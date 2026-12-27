#!/usr/bin/env python3
"""Extract 88-dimensional eGeMAPS functionals every 100 ms."""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import opensmile
import pandas as pd


_SMILE = None


def _make_smile(frame_config: str):
    return opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv01b,
        feature_level=opensmile.FeatureLevel.Functionals,
        options={"frameModeFunctionalsConf": frame_config},
        mixdown=True,
        loglevel=1,
    )


def _init_worker(frame_config: str):
    global _SMILE
    _SMILE = _make_smile(frame_config)


def _extract_one(job: Dict[str, str]) -> Tuple[str, int, str]:
    global _SMILE
    output = Path(job["cache_path"])
    if output.exists() and job["force"] != "1":
        with np.load(output, allow_pickle=False) as cached:
            return job["id"], int(cached["features"].shape[0]), "cached"

    table = _SMILE.process_file(job["audio_path"])
    features = table.to_numpy(dtype=np.float32, copy=True)
    if features.ndim != 2 or features.shape[1] != 88:
        raise RuntimeError(
            "{} produced an unexpected feature shape {}".format(
                job["audio_path"], features.shape
            )
        )
    if features.shape[0] == 0 or not np.isfinite(features).all():
        raise RuntimeError("{} produced empty or non-finite features".format(job["audio_path"]))

    starts = table.index.get_level_values("start").total_seconds().to_numpy(
        dtype=np.float32
    )
    ends = table.index.get_level_values("end").total_seconds().to_numpy(
        dtype=np.float32
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        features=features,
        starts_seconds=starts,
        ends_seconds=ends,
        feature_names=np.asarray(table.columns, dtype="U"),
        audio_size=np.int64(Path(job["audio_path"]).stat().st_size),
    )
    os.replace(str(temporary), str(output))
    return job["id"], features.shape[0], "extracted"


def build_manifest(repo_root: Path, cache_dir: Path) -> Tuple[pd.DataFrame, List[str]]:
    train_csv = repo_root / "diagnosis/train/adresso-train-mmse-scores.csv"
    train = pd.read_csv(train_csv)
    train = train.rename(columns={"adressfname": "id"})
    train["dx"] = train["dx"].str.lower()
    train["y_class"] = train["dx"].map({"cn": 0, "ad": 1})
    train["split"] = "train"
    train["audio_path"] = train.apply(
        lambda row: repo_root / "diagnosis/train/audio" / row["dx"] / (row["id"] + ".wav"),
        axis=1,
    )

    missing = train.loc[~train["audio_path"].map(Path.exists), "id"].tolist()
    train = train.loc[train["audio_path"].map(Path.exists)].copy()

    test_class_csv = (
        repo_root
        / "diagnosis/test-dist/test_set_labels/"
        / "test_results_task1_groundtruth_classification_ad_vs_cn.csv"
    )
    test_mmse_csv = (
        repo_root
        / "diagnosis/test-dist/test_set_labels/"
        / "test_results_task2_groundtruth_mmse_score_estimation_regression.csv"
    )
    test = pd.read_csv(test_class_csv).rename(columns={"ID": "id", "Dx": "dx"})
    test_mmse = pd.read_csv(test_mmse_csv).rename(columns={"ID": "id", "MMSE": "mmse"})
    test = test.merge(test_mmse, on="id", how="inner", validate="one_to_one")
    test["y_class"] = test["dx"].map({"Control": 0, "ProbableAD": 1})
    test["split"] = "test"
    test["audio_path"] = test["id"].map(
        lambda subject_id: repo_root / "diagnosis/test-dist/audio" / (subject_id + ".wav")
    )
    missing_test = test.loc[~test["audio_path"].map(Path.exists), "id"].tolist()
    if missing_test:
        raise FileNotFoundError("Test audio is missing for: {}".format(", ".join(missing_test)))

    columns = ["split", "id", "dx", "y_class", "mmse", "audio_path"]
    manifest = pd.concat([train[columns], test[columns]], ignore_index=True)
    manifest["cache_path"] = manifest.apply(
        lambda row: cache_dir / row["split"] / (row["id"] + ".npz"), axis=1
    )
    return manifest, missing


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=script_dir.parent)
    parser.add_argument(
        "--cache-dir", type=Path, default=script_dir / "artifacts/egemaps_100ms"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    cache_dir = args.cache_dir.resolve()
    frame_config = (
        Path(__file__).resolve().parent
        / "configs/FrameModeFunctionals_100ms.conf.inc"
    ).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest, missing = build_manifest(repo_root, cache_dir)
    if missing:
        print(
            "WARNING: excluding labelled training IDs with no WAV: {}".format(
                ", ".join(missing)
            ),
            file=sys.stderr,
        )

    jobs = []
    for row in manifest.itertuples(index=False):
        jobs.append(
            {
                "id": row.id,
                "audio_path": str(Path(row.audio_path).resolve()),
                "cache_path": str(Path(row.cache_path).resolve()),
                "force": "1" if args.force else "0",
            }
        )

    completed = 0
    total_frames = 0
    if args.workers == 1:
        _init_worker(str(frame_config))
        iterator = (_extract_one(job) for job in jobs)
        for subject_id, frame_count, status in iterator:
            completed += 1
            total_frames += frame_count
            print(
                "[{}/{}] {}: {} frames ({})".format(
                    completed, len(jobs), subject_id, frame_count, status
                ),
                flush=True,
            )
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(str(frame_config),),
        ) as pool:
            futures = {pool.submit(_extract_one, job): job for job in jobs}
            for future in as_completed(futures):
                subject_id, frame_count, status = future.result()
                completed += 1
                total_frames += frame_count
                print(
                    "[{}/{}] {}: {} frames ({})".format(
                        completed, len(jobs), subject_id, frame_count, status
                    ),
                    flush=True,
                )

    manifest_path = cache_dir / "manifest.csv"
    manifest_to_write = manifest.copy()
    for column in ["audio_path", "cache_path"]:
        manifest_to_write[column] = manifest_to_write[column].map(str)
    manifest_to_write.to_csv(manifest_path, index=False)

    metadata = {
        "feature_set": "openSMILE eGeMAPSv01b functionals",
        "opensmile_python_version": opensmile.__version__,
        "window_seconds": 0.1,
        "hop_seconds": 0.1,
        "mixdown": True,
        "feature_dimension": 88,
        "subjects": len(manifest),
        "train_subjects": int((manifest["split"] == "train").sum()),
        "test_subjects": int((manifest["split"] == "test").sum()),
        "total_frames": total_frames,
        "excluded_missing_train_audio": missing,
    }
    (cache_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print("Wrote {} and {} feature caches".format(manifest_path, len(manifest)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
