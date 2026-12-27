#!/usr/bin/env python3
"""Tune acoustic ADR baselines by train-only LOSO CV and evaluate the test set."""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
import warnings
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import minisom
import numpy as np
import opensmile
import pandas as pd
import scipy
import sklearn
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from acoustic_adr import ADRConfig, ADRTransformer


PAPER_RESULTS = {
    "classification": {
        "DT": {"cv": 0.7892, "test": 0.6056},
        "SVM": {"cv": 0.6928, "test": 0.6479},
    },
    "regression": {
        "DT": {"cv": 6.88, "test": 6.47},
        "SVR": {"cv": 6.96, "test": 6.09},
        "RF": {"cv": 7.89, "test": 8.18},
        "GP": {"cv": 6.71, "test": 6.81},
    },
}


def parse_int_list(value: str) -> List[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item < 2 for item in values):
        raise argparse.ArgumentTypeError("clusters must be comma-separated integers >= 2")
    return sorted(set(values))


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-dir", type=Path, default=script_dir / "artifacts/egemaps_100ms"
    )
    parser.add_argument(
        "--results-dir", type=Path, default=script_dir / "artifacts/results"
    )
    parser.add_argument(
        "--clusters",
        type=parse_int_list,
        default=parse_int_list(
            "5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100"
        ),
        help="SOM cluster candidates; reference [12] used 5,10,...,100",
    )
    parser.add_argument("--som-iterations", type=int, default=20000)
    parser.add_argument(
        "--som-max-frames",
        type=int,
        default=200000,
        help="maximum SOM candidate frames; 200000 includes all local training frames",
    )
    parser.add_argument("--frame-scaler", choices=["minmax", "standard"], default="minmax")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--rf-trees", type=int, default=100)
    parser.add_argument(
        "--scale-model-input",
        action="store_true",
        help="Standardise ADR vectors before SVM/SVR/GP (not stated in the paper)",
    )
    parser.add_argument(
        "--clip-mmse",
        action="store_true",
        help="Clip final test predictions to [0,30] (off for paper comparison)",
    )
    parser.add_argument("--force-adr", action="store_true")
    return parser.parse_args()


def load_recordings(rows: pd.DataFrame) -> List[np.ndarray]:
    recordings = []
    for row in rows.itertuples(index=False):
        with np.load(row.cache_path, allow_pickle=False) as cached:
            values = cached["features"].astype(np.float32, copy=False)
        if values.ndim != 2 or values.shape[1] != 88 or not np.isfinite(values).all():
            raise ValueError("Invalid feature cache for {}: {}".format(row.id, values.shape))
        recordings.append(values)
    return recordings


def adr_cache_path(results_dir: Path, config: ADRConfig) -> Path:
    return results_dir / "adr" / (
        "c{c}_scale-{scale}_iter-{iterations}_max-{maximum}_seed-{seed}.npz".format(
            c=config.n_clusters,
            scale=config.scaler,
            iterations=config.som_iterations,
            maximum=config.som_max_frames,
            seed=config.random_state,
        )
    )


def make_adr_matrices(
    train_recordings: Sequence[np.ndarray],
    test_recordings: Sequence[np.ndarray],
    train_ids: Sequence[str],
    test_ids: Sequence[str],
    config: ADRConfig,
    results_dir: Path,
    force: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    cache_path = adr_cache_path(results_dir, config)
    if cache_path.exists() and not force:
        with np.load(cache_path, allow_pickle=False) as cached:
            if (
                list(cached["train_ids"].astype(str)) == list(train_ids)
                and list(cached["test_ids"].astype(str)) == list(test_ids)
            ):
                print("ADR C={}: loading {}".format(config.n_clusters, cache_path))
                return cached["x_train"], cached["x_test"]

    print(
        "ADR C={}: fitting SOM ({} iterations; <= {} sampled frames)".format(
            config.n_clusters, config.som_iterations, config.som_max_frames
        ),
        flush=True,
    )
    transformer = ADRTransformer(config)
    x_train = transformer.fit_transform(train_recordings)
    x_test = transformer.transform(test_recordings)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        x_train=x_train,
        x_test=x_test,
        train_ids=np.asarray(train_ids, dtype="U"),
        test_ids=np.asarray(test_ids, dtype="U"),
        codebook=transformer.codebook_,
        scaler_scale=np.asarray(transformer.scaler_.scale_),
        scaler_min=np.asarray(
            getattr(transformer.scaler_, "min_", getattr(transformer.scaler_, "mean_", []))
        ),
    )
    return x_train, x_test


def maybe_scaled(estimator, enabled: bool):
    if enabled:
        return make_pipeline(StandardScaler(), estimator)
    return estimator


def classification_model(
    name: str, parameter: float, seed: int, scale_model_input: bool
):
    if name == "DT":
        return DecisionTreeClassifier(
            min_samples_leaf=int(parameter), random_state=seed
        )
    if name == "SVM":
        return maybe_scaled(
            SVC(kernel="linear", C=float(parameter)), scale_model_input
        )
    raise KeyError(name)


def regression_model(
    name: str, seed: int, rf_trees: int, scale_model_input: bool
):
    if name == "DT":
        return DecisionTreeRegressor(
            criterion="squared_error", min_samples_leaf=20, random_state=seed
        )
    if name == "SVR":
        return maybe_scaled(
            SVR(kernel="rbf", C=0.1, gamma="scale"), scale_model_input
        )
    if name == "RF":
        return RandomForestRegressor(
            n_estimators=rf_trees,
            criterion="squared_error",
            random_state=seed,
            n_jobs=1,
        )
    if name == "GP":
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * RBF(1.0, (1e-2, 1e3))
            + WhiteKernel(1.0, (1e-5, 1e2))
        )
        gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=0,
            random_state=seed,
        )
        return maybe_scaled(gp, scale_model_input)
    raise KeyError(name)


def loo_predictions(estimator, x: np.ndarray, y: np.ndarray, jobs: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        return cross_val_predict(
            estimator,
            x,
            y,
            cv=LeaveOneOut(),
            n_jobs=jobs,
            method="predict",
        )


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_ad": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity_ad": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity_cn": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "f1_ad": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    correlation = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 0 else float("nan")
    return {
        "rmse": float(rmse),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "pearson_r": correlation,
    }


def choose_best(rows: List[Dict], task: str) -> Dict:
    if task == "classification":
        return sorted(
            rows,
            key=lambda row: (
                -row["cv_accuracy"],
                row["clusters"],
                row.get("parameter", 0),
            ),
        )[0]
    return sorted(rows, key=lambda row: (row["cv_rmse"], row["clusters"]))[0]


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def main() -> int:
    args = parse_args()
    jobs = args.jobs
    if platform.system() == "Windows" and jobs > 1:
        print(
            "Windows detected: reducing --jobs from {} to 1 to avoid joblib worker memory exhaustion.".format(
                jobs
            ),
            flush=True,
        )
        jobs = 1
    started = time.time()
    feature_dir = args.feature_dir.resolve()
    results_dir = args.results_dir.resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = feature_dir / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(
            "Feature manifest not found. Run extract_features.py first: {}".format(
                manifest_path
            )
        )
    manifest = pd.read_csv(manifest_path)
    train = manifest.loc[manifest["split"] == "train"].reset_index(drop=True)
    test = manifest.loc[manifest["split"] == "test"].reset_index(drop=True)
    if len(train) != 163 or len(test) != 71:
        raise ValueError("Expected 163 usable train and 71 test rows; got {}/{}".format(len(train), len(test)))
    if train["id"].duplicated().any() or test["id"].duplicated().any():
        raise ValueError("Duplicate subject IDs in feature manifest")

    train_recordings = load_recordings(train)
    test_recordings = load_recordings(test)
    train_ids = train["id"].tolist()
    test_ids = test["id"].tolist()
    y_class_train = train["y_class"].to_numpy(dtype=int)
    y_class_test = test["y_class"].to_numpy(dtype=int)
    y_mmse_train = train["mmse"].to_numpy(dtype=float)
    y_mmse_test = test["mmse"].to_numpy(dtype=float)

    adr_by_clusters = {}
    for clusters in args.clusters:
        config = ADRConfig(
            n_clusters=clusters,
            scaler=args.frame_scaler,
            som_iterations=args.som_iterations,
            som_max_frames=args.som_max_frames,
            random_state=args.seed,
        )
        adr_by_clusters[clusters] = make_adr_matrices(
            train_recordings,
            test_recordings,
            train_ids,
            test_ids,
            config,
            results_dir,
            args.force_adr,
        )

    cv_rows: List[Dict] = []
    selected: Dict[str, Dict] = {"classification": {}, "regression": {}}
    test_results: Dict[str, Dict] = {"classification": {}, "regression": {}}
    prediction_table = pd.DataFrame(
        {
            "id": test_ids,
            "true_class": y_class_test,
            "true_dx": test["dx"].tolist(),
            "true_mmse": y_mmse_test,
        }
    )

    classification_parameters = {
        "DT": [float(value) for value in range(1, 21)],
        "SVM": [round(value / 10.0, 1) for value in range(1, 11)],
    }
    for model_name, parameters in classification_parameters.items():
        model_rows = []
        for clusters in args.clusters:
            x_train, _ = adr_by_clusters[clusters]
            for parameter in parameters:
                estimator = classification_model(
                    model_name, parameter, args.seed, args.scale_model_input
                )
                predictions = loo_predictions(estimator, x_train, y_class_train, jobs)
                row = {
                    "task": "classification",
                    "model": model_name,
                    "clusters": clusters,
                    "parameter": parameter,
                    "parameter_name": "min_samples_leaf" if model_name == "DT" else "C",
                    "cv_accuracy": float(accuracy_score(y_class_train, predictions)),
                    "cv_rmse": np.nan,
                }
                cv_rows.append(row)
                model_rows.append(row)
            print("CV classification {} C={}: done".format(model_name, clusters), flush=True)
        best = choose_best(model_rows, "classification")
        selected["classification"][model_name] = best
        x_train, x_test = adr_by_clusters[best["clusters"]]
        estimator = classification_model(
            model_name, best["parameter"], args.seed, args.scale_model_input
        )
        estimator.fit(x_train, y_class_train)
        predictions = estimator.predict(x_test).astype(int)
        metrics = classification_metrics(y_class_test, predictions)
        test_results["classification"][model_name] = metrics
        prediction_table["pred_class_{}".format(model_name.lower())] = predictions

    for model_name in ["DT", "SVR", "RF", "GP"]:
        model_rows = []
        for clusters in args.clusters:
            x_train, _ = adr_by_clusters[clusters]
            estimator = regression_model(
                model_name, args.seed, args.rf_trees, args.scale_model_input
            )
            predictions = loo_predictions(estimator, x_train, y_mmse_train, jobs)
            row = {
                "task": "regression",
                "model": model_name,
                "clusters": clusters,
                "parameter": np.nan,
                "parameter_name": "fixed",
                "cv_accuracy": np.nan,
                "cv_rmse": float(math.sqrt(mean_squared_error(y_mmse_train, predictions))),
            }
            cv_rows.append(row)
            model_rows.append(row)
            print("CV regression {} C={}: done".format(model_name, clusters), flush=True)
        best = choose_best(model_rows, "regression")
        selected["regression"][model_name] = best
        x_train, x_test = adr_by_clusters[best["clusters"]]
        estimator = regression_model(
            model_name, args.seed, args.rf_trees, args.scale_model_input
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator.fit(x_train, y_mmse_train)
        predictions = estimator.predict(x_test).astype(float)
        if args.clip_mmse:
            predictions = np.clip(predictions, 0.0, 30.0)
        metrics = regression_metrics(y_mmse_test, predictions)
        test_results["regression"][model_name] = metrics
        prediction_table["pred_mmse_{}".format(model_name.lower())] = predictions

    comparison_rows = []
    for model_name, paper in PAPER_RESULTS["classification"].items():
        observed_cv = selected["classification"][model_name]["cv_accuracy"]
        observed_test = test_results["classification"][model_name]["accuracy"]
        comparison_rows.append(
            {
                "task": "classification",
                "model": model_name,
                "metric": "accuracy",
                "paper_cv": paper["cv"],
                "our_cv": observed_cv,
                "cv_delta": observed_cv - paper["cv"],
                "paper_test": paper["test"],
                "our_test": observed_test,
                "test_delta": observed_test - paper["test"],
            }
        )
    for model_name, paper in PAPER_RESULTS["regression"].items():
        observed_cv = selected["regression"][model_name]["cv_rmse"]
        observed_test = test_results["regression"][model_name]["rmse"]
        comparison_rows.append(
            {
                "task": "regression",
                "model": model_name,
                "metric": "rmse",
                "paper_cv": paper["cv"],
                "our_cv": observed_cv,
                "cv_delta": observed_cv - paper["cv"],
                "paper_test": paper["test"],
                "our_test": observed_test,
                "test_delta": observed_test - paper["test"],
            }
        )

    pd.DataFrame(cv_rows).to_csv(results_dir / "cv_search.csv", index=False)
    prediction_table.to_csv(results_dir / "test_predictions.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(
        results_dir / "paper_comparison.csv", index=False
    )

    run_record = {
        "config": {
            "clusters": args.clusters,
            "som_iterations": args.som_iterations,
            "som_max_frames": args.som_max_frames,
            "frame_scaler": args.frame_scaler,
            "seed": args.seed,
            "jobs": jobs,
            "rf_trees": args.rf_trees,
            "scale_model_input": args.scale_model_input,
            "clip_mmse": args.clip_mmse,
        },
        "data": {
            "train_subjects": len(train),
            "test_subjects": len(test),
            "missing_training_audio": ["adrso024", "adrso056", "adrso078"],
        },
        "selected_by_train_loso_cv": selected,
        "test_results": test_results,
        "paper_results": PAPER_RESULTS,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "opensmile": opensmile.__version__,
            "minisom": getattr(minisom, "__version__", "2.3.1"),
            "joblib": joblib.__version__,
        },
        "elapsed_seconds": time.time() - started,
        "limitations": [
            "Three of the paper's 166 training WAVs are absent, leaving 163.",
            "The ADReSSo paper does not report SOM topology, cluster count, training schedule, feature scaling, or random seed.",
            "The paper does not fully specify RF or GP implementation defaults.",
            "scikit-learn estimators are not bit-equivalent to the paper's MATLAB R2019a estimators.",
        ],
    }
    (results_dir / "results.json").write_text(
        json.dumps(json_safe(run_record), indent=2) + "\n", encoding="utf-8"
    )

    print("\nTest results")
    for name, metrics in test_results["classification"].items():
        print(
            "  {:3s} classification: accuracy={:.4f}, macro-F1={:.4f}, confusion=[[{}, {}], [{}, {}]]".format(
                name,
                metrics["accuracy"],
                metrics["macro_f1"],
                metrics["tn"],
                metrics["fp"],
                metrics["fn"],
                metrics["tp"],
            )
        )
    for name, metrics in test_results["regression"].items():
        print(
            "  {:3s} MMSE: RMSE={:.4f}, MAE={:.4f}, r={:.4f}".format(
                name, metrics["rmse"], metrics["mae"], metrics["pearson_r"]
            )
        )
    print("Wrote results to {}".format(results_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
