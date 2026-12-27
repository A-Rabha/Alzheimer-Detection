from pathlib import Path
import sys


MODULE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MODULE_DIR.parent
sys.path.insert(0, str(MODULE_DIR))

from extract_features import build_manifest


def test_manifest_matches_local_dataset(tmp_path):
    manifest, missing = build_manifest(REPO_ROOT, tmp_path)
    assert len(manifest.query("split == 'train'")) == 163
    assert len(manifest.query("split == 'test'")) == 71
    assert missing == ["adrso024", "adrso056", "adrso078"]
    assert not manifest["id"].duplicated().any()
    assert set(manifest.query("split == 'train'")["y_class"]) == {0, 1}
