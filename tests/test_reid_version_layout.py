"""Version-centric Re-ID dataset layout: paths, query/gallery partition, migration (plan, apply, verify, cleanup)."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from safetrajai.paths import PROJECT_ROOT
from safetrajai.reid import migration, version_layout, version_paths
from safetrajai.reid.manifest import MANIFEST_FIELDS, summarize
from safetrajai.reid.training.data import identity_labels, manifest_version, read_manifest
from safetrajai.reid.training.evaluate import split_query_gallery

SCRIPT = PROJECT_ROOT / "document" / "reid" / "scripts" / "migrate" / "migrate_to_versions.py"


def _row(cls: str, identity: str, camera: str, date: str, split: str, n: int) -> list[dict]:
    return [{"crop_path": f"{cls}/{identity}/{i:06d}.jpg", "identity": identity, "class": cls,
             "camera": camera, "date": date, "split": split} for i in range(n)]


def _rows(extra: list[dict] | None = None) -> list[dict]:
    rows = (_row("car", "C000011 s_20250512000000_track1", "C000011", "20250512", "train", 5)
            + _row("car", "C000011 s_20250512000000_track2", "C000011", "20250512", "train", 4)
            + _row("bus", "C000054 s_20250629000000_track7", "C000054", "20250629", "val", 6)
            + _row("car", "C000054 s_20250629000000_track8", "C000054", "20250629", "val", 5)
            + _row("car", "C000054 s_20250629000000_track9", "C000054", "20250629", "val", 1))
    return rows + (extra or [])


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _legacy_version(root: Path, version: str, rows: list[dict], summary_extra: dict) -> None:
    directory = root / "splits" / version
    _write_csv(directory / "manifest.csv", MANIFEST_FIELDS, rows)
    (directory / "summary.json").write_text(json.dumps({**summarize(rows), **summary_extra}), encoding="utf-8")
    (directory / "split_rules.yaml").write_text("val: []\n", encoding="utf-8")


@pytest.fixture
def legacy_root(tmp_path: Path) -> Path:
    root = tmp_path / "reid"
    _write_csv(root / "auto_exclusions.csv", ("class", "identity", "image", "action", "rule"),
               [{"class": "car", "identity": "x", "image": "a.jpg", "action": "remove", "rule": "r"}] * 3)
    _write_csv(root / "exclusions.csv", ("class", "identity", "image", "action"),
               [{"class": "car", "identity": "y", "image": "b.jpg", "action": "remove"}] * 2)
    _write_csv(root / "fragment_merges.csv", ("class", "identity", "merged_identity", "sequence", "score"),
               [{"class": "car", "identity": "p", "merged_identity": "q", "sequence": "s", "score": "0.9"}] * 4)
    excl = {"exclusions": {"auto": 3, "manual": 2}, "excluded_cameras": []}
    _legacy_version(root, "v1", _rows(), {})
    _legacy_version(root, "v2", _rows(), excl)
    _legacy_version(root, "v3", _rows(), {**excl, "merges": {"path": "dataset/reid/fragment_merges.csv",
                                                              "merged_identities": 4, "merged_into": 4}})
    (root / "temp").mkdir()
    (root / "temp" / "DO_NOT_USE.md").write_text("# x\n| a | dataset/reid/temp/x | d | r | mv \"dataset/reid/temp/x\" \"dataset/reid/\" |\n",
                                                 encoding="utf-8")
    for row in _rows():
        crop = root / "crops" / row["crop_path"]
        crop.parent.mkdir(parents=True, exist_ok=True)
        crop.write_bytes(b"jpg")
    return root


def _tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_ownership_follows_summary_records(legacy_root: Path) -> None:
    owned = {v: migration.owned_metadata(legacy_root, v) for v in ("v1", "v2", "v3")}
    assert owned["v1"] == {}
    assert sorted(owned["v2"]) == ["auto_exclusions.csv", "exclusions.csv"]
    assert sorted(owned["v3"]) == ["auto_exclusions.csv", "exclusions.csv", "fragment_merges.csv"]


def test_ownership_rejects_count_mismatch(legacy_root: Path) -> None:
    summary = legacy_root / "splits" / "v2" / "summary.json"
    data = json.loads(summary.read_text(encoding="utf-8"))
    data["exclusions"]["auto"] = 99
    summary.write_text(json.dumps(data), encoding="utf-8")
    assert "auto_exclusions.csv" not in migration.owned_metadata(legacy_root, "v2")
    assert "auto_exclusions.csv" in migration.plan_migration(legacy_root)["unowned_metadata_sources"]["v2"]


def test_partition_matches_eval_protocol() -> None:
    rows = _rows()
    parts = version_layout.partition_rows(rows, seed=0)
    val = [r for r in rows if r["split"] == "val"]
    labels = identity_labels(val)
    queries, gallery = split_query_gallery(np.array([labels[(r["class"], r["identity"])] for r in val]), 0)
    assert parts["train"] == [r for r in rows if r["split"] == "train"]
    assert {r["crop_path"] for r in parts["query"]} == {val[i]["crop_path"] for i in queries}
    assert {r["crop_path"] for r in parts["gallery"]} == {val[i]["crop_path"] for i in gallery}
    assert len(parts["query"]) == 2
    assert len(parts["query"]) + len(parts["gallery"]) == len(val)


def test_paths_resolve_new_and_legacy_layout(tmp_path: Path) -> None:
    assert version_paths.manifest_path("v3", tmp_path) == tmp_path / "v3" / "splits" / "manifest.csv"
    assert version_paths.resolve_manifest("v3", tmp_path, None) == tmp_path / "v3" / "splits" / "manifest.csv"
    assert version_paths.resolve_manifest("v3", tmp_path, tmp_path / "old") == tmp_path / "old" / "v3" / "manifest.csv"
    assert manifest_version(tmp_path / "v3" / "splits" / "manifest.csv") == "v3"
    assert manifest_version(tmp_path / "old" / "v3" / "manifest.csv") == "v3"
    assert version_paths.metadata_file("exclusions.csv", "v2", tmp_path) == tmp_path / "v2" / "metadata" / "exclusions.csv"
    assert version_paths.metadata_file("exclusions.csv", None, tmp_path) == tmp_path / "_workspace" / "working" / "exclusions.csv"


def test_dry_run_changes_nothing(legacy_root: Path) -> None:
    before = _tree(legacy_root)
    plan = migration.plan_migration(legacy_root)
    assert _tree(legacy_root) == before
    assert any(op["dst"].endswith("v3/metadata/fragment_merges.csv") for op in plan["ops"])
    assert not any(op["dst"].endswith("v2/metadata/fragment_merges.csv") for op in plan["ops"])
    assert any("crops" in item["path"] for item in plan["kept"])


def test_apply_builds_complete_versions_without_touching_legacy(legacy_root: Path) -> None:
    legacy_before = _tree(legacy_root)
    migration.apply_migration(legacy_root, seed=0)
    for version in ("v1", "v2", "v3"):
        base = legacy_root / version
        for name in ("bounding_box_train", "bounding_box_test", "query", "crops", "metadata", "splits"):
            assert (base / name).is_dir(), (version, name)
        assert (base / "dataset.yaml").is_file() and (base / "README.md").is_file()
        manifest = read_manifest(base / "splits" / "manifest.csv")
        train = read_manifest(base / "bounding_box_train" / "images.csv")
        gallery = read_manifest(base / "bounding_box_test" / "images.csv")
        query = read_manifest(base / "query" / "images.csv")
        assert sorted(r["crop_path"] for r in train + gallery + query) == sorted(r["crop_path"] for r in manifest)
        config = yaml.safe_load((base / "dataset.yaml").read_text(encoding="utf-8"))
        assert config["dataset_version"] == version and config["crop_root"] == "../crops"
    assert not (legacy_root / "v1" / "metadata" / "exclusions.csv").exists()
    assert (legacy_root / "v2" / "metadata" / "exclusions.csv").exists()
    assert not (legacy_root / "v2" / "metadata" / "fragment_merges.csv").exists()
    assert (legacy_root / "v3" / "metadata" / "fragment_merges.csv").exists()
    assert set(legacy_before) <= set(_tree(legacy_root))
    with pytest.raises(FileExistsError):
        migration.apply_migration(legacy_root, seed=0)


def test_verify_passes_then_detects_identity_leakage(legacy_root: Path) -> None:
    migration.apply_migration(legacy_root, seed=0)
    report = migration.verify_migration(legacy_root, eval_cameras={"C000025"}, sample=50)
    assert report["ok"], report
    leak = legacy_root / "v2" / "bounding_box_train" / "images.csv"
    rows = read_manifest(leak)
    rows.append({**rows[0], "identity": "C000054 s_20250629000000_track7", "class": "bus"})
    _write_csv(leak, MANIFEST_FIELDS, rows)
    assert not migration.verify_migration(legacy_root, eval_cameras={"C000025"}, sample=50)["ok"]


def test_verify_flags_eval_camera(legacy_root: Path) -> None:
    migration.apply_migration(legacy_root, seed=0)
    assert not migration.verify_migration(legacy_root, eval_cameras={"C000054"}, sample=10)["ok"]


def test_cleanup_moves_legacy_into_workspace_and_deletes_nothing(legacy_root: Path) -> None:
    migration.apply_migration(legacy_root, seed=0)
    files_before = {p.name for p in legacy_root.rglob("*") if p.is_file()}
    migration.cleanup_legacy(legacy_root, eval_cameras={"C000025"}, sample=10)
    assert not (legacy_root / "splits").exists() and not (legacy_root / "temp").exists()
    assert not (legacy_root / "exclusions.csv").exists()
    assert (legacy_root / "_workspace" / "legacy" / "splits" / "v2" / "manifest.csv").exists()
    assert (legacy_root / "_workspace" / "temp" / "DO_NOT_USE.md").exists()
    assert "dataset/reid/_workspace/temp/x" in (legacy_root / "_workspace" / "temp" / "DO_NOT_USE.md").read_text(encoding="utf-8")
    assert (legacy_root / "crops").is_dir()
    assert files_before <= {p.name for p in legacy_root.rglob("*") if p.is_file()}


def test_cleanup_refuses_when_verification_fails(legacy_root: Path) -> None:
    migration.apply_migration(legacy_root, seed=0)
    (legacy_root / "v3" / "bounding_box_test" / "images.csv").write_text("crop_path\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        migration.cleanup_legacy(legacy_root, eval_cameras={"C000025"}, sample=10)
    assert (legacy_root / "splits" / "v3" / "manifest.csv").exists()


def test_cli_defaults_to_dry_run(legacy_root: Path) -> None:
    before = _tree(legacy_root)
    result = subprocess.run([sys.executable, str(SCRIPT), "--root", str(legacy_root)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "dry-run" in result.stdout
    assert _tree(legacy_root) == before


def _index_rows(tmp_path: Path) -> Path:
    crops = tmp_path / "crops"
    (crops / "_index").mkdir(parents=True)
    fields = ["crop_path", "identity", "class", "camera", "date", "time_s", "frame"]
    rows = [{"crop_path": f"car/{ident}/{i:06d}.jpg", "identity": ident, "class": "car", "camera": cam, "date": date_, "time_s": i, "frame": i}
            for ident, cam, date_ in (("C000011 s_20250512000000_track1", "C000011", "20250512"),
                                      ("C000054 s_20250629000000_track2", "C000054", "20250629"))
            for i in range(6)]
    with (crops / "_index" / "s.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path


def test_build_reid_split_writes_complete_version(tmp_path: Path) -> None:
    root = _index_rows(tmp_path)
    working = root / "_workspace" / "working"
    _write_csv(working / "exclusions.csv", ("class", "identity", "image", "action"), [])
    cmd = [sys.executable, str(PROJECT_ROOT / "document/reid/scripts/data/build_reid_split.py"), "--dataset-version", "vx",
           "--dataset-root", str(root), "--rules", str(PROJECT_ROOT / "config/reid/reid_split.yaml")]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    base = root / "vx"
    assert (base / "splits" / "manifest.csv").exists() and (base / "metadata" / "exclusions.csv").exists()
    assert not (base / "metadata" / "auto_exclusions.csv").exists()
    assert len(read_manifest(base / "bounding_box_train" / "images.csv")) == 6
    assert len(read_manifest(base / "query" / "images.csv")) == 1
    assert (base / "README.md").exists() and (base / "dataset.yaml").exists()
    again = subprocess.run(cmd, capture_output=True, text=True)
    assert again.returncode != 0 and "已存在" in (again.stderr + again.stdout)


def test_train_pack_eval_scripts_accept_dataset_version_and_legacy_flags() -> None:
    for name in ("train_reid.py", "pack_manifest.py", "eval_reid.py", "fusion_distance_stats.py"):
        out = subprocess.run([sys.executable, str(PROJECT_ROOT / "document" / "reid" / "scripts" / "train" / name), "--help"],
                             capture_output=True, text=True).stdout
        assert "--dataset-version" in out and "--version" in out and "--splits-root" in out, name
