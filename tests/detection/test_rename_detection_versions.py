"""Rename of the dataset/detection version folders to semantic versions (dry run first, manifest edits and run folders, fully reversible)."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "rename_detection_versions", PROJECT_ROOT / "document" / "detection" / "scripts" / "migrate" / "rename_detection_versions.py")
rename = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rename)

VERSION_MAP = {"ft_e2": "v1.0.0", "ft_r2_auto": "v2.0.0", "ft_r2": "v2.1.0"}
RUN_ID_MAP = {"ft_e2_s0": "v1.0.0_s0"}


def write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def make_tree(tmp_path: Path) -> tuple[Path, Path]:
    detection = tmp_path / "dataset" / "detection"
    runs = tmp_path / "runs" / "detection"
    for name, manifest in (
        ("ft_e2", {"version": "ft_e2", "base": "ft_e0", "frames": {"train": 2, "val": 1}}),
        ("ft_r2_auto", {"version": "ft_r2_auto", "frames": {"train": 2, "val": 1}, "note": "日本語 and ünï"}),
        ("ft_r2", {"version": "ft_r2", "base": "ft_r2_auto", "frames": {"train": 1, "val": 1}}),
    ):
        folder = detection / "datasets" / name
        write(folder / "manifest.json", json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
        write(folder / "data.yaml", f"path: {folder}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
        write(folder / "images" / "train" / "a.jpg", "x")
    write(runs / "finetune" / "ft_e2_s0" / "weights" / "best.pt", "w")
    write(runs / "finetune" / "ft_e2_s0" / "train_record.json", "{}")
    write(runs / "finetune" / "ft_e2_s0.log", "log")
    write(runs / "finetune" / "check" / "ft_e2" / "r.txt", "check")
    write(runs / "finetune" / "other" / "x.txt", "keep")
    return detection, runs


def snapshot(*roots: Path) -> dict[str, bytes]:
    return {str(path): path.read_bytes() for root in roots for path in sorted(root.rglob("*")) if path.is_file()}


def run_all(detection: Path, runs: Path, apply: bool) -> dict:
    return rename.run(detection, runs, VERSION_MAP, RUN_ID_MAP, apply=apply)


def test_dry_run_changes_nothing_and_reports_every_step(tmp_path: Path) -> None:
    detection, runs = make_tree(tmp_path)
    before = snapshot(detection, runs)
    plan = run_all(detection, runs, apply=False)
    assert snapshot(detection, runs) == before
    assert [(entry["old"], entry["new"]) for entry in plan["datasets"]] == [("ft_e2", "v1.0.0"), ("ft_r2", "v2.1.0"), ("ft_r2_auto", "v2.0.0")]
    assert len(plan["manifests"]) == 3 and len(plan["yaml_paths"]) == 3
    assert plan["run_paths"] == [
        {"source": "finetune/check/ft_e2", "target": "finetune/check/v1.0.0"},
        {"source": "finetune/ft_e2_s0", "target": "finetune/v1.0.0_s0"},
        {"source": "finetune/ft_e2_s0.log", "target": "finetune/v1.0.0_s0.log"},
    ]


def test_apply_renames_the_folders_and_keeps_every_file(tmp_path: Path) -> None:
    detection, runs = make_tree(tmp_path)
    files_before = sum(1 for path in tmp_path.rglob("*") if path.is_file())
    run_all(detection, runs, apply=True)
    assert sorted(path.name for path in (detection / "datasets").iterdir()) == ["v1.0.0", "v2.0.0", "v2.1.0"]
    assert (detection / "datasets" / "v2.1.0" / "images" / "train" / "a.jpg").is_file()
    assert (runs / "finetune" / "v1.0.0_s0" / "weights" / "best.pt").is_file()
    assert not (runs / "finetune" / "ft_e2_s0").exists() and (runs / "finetune" / "v1.0.0_s0.log").is_file()
    assert (runs / "finetune" / "check" / "v1.0.0" / "r.txt").is_file()
    assert sum(1 for path in tmp_path.rglob("*") if path.is_file()) == files_before + 1  # the record file


def test_manifest_changes_only_the_names_and_keeps_the_old_ones(tmp_path: Path) -> None:
    detection, runs = make_tree(tmp_path)
    original = json.loads((detection / "datasets" / "ft_r2" / "manifest.json").read_text(encoding="utf-8"))
    run_all(detection, runs, apply=True)
    changed = json.loads((detection / "datasets" / "v2.1.0" / "manifest.json").read_text(encoding="utf-8"))
    assert changed["version"] == "v2.1.0" and changed["base"] == "v2.0.0"
    assert changed["previous_name"] == "ft_r2" and changed["legacy_base"] == "ft_r2_auto"
    assert {key: value for key, value in changed.items() if key not in ("version", "base", "previous_name", "legacy_base")} == \
        {key: value for key, value in original.items() if key not in ("version", "base")}


def test_a_base_outside_the_map_stays_and_gets_no_legacy_base(tmp_path: Path) -> None:
    detection, runs = make_tree(tmp_path)
    run_all(detection, runs, apply=True)
    changed = json.loads((detection / "datasets" / "v1.0.0" / "manifest.json").read_text(encoding="utf-8"))
    assert changed["base"] == "ft_e0" and "legacy_base" not in changed and changed["previous_name"] == "ft_e2"
    auto = json.loads((detection / "datasets" / "v2.0.0" / "manifest.json").read_text(encoding="utf-8"))
    assert "base" not in auto and "legacy_base" not in auto and auto["note"] == "日本語 and ünï"


def test_data_yaml_path_points_to_the_new_folder_and_nothing_else_changes(tmp_path: Path) -> None:
    detection, runs = make_tree(tmp_path)
    run_all(detection, runs, apply=True)
    text = (detection / "datasets" / "v2.1.0" / "data.yaml").read_text(encoding="utf-8")
    assert text == f"path: {detection / 'datasets' / 'v2.1.0'}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n"


def test_the_record_carries_the_name_rules_for_the_text_rewrite(tmp_path: Path) -> None:
    detection, runs = make_tree(tmp_path)
    run_all(detection, runs, apply=True)
    record = json.loads((detection / rename.RECORD).read_text(encoding="utf-8"))
    assert record["name_rules"] == {**VERSION_MAP, **RUN_ID_MAP}
    assert len(record["datasets"]) == 3 and len(record["manifests"]) == 3 and len(record["run_paths"]) == 3


def test_a_second_apply_finds_nothing_to_do(tmp_path: Path) -> None:
    detection, runs = make_tree(tmp_path)
    run_all(detection, runs, apply=True)
    again = run_all(detection, runs, apply=True)
    assert again["datasets"] == [] and again["manifests"] == [] and again["yaml_paths"] == [] and again["run_paths"] == []


def test_an_existing_target_aborts_before_any_change(tmp_path: Path) -> None:
    detection, runs = make_tree(tmp_path)
    write(detection / "datasets" / "v2.1.0" / "already.txt", "x")
    before = snapshot(detection, runs)
    with pytest.raises(FileExistsError):
        run_all(detection, runs, apply=True)
    assert snapshot(detection, runs) == before


def test_a_manifest_that_does_not_round_trip_aborts_before_any_change(tmp_path: Path) -> None:
    detection, runs = make_tree(tmp_path)
    write(detection / "datasets" / "ft_r2" / "manifest.json", '{"version":"ft_r2","base":"ft_r2_auto"}')
    before = snapshot(detection, runs)
    with pytest.raises(ValueError):
        run_all(detection, runs, apply=True)
    assert snapshot(detection, runs) == before


def test_revert_restores_every_file_byte_for_byte(tmp_path: Path) -> None:
    detection, runs = make_tree(tmp_path)
    before = snapshot(detection, runs)
    run_all(detection, runs, apply=True)
    assert snapshot(detection, runs) != before
    rename.revert(detection, runs)
    after = {path: data for path, data in snapshot(detection, runs).items() if not path.endswith("rename_versions_v2.reverted.json")}
    assert after == before
    assert (detection / rename.REVERTED_RECORD).is_file() and not (detection / rename.RECORD).exists()


def test_revert_refuses_when_an_original_name_is_occupied(tmp_path: Path) -> None:
    detection, runs = make_tree(tmp_path)
    run_all(detection, runs, apply=True)
    write(detection / "datasets" / "ft_r2" / "squatter.txt", "x")
    with pytest.raises(FileExistsError):
        rename.revert(detection, runs)
    assert (detection / "datasets" / "v2.1.0" / "manifest.json").is_file()


def test_revert_refuses_when_a_manifest_was_edited_after_the_rename(tmp_path: Path) -> None:
    detection, runs = make_tree(tmp_path)
    run_all(detection, runs, apply=True)
    manifest = detection / "datasets" / "v2.1.0" / "manifest.json"
    manifest.write_text(manifest.read_text(encoding="utf-8").replace("v2.1.0", "v9.9.9"), encoding="utf-8")
    edited = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        rename.revert(detection, runs)
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == edited
    assert (detection / "datasets" / "v2.1.0").is_dir()


def test_revert_without_a_record_fails_clearly(tmp_path: Path) -> None:
    detection, runs = make_tree(tmp_path)
    with pytest.raises(FileNotFoundError):
        rename.revert(detection, runs)


def test_a_renamed_path_nested_inside_another_renamed_path_is_rejected(tmp_path: Path) -> None:
    detection, runs = make_tree(tmp_path)
    write(runs / "finetune" / "ft_e2_s0" / "ft_e2" / "x.txt", "nested")
    before = snapshot(detection, runs)
    with pytest.raises(ValueError):
        run_all(detection, runs, apply=True)
    assert snapshot(detection, runs) == before
