"""Migration from the 2026-12-23 version layout to the task-first layout (datasets/, benchmarks/, sources/annotated/)."""

import importlib.util
import json
from pathlib import Path

import pytest

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "migrate_detection_layout_v2", PROJECT_ROOT / "document" / "detection" / "scripts" / "migrate" / "migrate_detection_layout_v2.py")
migrate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(migrate)


def touch(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_v1_tree(root: Path) -> None:
    for version in ("v1.0.0", "v1.1.0"):
        touch(root / version / "data.yaml")
        touch(root / version / "export_record.json")
        touch(root / version / "images" / "train" / "a.jpg")
        touch(root / version / "labels" / "train" / "a.txt")
    touch(root / "eval" / "fair_val" / "data.yaml")
    touch(root / "eval" / "fair_val" / "images" / "f.jpg")
    touch(root / "eval" / "refine_val" / "data.yaml")
    touch(root / "eval" / "refine_val" / "images" / "val" / "r.jpg")
    touch(root / "sources" / "cvat_backups" / "state.json")
    touch(root / "sources" / "human_labels" / "hl_v1" / "labels.json")
    touch(root / "sources" / "review" / "train_r2" / "manifest.csv")
    touch(root / "sources" / "pseudo" / "pl1" / "selection.json")
    touch(root / "sources" / "migration_moves.json")
    touch(root / "sources" / "migration_report.md")
    touch(root / "temp" / "ft_old" / "data.yaml")
    touch(root / "temp" / "DO_NOT_USE.md")


def relative_files(root: Path) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


def test_plan_maps_each_folder_to_its_task_first_location(tmp_path: Path) -> None:
    make_v1_tree(tmp_path)
    plan = {move.source.relative_to(tmp_path).as_posix(): move.target.relative_to(tmp_path).as_posix() for move in migrate.plan_moves(tmp_path)}
    assert plan == {
        "v1.0.0": "datasets/v1.0.0",
        "v1.1.0": "datasets/v1.1.0",
        "eval/fair_val": "benchmarks/fair_val",
        "eval/refine_val": "benchmarks/refine_val",
        "sources/cvat_backups": "sources/annotated/cvat_backups",
        "sources/human_labels": "sources/annotated/human_labels",
        "sources/review": "sources/annotated/review",
        "sources/pseudo": "sources/pseudo_labeled",
    }


def test_quarantine_and_earlier_reports_stay_where_they_are(tmp_path: Path) -> None:
    make_v1_tree(tmp_path)
    migrate.run(tmp_path, apply=True)
    assert (tmp_path / "temp" / "ft_old" / "data.yaml").is_file()
    assert (tmp_path / "temp" / "DO_NOT_USE.md").is_file()
    assert (tmp_path / "sources" / "migration_moves.json").is_file()
    assert (tmp_path / "sources" / "migration_report.md").is_file()


def test_dry_run_changes_nothing(tmp_path: Path) -> None:
    make_v1_tree(tmp_path)
    before = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*"))
    records = migrate.run(tmp_path, apply=False)
    assert sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*")) == before
    assert len(records) == 8


def test_apply_moves_directories_and_keeps_every_file(tmp_path: Path) -> None:
    make_v1_tree(tmp_path)
    files_before = len(relative_files(tmp_path))
    records = migrate.run(tmp_path, apply=True)
    assert len(relative_files(tmp_path)) == files_before + 1  # the v2 moves record
    assert all(record["files_before"] == record["files_after"] for record in records)
    assert (tmp_path / "datasets" / "v1.0.0" / "images" / "train" / "a.jpg").is_file()
    assert (tmp_path / "benchmarks" / "fair_val" / "images" / "f.jpg").is_file()
    assert (tmp_path / "benchmarks" / "refine_val" / "images" / "val" / "r.jpg").is_file()
    assert (tmp_path / "sources" / "annotated" / "cvat_backups" / "state.json").is_file()
    assert (tmp_path / "sources" / "pseudo_labeled" / "pl1" / "selection.json").is_file()
    assert (tmp_path / "sources" / "migration_moves_v2.json").is_file()


def test_old_top_level_folders_are_gone_and_no_empty_scaffolding_is_made(tmp_path: Path) -> None:
    make_v1_tree(tmp_path)
    migrate.run(tmp_path, apply=True)
    assert not (tmp_path / "eval").exists()
    for old in ("v1.0.0", "v1.1.0"):
        assert not (tmp_path / old).exists()
    assert not (tmp_path / "staging").exists()
    assert not (tmp_path / "sources" / "raw").exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["benchmarks", "datasets", "sources", "temp"]


def test_a_second_run_finds_nothing_to_do(tmp_path: Path) -> None:
    make_v1_tree(tmp_path)
    migrate.run(tmp_path, apply=True)
    assert migrate.plan_moves(tmp_path) == []
    assert migrate.run(tmp_path, apply=True) == []


def test_a_conflicting_target_aborts_before_any_move(tmp_path: Path) -> None:
    make_v1_tree(tmp_path)
    touch(tmp_path / "datasets" / "v1.0.0" / "already.txt")
    with pytest.raises(FileExistsError):
        migrate.run(tmp_path, apply=True)
    assert (tmp_path / "v1.1.0" / "data.yaml").is_file()
    assert (tmp_path / "eval" / "fair_val" / "data.yaml").is_file()
    assert not (tmp_path / "sources" / "migration_moves_v2.json").exists()


def test_a_second_move_onto_the_same_target_is_refused(tmp_path: Path) -> None:
    make_v1_tree(tmp_path)
    moves = migrate.plan_moves(tmp_path)
    clash = migrate.Move(moves[0].source, moves[1].target)
    with pytest.raises(ValueError):
        migrate.check_plan(tmp_path, [moves[1], clash])


def make_tree_with_yaml_paths(root: Path) -> None:
    make_v1_tree(root)
    for version in ("v1.0.0", "v1.1.0"):
        touch(root / version / "data.yaml", f"path: /old/place/{version}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
        touch(root / version / "export_record.json", json.dumps({"version": version, "replaced_stems": ["a", "b"]}))
    touch(root / "eval" / "fair_val" / "data.yaml", "path: /old/place/eval/fair_val\ntrain: images\nval: images\n")
    touch(root / "eval" / "refine_val" / "data.yaml", "path: /old/place/eval/refine_val\ntrain: images/val\nval: images/val\n")
    touch(root / "eval" / "refine_val" / "data_C000011.yaml", "path: /old/place/eval/refine_val\ntrain: images/val\nval: images/val\n")


def snapshot(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def test_export_record_is_renamed_to_manifest_with_identical_content(tmp_path: Path) -> None:
    make_tree_with_yaml_paths(tmp_path)
    original = (tmp_path / "v1.0.0" / "export_record.json").read_bytes()
    migrate.run_full(tmp_path, apply=True)
    assert (tmp_path / "datasets" / "v1.0.0" / "manifest.json").read_bytes() == original
    assert not (tmp_path / "datasets" / "v1.0.0" / "export_record.json").exists()


def test_yaml_path_points_to_the_new_location_and_nothing_else_changes(tmp_path: Path) -> None:
    make_tree_with_yaml_paths(tmp_path)
    migrate.run_full(tmp_path, apply=True)
    version = (tmp_path / "datasets" / "v1.0.0" / "data.yaml").read_text(encoding="utf-8")
    assert version == f"path: {tmp_path / 'datasets' / 'v1.0.0'}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n"
    assert (tmp_path / "benchmarks" / "fair_val" / "data.yaml").read_text(encoding="utf-8").startswith(f"path: {tmp_path / 'benchmarks' / 'fair_val'}\n")
    assert (tmp_path / "benchmarks" / "refine_val" / "data_C000011.yaml").read_text(encoding="utf-8").startswith(
        f"path: {tmp_path / 'benchmarks' / 'refine_val'}\n")


def test_the_dry_run_lists_renames_and_yaml_rewrites_without_touching_anything(tmp_path: Path) -> None:
    make_tree_with_yaml_paths(tmp_path)
    before = snapshot(tmp_path)
    plan = migrate.run_full(tmp_path, apply=False)
    assert snapshot(tmp_path) == before
    assert len(plan["renames"]) == 2
    assert len(plan["yaml_paths"]) == 5


def test_a_second_full_run_finds_no_rename_and_no_yaml_rewrite(tmp_path: Path) -> None:
    make_tree_with_yaml_paths(tmp_path)
    migrate.run_full(tmp_path, apply=True)
    again = migrate.run_full(tmp_path, apply=True)
    assert again["moves"] == [] and again["renames"] == [] and again["yaml_paths"] == []


def test_a_version_that_already_has_a_manifest_aborts_before_any_move(tmp_path: Path) -> None:
    make_tree_with_yaml_paths(tmp_path)
    touch(tmp_path / "v1.0.0" / "manifest.json")
    with pytest.raises(FileExistsError):
        migrate.run_full(tmp_path, apply=True)
    assert (tmp_path / "v1.0.0" / "export_record.json").is_file()
    assert not (tmp_path / "datasets").exists()


def test_revert_restores_the_tree_byte_for_byte(tmp_path: Path) -> None:
    make_tree_with_yaml_paths(tmp_path)
    before = snapshot(tmp_path)
    migrate.run_full(tmp_path, apply=True)
    assert snapshot(tmp_path) != before
    migrate.revert(tmp_path)
    restored = snapshot(tmp_path)
    assert restored.pop("sources/migration_moves_v2.reverted.json")
    assert restored == before
    for new_folder in ("datasets", "benchmarks"):
        assert not (tmp_path / new_folder).exists()
    assert not (tmp_path / "sources" / "annotated").exists()


def test_revert_keeps_the_record_under_a_different_name(tmp_path: Path) -> None:
    make_tree_with_yaml_paths(tmp_path)
    migrate.run_full(tmp_path, apply=True)
    migrate.revert(tmp_path)
    assert not (tmp_path / "sources" / "migration_moves_v2.json").exists()
    assert (tmp_path / "sources" / "migration_moves_v2.reverted.json").is_file()


def test_revert_refuses_when_an_original_location_is_occupied(tmp_path: Path) -> None:
    make_tree_with_yaml_paths(tmp_path)
    migrate.run_full(tmp_path, apply=True)
    touch(tmp_path / "v1.0.0" / "stray.txt")
    after_apply = snapshot(tmp_path)
    with pytest.raises(FileExistsError):
        migrate.revert(tmp_path)
    assert snapshot(tmp_path) == after_apply


def test_revert_without_a_record_fails_clearly(tmp_path: Path) -> None:
    make_tree_with_yaml_paths(tmp_path)
    with pytest.raises(FileNotFoundError):
        migrate.revert(tmp_path)


def test_the_moves_record_lists_every_move_with_file_counts(tmp_path: Path) -> None:
    make_v1_tree(tmp_path)
    migrate.run(tmp_path, apply=True)
    record = json.loads((tmp_path / "sources" / "migration_moves_v2.json").read_text(encoding="utf-8"))
    sources = {move["source"]: move for move in record["moves"]}
    assert sources["v1.0.0"]["target"] == "datasets/v1.0.0"
    assert sources["v1.0.0"]["files_before"] == sources["v1.0.0"]["files_after"] == 4
    assert record["leftovers"] == []
