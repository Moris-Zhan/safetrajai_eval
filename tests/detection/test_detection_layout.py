"""Task-first dataset/detection layout: roots, the v1 migration plan (dry-run first), and no stale legacy paths in live code or on disk."""

import importlib.util
import re
from pathlib import Path

import pytest

from safetrajai import detection_layout as layout
from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "migrate_detection_layout", PROJECT_ROOT / "document" / "detection" / "scripts" / "migrate" / "migrate_detection_layout.py")
migrate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(migrate)


def touch(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_legacy_tree(root: Path) -> None:
    for version in ("v1.0.0", "v1.1.0"):
        touch(root / "exports" / version / "data.yaml")
        touch(root / "exports" / version / "images" / "train" / "a.jpg")
        touch(root / "exports" / version / "labels" / "train" / "a.txt")
    touch(root / "exports" / "temp" / "ft_v1" / "data.yaml")
    touch(root / "exports" / "temp" / "DO_NOT_USE.md")
    touch(root / "human" / "fair_val" / "images" / "f.jpg")
    touch(root / "human" / "cvat_backups" / "state.json")
    touch(root / "human" / "review" / "train_r2" / "manifest.csv")
    touch(root / "refine" / "refine_val" / "images" / "val" / "r.jpg")
    touch(root / "refine" / "human_labels" / "hl_v1" / "labels.json")
    touch(root / "pseudo" / "pilot_v1" / "manifest.csv")
    touch(root / "temp" / "train_r2_floor5" / "images" / "i.jpg")
    touch(root / "temp" / "DO_NOT_USE.md")


def test_layout_roots_are_children_of_detection_root() -> None:
    for path in (layout.DATASETS_ROOT, layout.BENCHMARKS_ROOT, layout.SOURCES_ROOT, layout.STAGING_ROOT, layout.TEMP_ROOT):
        assert path.parent == layout.DETECTION_ROOT
    assert not hasattr(layout, "EVAL_ROOT")
    assert layout.FAIR_VAL_ROOT.parent == layout.BENCHMARKS_ROOT
    assert layout.REFINE_VAL_ROOT.parent == layout.BENCHMARKS_ROOT
    assert layout.ANNOTATED_ROOT.parent == layout.SOURCES_ROOT
    assert layout.PSEUDO_ROOT == layout.SOURCES_ROOT / "pseudo_labeled"
    for path in (layout.REVIEW_ROOT, layout.HUMAN_LABELS_ROOT):
        assert path.parent == layout.ANNOTATED_ROOT


def test_version_root_rejects_reserved_names() -> None:
    assert layout.version_root("v2.1.0") == layout.DATASETS_ROOT / "v2.1.0"
    for name in ("datasets", "benchmarks", "sources", "staging", "temp", "", "a/b"):
        with pytest.raises(ValueError):
            layout.version_root(name)


def test_list_versions_scans_the_given_folder_for_yaml_directories(tmp_path: Path) -> None:
    touch(tmp_path / "v2.1.0" / "data.yaml")
    touch(tmp_path / "no_yaml" / "images" / "a.jpg")
    touch(tmp_path / "temp" / "data.yaml")
    assert layout.list_versions(tmp_path) == ["v2.1.0"]
    assert layout.list_versions(tmp_path / "missing") == []


def test_list_versions_defaults_to_the_datasets_folder() -> None:
    assert layout.list_versions.__defaults__ == (layout.DATASETS_ROOT,)


def test_plan_maps_legacy_dirs_to_version_layout(tmp_path: Path) -> None:
    make_legacy_tree(tmp_path)
    plan = {move.source.relative_to(tmp_path).as_posix(): move.target.relative_to(tmp_path).as_posix() for move in migrate.plan_moves(tmp_path)}
    assert plan == {
        "exports/v1.0.0": "v1.0.0",
        "exports/v1.1.0": "v1.1.0",
        "exports/temp/ft_v1": "temp/ft_v1",
        "exports/temp/DO_NOT_USE.md": "temp/DO_NOT_USE_exports_legacy.md",
        "human/fair_val": "eval/fair_val",
        "refine/refine_val": "eval/refine_val",
        "human/cvat_backups": "sources/cvat_backups",
        "human/review": "sources/review",
        "refine/human_labels": "sources/human_labels",
        "pseudo": "sources/pseudo",
    }


def test_dry_run_changes_nothing(tmp_path: Path) -> None:
    make_legacy_tree(tmp_path)
    before = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*"))
    migrate.run(tmp_path, apply=False)
    assert sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*")) == before


def test_apply_moves_directories_and_keeps_file_counts(tmp_path: Path) -> None:
    make_legacy_tree(tmp_path)
    files_before = sum(1 for path in tmp_path.rglob("*") if path.is_file())
    records = migrate.run(tmp_path, apply=True)
    files_after = sum(1 for path in tmp_path.rglob("*") if path.is_file())
    assert files_after == files_before + 1  # the moves record file
    assert all(record["files_before"] == record["files_after"] for record in records)
    assert (tmp_path / "v1.0.0" / "images" / "train" / "a.jpg").is_file()
    assert (tmp_path / "temp" / "ft_v1" / "data.yaml").is_file()
    assert (tmp_path / "temp" / "train_r2_floor5" / "images" / "i.jpg").is_file()
    assert (tmp_path / "eval" / "fair_val" / "images" / "f.jpg").is_file()
    assert (tmp_path / "sources" / "pseudo" / "pilot_v1" / "manifest.csv").is_file()
    for legacy in ("exports", "human", "refine", "pseudo"):
        assert not (tmp_path / legacy).exists()


def test_apply_is_idempotent(tmp_path: Path) -> None:
    make_legacy_tree(tmp_path)
    migrate.run(tmp_path, apply=True)
    assert migrate.plan_moves(tmp_path) == []
    assert migrate.run(tmp_path, apply=True) == []


def test_conflicting_target_aborts_before_any_move(tmp_path: Path) -> None:
    make_legacy_tree(tmp_path)
    touch(tmp_path / "eval" / "fair_val" / "already.txt")
    with pytest.raises(FileExistsError):
        migrate.run(tmp_path, apply=True)
    assert (tmp_path / "exports" / "v1.0.0" / "data.yaml").is_file()


LEGACY_PATTERN = re.compile(
    r"detection/(exports|human|refine|pseudo|eval|ft_\w+)\b|detection/sources/(cvat_backups|human_labels|review|pseudo)\b"
    r"|\"exports\"|\"refine_val\"\s*/|\"human\"\s*/|export_record\.json")
LIVE_CODE_ROOTS = ("document", "cvat", "utils/modules/safetrajai", "config")
EXEMPT_FILES = {"migrate_detection_layout.py", "migrate_detection_layout_v2.py", "rewrite_run_paths.py"}


def test_live_code_has_no_legacy_layout_paths() -> None:
    offenders = []
    for root in LIVE_CODE_ROOTS:
        for path in (PROJECT_ROOT / root).rglob("*"):
            if path.suffix not in {".py", ".sh", ".yaml", ".html"} or path.name in EXEMPT_FILES or "__pycache__" in path.parts:
                continue
            if {"_vendor", "reid", "deploy"} & set(path.parts):
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if LEGACY_PATTERN.search(line):
                    offenders.append(f"{path.relative_to(PROJECT_ROOT)}:{number}")
    assert offenders == []


@pytest.mark.skipif(not layout.DETECTION_ROOT.is_dir(), reason="dataset/detection not present")
def test_real_dataset_follows_the_task_first_layout() -> None:
    assert not any((layout.DETECTION_ROOT / name).exists() for name in ("exports", "human", "refine", "pseudo", "eval"))
    assert [path.name for path in layout.DETECTION_ROOT.iterdir() if path.is_dir() and (path / "data.yaml").is_file()] == []
    for root in (layout.FAIR_VAL_ROOT, layout.REFINE_VAL_ROOT, layout.REVIEW_ROOT, layout.PSEUDO_ROOT, layout.HUMAN_LABELS_ROOT):
        assert root.is_dir(), root
    for benchmark in (layout.FAIR_VAL_ROOT, layout.REFINE_VAL_ROOT):
        assert (benchmark / "data.yaml").is_file(), benchmark
    versions = layout.list_versions()
    assert versions, "no training version under datasets/"
    for version in versions:
        folder = layout.version_root(version)
        assert (folder / "images" / "val").is_dir()
        assert (folder / "manifest.json").is_file()
        assert not (folder / "export_record.json").exists()


def _version_defaults_in_scripts() -> list[tuple[str, str, str]]:
    import ast

    found = []
    for folder in ("document/detection/scripts", "cvat/scripts/review"):
        for path in sorted((PROJECT_ROOT / folder).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument"):
                    continue
                flags = [arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
                default = next((kw.value.value for kw in node.keywords if kw.arg == "default" and isinstance(kw.value, ast.Constant)), None)
                if ("--export" in flags or "--base" in flags) and isinstance(default, str):
                    found.append((path.name, flags[0], default))
    return found


def _missing_absolute_paths(folder: Path) -> list[str]:
    """Absolute paths of this repository written inside the yaml and list files of `folder` that do not exist."""
    pattern = re.compile(re.escape(str(PROJECT_ROOT)) + r"/[^\s\"',}\]]+")
    missing: set[str] = set()
    for path in sorted(folder.rglob("*")):
        if path.suffix in (".yaml", ".yml", ".txt") and path.parent.name != "labels" and path.is_file():
            missing.update(found for found in pattern.findall(path.read_text(encoding="utf-8"))
                           if not Path(found).exists())
    return sorted(missing)


def test_missing_absolute_paths_finds_a_path_that_points_at_a_moved_folder(tmp_path: Path) -> None:
    (tmp_path / "lists").mkdir()
    (tmp_path / "data_a.yaml").write_text(f"train: {PROJECT_ROOT}/dataset/detection/eval/refine_val/lists/a.txt\n",
                                          encoding="utf-8")
    (tmp_path / "lists" / "a.txt").write_text(f"{tmp_path}/images/a.jpg\n{PROJECT_ROOT}/pyproject.toml\n",
                                              encoding="utf-8")
    assert _missing_absolute_paths(tmp_path) == [f"{PROJECT_ROOT}/dataset/detection/eval/refine_val/lists/a.txt"]


def test_every_absolute_path_inside_the_benchmark_yaml_and_list_files_exists() -> None:
    benchmarks = layout.DETECTION_ROOT / "benchmarks"
    if not benchmarks.is_dir():
        pytest.skip("no benchmarks folder in this checkout")
    assert _missing_absolute_paths(benchmarks) == []


def test_default_versions_named_by_scripts_exist_in_the_layout() -> None:
    live = set(layout.list_versions())
    missing = [entry for entry in _version_defaults_in_scripts() if entry[2] not in live]
    assert not missing, f"defaults naming versions that are not live: {missing}"


def test_refine_export_rejects_a_reserved_name_before_any_other_check() -> None:
    import argparse

    spec = importlib.util.spec_from_file_location("refine_round_for_layout", PROJECT_ROOT / "document" / "detection" / "scripts" / "refine" / "refine_round.py")
    refine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(refine)
    args = argparse.Namespace(name="benchmarks", group_snapshot=Path("/nonexistent/snapshot.json"), base="v1.0.0", labels="hl_v1", execute=False)
    with pytest.raises(SystemExit) as raised:
        refine.run_export(args)
    assert "invalid training-set version name" in str(raised.value)


EVALUATION_CAMERAS = ("C000025", "C000012", "C000056")


def test_detection_training_images_never_come_from_an_evaluation_camera() -> None:
    import os

    offenders = []
    for version in layout.list_versions():
        train_dir = layout.version_root(version) / "images" / "train"
        if not train_dir.is_dir():
            continue
        with os.scandir(train_dir) as entries:
            offenders += [f"{version}/{entry.name}" for entry in entries if entry.name.startswith(EVALUATION_CAMERAS)]
    assert not offenders, offenders[:5]
