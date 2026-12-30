"""Stacking a pseudo-label pool onto a base dataset version: validation before any write, copy into staging, verified rename."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "build_stacked_version", PROJECT_ROOT / "document" / "detection" / "scripts" / "data" / "build_stacked_version.py")
stack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stack)

BASE_MANIFEST = {
    "version": "v2.1.0", "previous_name": "ft_r2", "base": "v2.0.0", "legacy_base": "ft_r2_auto", "labels": "hl_v1", "split": "train",
    "human_frames": {"train": 2}, "created_at": "2026-12-21T09:27:47+00:00", "frames": {"train": 3, "val": 2}, "replaced": 2,
    "removed": 0, "removed_stems": [], "ignore": "painted gray (114), no label", "val": ["C000012", "C000056"],
    "replaced_stems": ["C000011_a_000001", "C000011_a_000002"],
}
LABEL_RECORD = {"version": "pl1", "parameters": {"label_conf": 0.5, "ignore_conf": 0.25, "mask_drop_ratio": 0.5, "weights": "models/detection/yolo11x_base.pt", "imgsz": 640}}
SELECTION = {"version": "pl1", "parameters": {"spacing_sec": 2.0}}


def write_pair(root: Path, split: str, stem: str, label: str = "1 0.5 0.5 0.1 0.1\n") -> None:
    (root / "images" / split).mkdir(parents=True, exist_ok=True)
    (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    (root / "images" / split / f"{stem}.jpg").write_bytes(f"image {stem}".encode())
    (root / "labels" / split / f"{stem}.txt").write_text(label, encoding="utf-8")


@pytest.fixture
def world(tmp_path: Path) -> dict[str, Path]:
    datasets = tmp_path / "datasets"
    base = datasets / "v2.1.0"
    for stem in ("C000011_a_000001", "C000011_a_000002", "C000033_b_000003"):
        write_pair(base, "train", stem)
    for stem in ("C000012_v_000001", "C000056_v_000002"):
        write_pair(base, "val", stem)
    (base / "data.yaml").write_text(f"path: {base}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n  1: car\n", encoding="utf-8")
    (base / "manifest.json").write_text(json.dumps(BASE_MANIFEST), encoding="utf-8")
    pool = tmp_path / "pool" / "pl1"
    labelled = pool / "labelled"
    for stem in ("C000011_p_000010", "C000043_p_000011", "C000025_p_000012", "C000025_p_000013"):
        (labelled / "images").mkdir(parents=True, exist_ok=True)
        (labelled / "labels").mkdir(parents=True, exist_ok=True)
        (labelled / "images" / f"{stem}.jpg").write_bytes(f"pool {stem}".encode())
        (labelled / "labels" / f"{stem}.txt").write_text("0 0.4 0.4 0.2 0.2\n3 0.6 0.6 0.1 0.1\n", encoding="utf-8")
    (labelled / "label_record.json").write_text(json.dumps(LABEL_RECORD), encoding="utf-8")
    (pool / "selection.json").write_text(json.dumps(SELECTION), encoding="utf-8")
    return {"datasets": datasets, "base": base, "pool": pool, "staging": tmp_path / "staging", "root": tmp_path}


def build(world: dict[str, Path], **overrides) -> dict:
    arguments = {
        "base_root": world["base"], "pool_dir": world["pool"], "datasets_root": world["datasets"], "staging_root": world["staging"],
        "name": "v3.0.0", "alias": "new_base_line", "exclude_prefixes": ("C000025", "C000012", "C000056"), "apply": True, "min_free_gb": 0.0,
    }
    arguments.update(overrides)
    return stack.build_stacked(**arguments)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(root: Path) -> set[str]:
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()} if root.exists() else set()


def test_the_stack_has_the_base_train_frames_plus_the_kept_pool_frames_and_a_label_per_image(world: dict[str, Path]) -> None:
    report = build(world)
    out = world["datasets"] / "v3.0.0"
    images = sorted(path.stem for path in (out / "images" / "train").glob("*.jpg"))
    labels = sorted(path.stem for path in (out / "labels" / "train").glob("*.txt"))
    assert report["frames"] == {"train": 5, "val": 2} and images == labels and len(images) == 5
    assert {"C000011_p_000010", "C000043_p_000011"} <= set(images)


def test_pool_frames_from_evaluation_cameras_are_left_out_and_listed(world: dict[str, Path]) -> None:
    report = build(world)
    out = world["datasets"] / "v3.0.0"
    assert not list((out / "images" / "train").glob("C000025*")) and not list((out / "labels" / "train").glob("C000025*"))
    assert report["excluded_stems"] == ["C000025_p_000012", "C000025_p_000013"]


def test_the_validation_set_is_identical_to_the_base_file_by_file(world: dict[str, Path]) -> None:
    build(world)
    for kind in ("images", "labels"):
        for source in (world["base"] / kind / "val").iterdir():
            copy = world["datasets"] / "v3.0.0" / kind / "val" / source.name
            assert copy.stat().st_size == source.stat().st_size and sha(copy) == sha(source)


def test_the_base_train_frames_and_labels_are_copied_unchanged(world: dict[str, Path]) -> None:
    build(world)
    for source in (world["base"] / "images" / "train").iterdir():
        assert sha(world["datasets"] / "v3.0.0" / "images" / "train" / source.name) == sha(source)
    assert (world["datasets"] / "v3.0.0" / "labels" / "train" / "C000011_a_000001.txt").read_text(encoding="utf-8") == "1 0.5 0.5 0.1 0.1\n"


def test_files_are_copies_not_links_to_the_base_or_the_pool(world: dict[str, Path]) -> None:
    build(world)
    copy = world["datasets"] / "v3.0.0" / "images" / "val" / "C000012_v_000001.jpg"
    assert copy.stat().st_nlink == 1 and not copy.is_symlink()


def test_the_manifest_names_the_parent_the_pool_and_keeps_the_human_frames(world: dict[str, Path]) -> None:
    build(world)
    manifest = json.loads((world["datasets"] / "v3.0.0" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "v3.0.0" and manifest["alias"] == "new_base_line" and manifest["base"] == "v2.1.0"
    assert manifest["replaced_stems"] == BASE_MANIFEST["replaced_stems"] and manifest["replaced"] == 2
    assert manifest["frames"] == {"train": 5, "val": 2} and manifest["val"] == ["C000012", "C000056"]
    assert manifest["pseudo"]["source"] == "pl1" and manifest["pseudo"]["frames_added"] == 2
    assert manifest["pseudo"]["label_conf"] == 0.5 and manifest["pseudo"]["weights"].endswith("yolo11x_base.pt")
    assert manifest["pseudo"]["excluded_stems"] == ["C000025_p_000012", "C000025_p_000013"]
    assert "previous_name" not in manifest and "legacy_base" not in manifest and manifest["created_at"] != BASE_MANIFEST["created_at"]


def test_data_yaml_points_at_the_new_version_and_keeps_the_class_names(world: dict[str, Path]) -> None:
    build(world)
    text = (world["datasets"] / "v3.0.0" / "data.yaml").read_text(encoding="utf-8")
    assert f"path: {world['datasets'] / 'v3.0.0'}" in text and "1: car" in text and str(world["base"]) not in text


def test_a_stem_in_both_the_base_and_the_pool_aborts_before_anything_is_written(world: dict[str, Path]) -> None:
    (world["pool"] / "labelled" / "images" / "C000011_a_000001.jpg").write_bytes(b"x")
    (world["pool"] / "labelled" / "labels" / "C000011_a_000001.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    with pytest.raises(stack.StackError, match="C000011_a_000001"):
        build(world)
    assert not (world["datasets"] / "v3.0.0").exists() and tree(world["staging"]) == set()


def test_a_class_id_outside_zero_to_five_aborts_before_anything_is_written(world: dict[str, Path]) -> None:
    (world["pool"] / "labelled" / "labels" / "C000011_p_000010.txt").write_text("6 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    with pytest.raises(stack.StackError, match="C000011_p_000010"):
        build(world)
    assert not (world["datasets"] / "v3.0.0").exists() and tree(world["staging"]) == set()


def test_a_malformed_label_line_aborts(world: dict[str, Path]) -> None:
    (world["pool"] / "labelled" / "labels" / "C000011_p_000010.txt").write_text("1 0.5 0.5\n", encoding="utf-8")
    with pytest.raises(stack.StackError, match="C000011_p_000010"):
        build(world)


def test_missing_files_abort_before_any_write_and_every_one_is_listed(world: dict[str, Path]) -> None:
    (world["pool"] / "labelled" / "labels" / "C000011_p_000010.txt").unlink()
    (world["pool"] / "labelled" / "images" / "C000043_p_000011.jpg").unlink()
    with pytest.raises(stack.StackError) as error:
        build(world)
    assert "C000011_p_000010" in str(error.value) and "C000043_p_000011" in str(error.value)
    assert not (world["datasets"] / "v3.0.0").exists() and tree(world["staging"]) == set()


def test_a_base_train_frame_without_its_label_aborts(world: dict[str, Path]) -> None:
    (world["base"] / "labels" / "train" / "C000033_b_000003.txt").unlink()
    with pytest.raises(stack.StackError, match="C000033_b_000003"):
        build(world)


@pytest.mark.parametrize("name", ["datasets", "benchmarks", "sources", "staging", "temp", "", "a/b", ".."])
def test_reserved_and_unsafe_version_names_are_refused(world: dict[str, Path], name: str) -> None:
    with pytest.raises(stack.StackError, match="name"):
        build(world, name=name)


def test_an_existing_version_is_never_overwritten(world: dict[str, Path]) -> None:
    (world["datasets"] / "v3.0.0").mkdir()
    with pytest.raises(stack.StackError, match="already exists"):
        build(world)


def test_the_base_version_must_exist_and_the_pool_must_hold_a_label_record(world: dict[str, Path]) -> None:
    with pytest.raises(stack.StackError, match="base"):
        build(world, base_root=world["datasets"] / "v9.9.9")
    (world["pool"] / "labelled" / "label_record.json").unlink()
    with pytest.raises(stack.StackError, match="label_record"):
        build(world)


def test_a_dry_run_validates_and_reports_but_writes_nothing(world: dict[str, Path]) -> None:
    before = tree(world["root"])
    report = build(world, apply=False)
    assert report["frames"] == {"train": 5, "val": 2} and report["applied"] is False
    assert tree(world["root"]) == before


def test_too_little_free_disk_space_aborts_before_copying(world: dict[str, Path]) -> None:
    with pytest.raises(stack.StackError, match="free"):
        build(world, min_free_gb=10**9)
    assert not (world["datasets"] / "v3.0.0").exists()


def test_a_failed_copy_leaves_no_half_written_version(world: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"count": 0}
    real = stack.shutil.copyfile

    def flaky(source, target, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 4:
            raise OSError("disk error")
        return real(source, target, *args, **kwargs)

    monkeypatch.setattr(stack.shutil, "copyfile", flaky)
    with pytest.raises(OSError):
        build(world)
    assert not (world["datasets"] / "v3.0.0").exists()


def test_a_copy_that_differs_from_its_source_is_caught_before_the_rename(world: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    real = stack.shutil.copyfile

    def corrupting(source, target, *args, **kwargs):
        result = real(source, target, *args, **kwargs)
        if str(source).endswith("C000012_v_000001.jpg"):
            Path(target).write_bytes(b"corrupted")
        return result

    monkeypatch.setattr(stack.shutil, "copyfile", corrupting)
    with pytest.raises(stack.StackError, match="C000012_v_000001"):
        build(world)
    assert not (world["datasets"] / "v3.0.0").exists()


def test_the_staging_folder_is_removed_again_when_it_ends_up_empty(world: dict[str, Path]) -> None:
    build(world)
    assert not world["staging"].exists()


def test_a_staging_folder_that_already_held_other_work_is_kept(world: dict[str, Path]) -> None:
    (world["staging"] / "other_export").mkdir(parents=True)
    build(world)
    assert (world["staging"] / "other_export").is_dir() and not (world["staging"] / "v3.0.0.tmp").exists()


def test_the_base_and_the_pool_are_left_untouched(world: dict[str, Path]) -> None:
    before = {path: sha(path) for root in (world["base"], world["pool"]) for path in root.rglob("*") if path.is_file()}
    build(world)
    assert {path: sha(path) for path in before} == before
