"""layout: mot_v1 adapter for the versioned MOTChallenge dataset (cctv_all8_v1); synthetic trees only."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from safetrajai.evaluation.config_loader import load_config
from safetrajai.evaluation.dataset_layout import (
    discover_source_sequences,
    read_split_names,
    source_detection_dirs,
    source_gt_dir,
)

SEQ_A = "C000025_20251209145630_15s_1"
SEQ_B = "C000025_20251209152639_15s_1"
SEQ_OTHER_CAMERA = "C000054_20251209152639_15s_1"


@pytest.fixture
def v1_root(tmp_path: Path) -> Path:
    root = tmp_path / "cctv_all8_v1"
    (root / "sources" / "videos").mkdir(parents=True)
    (root / "splits").mkdir()
    for name in (SEQ_A, SEQ_B, SEQ_OTHER_CAMERA):
        (root / "sources" / "videos" / f"{name}.mp4").touch()
    (root / "sources" / "videos" / "Demo.mp4").touch()
    (root / "splits" / "all.txt").write_text(f"{SEQ_A}\n{SEQ_B}\n{SEQ_OTHER_CAMERA}\n", encoding="utf-8")
    (root / "splits" / "tune.txt").write_text(f"{SEQ_A}\n", encoding="utf-8")
    (root / "splits" / "holdout.txt").write_text(f"{SEQ_B}\n", encoding="utf-8")
    return root


def test_discover_mot_v1_defaults_to_all_and_skips_demo(v1_root: Path) -> None:
    found = discover_source_sequences(v1_root, "annotations_all8", layout="mot_v1")
    assert [p.stem for p in found] == [SEQ_A, SEQ_B, SEQ_OTHER_CAMERA]


def test_discover_mot_v1_filters_by_split_and_camera(v1_root: Path) -> None:
    assert [p.stem for p in discover_source_sequences(v1_root, "x", layout="mot_v1", split="tune")] == [SEQ_A]
    assert [p.stem for p in discover_source_sequences(v1_root, "x", layout="mot_v1", cameras=["C000025"])] == [SEQ_A, SEQ_B]
    assert [p.stem for p in discover_source_sequences(v1_root, "x", layout="mot_v1", split="holdout", cameras=["C000025"])] == [SEQ_B]


def test_unknown_split_is_an_error(v1_root: Path) -> None:
    with pytest.raises(ValueError, match="split"):
        read_split_names(v1_root, "nope")
    with pytest.raises(ValueError, match="split"):
        discover_source_sequences(v1_root, "x", layout="mot_v1", split="nope")


def test_split_is_rejected_for_other_layouts(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="split"):
        discover_source_sequences(tmp_path, "annotations_all8", layout="annotated", split="tune")


def test_source_gt_dir_and_detection_dirs_per_layout(tmp_path: Path) -> None:
    assert source_gt_dir(tmp_path, "mot_annotations_all8", SEQ_A, layout="mot_v1") == tmp_path / "sequences" / SEQ_A / "gt"
    assert source_gt_dir(tmp_path, "mot_annotations_all8", "S") == tmp_path / "mot_annotations_all8" / "mot_annotation_S" / "gt"
    assert source_detection_dirs(tmp_path, "annotations_all8", SEQ_A, layout="mot_v1") == (
        tmp_path / "sources" / "annotations" / SEQ_A / "images",
        tmp_path / "sources" / "annotations" / SEQ_A / "labels",
    )
    assert source_detection_dirs(tmp_path, "annotations_all8", "S") == (
        tmp_path / "annotations_all8" / "annotation_S" / "images" / "S",
        tmp_path / "annotations_all8" / "annotation_S" / "labels" / "S",
    )


def write_config(tmp_path: Path, paths: dict) -> str:
    path = tmp_path / "scenario.yaml"
    path.write_text(yaml.safe_dump({"paths": paths}), encoding="utf-8")
    return str(path)


def test_config_split_is_loaded_for_registered_mot_v1_dataset(tmp_path: Path) -> None:
    cfg = load_config(write_config(tmp_path, {"dataset": "cctv_all8_v1", "SPLIT": "tune"}))
    assert (cfg.dataset_layout, cfg.split) == ("mot_v1", "tune")
    assert load_config(write_config(tmp_path, {"dataset": "cctv_all8_v1"})).split is None


def test_config_rejects_unknown_split_and_split_on_other_layouts(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="SPLIT"):
        load_config(write_config(tmp_path, {"dataset": "cctv_all8_v1", "SPLIT": "val"}))
    with pytest.raises(ValueError, match="SPLIT"):
        load_config(write_config(tmp_path, {"dataset": "reid_sources", "SPLIT": "tune"}))


def test_build_det_eval_dataset_reads_images_and_labels_from_sources_annotations(tmp_path: Path) -> None:
    from safetrajai.evaluation.dataset_prep import build_det_eval_dataset

    root = tmp_path / "cctv_all8_v1"
    ann = root / "sources" / "annotations" / SEQ_A
    (ann / "images").mkdir(parents=True)
    (ann / "labels").mkdir()
    (ann / "images" / f"{SEQ_A}_f000000.jpg").write_bytes(b"jpg")
    (ann / "labels" / f"{SEQ_A}_f000000.txt").write_text("1 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    (root / "splits").mkdir()
    (root / "splits" / "all.txt").write_text(f"{SEQ_A}\n", encoding="utf-8")
    scenario = tmp_path / "scenario.yaml"
    scenario.write_text(
        yaml.safe_dump({"paths": {"dataset": "cctv_all8_v1", "SOURCE_VIDEO_DIR": str(root), "OUTPUT_ROOT": str(tmp_path / "out")}}),
        encoding="utf-8",
    )
    cfg = load_config(str(scenario))

    data_yaml = build_det_eval_dataset(cfg, SEQ_A, {0: "person", 1: "car"})

    assert data_yaml is not None and data_yaml.is_file()
    det_root = tmp_path / "out" / "det_eval" / SEQ_A
    assert (det_root / "images" / SEQ_A / f"{SEQ_A}_f000000.jpg").read_bytes() == b"jpg"
    assert (det_root / "labels" / SEQ_A / f"{SEQ_A}_f000000.txt").is_file()
