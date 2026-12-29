"""Matrix definition loader: schema validation and the real definition file shipped in config/."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from safetrajai.matrix.definition import MatrixDefinition, MatrixDefinitionError, load_matrix_definition
from safetrajai.paths import PROJECT_ROOT

REAL_DEFINITION = PROJECT_ROOT / "config" / "tracking" / "matrix" / "detector_reid_matrix.yaml"


def valid_raw() -> dict:
    return {
        "cache": {"root": "runs/tracking/det_cache", "conf_floor": 0.01, "imgsz": 640, "iou": 0.5},
        "base_configs": {"bytetrack": "config/tracking/bytetrack.yaml", "botsort": "config/tracking/botsort_reid_timm.yaml"},
        "reid_levels": {
            "none": {"use_reid": False},
            "native": {"use_reid": True, "model": "models/detection/yolo11x_base.pt"},
        },
        "detectors": {
            "yolo11x_base": {
                "weights": "models/detection/yolo11x_base.pt",
                "conda_env": "track_eval",
                "python": "/envs/track_eval/bin/python",
            },
            "yolo26x": {
                "weights": "runs/detection/finetune/bench/yolo26x/weights/best.pt",
                "conda_env": "det_bench",
                "python": "/envs/det_bench/bin/python",
            },
        },
    }


def write_definition(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "matrix.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_loads_a_valid_definition(tmp_path: Path) -> None:
    definition = load_matrix_definition(write_definition(tmp_path, valid_raw()))

    assert isinstance(definition, MatrixDefinition)
    assert list(definition.detectors) == ["yolo11x_base", "yolo26x"]
    assert definition.detectors["yolo26x"].conda_env == "det_bench"
    assert definition.cache_imgsz == 640
    assert definition.cache_iou == 0.5
    assert definition.conf_floor == 0.01
    assert definition.reid_levels["none"].use_reid is False
    assert definition.reid_levels["none"].model is None
    assert definition.reid_levels["native"].model == "models/detection/yolo11x_base.pt"


def test_missing_section_is_rejected(tmp_path: Path) -> None:
    raw = valid_raw()
    del raw["detectors"]

    with pytest.raises(MatrixDefinitionError, match="detectors"):
        load_matrix_definition(write_definition(tmp_path, raw))


def test_unknown_top_level_key_is_rejected(tmp_path: Path) -> None:
    raw = valid_raw()
    raw["detecters"] = {}

    with pytest.raises(MatrixDefinitionError, match="detecters"):
        load_matrix_definition(write_definition(tmp_path, raw))


def test_detector_without_weights_is_rejected(tmp_path: Path) -> None:
    raw = valid_raw()
    del raw["detectors"]["yolo26x"]["weights"]

    with pytest.raises(MatrixDefinitionError, match="yolo26x"):
        load_matrix_definition(write_definition(tmp_path, raw))


def test_reid_level_that_enables_reid_needs_a_model(tmp_path: Path) -> None:
    raw = valid_raw()
    raw["reid_levels"]["native"] = {"use_reid": True}

    with pytest.raises(MatrixDefinitionError, match="native"):
        load_matrix_definition(write_definition(tmp_path, raw))


def test_reid_level_that_disables_reid_must_not_name_a_model(tmp_path: Path) -> None:
    raw = valid_raw()
    raw["reid_levels"]["none"] = {"use_reid": False, "model": "models/x.pt"}

    with pytest.raises(MatrixDefinitionError, match="none"):
        load_matrix_definition(write_definition(tmp_path, raw))


def test_conf_floor_must_be_positive_and_below_one(tmp_path: Path) -> None:
    raw = valid_raw()
    raw["cache"]["conf_floor"] = 0

    with pytest.raises(MatrixDefinitionError, match="conf_floor"):
        load_matrix_definition(write_definition(tmp_path, raw))


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(MatrixDefinitionError, match="not found"):
        load_matrix_definition(tmp_path / "missing.yaml")


def test_real_definition_lists_the_seven_detectors_and_three_reid_levels() -> None:
    definition = load_matrix_definition(REAL_DEFINITION)

    assert sorted(definition.detectors) == sorted(
        ["yolo11x_base", "r2_t2", "yolo11x_coco", "yolo12x", "rtdetr_x", "yolo26x", "yolov13x"]
    )
    assert sorted(definition.reid_levels) == ["dinov2", "native", "none"]
    assert sorted(definition.base_configs) == ["botsort", "bytetrack"]
    assert definition.detectors["yolo26x"].conda_env == "det_bench"
    assert definition.detectors["yolov13x"].conda_env == "det_bench_v13"
    assert {d.conda_env for k, d in definition.detectors.items() if k not in ("yolo26x", "yolov13x")} == {"track_eval"}


def test_real_definition_cache_settings_match_the_base_configs() -> None:
    definition = load_matrix_definition(REAL_DEFINITION)

    for config_path in definition.base_configs.values():
        raw = yaml.safe_load((PROJECT_ROOT / config_path).read_text(encoding="utf-8"))
        assert raw["tracking_params"]["imgsz"] == definition.cache_imgsz
        assert raw["tracking_params"]["iou"] == definition.cache_iou
