"""Matrix config generator: 28 combos, three Re-ID writings, and the single-variable structured diff."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from safetrajai.evaluation.config_loader import load_config
from safetrajai.matrix.configs import (
    MatrixConfigError,
    build_combo_config,
    check_single_variable,
    diff_config_paths,
    generate_matrix_configs,
    list_combos,
)
from safetrajai.matrix.definition import load_matrix_definition
from safetrajai.paths import PROJECT_ROOT

DEFINITION_PATH = PROJECT_ROOT / "config" / "tracking" / "matrix" / "detector_reid_matrix.yaml"
CLASS_NAMES = ("person", "car", "scooter", "small_truck", "bus", "truck")
RUN_ID = "matrix_test"
ALWAYS_CHANGED = {"models.det_source", "models.det_model_path", "paths.OUTPUT_ROOT"}


@pytest.fixture(scope="module")
def definition():
    return load_matrix_definition(DEFINITION_PATH)


def read_base(definition, tracker: str) -> dict:
    return yaml.safe_load((PROJECT_ROOT / definition.base_configs[tracker]).read_text(encoding="utf-8"))


def combo_by_id(definition, combo_id: str):
    return next(combo for combo in list_combos(definition) if combo.combo_id == combo_id)


def class_params(config: dict) -> dict:
    return config["class_tracking"]["class_tracking_params"]


def test_lists_21_botsort_and_7_bytetrack_combos(definition) -> None:
    combos = list_combos(definition)

    assert len(combos) == 28
    assert sum(combo.tracker == "botsort" for combo in combos) == 21
    assert sum(combo.tracker == "bytetrack" for combo in combos) == 7
    assert len({combo.combo_id for combo in combos}) == 28
    assert {combo.detector_id for combo in combos} == set(definition.detectors)


def test_combo_ids_follow_the_detector_tracker_level_pattern(definition) -> None:
    ids = {combo.combo_id for combo in list_combos(definition)}

    assert "yolo11x_base__botsort_none" in ids
    assert "r2_t2__botsort_native" in ids
    assert "yolov13x__botsort_dinov2" in ids
    assert "rtdetr_x__bytetrack" in ids
    assert not any(combo_id.startswith("rtdetr_x__bytetrack_") for combo_id in ids)


def test_generate_writes_28_named_files_under_the_run_directory(definition, tmp_path: Path) -> None:
    written = generate_matrix_configs(definition, RUN_ID, model_matrix_root=tmp_path)

    config_dir = tmp_path / RUN_ID / "configs"
    assert len(written) == 28
    assert sorted(path.name for path in config_dir.iterdir()) == sorted(
        f"{combo.combo_id}.yaml" for combo in list_combos(definition)
    )
    assert all(path.parent == config_dir for _, path in written)


def test_generated_config_points_to_its_detector_cache_and_own_output_directory(definition, tmp_path: Path) -> None:
    generate_matrix_configs(definition, RUN_ID, model_matrix_root=tmp_path)

    config = yaml.safe_load((tmp_path / RUN_ID / "configs" / "yolo12x__botsort_dinov2.yaml").read_text(encoding="utf-8"))

    assert config["models"]["det_model_path"] == definition.detectors["yolo12x"].weights
    assert config["models"]["det_source"] == {"type": "cache", "path": f"{definition.cache_root}/yolo12x"}
    assert RUN_ID in config["paths"]["OUTPUT_ROOT"]
    assert "yolo12x__botsort_dinov2" in config["paths"]["OUTPUT_ROOT"]


def test_every_combo_gets_its_own_output_directory(definition) -> None:
    roots = {
        build_combo_config(read_base(definition, combo.tracker), combo, definition, RUN_ID)["paths"]["OUTPUT_ROOT"]
        for combo in list_combos(definition)
    }

    assert len(roots) == 28


@pytest.mark.parametrize(
    ("level", "expected_model"),
    [
        ("native", "models/detection/yolo11x_base.pt"),
        ("dinov2", "models/reid/class_reid_weights_dinov2s_v3/model.pt"),
    ],
)
def test_reid_levels_with_a_model_apply_the_same_writing_to_all_six_classes(definition, level: str, expected_model: str) -> None:
    combo = combo_by_id(definition, f"yolo11x_base__botsort_{level}")

    config = build_combo_config(read_base(definition, "botsort"), combo, definition, RUN_ID)

    assert set(class_params(config)) == set(CLASS_NAMES)
    for params in class_params(config).values():
        assert params["use_reid"] is True
        assert params["model"] == expected_model


def test_reid_level_none_turns_reid_off_and_keeps_every_other_field(definition) -> None:
    combo = combo_by_id(definition, "yolo11x_base__botsort_none")
    base = read_base(definition, "botsort")

    config = build_combo_config(base, combo, definition, RUN_ID)

    assert all(params["use_reid"] is False for params in class_params(config).values())
    assert class_params(config) == class_params(base)
    assert diff_config_paths(base, config) == ALWAYS_CHANGED


def test_bytetrack_combos_leave_class_tracking_untouched(definition) -> None:
    combo = combo_by_id(definition, "yolo26x__bytetrack")
    base = read_base(definition, "bytetrack")

    config = build_combo_config(base, combo, definition, RUN_ID)

    assert config["class_tracking"] == base["class_tracking"]
    assert diff_config_paths(base, config) == ALWAYS_CHANGED


def test_build_does_not_mutate_its_base_config(definition) -> None:
    base = read_base(definition, "botsort")
    snapshot = copy.deepcopy(base)

    build_combo_config(base, combo_by_id(definition, "r2_t2__botsort_dinov2"), definition, RUN_ID)

    assert base == snapshot


def test_all_28_generated_configs_pass_the_single_variable_check(definition) -> None:
    for combo in list_combos(definition):
        base = read_base(definition, combo.tracker)
        check_single_variable(base, build_combo_config(base, combo, definition, RUN_ID), combo)


def test_diff_reports_added_removed_and_changed_leaf_paths() -> None:
    base = {"a": {"b": 1, "c": 2}, "d": [1, 2], "e": 5}
    derived = {"a": {"b": 1, "c": 3}, "d": [1, 2, 3], "f": {"g": 1}}

    assert diff_config_paths(base, derived) == {"a.c", "d", "e", "f"}


@pytest.mark.parametrize(
    ("mutate", "expected_path"),
    [
        (lambda config: config["tracking_params"].__setitem__("conf", 0.3), "tracking_params.conf"),
        (lambda config: config["classes_to_run"].__setitem__("bus", 9), "classes_to_run.bus"),
        (
            lambda config: config["class_tracking"]["default_tracking_params"].__setitem__("match_thresh", 0.5),
            "class_tracking.default_tracking_params.match_thresh",
        ),
        (
            lambda config: class_params(config)["car"].__setitem__("match_thresh", 0.5),
            "class_tracking.class_tracking_params.car.match_thresh",
        ),
        (
            lambda config: class_params(config)["car"].__setitem__("proximity_thresh", 0.9),
            "class_tracking.class_tracking_params.car.proximity_thresh",
        ),
        (lambda config: config["trackeval"].__setitem__("tracker_name", "other"), "trackeval.tracker_name"),
    ],
)
def test_extra_differences_fail_and_name_the_offending_path(definition, mutate, expected_path: str) -> None:
    combo = combo_by_id(definition, "yolo11x_base__botsort_dinov2")
    base = read_base(definition, "botsort")
    derived = build_combo_config(base, combo, definition, RUN_ID)
    mutate(derived)

    with pytest.raises(MatrixConfigError, match=expected_path.replace(".", r"\.")):
        check_single_variable(base, derived, combo)


def test_reid_fields_are_not_allowed_to_differ_in_a_bytetrack_combo(definition) -> None:
    combo = combo_by_id(definition, "yolo11x_base__bytetrack")
    base = read_base(definition, "bytetrack")
    derived = build_combo_config(base, combo, definition, RUN_ID)
    class_params(derived)["car"]["use_reid"] = True

    with pytest.raises(MatrixConfigError, match=r"class_tracking\.class_tracking_params\.car\.use_reid"):
        check_single_variable(base, derived, combo)


def test_a_mixed_reid_writing_across_classes_is_rejected(definition) -> None:
    combo = combo_by_id(definition, "yolo11x_base__botsort_dinov2")
    base = read_base(definition, "botsort")
    derived = build_combo_config(base, combo, definition, RUN_ID)
    class_params(derived)["bus"]["model"] = "models/detection/yolo11x_base.pt"

    with pytest.raises(MatrixConfigError, match="bus"):
        check_single_variable(base, derived, combo)


def test_generate_refuses_to_overwrite_an_existing_run(definition, tmp_path: Path) -> None:
    generate_matrix_configs(definition, RUN_ID, model_matrix_root=tmp_path)

    with pytest.raises(MatrixConfigError, match="already"):
        generate_matrix_configs(definition, RUN_ID, model_matrix_root=tmp_path)


def test_generation_leaves_the_base_config_files_unchanged(definition, tmp_path: Path) -> None:
    base_files = [PROJECT_ROOT / path for path in definition.base_configs.values()]
    before = [path.read_bytes() for path in base_files]

    generate_matrix_configs(definition, RUN_ID, model_matrix_root=tmp_path)

    assert [path.read_bytes() for path in base_files] == before


def test_generated_config_loads_through_the_normal_config_loader(definition, tmp_path: Path) -> None:
    generate_matrix_configs(definition, RUN_ID, model_matrix_root=tmp_path)

    loaded = load_config(tmp_path / RUN_ID / "configs" / "r2_t2__botsort_native.yaml")

    assert loaded.det_source == {"type": "cache", "path": f"{definition.cache_root}/r2_t2"}
    assert loaded.det_model_path == definition.detectors["r2_t2"].weights
    assert str(loaded.OUTPUT_ROOT).endswith("r2_t2__botsort_native")
