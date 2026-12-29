"""Parity gate: live and cached detections must give the same HOTA (combined and per class) within 0.01 points."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from safetrajai.matrix.configs import diff_config_paths
from safetrajai.matrix.definition import load_matrix_definition
from safetrajai.matrix.parity import build_parity_configs, compare_scores, write_parity_record
from safetrajai.paths import PROJECT_ROOT

DEFINITION_PATH = PROJECT_ROOT / "config" / "tracking" / "matrix" / "detector_reid_matrix.yaml"


def scores(overall: float | None, **per_class: float | None) -> dict:
    return {"overall": {"HOTA": overall}, "per_class": {name: {"HOTA": value} for name, value in per_class.items()}}


def test_identical_scores_pass_with_zero_gaps() -> None:
    result = compare_scores(scores(80.0, car=82.0, bus=70.0), scores(80.0, car=82.0, bus=70.0))

    assert result["passed"] is True
    assert result["combined"] == {"live": 80.0, "cache": 80.0, "gap": 0.0}
    assert result["per_class"]["car"]["gap"] == 0.0
    assert result["failures"] == []


def test_a_gap_exactly_at_the_threshold_passes() -> None:
    assert compare_scores(scores(80.0, car=82.0), scores(80.01, car=82.0))["passed"] is True


def test_a_combined_gap_above_the_threshold_fails_and_is_named() -> None:
    result = compare_scores(scores(80.0, car=82.0), scores(80.02, car=82.0))

    assert result["passed"] is False
    assert result["failures"] == ["combined"]


def test_one_class_above_the_threshold_fails_even_when_the_combined_gap_is_small() -> None:
    result = compare_scores(scores(80.0, car=82.0, bus=70.0), scores(80.0, car=82.0, bus=70.5))

    assert result["passed"] is False
    assert result["failures"] == ["bus"]
    assert result["per_class"]["bus"]["gap"] == pytest.approx(0.5)


def test_a_class_without_ground_truth_in_both_runs_is_not_a_failure() -> None:
    result = compare_scores(scores(80.0, truck=None), scores(80.0, truck=None))

    assert result["passed"] is True
    assert result["per_class"]["truck"]["gap"] is None


def test_a_value_on_only_one_side_fails() -> None:
    result = compare_scores(scores(80.0, truck=None), scores(80.0, truck=60.0))

    assert result["passed"] is False
    assert result["failures"] == ["truck"]


def test_a_class_missing_on_one_side_fails() -> None:
    result = compare_scores(scores(80.0, car=82.0), scores(80.0, car=82.0, bus=70.0))

    assert result["passed"] is False
    assert "bus" in result["failures"]


def test_the_threshold_is_part_of_the_result() -> None:
    assert compare_scores(scores(80.0), scores(80.0))["threshold"] == 0.01


def test_parity_configs_differ_only_in_the_detection_source_and_output_folder(tmp_path: Path) -> None:
    definition = load_matrix_definition(DEFINITION_PATH)
    base = yaml.safe_load((PROJECT_ROOT / definition.base_configs["botsort"]).read_text(encoding="utf-8"))

    live, cache = build_parity_configs(base, definition, "yolo11x_base", tmp_path / "cache", tmp_path / "parity")

    assert diff_config_paths(live, cache) == {"models.det_source.type", "models.det_source.path", "paths.OUTPUT_ROOT"}
    assert live["models"]["det_source"] == {"type": "live"}
    assert cache["models"]["det_source"] == {"type": "cache", "path": str(tmp_path / "cache" / "yolo11x_base")}
    assert live["models"]["det_model_path"] == cache["models"]["det_model_path"] == definition.detectors["yolo11x_base"].weights


def test_parity_configs_keep_the_base_tracker_settings_and_turn_reid_off(tmp_path: Path) -> None:
    definition = load_matrix_definition(DEFINITION_PATH)
    base = yaml.safe_load((PROJECT_ROOT / definition.base_configs["botsort"]).read_text(encoding="utf-8"))

    live, _ = build_parity_configs(base, definition, "yolo11x_base", tmp_path / "cache", tmp_path / "parity")

    assert live["class_tracking"] == base["class_tracking"]
    assert live["tracking_params"] == base["tracking_params"]
    assert live["paths"]["OUTPUT_ROOT"] != base["paths"]["OUTPUT_ROOT"]


def test_the_two_runs_get_separate_output_folders(tmp_path: Path) -> None:
    definition = load_matrix_definition(DEFINITION_PATH)
    base = yaml.safe_load((PROJECT_ROOT / definition.base_configs["botsort"]).read_text(encoding="utf-8"))

    live, cache = build_parity_configs(base, definition, "yolo11x_base", tmp_path / "cache", tmp_path / "parity")

    assert live["paths"]["OUTPUT_ROOT"] != cache["paths"]["OUTPUT_ROOT"]
    assert str(tmp_path / "parity") in live["paths"]["OUTPUT_ROOT"]


def test_write_replaces_the_record_and_keeps_every_attempt_in_the_history(tmp_path: Path) -> None:
    record_path = tmp_path / "parity.json"
    history_path = tmp_path / "parity_history.jsonl"

    write_parity_record(record_path, history_path, {"passed": False, "attempt": 1})
    write_parity_record(record_path, history_path, {"passed": True, "attempt": 2})

    assert json.loads(record_path.read_text(encoding="utf-8")) == {"passed": True, "attempt": 2}
    assert [json.loads(line)["attempt"] for line in history_path.read_text(encoding="utf-8").splitlines()] == [1, 2]
    assert not list(tmp_path.glob("*.tmp"))
