"""export_det_cache CLI: detector selection, environment check and --help (no inference is run)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from safetrajai.matrix.definition import DetectorSpec, MatrixDefinition
from safetrajai.paths import PROJECT_ROOT

SCRIPT = PROJECT_ROOT / "document" / "tracking" / "scripts" / "matrix" / "export_det_cache.py"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("export_det_cache_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def definition_with(*detectors: DetectorSpec) -> MatrixDefinition:
    return MatrixDefinition(
        cache_root="runs/tracking/det_cache",
        conf_floor=0.01,
        cache_imgsz=640,
        cache_iou=0.5,
        base_configs={"bytetrack": "config/tracking/bytetrack.yaml"},
        reid_levels={},
        detectors={d.detector_id: d for d in detectors},
    )


def spec_for(detector_id: str, python: str) -> DetectorSpec:
    return DetectorSpec(detector_id, f"models/{detector_id}.pt", "some_env", python)


def test_select_detector_returns_the_named_spec() -> None:
    cli = load_script()
    wanted = spec_for("yolo26x", "/envs/det_bench/bin/python")

    assert cli.select_detector(definition_with(spec_for("yolo11x_base", "/envs/a/bin/python"), wanted), "yolo26x") == wanted


def test_select_detector_lists_known_ids_when_unknown() -> None:
    cli = load_script()

    with pytest.raises(SystemExit, match="yolo11x_base"):
        cli.select_detector(definition_with(spec_for("yolo11x_base", "/envs/a/bin/python")), "nope")


def test_check_environment_accepts_the_matching_prefix(tmp_path: Path) -> None:
    cli = load_script()
    spec = spec_for("yolo11x_base", str(tmp_path / "bin" / "python"))

    cli.check_environment(spec, running_prefix=tmp_path)


def test_check_environment_rejects_another_environment(tmp_path: Path) -> None:
    cli = load_script()
    spec = spec_for("yolo26x", str(tmp_path / "det_bench" / "bin" / "python"))

    with pytest.raises(SystemExit, match="yolo26x"):
        cli.check_environment(spec, running_prefix=tmp_path / "track_eval")


def test_help_runs_and_names_the_required_arguments() -> None:
    result = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=120)

    assert result.returncode == 0
    assert "--detector" in result.stdout
