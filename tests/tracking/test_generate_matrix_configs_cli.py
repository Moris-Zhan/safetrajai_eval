"""generate_matrix_configs CLI: writes the 28 configs, supports --dry-run and refuses to reuse a run id."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from safetrajai.paths import PROJECT_ROOT

SCRIPT = PROJECT_ROOT / "document" / "tracking" / "scripts" / "matrix" / "generate_matrix_configs.py"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("generate_matrix_configs_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_main_writes_28_configs_and_reports_the_directory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    load_script().main(["--run-id", "cli_run", "--output-root", str(tmp_path)])

    config_dir = tmp_path / "cli_run" / "configs"
    assert len(list(config_dir.glob("*.yaml"))) == 28
    output = capsys.readouterr().out
    assert "28" in output
    assert str(config_dir) in output


def test_dry_run_lists_every_combo_and_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    load_script().main(["--run-id", "cli_run", "--output-root", str(tmp_path), "--dry-run"])

    output = capsys.readouterr().out
    assert "yolo11x_base__botsort_none" in output
    assert "yolov13x__bytetrack" in output
    assert list(tmp_path.iterdir()) == []


def test_reusing_a_run_id_exits_with_a_message(tmp_path: Path) -> None:
    script = load_script()
    script.main(["--run-id", "cli_run", "--output-root", str(tmp_path)])

    with pytest.raises(SystemExit, match="already"):
        script.main(["--run-id", "cli_run", "--output-root", str(tmp_path)])


def test_a_missing_matrix_definition_exits_with_a_message(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        load_script().main(["--run-id", "cli_run", "--output-root", str(tmp_path), "--matrix", str(tmp_path / "missing.yaml")])


def test_help_runs_without_loading_any_model() -> None:
    result = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, check=False)

    assert result.returncode == 0
    assert "--run-id" in result.stdout
