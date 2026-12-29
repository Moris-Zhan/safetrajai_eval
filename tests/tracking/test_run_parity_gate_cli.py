"""run_parity_gate CLI: guards, the live-versus-cache comparison, the parity.json record and the exit status."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from safetrajai.matrix.runner import MatrixRunError, check_parity
from safetrajai.paths import PROJECT_ROOT

SCRIPT = PROJECT_ROOT / "document" / "tracking" / "scripts" / "matrix" / "run_parity_gate.py"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_parity_gate_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scores(overall: float, **per_class: float) -> dict:
    return {"sequences": ["s1"], "overall": {"HOTA": overall}, "per_class": {name: {"HOTA": value} for name, value in per_class.items()}}


@pytest.fixture
def cache_root(tmp_path: Path) -> Path:
    cache_dir = tmp_path / "cache" / "yolo11x_base"
    cache_dir.mkdir(parents=True)
    (cache_dir / "manifest.json").write_text("{}", encoding="utf-8")
    return tmp_path / "cache"


def args(tmp_path: Path, cache_root: Path, *extra: str) -> list[str]:
    return ["--output-root", str(tmp_path / "out"), "--cache-root", str(cache_root), *extra]


def scorer(live: dict, cache: dict):
    return lambda config_path: live if config_path.stem == "live" else cache


def test_without_the_approved_flag_nothing_runs(tmp_path: Path, cache_root: Path) -> None:
    ran: list[Path] = []

    with pytest.raises(SystemExit, match="approv"):
        load_script().main(args(tmp_path, cache_root), run_combo=lambda path, log: ran.append(path), read_scores=scorer(scores(80.0), scores(80.0)))

    assert ran == []
    assert not (tmp_path / "out" / "parity.json").exists()


def test_a_missing_detection_cache_points_to_the_export_command(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="export_det_cache"):
        load_script().main(args(tmp_path, tmp_path / "no_cache", "--approved"), run_combo=lambda path, log: None, read_scores=scorer(scores(80.0), scores(80.0)))


def test_dry_run_prints_the_plan_and_runs_nothing(tmp_path: Path, cache_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ran: list[Path] = []

    load_script().main(args(tmp_path, cache_root, "--dry-run"), run_combo=lambda path, log: ran.append(path), read_scores=scorer(scores(80.0), scores(80.0)))

    assert ran == []
    assert "yolo11x_base" in capsys.readouterr().out
    assert not (tmp_path / "out" / "parity.json").exists()


def test_equal_scores_write_a_passed_record_that_the_matrix_runner_accepts(tmp_path: Path, cache_root: Path) -> None:
    ran: list[str] = []

    load_script().main(
        args(tmp_path, cache_root, "--approved"),
        run_combo=lambda path, log: ran.append(path.stem),
        read_scores=scorer(scores(80.0, car=82.0), scores(80.0, car=82.0)),
    )

    record = json.loads((tmp_path / "out" / "parity.json").read_text(encoding="utf-8"))
    assert sorted(ran) == ["cache", "live"]
    assert record["passed"] is True
    assert record["detector"] == "yolo11x_base"
    assert record["combined"]["gap"] == 0.0
    assert record["live"]["elapsed_s"] >= 0 and record["cache"]["elapsed_s"] >= 0
    assert "code_revision" in record
    check_parity(tmp_path / "out" / "parity.json")
    assert len((tmp_path / "out" / "parity_history.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_both_configs_are_written_next_to_the_attempt(tmp_path: Path, cache_root: Path) -> None:
    seen: list[Path] = []

    load_script().main(
        args(tmp_path, cache_root, "--approved"),
        run_combo=lambda path, log: seen.append(path),
        read_scores=scorer(scores(80.0), scores(80.0)),
    )

    assert all(path.is_file() for path in seen)
    assert {path.parent for path in seen} == {seen[0].parent}


def test_a_gap_above_the_threshold_records_a_failed_gate_and_stops_with_the_class(tmp_path: Path, cache_root: Path) -> None:
    with pytest.raises(SystemExit, match="bus"):
        load_script().main(
            args(tmp_path, cache_root, "--approved"),
            run_combo=lambda path, log: None,
            read_scores=scorer(scores(80.0, bus=70.0), scores(80.0, bus=70.5)),
        )

    record = json.loads((tmp_path / "out" / "parity.json").read_text(encoding="utf-8"))
    assert record["passed"] is False
    assert record["failures"] == ["bus"]
    with pytest.raises(MatrixRunError, match="not passed"):
        check_parity(tmp_path / "out" / "parity.json")


def test_a_crashed_run_records_a_failed_gate_with_the_error(tmp_path: Path, cache_root: Path) -> None:
    def run_combo(path: Path, log: Path) -> None:
        if path.stem == "cache":
            raise RuntimeError("cache replay crashed")

    with pytest.raises(SystemExit, match="cache replay crashed"):
        load_script().main(args(tmp_path, cache_root, "--approved"), run_combo=run_combo, read_scores=scorer(scores(80.0), scores(80.0)))

    record = json.loads((tmp_path / "out" / "parity.json").read_text(encoding="utf-8"))
    assert record["passed"] is False
    assert "cache replay crashed" in record["error"]


def test_too_little_free_disk_space_runs_nothing(tmp_path: Path, cache_root: Path) -> None:
    ran: list[Path] = []

    with pytest.raises(SystemExit, match="disk"):
        load_script().main(
            args(tmp_path, cache_root, "--approved", "--min-free-gb", "1000000000"),
            run_combo=lambda path, log: ran.append(path),
            read_scores=scorer(scores(80.0), scores(80.0)),
        )

    assert ran == []


def test_help_runs_without_loading_any_model() -> None:
    result = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, check=False)

    assert result.returncode == 0
    assert "--approved" in result.stdout
