"""run_matrix CLI: approval and parity guards, --only, --dry-run, results.jsonl and the exit status on failures."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from safetrajai.matrix.configs import generate_matrix_configs, list_combos
from safetrajai.matrix.definition import load_matrix_definition
from safetrajai.paths import PROJECT_ROOT

SCRIPT = PROJECT_ROOT / "document" / "tracking" / "scripts" / "matrix" / "run_matrix.py"
DEFINITION_PATH = PROJECT_ROOT / "config" / "tracking" / "matrix" / "detector_reid_matrix.yaml"
RUN_ID = "cli_run"
SCORES = {"sequences": ["s1"], "overall": {"HOTA": 80.0}, "per_class": {}}


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_matrix_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def root(tmp_path: Path) -> Path:
    generate_matrix_configs(load_matrix_definition(DEFINITION_PATH), RUN_ID, model_matrix_root=tmp_path)
    return tmp_path


def passing_parity(root: Path) -> None:
    (root / "parity.json").write_text(json.dumps({"passed": True}), encoding="utf-8")


def base_args(root: Path, *extra: str) -> list[str]:
    return ["--run-id", RUN_ID, "--output-root", str(root), *extra]


def read_records(root: Path) -> list[dict]:
    path = root / RUN_ID / "results.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_without_the_approved_flag_nothing_runs(root: Path) -> None:
    passing_parity(root)
    ran: list[Path] = []

    with pytest.raises(SystemExit, match="approv"):
        load_script().main(base_args(root), run_combo=lambda path, log: ran.append(path), read_scores=lambda path: SCORES)

    assert ran == []
    assert not (root / RUN_ID / "results.jsonl").exists()


def test_without_a_passed_parity_record_nothing_runs(root: Path) -> None:
    ran: list[Path] = []

    with pytest.raises(SystemExit, match="parity"):
        load_script().main(base_args(root, "--approved"), run_combo=lambda path, log: ran.append(path), read_scores=lambda path: SCORES)

    assert ran == []


def test_dry_run_lists_the_plan_and_runs_nothing(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ran: list[Path] = []

    load_script().main(base_args(root, "--dry-run"), run_combo=lambda path, log: ran.append(path), read_scores=lambda path: SCORES)

    output = capsys.readouterr().out
    assert ran == []
    assert "28" in output
    assert "yolo11x_base__botsort_dinov2" in output
    assert "parity" in output


def test_only_runs_the_named_combos(root: Path) -> None:
    passing_parity(root)
    ran: list[str] = []

    load_script().main(
        base_args(root, "--approved", "--only", "yolo11x_base__botsort_dinov2", "r2_t2__bytetrack"),
        run_combo=lambda path, log: ran.append(path.stem),
        read_scores=lambda path: SCORES,
    )

    assert ran == ["yolo11x_base__botsort_dinov2", "r2_t2__bytetrack"]
    assert [record["combo_id"] for record in read_records(root)] == ran


def test_an_unknown_combo_id_is_rejected_before_running(root: Path) -> None:
    passing_parity(root)

    with pytest.raises(SystemExit, match="unknown combo"):
        load_script().main(
            base_args(root, "--approved", "--only", "nope__bytetrack"),
            run_combo=lambda path, log: None,
            read_scores=lambda path: SCORES,
        )


def test_a_missing_run_directory_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "parity.json").write_text(json.dumps({"passed": True}), encoding="utf-8")

    with pytest.raises(SystemExit, match="configs"):
        load_script().main(base_args(tmp_path, "--approved"), run_combo=lambda path, log: None, read_scores=lambda path: SCORES)


def test_the_log_path_is_passed_to_the_runner(root: Path) -> None:
    passing_parity(root)
    logs: list[Path] = []

    load_script().main(
        base_args(root, "--approved", "--only", "r2_t2__bytetrack"),
        run_combo=lambda path, log: logs.append(log),
        read_scores=lambda path: SCORES,
    )

    assert logs == [root / RUN_ID / "logs" / "r2_t2__bytetrack.log"]


def test_failed_combos_make_the_exit_status_fail_but_the_rest_still_run(root: Path) -> None:
    passing_parity(root)

    def run_combo(path: Path, log: Path) -> None:
        if path.stem == "r2_t2__bytetrack":
            raise RuntimeError("boom")

    with pytest.raises(SystemExit, match="r2_t2__bytetrack"):
        load_script().main(
            base_args(root, "--approved", "--only", "r2_t2__bytetrack", "yolo12x__bytetrack"),
            run_combo=run_combo,
            read_scores=lambda path: SCORES,
        )

    assert [(record["combo_id"], record["status"]) for record in read_records(root)] == [
        ("r2_t2__bytetrack", "failed"),
        ("yolo12x__bytetrack", "done"),
    ]


def test_a_second_invocation_resumes_and_skips_done_combos(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    passing_parity(root)
    script = load_script()
    args = base_args(root, "--approved", "--only", "r2_t2__bytetrack", "yolo12x__bytetrack")
    script.main(args, run_combo=lambda path, log: None, read_scores=lambda path: SCORES)
    capsys.readouterr()
    ran: list[str] = []

    script.main(args, run_combo=lambda path, log: ran.append(path.stem), read_scores=lambda path: SCORES)

    assert ran == []
    assert "already done" in capsys.readouterr().out
    assert len(read_records(root)) == 2


def test_too_little_free_disk_space_stops_before_any_combo_runs(root: Path) -> None:
    passing_parity(root)
    ran: list[Path] = []

    with pytest.raises(SystemExit, match="disk"):
        load_script().main(
            base_args(root, "--approved", "--min-free-gb", "1000000000"),
            run_combo=lambda path, log: ran.append(path),
            read_scores=lambda path: SCORES,
        )

    assert ran == []
    assert not (root / RUN_ID / "results.jsonl").exists()


def test_dry_run_reports_the_free_disk_space(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    load_script().main(base_args(root, "--dry-run"))

    assert "GB free" in capsys.readouterr().out


def test_every_combo_has_a_config_in_the_generated_run(root: Path) -> None:
    combos = list_combos(load_matrix_definition(DEFINITION_PATH))

    assert all((root / RUN_ID / "configs" / f"{combo.combo_id}.yaml").is_file() for combo in combos)


def test_help_runs_without_loading_any_model() -> None:
    result = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, check=False)

    assert result.returncode == 0
    assert "--approved" in result.stdout
