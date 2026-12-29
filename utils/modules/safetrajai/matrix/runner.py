"""Run the matrix combos one at a time: parity gate, per-combo results in results.jsonl, resume and failure isolation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from safetrajai.evaluation.config_loader import load_config
from safetrajai.matrix.scores import read_combo_scores
from safetrajai.paths import PROJECT_ROOT

TRACK_EVAL_SCRIPT = PROJECT_ROOT / "track_eval.py"
ERROR_SUMMARY_CHARS = 500
LOG_TAIL_LINES = 5

ComboPair = tuple[str, Path]


class MatrixRunError(RuntimeError):
    """The matrix may not start (parity gate) or one stage1/stage2 run failed."""


def check_parity(parity_path: Path) -> None:
    if not parity_path.is_file():
        raise MatrixRunError(f"parity record not found: {parity_path}; run the parity gate first")
    try:
        record = json.loads(parity_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as error:
        raise MatrixRunError(f"parity record unreadable ({error}): {parity_path}") from error
    if not isinstance(record, dict) or record.get("passed") is not True:
        details = {key: value for key, value in record.items() if key != "passed"} if isinstance(record, dict) else record
        raise MatrixRunError(f"parity gate has not passed ({parity_path}): {json.dumps(details, ensure_ascii=False)}")


def latest_statuses(results_path: Path) -> dict[str, dict]:
    if not results_path.is_file():
        return {}
    statuses: dict[str, dict] = {}
    for line in results_path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and "combo_id" in record:
            statuses[record["combo_id"]] = record
    return statuses


def pending_combos(combos: Sequence[ComboPair], statuses: Mapping[str, Mapping]) -> list[ComboPair]:
    return [(combo_id, path) for combo_id, path in combos if statuses.get(combo_id, {}).get("status") != "done"]


def _append_result(results_path: Path, record: Mapping) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _error_summary(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"[-ERROR_SUMMARY_CHARS:]


def check_free_space(path: Path, min_free_gb: float) -> None:
    free_gb = shutil.disk_usage(path).free / 1e9
    if free_gb < min_free_gb:
        raise MatrixRunError(f"disk space too low on {path}: {free_gb:.1f} GB free, at least {min_free_gb:g} GB required")


def run_matrix(
    combos: Sequence[ComboPair],
    results_path: Path,
    run_combo: Callable[[Path], None],
    read_scores: Callable[[Path], dict],
    *,
    clock: Callable[[], float] = time.monotonic,
    before_each: Callable[[], None] | None = None,
) -> list[dict]:
    written: list[dict] = []
    for combo_id, config_path in pending_combos(combos, latest_statuses(results_path)):
        if before_each is not None:
            before_each()
        started = clock()
        try:
            run_combo(config_path)
            record: dict = {"combo_id": combo_id, "status": "done", "scores": read_scores(config_path)}
        except Exception as error:
            record = {"combo_id": combo_id, "status": "failed", "error": _error_summary(error)}
        record["elapsed_s"] = round(clock() - started, 1)
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        _append_result(results_path, record)
        written.append(record)
    return written


def run_track_eval(config_path: Path, log_path: Path, *, python: str, script: Path = TRACK_EVAL_SCRIPT) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            [python, str(script), "--config", str(config_path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=PROJECT_ROOT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            check=False,
        )
    if completed.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-LOG_TAIL_LINES:])
        raise MatrixRunError(f"track_eval ended with exit code {completed.returncode} (log: {log_path}); last lines:\n{tail}")


def scores_for_config(config_path: Path) -> dict:
    config = load_config(config_path)
    output_root = Path(config.OUTPUT_ROOT)
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    return read_combo_scores(
        output_root / config.run_track_eval_dir,
        None,
        config.tracker_name,
        f"{config.benchmark_name}-{config.split_name}",
        list(config.classes_to_run),
    )
