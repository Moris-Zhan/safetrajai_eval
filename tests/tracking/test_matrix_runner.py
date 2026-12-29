"""Matrix runner: parity gate, one combo at a time, failure isolation, results.jsonl and resume (stage1/stage2 are mocked)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from safetrajai.matrix.runner import (
    MatrixRunError,
    check_free_space,
    check_parity,
    latest_statuses,
    pending_combos,
    run_matrix,
    run_track_eval,
    scores_for_config,
)

COMBO_IDS = ["a__bytetrack", "b__bytetrack", "c__bytetrack"]
SCORES = {"sequences": ["s1"], "overall": {"HOTA": 80.0, "IDSW": 3}, "per_class": {"car": {"HOTA": 80.0}}}


def pairs(tmp_path: Path, ids: list[str] = COMBO_IDS) -> list[tuple[str, Path]]:
    return [(combo_id, tmp_path / f"{combo_id}.yaml") for combo_id in ids]


def read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_parity(path: Path, passed: bool) -> None:
    path.write_text(json.dumps({"passed": passed, "combined_gap": 0.002 if passed else 0.4}), encoding="utf-8")


def test_missing_parity_record_refuses_to_run(tmp_path: Path) -> None:
    with pytest.raises(MatrixRunError, match="parity"):
        check_parity(tmp_path / "parity.json")


def test_failed_parity_refuses_to_run_and_reports_the_gap(tmp_path: Path) -> None:
    write_parity(tmp_path / "parity.json", passed=False)

    with pytest.raises(MatrixRunError, match="not passed") as error:
        check_parity(tmp_path / "parity.json")

    assert "0.4" in str(error.value)


def test_unreadable_parity_record_refuses_to_run(tmp_path: Path) -> None:
    (tmp_path / "parity.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(MatrixRunError, match="parity"):
        check_parity(tmp_path / "parity.json")


def test_passed_parity_is_accepted(tmp_path: Path) -> None:
    write_parity(tmp_path / "parity.json", passed=True)

    check_parity(tmp_path / "parity.json")


def test_runs_every_combo_in_order_one_at_a_time(tmp_path: Path) -> None:
    running: list[str] = []
    order: list[str] = []

    def run_combo(config_path: Path) -> None:
        assert running == [], "two combos ran at the same time"
        running.append(config_path.stem)
        order.append(config_path.stem)
        running.pop()

    run_matrix(pairs(tmp_path), tmp_path / "results.jsonl", run_combo, lambda path: SCORES)

    assert order == COMBO_IDS


def test_done_records_carry_scores_and_elapsed_time(tmp_path: Path) -> None:
    results = tmp_path / "results.jsonl"

    run_matrix(pairs(tmp_path, COMBO_IDS[:1]), results, lambda path: None, lambda path: SCORES)

    (record,) = read_records(results)
    assert record["combo_id"] == "a__bytetrack"
    assert record["status"] == "done"
    assert record["scores"] == SCORES
    assert record["elapsed_s"] >= 0
    assert record["finished_at"].endswith("+00:00")


def test_a_failed_combo_is_recorded_and_the_others_still_run(tmp_path: Path) -> None:
    results = tmp_path / "results.jsonl"

    def run_combo(config_path: Path) -> None:
        if config_path.stem == "b__bytetrack":
            raise RuntimeError("stage1 crashed")

    run_matrix(pairs(tmp_path), results, run_combo, lambda path: SCORES)

    statuses = {record["combo_id"]: record for record in read_records(results)}
    assert [statuses[combo_id]["status"] for combo_id in COMBO_IDS] == ["done", "failed", "done"]
    assert "stage1 crashed" in statuses["b__bytetrack"]["error"]
    assert "scores" not in statuses["b__bytetrack"]


def test_unreadable_scores_mark_the_combo_failed_instead_of_zero(tmp_path: Path) -> None:
    results = tmp_path / "results.jsonl"

    def read_scores(path: Path) -> dict:
        raise ValueError("summary missing")

    run_matrix(pairs(tmp_path, COMBO_IDS[:1]), results, lambda path: None, read_scores)

    (record,) = read_records(results)
    assert record["status"] == "failed"
    assert "summary missing" in record["error"]
    assert "scores" not in record


def test_a_keyboard_interrupt_stops_the_run_without_recording_the_combo(tmp_path: Path) -> None:
    results = tmp_path / "results.jsonl"

    def run_combo(config_path: Path) -> None:
        if config_path.stem == "b__bytetrack":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_matrix(pairs(tmp_path), results, run_combo, lambda path: SCORES)

    assert [record["combo_id"] for record in read_records(results)] == ["a__bytetrack"]


def test_resume_skips_done_combos_and_retries_failed_ones(tmp_path: Path) -> None:
    results = tmp_path / "results.jsonl"
    results.write_text(
        "\n".join(
            json.dumps(record)
            for record in (
                {"combo_id": "a__bytetrack", "status": "done"},
                {"combo_id": "b__bytetrack", "status": "failed", "error": "boom"},
            )
        )
        + "\n",
        encoding="utf-8",
    )
    ran: list[str] = []

    run_matrix(pairs(tmp_path), results, lambda path: ran.append(path.stem), lambda path: SCORES)

    assert ran == ["b__bytetrack", "c__bytetrack"]


def test_the_latest_record_of_a_combo_wins(tmp_path: Path) -> None:
    results = tmp_path / "results.jsonl"
    results.write_text(
        json.dumps({"combo_id": "a__bytetrack", "status": "failed"}) + "\n" + json.dumps({"combo_id": "a__bytetrack", "status": "done"}) + "\n",
        encoding="utf-8",
    )

    assert latest_statuses(results)["a__bytetrack"]["status"] == "done"
    assert pending_combos(pairs(tmp_path), latest_statuses(results)) == pairs(tmp_path)[1:]


def test_a_missing_results_file_means_nothing_is_done(tmp_path: Path) -> None:
    assert latest_statuses(tmp_path / "results.jsonl") == {}
    assert pending_combos(pairs(tmp_path), {}) == pairs(tmp_path)


def test_a_truncated_last_line_is_ignored_on_resume(tmp_path: Path) -> None:
    results = tmp_path / "results.jsonl"
    results.write_text(json.dumps({"combo_id": "a__bytetrack", "status": "done"}) + '\n{"combo_id": "b__byte', encoding="utf-8")

    assert set(latest_statuses(results)) == {"a__bytetrack"}


def test_run_track_eval_reports_the_exit_code_and_log_tail(tmp_path: Path) -> None:
    script = tmp_path / "fake_track_eval.py"
    script.write_text("import sys\nprint('stage1 started')\nprint('CUDA error', file=sys.stderr)\nsys.exit(3)\n", encoding="utf-8")

    with pytest.raises(MatrixRunError, match="exit code 3") as error:
        run_track_eval(tmp_path / "a.yaml", tmp_path / "logs" / "a.log", python=sys.executable, script=script)

    assert "CUDA error" in str(error.value)
    assert (tmp_path / "logs" / "a.log").read_text(encoding="utf-8").startswith("stage1 started")


def test_run_track_eval_passes_the_config_path_and_succeeds(tmp_path: Path) -> None:
    script = tmp_path / "fake_track_eval.py"
    script.write_text("import sys\nprint(sys.argv[1:])\n", encoding="utf-8")

    run_track_eval(tmp_path / "a.yaml", tmp_path / "a.log", python=sys.executable, script=script)

    assert "--config" in (tmp_path / "a.log").read_text(encoding="utf-8")


def write_summary(stage2: Path, sequence: str, class_name: str, gt: int) -> None:
    folder = stage2 / sequence / "trackers" / "mot_challenge" / "CCTV-val" / f"YOLO11x__{class_name}"
    folder.mkdir(parents=True)
    (folder / f"{class_name}_summary.txt").write_text(
        "HOTA DetA AssA IDSW IDF1 IDTP IDFN IDFP GT_Dets\n80.0 70.0 90.0 2 90.0 90 5 5 " + f"{gt}\n", encoding="utf-8"
    )


def test_scores_for_config_reads_the_stage2_folder_named_by_the_config(tmp_path: Path) -> None:
    output_root = tmp_path / "out"
    config = tmp_path / "combo.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "paths": {"OUTPUT_ROOT": str(output_root)},
                "trackeval": {"benchmark_name": "CCTV", "split_name": "val", "tracker_name": "YOLO11x"},
                "classes_to_run": {"car": 1, "person": 0},
            }
        ),
        encoding="utf-8",
    )
    stage2 = output_root / "mot_annotations_all8"
    for sequence in ("s1", "s2"):
        for class_name, gt in (("car", 100), ("person", 50)):
            write_summary(stage2, sequence, class_name, gt)

    scores = scores_for_config(config)

    assert scores["sequences"] == ["s1", "s2"]
    assert set(scores["per_class"]) == {"car", "person"}
    assert scores["overall"]["GT_Dets"] == 300


def test_free_space_below_the_minimum_is_refused_and_names_the_numbers(tmp_path: Path) -> None:
    with pytest.raises(MatrixRunError, match="disk") as error:
        check_free_space(tmp_path, min_free_gb=10**9)

    assert "GB" in str(error.value)


def test_enough_free_space_is_accepted(tmp_path: Path) -> None:
    check_free_space(tmp_path, min_free_gb=0.001)


def test_the_guard_runs_before_every_combo(tmp_path: Path) -> None:
    calls: list[str] = []

    run_matrix(
        pairs(tmp_path),
        tmp_path / "results.jsonl",
        lambda path: calls.append(f"run:{path.stem}"),
        lambda path: SCORES,
        before_each=lambda: calls.append("guard"),
    )

    assert calls == ["guard", "run:a__bytetrack", "guard", "run:b__bytetrack", "guard", "run:c__bytetrack"]


def test_a_guard_error_stops_the_run_and_leaves_no_record_for_that_combo(tmp_path: Path) -> None:
    results = tmp_path / "results.jsonl"
    guard_calls = []

    def guard() -> None:
        guard_calls.append(1)
        if len(guard_calls) == 2:
            raise MatrixRunError("disk space too low")

    with pytest.raises(MatrixRunError, match="disk"):
        run_matrix(pairs(tmp_path), results, lambda path: None, lambda path: SCORES, before_each=guard)

    assert [record["combo_id"] for record in read_records(results)] == ["a__bytetrack"]
