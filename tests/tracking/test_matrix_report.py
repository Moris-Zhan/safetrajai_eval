"""Matrix report: the table, the two SVG figures and the limitations, built only from the recorded results."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from safetrajai.matrix.report import (
    COLUMNS,
    latest_results,
    render_heatmap_svg,
    render_markdown,
    render_scatter_svg,
    result_rows,
    split_combo_id,
)
from safetrajai.paths import PROJECT_ROOT

SCRIPT = PROJECT_ROOT / "document" / "tracking" / "scripts" / "matrix" / "build_matrix_report.py"
ALL_IDS = [f"{detector}__{column}" for detector in ("alpha", "beta") for column in COLUMNS]


def record(combo_id: str, hota: float, *, idsw: int = 10, status: str = "done", bus_gt: int = 21) -> dict:
    if status != "done":
        return {"combo_id": combo_id, "status": status, "error": "AttributeError: boom", "elapsed_s": 5.0}
    scores = {
        "sequences": ["s1"],
        "overall": {"HOTA": hota, "DetA": hota - 2, "AssA": hota + 3, "IDF1": hota + 10, "IDSW": idsw, "GT_Dets": 3890},
        "per_class": {"car": {"HOTA": hota + 1, "GT_Dets": 2084}, "bus": {"HOTA": hota + 5, "GT_Dets": bus_gt}},
    }
    return {"combo_id": combo_id, "status": "done", "scores": scores, "elapsed_s": 30.0}


def write_results(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")


PARITY = {"passed": True, "threshold": 0.01, "detector": "alpha", "combined": {"live": 83.87, "cache": 83.87, "gap": 0.0}}
FACTS = {
    "alpha": {"ultralytics": "8.3.141", "environment": "track_eval"},
    "beta": {"ultralytics": "8.4.253", "environment": "det_bench"},
}


def markdown(rows: list[dict], *, s2_trials: list[dict] | None = None, map_scores: dict | None = None) -> str:
    return render_markdown(
        run_id="run_x", report_date="2026-12-29", rows=rows, parity=PARITY, s2_trials=s2_trials or [],
        detector_facts=FACTS, map_scores=map_scores or {"alpha": 0.9, "beta": 0.8},
    )


def test_the_latest_record_of_each_combo_wins(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    write_results(path, [record("alpha__bytetrack", 0, status="failed"), record("alpha__bytetrack", 77.5)])

    assert latest_results(path)["alpha__bytetrack"]["status"] == "done"


def test_combo_ids_split_into_the_detector_and_the_tracker_column() -> None:
    assert split_combo_id("yolo11x_base__botsort_dinov2") == ("yolo11x_base", "botsort_dinov2")
    assert split_combo_id("r2_t2__bytetrack") == ("r2_t2", "bytetrack")


def test_rows_are_sorted_by_hota_and_missing_values_stay_empty_instead_of_zero() -> None:
    results = {
        "alpha__botsort_none": record("alpha__botsort_none", 70.0),
        "alpha__bytetrack": record("alpha__bytetrack", 80.0),
        "beta__bytetrack": record("beta__bytetrack", 0, status="failed"),
    }

    rows = result_rows(ALL_IDS, results)

    assert [row["combo_id"] for row in rows[:2]] == ["alpha__bytetrack", "alpha__botsort_none"]
    failed = next(row for row in rows if row["combo_id"] == "beta__bytetrack")
    missing = next(row for row in rows if row["combo_id"] == "beta__botsort_none")
    assert (failed["status"], failed["hota"], failed["error"]) == ("failed", None, "AttributeError: boom")
    assert (missing["status"], missing["hota"]) == ("not_run", None)
    assert len(rows) == len(ALL_IDS)


def test_the_main_table_shows_the_recorded_values_on_the_0_to_100_scale() -> None:
    rows = result_rows(ALL_IDS, {"alpha__bytetrack": record("alpha__bytetrack", 83.8752, idsw=11)})

    text = markdown(rows)

    assert "alpha__bytetrack" in text
    assert "83.88" in text and "86.88" in text and "93.88" in text
    assert "| 11 |" in text
    assert "0–100" in text


def test_failed_and_not_run_combos_are_marked_with_words() -> None:
    results = {"alpha__bytetrack": record("alpha__bytetrack", 80.0), "beta__bytetrack": record("beta__bytetrack", 0, status="failed")}

    text = markdown(result_rows(ALL_IDS, results))

    assert "失敗" in text and "AttributeError: boom" in text
    assert "未執行" in text


def test_the_limitations_name_the_single_camera_same_data_tuning_versions_and_bus_samples() -> None:
    rows = result_rows(ALL_IDS, {"alpha__bytetrack": record("alpha__bytetrack", 80.0, bus_gt=21)})

    text = markdown(rows)

    assert "單一鏡頭" in text
    assert "同資料" in text
    assert "8.3.141" in text and "8.4.253" in text
    assert "bus" in text and "21" in text


def test_a_detector_without_a_map_score_is_named_in_the_report() -> None:
    rows = result_rows(ALL_IDS, {"alpha__bytetrack": record("alpha__bytetrack", 80.0)})

    text = markdown(rows, map_scores={"alpha": 0.9, "beta": None})

    assert "沒有 fair_val mAP50-95 的偵測器：beta" in text
    assert "沒有 fair_val mAP50-95 的偵測器" not in markdown(rows)


def test_the_parity_gate_result_is_reported() -> None:
    text = markdown(result_rows(ALL_IDS, {"alpha__bytetrack": record("alpha__bytetrack", 80.0)}))

    assert "一致性關卡" in text and "通過" in text and "0.01" in text


def test_s2_is_reported_as_not_run_without_trials_and_listed_with_trials() -> None:
    rows = result_rows(ALL_IDS, {"alpha__bytetrack": record("alpha__bytetrack", 80.0)})

    assert "NOT RUN" in markdown(rows)

    trial = {"combo_id": "alpha__bytetrack", "attempt": 1, "target_class": "car", "accepted": False, "failed_conditions": ["idsw"], "scores": record("x", 80.2)["scores"]}
    with_trials = markdown(rows, s2_trials=[trial])
    assert "NOT RUN" not in with_trials
    assert "idsw" in with_trials and "car" in with_trials


def test_every_s2_attempt_shows_its_parameters_gain_idsw_change_and_the_untried_combos(tmp_path: Path) -> None:
    rows = result_rows(ALL_IDS, {"alpha__botsort_dinov2": record("alpha__botsort_dinov2", 80.0), "beta__bytetrack": record("beta__bytetrack", 70.0)})
    trial = {"combo_id": "alpha__botsort_dinov2", "attempt": 1, "target_class": "car", "accepted": False, "failed_conditions": ["combined_gain"],
             "params": {"match_thresh": 0.7}, "combined_gain": -0.1234, "idsw_delta": 2, "scores": record("x", 79.8764)["scores"]}

    text = markdown(rows, s2_trials=[trial])

    assert "match_thresh" in text and "0.7" in text
    assert "-0.1234" in text and "+2" in text
    assert "S2 只對上表出現的組合執行" in text


def test_an_s2_attempt_without_grid_parameters_is_shown_with_a_dash() -> None:
    rows = result_rows(ALL_IDS, {"alpha__botsort_dinov2": record("alpha__botsort_dinov2", 80.0)})
    trial = {"combo_id": "alpha__botsort_dinov2", "attempt": 1, "target_class": "car", "accepted": False, "failed_conditions": ["grid_search_failed"], "params": None}

    text = markdown(rows, s2_trials=[trial])

    assert "grid_search_failed" in text and "| — |" in text


def test_the_heatmap_shows_every_detector_the_values_and_the_unrun_cells(tmp_path: Path) -> None:
    rows = result_rows(ALL_IDS, {"alpha__bytetrack": record("alpha__bytetrack", 83.8752)})
    path = tmp_path / "heatmap.svg"

    render_heatmap_svg(rows, ["alpha", "beta"], path)

    svg = path.read_text(encoding="utf-8")
    assert svg.lstrip().startswith("<?xml") and "<svg" in svg
    assert "alpha" in svg and "beta" in svg and "83.88" in svg
    assert "not run" in svg and "HOTA" in svg


def test_the_scatter_plots_each_detector_with_a_map_and_lists_the_ones_it_leaves_out(tmp_path: Path) -> None:
    path = tmp_path / "scatter.svg"

    omitted = render_scatter_svg([("alpha", 90.0, 83.9), ("beta", None, 70.0)], path)

    svg = path.read_text(encoding="utf-8")
    assert omitted == ["beta"]
    assert "alpha" in svg and "beta" not in svg
    assert "mAP50-95" in svg and "HOTA" in svg


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_matrix_report_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_cli_writes_the_report_and_both_figures_from_a_run_folder(tmp_path: Path) -> None:
    run_dir = tmp_path / "out" / "run_x"
    run_dir.mkdir(parents=True)
    write_results(run_dir / "results.jsonl", [record("yolo11x_base__bytetrack", 79.03), record("r2_t2__botsort_none", 82.5)])
    (tmp_path / "out" / "parity.json").write_text(json.dumps(PARITY), encoding="utf-8")
    reports = tmp_path / "reports"

    load_script().main([
        "--run-id", "run_x", "--date", "2026-12-29", "--output-root", str(tmp_path / "out"),
        "--cache-root", str(tmp_path / "no_cache"), "--finetune-root", str(tmp_path / "no_finetune"),
        "--reports-dir", str(reports),
    ])

    base = "2026-12-29-detector-reid-tracking-matrix"
    text = (reports / f"{base}.md").read_text(encoding="utf-8")
    assert (reports / f"{base}-heatmap.svg").is_file() and (reports / f"{base}-scatter.svg").is_file()
    assert "yolo11x_base__bytetrack" in text and "79.03" in text and "82.50" in text
    assert text.count("未執行") >= 26


def test_the_cli_refuses_to_overwrite_an_existing_report(tmp_path: Path) -> None:
    run_dir = tmp_path / "out" / "run_x"
    run_dir.mkdir(parents=True)
    write_results(run_dir / "results.jsonl", [record("yolo11x_base__bytetrack", 79.03)])
    (tmp_path / "out" / "parity.json").write_text(json.dumps(PARITY), encoding="utf-8")
    args = [
        "--run-id", "run_x", "--date", "2026-12-29", "--output-root", str(tmp_path / "out"),
        "--cache-root", str(tmp_path / "no_cache"), "--finetune-root", str(tmp_path / "no_finetune"),
        "--reports-dir", str(tmp_path / "reports"),
    ]

    load_script().main(args)
    with pytest.raises(SystemExit, match="exists"):
        load_script().main(args)


def test_help_runs_without_reading_any_result() -> None:
    result = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, check=False)

    assert result.returncode == 0 and "--run-id" in result.stdout
