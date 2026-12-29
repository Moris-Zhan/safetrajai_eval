"""Matrix score reader: per-class and overall scores from stage2 TrackEval summaries, unified to a 0-100 scale."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from safetrajai.matrix.scores import (
    ScoreReadError,
    combine_scores,
    normalize_metrics,
    read_combo_scores,
    to_percent_scale,
)
from safetrajai.paths import PROJECT_ROOT

FIXTURE = PROJECT_ROOT / "tests" / "tracking" / "fixtures" / "excel_export" / "trackeval_multi.json"
SPLIT = "CCTV-val"
TRACKER = "YOLO11x"
HEADER = "HOTA DetA AssA IDSW IDF1 IDTP IDFN IDFP GT_Dets"


def summary_text(hota: float, deta: float, assa: float, idsw: int, idtp: int, idfn: int, idfp: int, gt: int, idf1: float) -> str:
    return f"{HEADER}\n{hota} {deta} {assa} {idsw} {idf1} {idtp} {idfn} {idfp} {gt}\n"


def write_summary(stage2: Path, sequence: str, class_name: str, text: str) -> None:
    folder = stage2 / sequence / "trackers" / "mot_challenge" / SPLIT / f"{TRACKER}__{class_name}"
    folder.mkdir(parents=True)
    (folder / f"{class_name}_summary.txt").write_text(text, encoding="utf-8")


def two_by_two_tree(tmp_path: Path) -> Path:
    stage2 = tmp_path / "mot_annotations"
    write_summary(stage2, "seq1", "car", summary_text(80.0, 70.0, 90.0, 2, 90, 5, 5, 100, 90.0))
    write_summary(stage2, "seq2", "car", summary_text(60.0, 50.0, 70.0, 4, 150, 30, 20, 300, 85.7))
    write_summary(stage2, "seq1", "person", summary_text(40.0, 30.0, 50.0, 1, 10, 5, 5, 50, 66.7))
    write_summary(stage2, "seq2", "person", summary_text(0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0))
    return stage2


def read_two_by_two(stage2: Path, **kwargs) -> dict:
    return read_combo_scores(stage2, ["seq1", "seq2"], TRACKER, SPLIT, ["car", "person"], **kwargs)


def test_percent_source_is_kept_as_it_is() -> None:
    assert to_percent_scale(87.356, "percent") == 87.356


def test_unit_source_is_multiplied_by_100() -> None:
    assert to_percent_scale(0.15, "unit") == pytest.approx(15.0)


def test_unknown_scale_is_rejected() -> None:
    with pytest.raises(ValueError, match="scale"):
        to_percent_scale(0.5, "fraction")  # type: ignore[arg-type]


def test_normalize_scales_rate_metrics_and_leaves_counts_alone() -> None:
    metrics = {"HOTA": 0.5, "DetA": 0.4, "AssA": 0.6, "IDF1": 0.3, "IDSW": 7.0, "GT_Dets": 120.0}

    assert normalize_metrics(metrics, "unit") == pytest.approx(
        {"HOTA": 50.0, "DetA": 40.0, "AssA": 60.0, "IDF1": 30.0, "IDSW": 7.0, "GT_Dets": 120.0}
    )
    assert normalize_metrics(metrics, "percent") == metrics


def test_existing_excel_fixture_values_convert_from_unit_scale() -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    row = next(r for r in fixture["means_data"] if r["seq"] == "seqA" and r["class"] == "bus")
    metrics = {"HOTA": row["HOTA.HOTA_mean"], "DetA": row["HOTA.DetA_mean"], "AssA": row["HOTA.AssA_mean"]}

    converted = normalize_metrics(metrics, "unit")

    assert converted == pytest.approx({"HOTA": 15.0, "DetA": 7.5, "AssA": 15.0})


def test_combine_weights_hota_family_by_ground_truth_boxes_and_sums_idsw() -> None:
    rows = [
        {"HOTA": 80.0, "DetA": 70.0, "AssA": 90.0, "IDSW": 2.0, "IDTP": 90.0, "IDFN": 5.0, "IDFP": 5.0, "GT_Dets": 100.0},
        {"HOTA": 60.0, "DetA": 50.0, "AssA": 70.0, "IDSW": 4.0, "IDTP": 150.0, "IDFN": 30.0, "IDFP": 20.0, "GT_Dets": 300.0},
    ]

    combined = combine_scores(rows)

    assert combined["HOTA"] == pytest.approx(65.0)
    assert combined["DetA"] == pytest.approx(55.0)
    assert combined["AssA"] == pytest.approx(75.0)
    assert combined["IDSW"] == 6
    assert combined["GT_Dets"] == 400
    assert combined["IDF1"] == pytest.approx(100 * 240 / (240 + 0.5 * 35 + 0.5 * 25))


def test_combine_without_ground_truth_gives_none_for_rates() -> None:
    combined = combine_scores([{"HOTA": 0.0, "DetA": 0.0, "AssA": 0.0, "IDSW": 0.0, "IDTP": 0.0, "IDFN": 0.0, "IDFP": 0.0, "GT_Dets": 0.0}])

    assert combined["HOTA"] is None
    assert combined["IDF1"] is None
    assert combined["IDSW"] == 0
    assert combined["GT_Dets"] == 0


def test_reads_per_class_scores_over_all_sequences(tmp_path: Path) -> None:
    scores = read_two_by_two(two_by_two_tree(tmp_path))

    assert set(scores["per_class"]) == {"car", "person"}
    assert scores["per_class"]["car"]["HOTA"] == pytest.approx(65.0)
    assert scores["per_class"]["car"]["IDSW"] == 6
    assert scores["per_class"]["person"]["GT_Dets"] == 50
    assert scores["per_class"]["person"]["HOTA"] == pytest.approx(40.0)


def test_overall_combines_every_class_and_sequence(tmp_path: Path) -> None:
    scores = read_two_by_two(two_by_two_tree(tmp_path))

    assert scores["overall"]["GT_Dets"] == 450
    assert scores["overall"]["IDSW"] == 7
    assert scores["overall"]["HOTA"] == pytest.approx((80 * 100 + 60 * 300 + 40 * 50) / 450)


def test_unit_scale_source_gives_the_same_scores_as_percent_source(tmp_path: Path) -> None:
    percent = read_two_by_two(two_by_two_tree(tmp_path / "percent"))

    unit_stage2 = tmp_path / "unit" / "mot_annotations"
    write_summary(unit_stage2, "seq1", "car", summary_text(0.8, 0.7, 0.9, 2, 90, 5, 5, 100, 0.9))
    write_summary(unit_stage2, "seq2", "car", summary_text(0.6, 0.5, 0.7, 4, 150, 30, 20, 300, 0.857))
    write_summary(unit_stage2, "seq1", "person", summary_text(0.4, 0.3, 0.5, 1, 10, 5, 5, 50, 0.667))
    write_summary(unit_stage2, "seq2", "person", summary_text(0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0))
    unit = read_two_by_two(unit_stage2, source_scale="unit")

    assert unit["overall"]["HOTA"] == pytest.approx(percent["overall"]["HOTA"])
    assert unit["per_class"]["car"]["AssA"] == pytest.approx(percent["per_class"]["car"]["AssA"])
    assert unit["overall"]["IDSW"] == percent["overall"]["IDSW"]


def test_missing_summary_names_the_class_sequence_and_path(tmp_path: Path) -> None:
    stage2 = two_by_two_tree(tmp_path)
    (stage2 / "seq2" / "trackers" / "mot_challenge" / SPLIT / f"{TRACKER}__car" / "car_summary.txt").unlink()

    with pytest.raises(ScoreReadError, match=r"car.*seq2|seq2.*car") as error:
        read_two_by_two(stage2)

    assert "car_summary.txt" in str(error.value)


def test_summary_without_a_needed_metric_is_rejected(tmp_path: Path) -> None:
    stage2 = tmp_path / "mot_annotations"
    write_summary(stage2, "seq1", "car", "HOTA DetA\n80.0 70.0\n")

    with pytest.raises(ScoreReadError, match="AssA"):
        read_combo_scores(stage2, ["seq1"], TRACKER, SPLIT, ["car"])


def test_sequences_default_to_the_folders_of_the_stage2_directory(tmp_path: Path) -> None:
    stage2 = two_by_two_tree(tmp_path)

    scores = read_combo_scores(stage2, None, TRACKER, SPLIT, ["car", "person"])

    assert scores["sequences"] == ["seq1", "seq2"]
    assert scores["overall"]["GT_Dets"] == 450
