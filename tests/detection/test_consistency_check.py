import importlib.util

import pytest

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "consistency_check", PROJECT_ROOT / "document" / "detection" / "scripts" / "refine" / "consistency_check.py")
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

CAR, BUS = 1, 4


def box(cls: int = CAR, conf: float = 0.9, x: float = 100.0) -> dict:
    return {"xyxy": [x, 100.0, x + 100.0, 200.0], "cls": cls, "conf": conf}


def test_box_found_everywhere_is_stable() -> None:
    target = box()
    result = check.classify(target, tta=[[box()], [box(x=102)], [box(x=98)]], neighbors=[[box()], [box()]])
    assert result["status"] == "stable" and result["reasons"] == []


def test_a_box_missing_in_some_variants_is_suspect() -> None:
    result = check.classify(box(), tta=[[box()], [], [box()]], neighbors=[[box()], [box()]])
    assert result["status"] == "suspect" and result["reasons"] == ["tta_partial"]


def test_a_box_below_the_confidence_in_one_variant_counts_as_missing() -> None:
    result = check.classify(box(), tta=[[box()], [box(conf=0.2)], [box()]], neighbors=[[box()]])
    assert "tta_partial" in result["reasons"]


def test_different_class_at_the_same_place_is_suspect_and_recorded() -> None:
    result = check.classify(box(), tta=[[box()], [box(cls=BUS, conf=0.8)], [box()]], neighbors=[[box()]])
    assert result["status"] == "suspect" and "tta_class" in result["reasons"]
    assert result["tta"][1] == {"cls": BUS, "conf": 0.8}
    assert result["tta"][0] == {"cls": CAR, "conf": 0.9}


def test_low_confidence_boxes_are_low_and_not_checked() -> None:
    result = check.classify(box(conf=0.2), tta=[[]], neighbors=[[]])
    assert result["status"] == "low" and result["reasons"] == []


def test_class_jump_between_frames_is_suspect() -> None:
    result = check.classify(box(), tta=[[box()]], neighbors=[[box(cls=BUS)], [box(cls=BUS)]])
    assert result["status"] == "suspect" and result["reasons"] == ["temporal_class"]


def test_a_box_only_in_the_target_frame_is_isolated() -> None:
    result = check.classify(box(), tta=[[box()]], neighbors=[[box(x=700)], [], [box(x=900)]])
    assert result["status"] == "suspect" and result["reasons"] == ["temporal_isolated"]


def test_isolated_ignores_weak_neighbours_below_the_pairing_floor() -> None:
    result = check.classify(box(), tta=[[box()]], neighbors=[[box(conf=0.05)]])
    assert result["reasons"] == ["temporal_isolated"]


def test_missing_neighbours_are_unchecked_never_stable() -> None:
    for neighbors in (None, []):
        result = check.classify(box(), tta=[[box()]], neighbors=neighbors)
        assert result["status"] == "suspect" and result["reasons"] == ["temporal_unchecked"]


def test_reasons_accumulate() -> None:
    result = check.classify(box(), tta=[[box()], []], neighbors=[[box(cls=BUS)]])
    assert result["reasons"] == ["tta_partial", "temporal_class"]


def test_pairing_needs_the_iou_threshold() -> None:
    # shifted by half a width: IoU 1/3 < 0.6, so the variant does not contain the box
    result = check.classify(box(), tta=[[box(x=150)]], neighbors=[[box()]])
    assert result["reasons"] == ["tta_partial"]


def test_summarize_counts_by_status_and_reason() -> None:
    records = [{"boxes": [{"status": "stable", "reasons": []},
                          {"status": "suspect", "reasons": ["tta_partial", "temporal_class"]},
                          {"status": "low", "reasons": []}]},
               {"boxes": [{"status": "suspect", "reasons": ["temporal_isolated"]}]}]
    summary = check.summarize(records)
    assert summary["frames"] == 2 and summary["status"] == {"stable": 1, "suspect": 2, "low": 1}
    assert summary["reasons"] == {"tta_partial": 1, "temporal_class": 1, "temporal_isolated": 1}


def test_iou() -> None:
    assert check.iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert check.iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_human_train_stems_selects_train_role_frames_of_one_sequence(tmp_path):
    import json
    labels = {"frames": {"a": {"image": "C000011_20250512065725_f000050.jpg"},
                         "b": {"image": "C000011_20250512065725_f000100.jpg"},
                         "c": {"image": "C000043_20250514071352_f000010.jpg"}}}
    (tmp_path / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    (tmp_path / "split.json").write_text(json.dumps({"roles": {"a": "train", "b": "val", "c": "train"}}), encoding="utf-8")
    assert check.human_train_stems(tmp_path, None) == ["C000011_20250512065725_000050", "C000043_20250514071352_000010"]
    assert check.human_train_stems(tmp_path, "C000043_20250514071352") == ["C000043_20250514071352_000010"]
