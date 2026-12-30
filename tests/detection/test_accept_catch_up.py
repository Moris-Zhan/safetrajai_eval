import importlib.util
import json
from pathlib import Path

import pytest

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "accept_catch_up", PROJECT_ROOT / "document" / "detection" / "scripts" / "train" / "accept_catch_up.py")
accept = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(accept)

CLASSES = ("person", "car", "scooter", "small_truck", "bus", "truck")


def _scores(fair: float = 0.5086, per_class: float = 0.6, tune: float = 0.8, version: str | None = "8.3.141") -> dict:
    return {"ultralytics": version,
            "fair_val": {"map50_95": fair, "map50": fair + 0.04},
            "refine_val": {"per_class_map50": {name: per_class for name in CLASSES}},
            "tune": {"map50_95": tune, "map50": tune + 0.1}}


def test_a_candidate_equal_to_the_reference_passes():
    decision = accept.decide_catch_up(_scores(), _scores())
    assert decision["passed"] is True and decision["failed"] == []


def test_a_fair_val_score_exactly_two_points_below_the_reference_passes():
    decision = accept.decide_catch_up(_scores(fair=0.5086 - 0.02), _scores())
    assert decision["passed"] is True
    assert decision["checks"]["fair_val_total"]["value"] == pytest.approx(-0.02)


def test_a_fair_val_score_just_below_the_margin_fails():
    decision = accept.decide_catch_up(_scores(fair=0.5086 - 0.0201), _scores())
    assert decision["passed"] is False and decision["failed"] == ["fair_val_total"]


def test_one_class_six_points_below_fails_and_is_named_with_its_difference():
    candidate = _scores()
    candidate["refine_val"]["per_class_map50"]["bus"] = 0.6 - 0.06
    decision = accept.decide_catch_up(candidate, _scores())
    assert decision["failed"] == ["refine_val_classes"]
    assert decision["checks"]["refine_val_classes"]["classes"] == {"bus": pytest.approx(-0.06)}


def test_a_class_exactly_five_points_below_passes():
    candidate = _scores()
    candidate["refine_val"]["per_class_map50"]["truck"] = 0.6 - 0.05
    assert accept.decide_catch_up(candidate, _scores())["passed"] is True


def test_a_low_tune_score_is_reported_but_never_decides():
    decision = accept.decide_catch_up(_scores(tune=0.3), _scores(tune=0.8))
    assert decision["passed"] is True
    assert decision["reported"]["tune"] == {"map50_95": pytest.approx(-0.5), "map50": pytest.approx(-0.5)}


def test_classes_without_ground_truth_in_the_reference_are_skipped():
    reference = _scores()
    reference["refine_val"]["per_class_map50"]["small_truck"] = None
    candidate = _scores()
    candidate["refine_val"]["per_class_map50"]["small_truck"] = None
    decision = accept.decide_catch_up(candidate, reference)
    assert decision["passed"] is True
    assert "small_truck" not in decision["checks"]["refine_val_classes"]["compared"]


def test_a_class_the_candidate_lacks_but_the_reference_has_is_an_error():
    candidate = _scores()
    candidate["refine_val"]["per_class_map50"]["bus"] = None
    with pytest.raises(ValueError, match="bus"):
        accept.decide_catch_up(candidate, _scores())


def test_no_comparable_class_is_an_error():
    empty = {"ultralytics": "8.3.141", "fair_val": {"map50_95": 0.5, "map50": 0.5},
             "refine_val": {"per_class_map50": {name: None for name in CLASSES}},
             "tune": {"map50_95": 0.5, "map50": 0.5}}
    with pytest.raises(ValueError, match="comparable"):
        accept.decide_catch_up(empty, empty)


@pytest.mark.parametrize("candidate_version, reference_version", [("8.4.253", "8.3.141"), (None, "8.3.141"),
                                                                    ("8.3.141", None), ("unknown", "unknown")])
def test_different_or_unknown_versions_are_refused(candidate_version, reference_version):
    with pytest.raises(ValueError, match="Ultralytics"):
        accept.decide_catch_up(_scores(version=candidate_version), _scores(version=reference_version))


def _eval_file(path: Path, name: str, scores: dict, imgsz: str = "640") -> Path:
    def block(value: float) -> dict:
        return {"all": {"map50_95": value, "map50": value + 0.04,
                        "per_class_ap50_95": {c: value for c in CLASSES},
                        "per_class_ap50": scores["refine_val"]["per_class_map50"]}}

    entry = {"weights": f"/w/{name}.pt", "sizes": {imgsz: {
        "tune": block(scores["tune"]["map50_95"]), "refine_val": block(0.6), "fair_val": block(scores["fair_val"]["map50_95"])}}}
    if scores["ultralytics"] is not None:
        entry["ultralytics"] = scores["ultralytics"]
    path.write_text(json.dumps({name: entry}), encoding="utf-8")
    return path


def test_load_scores_reads_the_sets_the_version_and_the_weights(tmp_path: Path):
    file = _eval_file(tmp_path / "e.json", "cand", _scores(fair=0.45, tune=0.7, version="8.4.253"))
    loaded = accept.load_scores(file, "cand", "640")
    assert loaded["ultralytics"] == "8.4.253" and loaded["weights"] == "/w/cand.pt"
    assert loaded["fair_val"]["map50_95"] == pytest.approx(0.45)
    assert loaded["tune"]["map50_95"] == pytest.approx(0.7)
    assert loaded["refine_val"]["per_class_map50"]["bus"] == pytest.approx(0.6)


def test_load_scores_marks_a_missing_version_unknown_and_rejects_unknown_names(tmp_path: Path):
    file = _eval_file(tmp_path / "e.json", "cand", _scores(version=None))
    assert accept.load_scores(file, "cand", "640")["ultralytics"] is None
    with pytest.raises(ValueError, match="other"):
        accept.load_scores(file, "other", "640")
    with pytest.raises(ValueError, match="320"):
        accept.load_scores(file, "cand", "320")


def test_the_command_writes_a_judgement_with_the_inputs_and_never_overwrites_it(tmp_path: Path):
    candidate = _eval_file(tmp_path / "cand.json", "cand", _scores(fair=0.45))
    reference = _eval_file(tmp_path / "ref.json", "ref", _scores())
    out = tmp_path / "judgement.json"
    argv = ["--candidate", f"cand={candidate}", "--reference", f"ref={reference}", "--out", str(out)]
    assert accept.main(argv) == 0
    judgement = json.loads(out.read_text(encoding="utf-8"))
    assert judgement["passed"] is False and judgement["failed"] == ["fair_val_total"]
    assert judgement["candidate"]["name"] == "cand" and judgement["candidate"]["eval"] == str(candidate)
    assert judgement["reference"]["name"] == "ref" and judgement["ultralytics"] == "8.3.141"
    assert judgement["thresholds"] == {"fair_val_map50_95": 0.02, "refine_val_class_map50": 0.05}
    assert "decided_at" in judgement and judgement["imgsz"] == "640"
    assert accept.main(argv) == 2
    assert json.loads(out.read_text(encoding="utf-8")) == judgement


def test_the_command_exits_with_two_and_writes_nothing_on_a_version_mismatch(tmp_path: Path):
    candidate = _eval_file(tmp_path / "cand.json", "cand", _scores(version="8.4.253"))
    reference = _eval_file(tmp_path / "ref.json", "ref", _scores(version="8.3.141"))
    out = tmp_path / "judgement.json"
    assert accept.main(["--candidate", f"cand={candidate}", "--reference", f"ref={reference}", "--out", str(out)]) == 2
    assert not out.exists()
