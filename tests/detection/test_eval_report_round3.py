import importlib.util
import json
from pathlib import Path

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "build_eval_report", PROJECT_ROOT / "document" / "detection" / "scripts" / "train" / "build_eval_report.py")
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)

CLASSES = ("person", "car", "scooter", "small_truck", "bus", "truck")


def _eval(name: str, person: float, mean: float = 0.7) -> dict:
    block = {"all": {"map50_95": 0.5, "map50": mean, "per_class_ap50": {c: (person if c == "person" else 0.7) for c in CLASSES},
                     "per_class_ap50_95": {c: 0.4 for c in CLASSES}}}
    return {name: {"sizes": {"640": {"tune": block, "refine_val": block, "fair_val": block}}}}


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def _trial(name: str, round_number: int, accepted: bool, failed: list[str], epochs: int = 50, auto_ratio: float = 1.0,
           previous: float = -0.01) -> dict:
    config = {"lr0": 1e-05, "freeze": 10, "epochs": epochs, "imgsz": 640, "human_repeat": 3, "auto_ratio": auto_ratio, "seed": 0}
    checks = {"refine_val_mean": {"value": 0.1, "threshold": 0.01, "passed": True},
              "previous_round": {"value": previous, "threshold": 0.01, "passed": previous >= 0.01}}
    return {"trial": name, "round": round_number, "config": config, "accepted": accepted, "failed": failed, "checks": checks}


def _scenario(candidate: float, reference: float) -> dict:
    return {"r1_t4": {"HOTA": candidate, "DetA": 0.7, "AssA": 0.8}, "reference": {"HOTA": reference, "DetA": 0.7, "AssA": 0.8}}


def _root(tmp_path: Path) -> Path:
    _jsonl(tmp_path / "refine" / "r3" / "trials.jsonl",
           [_trial("r3_t6", 3, False, ["previous_round"], auto_ratio=0.0, previous=-0.0155),
            _trial("r3_t7", 3, False, ["previous_round"], epochs=100, auto_ratio=0.0, previous=-0.0016)])
    _write(tmp_path / "refine" / "r3_t6" / "eval.json", _eval("r3_t6", 0.4561, 0.6910))
    _write(tmp_path / "refine" / "r3_t7" / "eval.json", _eval("r3_t7", 0.4403, 0.7049))
    _jsonl(tmp_path / "refine" / "r1" / "trials.jsonl",
           [_trial("r1_t4", 1, True, []), _trial("r1_t4_s1", 1, True, [])])
    _write(tmp_path / "refine" / "r1_t4" / "eval.json", _eval("r1_t4", 0.4637, 0.6916))
    _write(tmp_path / "refine" / "r1_t4_s1" / "eval.json", _eval("r1_t4_s1", 0.4637, 0.6916))
    _jsonl(tmp_path / "refine" / "holdout.jsonl",
           [{"model": "r1_t4", "attempt": 1, "passed": True, "gap": -0.0095, "threshold": -0.02,
             "scenarios": {"bytetrack": _scenario(0.7871, 0.7966), "botsort_noreid": _scenario(0.8178, 0.8246),
                           "botsort_reid": {"r1_t4": None, "reference": {"HOTA": 0.8228, "DetA": 0.8, "AssA": 0.85}}},
             "note": "written by hand after a reboot interrupted accept"}])
    return tmp_path


def test_round_table_lists_every_trial_with_its_person_score_and_failed_condition(tmp_path: Path) -> None:
    trials = report.load_round_trials(_root(tmp_path), 3)
    text = "\n".join(report.render_round_trials(3, trials))
    assert "r3_t6" in text and "r3_t7" in text
    assert "0.4561" in text and "0.4403" in text and "0.7049" in text
    assert "previous_round" in text and "-0.0016" in text


def test_scores_come_from_the_image_size_the_trial_was_decided_at(tmp_path: Path) -> None:
    trial = {**_trial("r3_t1", 3, False, ["refine_val_classes"]), "decided_at_imgsz": 960}
    _jsonl(tmp_path / "refine" / "r3" / "trials.jsonl", [trial])
    at_640, at_960 = _eval("r3_t1", 0.4856, 0.7035)["r3_t1"]["sizes"]["640"], _eval("r3_t1", 0.4027, 0.6999)["r3_t1"]["sizes"]["640"]
    _write(tmp_path / "refine" / "r3_t1" / "eval.json", {"r3_t1": {"sizes": {"640": at_640, "960": at_960}}})
    (row,) = report.load_round_trials(tmp_path, 3)
    assert row["person_map50"] == 0.4027 and row["refine_val_map50"] == 0.6999


def test_round_table_is_omitted_when_the_round_was_never_run(tmp_path: Path) -> None:
    assert report.load_round_trials(tmp_path, 3) == []


def test_acceptance_section_shows_the_holdout_hota_and_the_verdict(tmp_path: Path) -> None:
    data = report.load_acceptance(_root(tmp_path))
    text = "\n".join(report.render_acceptance(data))
    assert "0.7871" in text and "0.7966" in text and "-0.0095" in text
    assert "通過" in text and "1／3" in text


def test_unfinished_scenario_is_a_dash_not_a_number(tmp_path: Path) -> None:
    data = report.load_acceptance(_root(tmp_path))
    rows = [line for line in report.render_acceptance(data) if "BoTSORT 有 Re-ID" in line]
    assert rows and "0.8228" in rows[0] and report.UNAVAILABLE in rows[0]


def test_acceptance_notes_when_both_seeds_score_identically(tmp_path: Path) -> None:
    data = report.load_acceptance(_root(tmp_path))
    assert data["seed1_identical"] is True
    assert "完全相同" in "\n".join(report.render_acceptance(data))


def test_acceptance_section_is_omitted_without_a_holdout_record(tmp_path: Path) -> None:
    assert report.load_acceptance(tmp_path) is None
