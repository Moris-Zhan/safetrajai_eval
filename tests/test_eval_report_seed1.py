import importlib.util
import json
from pathlib import Path

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "build_eval_report", PROJECT_ROOT / "document" / "detection" / "scripts" / "train" / "build_eval_report.py")
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)

CLASSES = ("person", "car", "scooter", "small_truck", "bus", "truck")


def _eval(name: str, person: float) -> dict:
    block = {"all": {"map50_95": 0.5, "map50": 0.6, "per_class_ap50": {c: (person if c == "person" else 0.7) for c in CLASSES},
                     "per_class_ap50_95": {c: 0.4 for c in CLASSES}}}
    return {name: {"sizes": {"640": {"tune": block, "refine_val": block, "fair_val": block}}}}


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _root(tmp_path: Path) -> Path:
    _write(tmp_path / "refine" / "r2_t2" / "eval.json", _eval("r2_t2", 0.44))
    _write(tmp_path / "refine" / "r2_t2_s1" / "eval.json", _eval("r2_t2_s1", 0.43))
    _write(tmp_path / "refine" / "state.json",
           {"reference": {"scores": {"refine_val": {"per_class_map50": {c: (0.435 if c == "person" else 0.5) for c in CLASSES}}}}})
    record = {"trial": "r2_t2_s1", "accepted": False, "failed": ["refine_val_classes"]}
    (tmp_path / "refine" / "r2").mkdir(parents=True, exist_ok=True)
    (tmp_path / "refine" / "r2" / "trials.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    return tmp_path


def test_seed1_section_lists_both_seeds_and_the_failed_condition(tmp_path: Path) -> None:
    data = report.load_seed1(_root(tmp_path))
    text = "\n".join(report.render_seed1(data))
    assert "0.4400" in text and "0.4300" in text and "0.4350" in text
    assert "refine_val_classes" in text and "未通過" in text


def test_seed1_section_is_omitted_when_no_seed1_was_run(tmp_path: Path) -> None:
    assert report.load_seed1(tmp_path) is None
