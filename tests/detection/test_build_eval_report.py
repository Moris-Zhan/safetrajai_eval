import importlib.util
import json
import sys
from pathlib import Path

import pytest

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "build_eval_report", PROJECT_ROOT / "document" / "detection" / "scripts" / "train" / "build_eval_report.py")
report = importlib.util.module_from_spec(_spec)
sys.modules["build_eval_report"] = report
_spec.loader.exec_module(report)

SETS = ("tune", "refine_val", "fair_val")


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _eval_json(name: str, scores: dict[str, tuple[float, float]]) -> dict:
    return {name: {"weights": f"/x/{name}.pt", "sizes": {"640": {
        data_set: {"all": {"map50_95": scores[data_set][0], "map50": scores[data_set][1]}} for data_set in SETS}}}}


def _record(name: str, env: str, ultralytics: str, parameters: int, total_ms: float) -> dict:
    return {"model": name, "environment": env, "export": "v2.1.0", "epochs": 100, "freeze": None,
            "packages": {"ultralytics": ultralytics, "torch": "2.7.1+cu128"},
            "weights": {"source": f"src:{name}.pt", "sha256": "a" * 64, "trained_sha256": "b" * 64},
            "parameters": parameters, "latency_ms": {"inference": total_ms - 1, "total": total_ms}}


def _track(hota: float, idsw: int) -> dict:
    scenario = {"weights": "w.pt", "overall": {"HOTA": hota, "DetA": 0.6, "AssA": 0.7, "IDSW": idsw}}
    return {"tune": {name: scenario for name in ("bytetrack", "botsort_noreid", "botsort_reid")}}


@pytest.fixture()
def run_root(tmp_path: Path) -> Path:
    root = tmp_path / "finetune"
    cross = root / "bench" / "crosscheck"
    scores83 = {
        "yolo11x_base": {"tune": (0.8719, 0.9819), "refine_val": (0.5349, 0.5832), "fair_val": (0.5086, 0.5690)},
        "r2_t2": {"tune": (0.7953, 0.9625), "refine_val": (0.5854, 0.7065), "fair_val": (0.5390, 0.6481)},
        "yolo11x_coco": {"tune": (0.4736, 0.6727), "refine_val": (0.5321, 0.6748), "fair_val": (0.4320, 0.5616)},
        "yolo12x": {"tune": (0.4384, 0.6065), "refine_val": (0.5159, 0.6538), "fair_val": (0.4059, 0.5133)},
        "rtdetr_x": {"tune": (0.3474, 0.5076), "refine_val": (0.4445, 0.5645), "fair_val": (0.3215, 0.4320)},
        "yolov13x": {"tune": (0.4606, 0.6492), "refine_val": (0.5311, 0.6682), "fair_val": (0.4249, 0.5487)},
    }
    _write(cross / "yolo11x_base_in_track_eval.json", _eval_json("yolo11x_base", scores83["yolo11x_base"]))
    _write(root / "refine" / "r2_t2" / "eval.json", _eval_json("r2_t2", scores83["r2_t2"]))
    for name in ("yolo11x_coco", "yolo12x", "rtdetr_x"):
        _write(cross / f"{name}_in_track_eval.json", _eval_json(name, scores83[name]))
    _write(root / "bench" / "yolov13x" / "eval.json", _eval_json("yolov13x", scores83["yolov13x"]))
    scores84 = {
        "r2_t2": {"tune": (0.7818, 0.9569), "refine_val": (0.5794, 0.7035), "fair_val": (0.5320, 0.6452)},
        "yolo11x_coco": {"tune": (0.3899, 0.5618), "refine_val": (0.4748, 0.6208), "fair_val": (0.3696, 0.5014)},
        "yolo12x": {"tune": (0.3819, 0.5427), "refine_val": (0.4653, 0.6085), "fair_val": (0.3675, 0.4794)},
        "yolo26x": {"tune": (0.3901, 0.5481), "refine_val": (0.5229, 0.6698), "fair_val": (0.3976, 0.5213)},
        "rtdetr_x": {"tune": (0.3636, 0.5314), "refine_val": (0.4980, 0.6380), "fair_val": (0.3379, 0.4526)},
    }
    _write(cross / "r2_t2_in_det_bench.json", _eval_json("r2_t2", scores84["r2_t2"]))
    for name in ("yolo11x_coco", "yolo12x", "yolo26x", "rtdetr_x"):
        _write(root / "bench" / name / "eval.json", _eval_json(name, scores84[name]))
    records = {"yolo11x_coco": ("det_bench", "8.4.253", 56880706, 6.74), "yolo12x": ("det_bench", "8.4.253", 59125314, 8.21),
               "yolo26x": ("det_bench", "8.4.253", 58822428, 6.48), "rtdetr_x": ("det_bench", "8.4.253", 67315782, 12.05),
               "yolov13x": ("det_bench_v13", "8.3.63", 63892073, 10.03)}
    for name, (env, version, parameters, total_ms) in records.items():
        _write(root / "bench" / name / "bench_record.json", _record(name, env, version, parameters, total_ms))
    _write(cross / "r2_t2_measure_det_bench.json", {"packages": {"ultralytics": "8.4.253", "torch": "2.7.1+cu128"},
           "parameters": 145584066, "speeds": [{"preprocess": 0.3, "inference": 7.7, "postprocess": 0.4}] * 3})
    _write(cross / "r2_t2_weights_sha256.json", {"base": "c" * 64, "refined": "d" * 64})
    for name, (hota, idsw) in {"reference": (0.8449, 7), "r2_t2": (0.8279, 14), "bench_yolo11x_coco": (0.7170, 13)}.items():
        _write(root / "refine" / "track" / name / "track_eval.json", _track(hota, idsw))
    return root


def test_three_set_scores_in_the_report_equal_the_input_json(run_root: Path):
    text = report.render_markdown(report.collect_report_data(run_root))
    for expected in ("0.5390", "0.6481", "0.7953", "0.4320", "0.4249", "0.8719", "0.5320", "0.3976"):
        assert expected in text


def test_models_the_validator_cannot_run_are_dashes_not_numbers(run_root: Path):
    data = report.collect_report_data(run_root)
    assert data["scores_83"]["yolo26x"] is None
    assert data["scores_84"]["yolov13x"] is None
    text = report.render_markdown(data)
    row = next(line for line in text.splitlines() if line.startswith("| YOLO26x") and "0.3976" not in line)
    assert "—" in row


def test_tracking_table_and_model_facts_match_inputs(run_root: Path):
    text = report.render_markdown(report.collect_report_data(run_root))
    for expected in ("0.8449", "0.8279", "0.7170", "145,584,066", "56,880,706", "8.3.63", "8.4.253", "c" * 64, "d" * 64):
        assert expected in text


def test_report_is_traditional_chinese_without_images_or_limitations_section(run_root: Path):
    text = report.render_markdown(report.collect_report_data(run_root))
    assert "![" not in text and "<img" not in text
    assert "限制" not in text
    assert "基本設定" in text and "多架構比較" in text


def test_cli_writes_markdown_and_matching_html(run_root: Path, tmp_path: Path):
    markdown_path, html_path = tmp_path / "report.md", tmp_path / "index.html"
    report.main(["--root", str(run_root), "--out-md", str(markdown_path), "--out-html", str(html_path)])
    assert "0.5390" in markdown_path.read_text(encoding="utf-8")
    html = html_path.read_text(encoding="utf-8")
    assert "0.5390" in html and "<table" in html and "<img" not in html


def test_json_preceded_by_library_warning_lines_is_still_read(run_root: Path):
    measure_path = run_root / "bench" / "crosscheck" / "r2_t2_measure_det_bench.json"
    measure_path.write_text("WARNING settings updated\nView settings with 'yolo settings'\n" + measure_path.read_text(encoding="utf-8"),
                            encoding="utf-8")
    data = report.collect_report_data(run_root)
    assert data["facts"]["r2_t2"]["parameters"] == 145584066


def test_hota_stored_as_a_percentage_is_shown_on_the_same_zero_to_one_scale(run_root: Path):
    _write(run_root / "refine" / "track" / "reference" / "track_eval.json", _track(78.6976, 17))
    text = report.render_markdown(report.collect_report_data(run_root))
    assert "0.7870" in text and "78.6976" not in text


def test_html_carries_a_search_description_right_after_the_title(run_root: Path):
    html = report.render_html(report.render_markdown(report.collect_report_data(run_root)))
    title_end = html.index("</title>") + len("</title>")
    assert html[title_end:].startswith('<meta name="claude:search" content="')
    description = html[title_end:].split('content="', 1)[1].split('"', 1)[0]
    assert 0 < len(description) < 600
