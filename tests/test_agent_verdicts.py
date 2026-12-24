import importlib.util
import json

import numpy as np

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "agent_verdicts", PROJECT_ROOT / "document" / "detection" / "scripts" / "refine" / "agent_verdicts.py")
agent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agent)

TAG = "yolo11x_base"


def _box(x: float, status: str = "suspect", cls: int = 1, conf: float = 0.6) -> dict:
    return {"xyxy": [x, 10.0, x + 40.0, 50.0], "cls": cls, "conf": conf, "status": status,
            "reasons": ["tta_partial"] if status == "suspect" else []}


def _record(stem: str, xs: list[float], status: str = "suspect") -> dict:
    return {"stem": stem, "boxes": [_box(x, status) for x in xs]}


def test_box_key_is_stable_and_depends_on_model_frame_and_position():
    key = agent.box_key(TAG, "C000011_20250512065725_000050", [10.2, 10.4, 50.1, 50.0])
    assert key == agent.box_key(TAG, "C000011_20250512065725_000050", [10.2, 10.4, 50.1, 50.0])
    assert key != agent.box_key("other", "C000011_20250512065725_000050", [10.2, 10.4, 50.1, 50.0])
    assert key != agent.box_key(TAG, "C000011_20250512065725_000051", [10.2, 10.4, 50.1, 50.0])
    assert key != agent.box_key(TAG, "C000011_20250512065725_000050", [90.0, 10.4, 50.1, 50.0])


def test_select_takes_only_suspects_and_blocks_evaluation_cameras_and_validation_frames():
    records = [_record("C000011_20250512065725_000001", [0, 100]),
               _record("C000025_20250512065725_000001", [0]),          # evaluation camera
               _record("m_C000012_20250512065725_000001", [0]),        # evaluation camera, mined prefix
               _record("C000043_20250514071352_000010", [0]),          # validation frame
               _record("C000043_20250514071352_000020", [0], status="stable")]
    chosen, report = agent.select_boxes(records, TAG, blocked_stems={"C000043_20250514071352_000010"},
                                        cached_keys=set(), limit=None)
    assert [item["stem"] for item in chosen] == ["C000011_20250512065725_000001"] * 2
    assert report["blocked"] == 3 and report["suspect"] == 5 and report["selected"] == 2


def test_select_skips_cached_and_truncates_to_the_budget():
    records = [_record("C000011_20250512065725_000001", [0, 100, 200, 300])]
    cached = {agent.box_key(TAG, "C000011_20250512065725_000001", [0.0, 10.0, 40.0, 50.0])}
    chosen, report = agent.select_boxes(records, TAG, blocked_stems=set(), cached_keys=cached, limit=2)
    assert [item["xyxy"][0] for item in chosen] == [100.0, 200.0]
    assert report["cached"] == 1 and report["over_budget"] == 1 and report["selected"] == 2


def test_chunks_hold_twelve_cells():
    assert [len(c) for c in agent.chunk(list(range(25)), agent.CELLS)] == [12, 12, 1]


def test_cell_has_a_red_target_box():
    image = np.full((400, 600, 3), 90, dtype=np.uint8)
    cell = agent.render_cell(image, [200.0, 150.0, 220.0, 170.0], number=1)
    assert cell.shape == (agent.CELL_PX, agent.CELL_PX, 3)
    reds = (cell[..., 2] > 200) & (cell[..., 1] < 60) & (cell[..., 0] < 60)
    assert reds.sum() > 20


def test_cell_short_side_is_enlarged_to_the_minimum():
    window = agent.crop_window([200.0, 150.0, 220.0, 170.0], (400, 600), 0.5)
    assert window == (190, 140, 230, 180)
    assert agent.scale_for(40, 40) >= 96 / 40


def test_montage_is_a_four_by_three_grid():
    cells = [np.zeros((agent.CELL_PX, agent.CELL_PX, 3), np.uint8) for _ in range(5)]
    sheet = agent.build_montage(cells)
    assert sheet.shape == (3 * agent.CELL_PX, 4 * agent.CELL_PX, 3)


def test_prepare_writes_batch_files_with_cell_fields(tmp_path):
    chosen = [{"key": f"k{i}", "stem": "C000011_20250512065725_000001", "xyxy": [10.0 * i, 10.0, 10.0 * i + 30, 50.0],
               "cls": 1, "conf": 0.5, "reasons": ["tta_partial"]} for i in range(14)]
    image = np.full((200, 300, 3), 100, dtype=np.uint8)
    written = agent.write_batches(tmp_path, chosen, lambda stem: image)
    assert [p.name for p in written] == ["batch_0.json", "batch_1.json"]
    first = json.loads((tmp_path / "batch_0.json").read_text(encoding="utf-8"))
    assert first["image"] == "batch_0.png" and (tmp_path / "batch_0.png").exists()
    assert [c["cell"] for c in first["cells"]] == list(range(1, 13))
    assert {"key", "stem", "xyxy", "model_class", "conf", "reasons"} <= set(first["cells"][0])
    assert first["cells"][0]["model_class"] == "car"
    assert len(json.loads((tmp_path / "batch_1.json").read_text(encoding="utf-8"))["cells"]) == 2


BATCH = {"batch": 0, "cells": [{"cell": 1, "key": "k1"}, {"cell": 2, "key": "k2"}, {"cell": 3, "key": "k3"}]}


def test_collect_accepts_valid_verdicts():
    verdict = {"batch": 0, "verdicts": [{"cell": 1, "verdict": "car", "reason": "box truck"},
                                        {"cell": 2, "verdict": "ignore", "reason": "blurry"},
                                        {"cell": 3, "verdict": "delete", "reason": "group box"}]}
    records, report = agent.collect_verdicts(BATCH, verdict)
    assert [r["verdict"] for r in records] == ["car", "ignore", "delete"]
    assert report == {"valid": 3, "undecided": 0}


def test_collect_treats_missing_cells_as_undecided():
    verdict = {"batch": 0, "verdicts": [{"cell": 1, "verdict": "bus", "reason": "x"}]}
    records, report = agent.collect_verdicts(BATCH, verdict)
    by_key = {r["key"]: r for r in records}
    assert by_key["k2"]["verdict"] is None and by_key["k3"]["verdict"] is None
    assert report == {"valid": 1, "undecided": 2}


def test_collect_treats_illegal_options_and_bad_shapes_as_undecided():
    verdict = {"batch": 0, "verdicts": [{"cell": 1, "verdict": "motorbike", "reason": "x"},
                                        {"cell": 2, "verdict": "car"},                       # no reason
                                        {"cell": 9, "verdict": "car", "reason": "x"},        # unknown cell
                                        {"cell": 3, "verdict": "car", "reason": "a"},
                                        {"cell": 3, "verdict": "bus", "reason": "b"}]}       # duplicate cell
    records, report = agent.collect_verdicts(BATCH, verdict)
    assert all(r["verdict"] is None for r in records)
    assert report == {"valid": 0, "undecided": 3}


def test_collect_of_a_malformed_file_leaves_everything_undecided():
    records, report = agent.collect_verdicts(BATCH, ["not", "a", "dict"])
    assert report == {"valid": 0, "undecided": 3}


def test_cache_roundtrip_and_only_decided_keys_count_as_cached(tmp_path):
    cache = tmp_path / "agent_cache.jsonl"
    agent.append_cache(cache, [{"key": "a", "verdict": "car", "reason": "r", "batch": 0},
                               {"key": "b", "verdict": None, "reason": "", "batch": 0}])
    assert agent.cached_keys(cache) == {"a"}
    assert agent.cached_keys(tmp_path / "missing.jsonl") == set()


def test_human_answer_is_the_matched_class_ignore_or_delete():
    humans = [{"label": "car", "xyxy": [0.0, 0.0, 100.0, 100.0]}, {"label": "ignore", "xyxy": [200.0, 0.0, 300.0, 100.0]}]
    assert agent.human_answer([5.0, 5.0, 100.0, 100.0], humans) == "car"
    assert agent.human_answer([205.0, 0.0, 300.0, 100.0], humans) == "ignore"
    assert agent.human_answer([500.0, 0.0, 600.0, 100.0], humans) == "delete"
    assert agent.human_answer([0.0, 0.0, 30.0, 30.0], humans) == "delete"   # IoU below 0.5


def test_human_answer_takes_the_best_overlap():
    humans = [{"label": "car", "xyxy": [0.0, 0.0, 100.0, 100.0]}, {"label": "bus", "xyxy": [40.0, 0.0, 140.0, 100.0]}]
    assert agent.human_answer([38.0, 0.0, 140.0, 100.0], humans) == "bus"


def test_seeded_shuffle_is_reproducible_and_a_longer_limit_extends_the_shorter_sample():
    records = [_record("C000011_20250512065725_000001", [10.0 * i for i in range(40)])]
    first, _ = agent.select_boxes(records, TAG, set(), set(), 10, seed=7)
    again, _ = agent.select_boxes(records, TAG, set(), set(), 10, seed=7)
    other, _ = agent.select_boxes(records, TAG, set(), set(), 10, seed=8)
    assert [c["key"] for c in first] == [c["key"] for c in again] != [c["key"] for c in other]
    judged = {c["key"] for c in first}
    more, _ = agent.select_boxes(records, TAG, set(), judged, 10, seed=7)
    longer, _ = agent.select_boxes(records, TAG, set(), set(), 20, seed=7)
    assert [c["key"] for c in first + more] == [c["key"] for c in longer]


def _verdict(key: str, verdict) -> dict:
    return {"key": key, "verdict": verdict, "reason": "r", "batch": 0}


def test_calibration_agreement_per_judgment_type():
    model = {f"k{i}": "car" for i in range(10)}
    human = {"k0": "bus", "k1": "bus", "k2": "car", "k3": "delete", "k4": "delete", "k5": "car", "k6": "ignore",
             "k7": "car", "k8": "truck", "k9": "car"}
    records = [_verdict("k0", "bus"), _verdict("k1", "bus"), _verdict("k2", "bus"),       # change: 2 of 3 agree
               _verdict("k3", "delete"), _verdict("k4", "delete"), _verdict("k5", "delete"),  # delete: 2 of 3
               _verdict("k6", "ignore"),                                                   # ignore: 1 of 1
               _verdict("k7", "car"), _verdict("k8", None), _verdict("kX", "delete")]      # keep, undecided, unknown key
    result = agent.calibrate(records, model, human, min_rate=0.8, min_samples=2)
    assert result["change"] == {"samples": 3, "agree": 2, "rate": 0.667, "adopted": False, "note": "below threshold"}
    assert result["delete"]["samples"] == 3 and result["delete"]["adopted"] is False
    assert result["ignore"] == {"samples": 1, "agree": 1, "rate": 1.0, "adopted": False, "note": "too few samples"}
    assert result["keep"] == {"samples": 1, "agree": 1}
    assert result["undecided"] == 1 and result["unknown_keys"] == 1


def test_calibration_adopts_a_type_at_threshold_with_enough_samples():
    model = {f"k{i}": "car" for i in range(5)}
    human = {f"k{i}": "delete" for i in range(5)}
    human["k4"] = "car"
    records = [_verdict(f"k{i}", "delete") for i in range(5)]
    result = agent.calibrate(records, model, human, min_rate=0.8, min_samples=5)
    assert result["delete"] == {"samples": 5, "agree": 4, "rate": 0.8, "adopted": True, "note": ""}


ALL_ADOPTED = {"keep", "change", "ignore", "delete"}


def _verdicts(record: dict, answers: list[str | None]) -> dict:
    suspects = [box for box in record["boxes"] if box["status"] == "suspect"]
    return {agent.box_key(TAG, record["stem"], box["xyxy"]): answer for box, answer in zip(suspects, answers)
            if answer is not None}


def test_adopted_kinds_follow_the_calibration_thresholds():
    calibration = {"keep": {"samples": 194, "agree": 178},
                   "change": {"samples": 36, "agree": 23, "rate": 0.639, "adopted": False},
                   "ignore": {"samples": 41, "agree": 3, "rate": 0.073, "adopted": False},
                   "delete": {"samples": 40, "agree": 36, "rate": 0.9, "adopted": True}}
    assert agent.adopted_kinds(calibration) == {"keep", "delete"}
    assert agent.adopted_kinds({**calibration, "keep": {"samples": 20, "agree": 20}}) == {"delete"}


def test_stable_boxes_become_labels_and_low_boxes_gray():
    record = {"stem": "s", "boxes": [_box(0.0, "stable"), _box(100.0, "low", conf=0.2)]}
    labels, gray, counts = agent.treat_frame(record, TAG, {}, set(), budget_exhausted=False)
    assert labels == [(1, 0.0, 10.0, 40.0, 50.0)] and gray == [(1, 100.0, 10.0, 140.0, 50.0)]
    assert counts[("car", "stable")] == 1 and counts[("car", "low")] == 1


def test_adopted_class_change_becomes_the_label():
    record = _record("s", [0.0])
    labels, gray, counts = agent.treat_frame(record, TAG, _verdicts(record, ["scooter"]), ALL_ADOPTED, False)
    assert labels == [(2, 0.0, 10.0, 40.0, 50.0)] and gray == [] and counts[("car", "adopted")] == 1


def test_adopted_keep_keeps_the_model_class_and_adopted_delete_removes_the_box():
    record = _record("s", [0.0, 100.0])
    labels, gray, counts = agent.treat_frame(record, TAG, _verdicts(record, ["car", "delete"]), ALL_ADOPTED, False)
    assert [label[0] for label in labels] == [1] and gray == [] and counts[("car", "adopted")] == 2


def test_adopted_ignore_is_painted_gray():
    record = _record("s", [0.0])
    labels, gray, counts = agent.treat_frame(record, TAG, _verdicts(record, ["ignore"]), ALL_ADOPTED, False)
    assert labels == [] and len(gray) == 1 and counts[("car", "adopted")] == 1


def test_judgments_of_an_unadopted_kind_are_painted_gray():
    record = _record("s", [0.0, 100.0, 200.0])
    verdicts = _verdicts(record, ["scooter", "delete", "car"])
    labels, gray, counts = agent.treat_frame(record, TAG, verdicts, set(), False)
    assert labels == [] and len(gray) == 3 and counts[("car", "not_adopted")] == 3


def test_a_suspect_without_a_verdict_is_undecided_or_over_budget():
    record = _record("s", [0.0])
    _, gray, counts = agent.treat_frame(record, TAG, {}, ALL_ADOPTED, budget_exhausted=False)
    assert len(gray) == 1 and counts[("car", "undecided")] == 1
    _, gray, counts = agent.treat_frame(record, TAG, {}, ALL_ADOPTED, budget_exhausted=True)
    assert len(gray) == 1 and counts[("car", "over_budget")] == 1 and ("car", "undecided") not in counts


def test_the_default_route_without_calibration_paints_every_suspect_gray():
    record = _record("s", [0.0, 100.0])
    labels, gray, _ = agent.treat_frame(record, TAG, _verdicts(record, ["car", "scooter"]), set(), False)
    assert labels == [] and len(gray) == 2


def test_gray_ratio_is_the_gray_share_of_all_boxes_of_a_frame():
    assert agent.gray_ratio([(1, 0, 0, 1, 1)] * 3, [(1, 0, 0, 1, 1)]) == 0.25
    assert agent.gray_ratio([], []) == 0.0
    assert agent.gray_ratio([], [(1, 0, 0, 1, 1)]) == 1.0
