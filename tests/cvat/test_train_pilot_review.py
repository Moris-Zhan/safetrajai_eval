"""Pure logic of the train-pilot review page: defaults, final boxes, overlap post-check, change kinds, conflicts."""

import importlib.util

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "train_pilot_review", PROJECT_ROOT / "cvat" / "scripts" / "review" / "train_pilot_review.py")
review = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(review)


def shape(shape_id: int, label: str, xyxy: list, low_conf: bool = False, conf: float = 0.8) -> dict:
    return {"id": shape_id, "label": label, "xyxy": xyxy, "low_conf": low_conf, "conf": conf}


def test_low_conf_boxes_default_to_ignore_and_others_keep_their_class():
    shapes = [shape(1, "car", [0, 0, 10, 10]), shape(2, "scooter", [50, 50, 60, 60], low_conf=True)]
    assert review.default_verdicts(shapes) == {"0": "car", "1": "ignore"}


def test_low_conf_box_duplicating_a_kept_label_defaults_to_delete():
    shapes = [shape(1, "car", [0, 0, 10, 10]), shape(2, "truck", [0, 0, 10, 11], low_conf=True)]
    assert review.default_verdicts(shapes)["1"] == "delete"


def test_frames_already_edited_in_cvat_keep_their_current_labels():
    shapes = [shape(1, "car", [0, 0, 10, 10], low_conf=True), shape(2, "truck", [0, 0, 10, 11], low_conf=True)]
    assert review.default_verdicts(shapes, auto_ignore=False) == {"0": "car", "1": "truck"}


def test_final_boxes_apply_verdicts_corrections_and_added_boxes():
    shapes = [shape(1, "car", [0, 0, 10, 10]), shape(2, "car", [20, 0, 30, 10]), shape(3, "bus", [40, 0, 50, 10])]
    answer = {"boxes": {"0": "car", "1": "delete", "2": "ignore"}, "corrections": {"0": [1, 1, 11, 11]},
              "added": [{"label": "person", "xyxy": [60, 0, 65, 10]}]}
    final = review.final_boxes(shapes, answer)
    assert [(b["label"], b["xyxy"], b["source"]) for b in final] == [
        ("car", [1, 1, 11, 11], 1), ("ignore", [40, 0, 50, 10], 3), ("person", [60, 0, 65, 10], None)]


def test_postcheck_merges_same_class_duplicates_keeping_higher_conf():
    boxes = [{"label": "car", "xyxy": [0, 0, 10, 10], "conf": 0.5, "source": 1},
             {"label": "car", "xyxy": [0, 0, 10, 10.5], "conf": 0.9, "source": 2}]
    kept, conflicts = review.postcheck(boxes)
    assert [b["source"] for b in kept] == [2] and conflicts == []


def test_postcheck_drops_ignore_covering_a_label_and_lists_cross_class_pairs():
    boxes = [{"label": "car", "xyxy": [0, 0, 10, 10], "conf": 0.9, "source": 1},
             {"label": "ignore", "xyxy": [0, 0, 10, 10], "conf": 0.2, "source": 2},
             {"label": "truck", "xyxy": [0, 0, 10, 9.8], "conf": 0.6, "source": 3},
             {"label": "scooter", "xyxy": [50, 0, 60, 10], "conf": 0.8, "source": 4},
             {"label": "person", "xyxy": [50, 0, 60, 10], "conf": 0.8, "source": 5}]
    kept, conflicts = review.postcheck(boxes)
    assert [b["source"] for b in kept] == [1, 3, 4, 5]
    assert conflicts == [(0, 1)]  # car vs truck; scooter/person keep both


def test_resolve_applies_overlap_choices():
    boxes = [{"label": "car", "xyxy": [0, 0, 10, 10]}, {"label": "truck", "xyxy": [0, 0, 10, 10]}]
    assert [b["label"] for b in review.resolve(boxes, [(0, 1)], {"0-1": "b"})] == ["truck"]
    assert len(review.resolve(boxes, [(0, 1)], {"0-1": "both"})) == 2


def test_change_kinds_against_the_prefill():
    shapes = [shape(1, "car", [0, 0, 10, 10]), shape(2, "car", [20, 0, 30, 10]), shape(3, "bus", [40, 0, 50, 10]),
              shape(4, "car", [60, 0, 70, 10]), shape(5, "car", [80, 0, 90, 10])]
    final = [{"label": "car", "xyxy": [0, 0, 10, 10], "source": 1},
             {"label": "truck", "xyxy": [20, 0, 30, 10], "source": 2},
             {"label": "ignore", "xyxy": [40, 0, 50, 10], "source": 3},
             {"label": "car", "xyxy": [61, 0, 71, 10], "source": 4},
             {"label": "person", "xyxy": [100, 0, 105, 10], "source": None},
             {"label": "ignore", "xyxy": [110, 0, 115, 10], "source": None}]
    assert review.change_kinds(shapes, final) == {
        "kept": 1, "relabel": 1, "to_ignore": 1, "moved": 1, "deleted": 1, "added": 1, "added_ignore": 1}


def test_same_shapes_ignores_order_and_float_noise():
    a = [{"label": "car", "xyxy": [0, 0, 10, 10]}, {"label": "bus", "xyxy": [5, 5, 9, 9]}]
    b = [{"label": "bus", "xyxy": [5.01, 5, 9, 9]}, {"label": "car", "xyxy": [0, 0, 10, 10]}]
    assert review.same_shapes(a, b)
    assert not review.same_shapes(a, b[:1])
    assert not review.same_shapes(a, [{"label": "truck", "xyxy": [5, 5, 9, 9]}, b[1]])


def test_same_shapes_tolerates_snapshot_rounding_across_a_boundary():
    # The snapshot keeps 2 decimals: 294.6547 came back as 294.65, which rounds to a different 0.1 px (frame 1).
    written = [{"label": "car", "xyxy": [294.6547082910547, 151.85152416025448, 335.0448706291045, 188.81879138491058]}]
    stored = [{"label": "car", "xyxy": [294.65, 151.85, 335.04, 188.82]}]
    assert review.same_shapes(written, stored)
    assert not review.same_shapes(written, [{"label": "car", "xyxy": [295.65, 151.85, 335.04, 188.82]}])


def test_frame_seconds_caps_idle_time():
    assert review.frame_seconds(100.0, 160.0) == 60.0
    assert review.frame_seconds(100.0, 100.0 + 3600) == review.IDLE_CAP_S
    assert review.frame_seconds(None, 160.0) is None


def frame(number: int, shapes: list, part: str = "active", edited: bool = False) -> dict:
    return {"frame": number, "image": f"im{number}.jpg", "part": part, "edited": edited, "shapes": shapes}


def test_plan_sync_takes_done_frames_and_holds_unresolved_overlaps():
    frames = [frame(0, [shape(1, "car", [0, 0, 10, 10]), shape(2, "truck", [0, 0, 10, 9.9])]),
              frame(1, [shape(3, "car", [0, 0, 10, 10])]),
              frame(2, [shape(4, "bus", [0, 0, 10, 10])])]
    answers = {"f0": {"snapshot": "s1", "boxes": {}, "done": True, "opened": 0.0, "done_at": 30.0},
               "f1": {"snapshot": "s1", "boxes": {"0": "ignore"}, "done": True, "opened": 0.0, "done_at": 20.0},
               "f2": {"snapshot": "s1", "boxes": {}, "done": False}}
    plan = review.plan_sync(frames, answers, {}, "s1", synced=set())
    assert [f["frame"] for f in plan["final"]] == [1]
    assert list(plan["pending_overlaps"]) == ["f0"] and plan["pending_overlaps"]["f0"][0]["key"] == "0-1"
    chosen = review.plan_sync(frames, answers, {"f0": {"0-1": "a"}}, "s1", synced=set())
    assert [f["frame"] for f in chosen["final"]] == [0, 1]
    assert [b["label"] for b in chosen["final"][0]["boxes"]] == ["car"]


def test_plan_sync_skips_synced_frames_and_reports_stale_answers():
    frames = [frame(0, [shape(1, "car", [0, 0, 10, 10])]), frame(1, [shape(9, "car", [5, 5, 10, 10])])]
    answers = {"f0": {"snapshot": "s1", "boxes": {}, "done": True, "done_at": 1.0},
               "f1": {"snapshot": "s0", "boxes": {}, "done": True, "done_at": 1.0}}
    plan = review.plan_sync(frames, answers, {}, "s1", synced={0}, unchanged_since={"s0": set()})
    assert plan["final"] == [] and plan["stale"] == ["f1"]
    plan = review.plan_sync(frames, answers, {}, "s1", synced=set(), unchanged_since={"s0": {1}})
    assert [f["frame"] for f in plan["final"]] == [0, 1]


def test_part_stats_rates_and_times():
    final = [{"part": "active", "shapes": 4, "changes": {"kept": 2, "to_ignore": 1, "relabel": 1, "added": 1}, "seconds": 60.0},
             {"part": "active", "shapes": 6, "changes": {"kept": 6}, "seconds": 120.0}]
    stats = review.part_stats(final)["active"]
    assert stats["frames"] == 2 and stats["shapes"] == 10
    assert stats["correction_rate"] == 0.2 and stats["correction_rate_without_ignore"] == 0.1
    assert stats["median_seconds_per_frame"] == 90.0


def test_part_stats_sums_assisted_work_and_tolerates_older_finals():
    final = [{"part": "active", "shapes": 4, "changes": {"kept": 4}, "seconds": 60.0,
              "assisted": {"auto_added_kept": 2, "auto_added_changed": 1, "manual_applied": 0}},
             {"part": "active", "shapes": 3, "changes": {"kept": 3}, "seconds": 30.0}]
    assert review.part_stats(final)["active"]["assisted"] == {"auto_added_kept": 2, "auto_added_changed": 1, "manual_applied": 0}


def test_replace_prefill_swaps_boxes_and_part_of_listed_frames_only():
    original = {"weights": "base.pt", "frames": [
        {"image": "a.jpg", "part": "active", "boxes": [{"label": "car"}], "removed_overlaps": []},
        {"image": "b.jpg", "part": "active", "boxes": [{"label": "bus"}], "removed_overlaps": []}]}
    new = [{"frame": 1, "image": "b.jpg", "boxes": [{"label": "truck"}], "removed_overlaps": [{"label": "car"}]}]
    merged = review.replace_prefill(original, new, "r2_prelabel_v1", "runs/detection/finetune/r2_prelabel_v1/weights/last.pt")
    assert merged["frames"][0] == original["frames"][0]
    assert merged["frames"][1] == {"image": "b.jpg", "part": "active_prelabel", "boxes": [{"label": "truck"}],
                                   "removed_overlaps": [{"label": "car"}], "prefill_source": "r2_prelabel_v1"}
    assert merged["prelabel"] == [{"name": "r2_prelabel_v1", "weights": "runs/detection/finetune/r2_prelabel_v1/weights/last.pt",
                                   "frames": [1]}]
    assert original["frames"][1]["part"] == "active"  # the input is not changed
    try:
        review.replace_prefill(original, [{**new[0], "image": "c.jpg"}], "x", "w")
    except ValueError:
        pass
    else:
        raise AssertionError("an image mismatch must be refused")
