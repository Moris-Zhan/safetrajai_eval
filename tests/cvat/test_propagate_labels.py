"""Suggestions copied from reviewed frames of the same sequence (cvat/scripts/review/propagate_labels.py)."""

import importlib.util

import numpy as np

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location("propagate_labels", PROJECT_ROOT / "cvat" / "scripts" / "review" / "propagate_labels.py")
prop = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prop)
review = prop.review

SCENE = np.random.default_rng(0).integers(0, 255, (120, 160), dtype=np.uint8)
OTHER = np.random.default_rng(1).integers(0, 255, (120, 160), dtype=np.uint8)


def frame(key, frame_idx, shapes=(), final=None, image=SCENE):
    shapes = [{"id": f"{key}-{n}", "label": label, "xyxy": list(xyxy), "low_conf": False} for n, (label, xyxy) in enumerate(shapes)]
    final = None if final is None else [{"label": label, "xyxy": list(xyxy), "source": None if source is None else f"{key}-{source}"}
                                        for label, xyxy, source in final]
    return {"key": key, "seq": "s", "frame_idx": frame_idx, "shapes": shapes, "defaults": review.default_verdicts(shapes),
            "final": final, "image": image}


def load(item):
    return item["image"]


def test_a_drawn_box_is_added_where_the_target_has_no_model_box_and_looks_the_same():
    source = frame("a", 10, final=[("scooter", (100, 60, 130, 110), None)])
    target = frame("b", 12, shapes=[("car", (10, 10, 40, 40))])
    result = prop.suggest(target, [source], load, 0.9)
    assert result["added"] == [{"label": "scooter", "xyxy": [100, 60, 130, 110]}]
    assert result["origin"] == {"add:0": "a"}


def test_no_add_when_the_place_looks_different_or_a_model_box_is_there():
    source = frame("a", 10, final=[("scooter", (100, 60, 130, 110), None)])
    assert prop.suggest(frame("b", 12, image=OTHER), [source], load, 0.9)["added"] == []
    covered = frame("c", 12, shapes=[("scooter", (102, 62, 131, 112))])
    assert prop.suggest(covered, [source], load, 0.9)["added"] == []


def test_drawn_ignore_boxes_are_added_only_when_asked():
    source = frame("a", 10, final=[("ignore", (100, 60, 130, 110), None)])
    target = frame("b", 12)
    assert prop.suggest(target, [source], load, 0.9)["added"] == []
    assert prop.suggest(target, [source], load, 0.9, include_ignore_adds=True)["added"][0]["label"] == "ignore"


def test_a_relabel_is_copied_from_the_nearest_source_unless_the_next_one_disagrees():
    box = (20, 20, 60, 50)
    near = frame("near", 11, shapes=[("car", box)], final=[("small_truck", box, 0)])
    far = frame("far", 30, shapes=[("car", box)], final=[("car", box, 0)])
    target = frame("t", 10, shapes=[("car", box)])
    assert prop.suggest(target, [near], load, 0.9)["boxes"] == {"0": "small_truck"}
    assert prop.suggest(target, [near, far], load, 0.9)["boxes"] == {}
    assert prop.suggest(target, [near], load, 0.9, rules=("add",))["boxes"] == {}


def test_a_box_dragged_elsewhere_counts_as_deleted_at_its_old_place():
    box = (20, 20, 60, 50)
    source = frame("a", 11, shapes=[("car", box)], final=[("scooter", (100, 60, 130, 110), 0)])
    target = frame("t", 10, shapes=[("car", box)])
    result = prop.suggest(target, [source], load, 0.9)
    assert result["boxes"] == {"0": "delete"}
    assert result["added"] == [{"label": "scooter", "xyxy": [100, 60, 130, 110]}]


def test_nearest_only_keeps_the_closest_reviewed_frame():
    sources = [frame("a", 40, final=[]), frame("b", 9, final=[]), frame("c", 14, final=[])]
    assert [s["key"] for s in prop.nearest_sources(frame("t", 10), sources, 1)] == ["b"]


def test_place_history_counts_the_verdicts_given_at_the_same_place():
    box = (20, 20, 60, 50)
    sources = [frame("a", 1, shapes=[("car", box)], final=[("car", box, 0)]),
               frame("b", 2, shapes=[("car", box)], final=[("small_truck", box, 0)]),
               frame("c", 3, shapes=[("car", box)], final=[("car", box, 0)]),
               frame("d", 4, shapes=[("car", box)], final=[("car", box, 0)], image=OTHER)]
    assert prop.place_history(frame("t", 5, shapes=[("car", box)]), sources, load, 0.9) == {"0": {"car": 2, "small_truck": 1}}


def test_assisted_counts_split_untouched_and_changed_suggestions():
    answer = {"added": [{"label": "scooter", "xyxy": [1, 1, 5, 5], "auto": "auto", "orig": {"label": "scooter", "xyxy": [1, 1, 5, 5]}},
                        {"label": "car", "xyxy": [9, 9, 20, 20], "auto": "auto", "orig": {"label": "scooter", "xyxy": [9, 9, 20, 20]}},
                        {"label": "bus", "xyxy": [30, 30, 50, 50]}],
              "manual_applied": 3, "auto_suggested": 4}
    assert review.assisted_counts(answer) == {"auto_added_kept": 1, "auto_added_changed": 1, "auto_added_rejected": 2,
                                              "manual_applied": 3}


def test_round_frames_read_a_done_answer_against_the_snapshot_it_was_given_on():
    old = {"frames": [{"frame": 0, "image": "a.jpg", "shapes": [{"id": 1, "label": "car", "xyxy": [0, 0, 10, 10]},
                                                                {"id": 2, "label": "car", "xyxy": [20, 20, 30, 30]}]}]}
    new = {"frames": [{"frame": 0, "image": "a.jpg", "shapes": [{"id": 7, "label": "bus", "xyxy": [20, 20, 30, 30]}]}]}
    answer = {"snapshot": "old.json", "done": True, "boxes": {"0": "delete", "1": "bus"}, "corrections": {}, "added": []}
    meta = {"a.jpg": {"seq": "s", "frame_idx": "5"}}
    [item] = prop.round_frames("r", {"f0": answer}, new, meta, load_snapshot={"old.json": old}.__getitem__)
    assert [s["id"] for s in item["shapes"]] == [1, 2]
    assert [(b["label"], b["source"]) for b in item["final"]] == [("bus", 2)]
