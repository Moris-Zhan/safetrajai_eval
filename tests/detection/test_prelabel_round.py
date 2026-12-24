"""Temporary pre-labeling model of a review round (document/detection/scripts/data/prelabel_round.py)."""

import importlib.util

import numpy as np

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "prelabel_round", PROJECT_ROOT / "document" / "detection" / "scripts" / "data" / "prelabel_round.py")
pre = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pre)


def item(key, seq, frame_idx):
    return {"key": key, "seq": seq, "frame_idx": frame_idx}


def test_holdout_takes_a_fifth_of_each_sequence_and_is_reproducible():
    frames = [item(f"a{i}", "A", i) for i in range(10)] + [item(f"b{i}", "B", i) for i in range(5)] + [item("c0", "C", 0)]
    held = pre.holdout_keys(frames, share=0.2, seed=0)
    assert sum(k.startswith("a") for k in held) == 2
    assert sum(k.startswith("b") for k in held) == 1
    assert "c0" not in held  # a sequence with a single frame keeps it for training
    assert held == pre.holdout_keys(frames, share=0.2, seed=0)


def shape(label, xyxy, low_conf=False):
    return {"label": label, "xyxy": list(xyxy), "low_conf": low_conf}


def final(label, xyxy):
    return {"label": label, "xyxy": list(xyxy)}


def test_edit_count_matches_prefill_after_default_verdicts_to_the_final_boxes():
    prefill = [shape("car", (0, 0, 10, 10)),                    # kept as is
               shape("car", (20, 0, 30, 10)),                   # relabeled to small_truck
               shape("scooter", (40, 0, 50, 10)),               # moved
               shape("person", (60, 0, 70, 10)),                # deleted by the person
               shape("car", (80, 0, 90, 10), low_conf=True),    # default ignore, kept as ignore
               shape("car", (0, 0, 10, 10.5), low_conf=True)]   # default delete (duplicate), absent
    finals = [final("car", (0, 0, 10, 10)), final("small_truck", (20, 0, 30, 10)), final("scooter", (41, 0, 53, 12)),
              final("ignore", (80, 0, 90, 10)), final("bus", (100, 0, 140, 30))]  # bus is added
    counts = pre.edit_count(prefill, finals)
    assert counts == {"add": 1, "delete": 1, "relabel": 1, "resize": 1, "total": 4}


def test_training_labels_skip_ignore_boxes_and_paint_them_gray():
    image = np.full((20, 40, 3), 200, dtype=np.uint8)
    boxes = [final("car", (0, 0, 10, 10)), final("ignore", (20, 5, 30, 15))]
    painted, lines = pre.training_sample(image, boxes)
    assert lines == ["1 0.125000 0.250000 0.250000 0.500000"]
    assert (painted[5:15, 20:30] == pre.GRAY).all()
    assert (painted[0:10, 0:10] == 200).all()
    assert (image == 200).all()  # the input image is not changed
