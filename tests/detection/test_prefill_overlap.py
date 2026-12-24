from safetrajai.detection.prefill import suppress_cross_class_overlaps


def box(label: str, conf: float, xyxy: list[float]) -> dict:
    return {"label": label, "conf": conf, "xyxy": xyxy}


def test_cross_class_pair_keeps_higher_conf_and_flags_survivor():
    boxes = [box("scooter", 0.4, [0, 0, 10, 10]), box("car", 0.9, [0, 0, 10, 9.5])]
    kept, removed = suppress_cross_class_overlaps(boxes, iou_thresh=0.7)
    assert [b["label"] for b in kept] == ["car"]
    assert kept[0]["overlap"] is True
    assert len(removed) == 1
    assert removed[0]["label"] == "scooter"
    assert removed[0]["suppressed_by"] == {"label": "car", "conf": 0.9, "xyxy": [0, 0, 10, 9.5]}
    assert removed[0]["iou"] == 0.95


def test_below_threshold_and_same_class_pairs_are_untouched():
    boxes = [
        box("car", 0.9, [0, 0, 10, 10]),
        box("scooter", 0.8, [0, 0, 10, 6]),  # IoU 0.6 with the car
        box("car", 0.5, [0, 0, 10, 9.5]),  # same class as the first box
    ]
    kept, removed = suppress_cross_class_overlaps(boxes, iou_thresh=0.7)
    assert removed == []
    assert [b["label"] for b in kept] == ["car", "scooter", "car"]
    assert all(b["overlap"] is False for b in kept)


def test_kept_boxes_keep_input_order_and_inputs_are_not_mutated():
    boxes = [
        box("truck", 0.3, [50, 50, 60, 60]),
        box("small_truck", 0.6, [0, 0, 10, 10]),
        box("truck", 0.7, [50, 50, 60, 60]),
        box("car", 0.5, [0, 0, 10, 10]),
    ]
    snapshot = [dict(b) for b in boxes]
    kept, removed = suppress_cross_class_overlaps(boxes, iou_thresh=0.7)
    assert [(b["label"], b["conf"]) for b in kept] == [("truck", 0.3), ("small_truck", 0.6), ("truck", 0.7)]
    assert [b["overlap"] for b in kept] == [False, True, False]
    assert [(b["label"], b["suppressed_by"]["label"]) for b in removed] == [("car", "small_truck")]
    assert boxes == snapshot


def test_suppressed_box_does_not_suppress_others():
    # bus suppresses car; scooter overlaps only the car, so it survives
    boxes = [
        box("bus", 0.9, [0, 0, 10, 10]),
        box("car", 0.8, [1, 0, 11, 10]),
        box("scooter", 0.7, [2, 0, 12, 10]),
    ]
    kept, removed = suppress_cross_class_overlaps(boxes, iou_thresh=0.7)
    assert [b["label"] for b in kept] == ["bus", "scooter"]
    assert [b["label"] for b in removed] == ["car"]


def test_empty_input():
    assert suppress_cross_class_overlaps([], iou_thresh=0.7) == ([], [])


def test_scooter_person_pair_keeps_both_and_flags_both():
    # a pedestrian beside a parked scooter must not be deleted; the reviewer decides in CVAT
    boxes = [box("person", 0.6, [0, 0, 10, 10]), box("scooter", 0.8, [0, 0, 10, 9.5])]
    kept, removed = suppress_cross_class_overlaps(boxes, iou_thresh=0.7)
    assert removed == []
    assert [(b["label"], b["overlap"]) for b in kept] == [("person", True), ("scooter", True)]


def test_keep_both_pair_does_not_shield_other_overlaps():
    # the person is kept beside the scooter but still loses to a more confident car on the same spot
    boxes = [
        box("car", 0.9, [0, 0, 10, 10]),
        box("scooter", 0.8, [0, 0, 10, 6]),  # IoU 0.6 with the car, so it survives
        box("person", 0.6, [0, 0, 10, 7]),  # IoU 0.86 with the scooter (exempt), 0.7 with the car
    ]
    kept, removed = suppress_cross_class_overlaps(boxes, iou_thresh=0.7)
    assert [b["label"] for b in kept] == ["car", "scooter"]
    assert [(b["label"], b["suppressed_by"]["label"]) for b in removed] == [("person", "car")]


def test_keep_both_pairs_can_be_disabled():
    boxes = [box("person", 0.6, [0, 0, 10, 10]), box("scooter", 0.8, [0, 0, 10, 9.5])]
    kept, removed = suppress_cross_class_overlaps(boxes, iou_thresh=0.7, keep_both_pairs=frozenset())
    assert [b["label"] for b in kept] == ["scooter"]
    assert [b["label"] for b in removed] == ["person"]
