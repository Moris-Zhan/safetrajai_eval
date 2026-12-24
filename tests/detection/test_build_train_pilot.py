"""Frame selection and check_class flag of the train-label correction pilot."""

import importlib.util
from collections import Counter

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "build_train_pilot", PROJECT_ROOT / "document" / "detection" / "scripts" / "data" / "build_train_pilot.py")
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)


def frame(camera: str, index: int, score: float) -> dict:
    return {"camera": camera, "key": f"{camera}_{index}", "score": score}


def make_pool() -> list[dict]:
    big = [frame("A", i, float(i)) for i in range(100)]
    small = [frame("B", i, 0.0) for i in range(12)]
    return big + small


def test_active_and_random_are_disjoint_and_sized():
    active, random_part = pilot.select_frames(make_pool(), n_active=20, n_random=20, min_per_camera=10, seed=0)
    keys_active = {f["key"] for f in active}
    keys_random = {f["key"] for f in random_part}
    assert len(active) == 20 and len(random_part) == 20
    assert not keys_active & keys_random


def test_every_camera_reaches_the_minimum_across_both_parts():
    active, random_part = pilot.select_frames(make_pool(), n_active=20, n_random=20, min_per_camera=10, seed=0)
    per_camera = Counter(f["camera"] for f in active + random_part)
    assert per_camera["B"] >= 10


def test_active_part_prefers_high_scores_beyond_camera_minimum():
    active, _ = pilot.select_frames(make_pool(), n_active=20, n_random=20, min_per_camera=10, seed=0)
    a_scores = sorted((f["score"] for f in active if f["camera"] == "A"), reverse=True)
    assert a_scores[0] == 99.0
    assert min(a_scores) >= 80.0


def test_selection_is_deterministic_for_a_seed():
    first = pilot.select_frames(make_pool(), n_active=20, n_random=20, min_per_camera=10, seed=3)
    second = pilot.select_frames(make_pool(), n_active=20, n_random=20, min_per_camera=10, seed=3)
    assert first == second


def test_camera_with_too_few_frames_is_an_error():
    pool = [frame("A", i, 0.0) for i in range(50)] + [frame("B", i, 0.0) for i in range(3)]
    try:
        pilot.select_frames(pool, n_active=10, n_random=10, min_per_camera=10, seed=0)
    except SystemExit as error:
        assert "B" in str(error)
    else:
        raise AssertionError("expected SystemExit")


def test_check_class_flags_large_vehicle_labels_and_large_cars():
    image_area = 1000 * 500
    assert pilot.needs_class_check({"label": "bus", "xyxy": [0, 0, 5, 5]}, image_area, 0.015)
    assert pilot.needs_class_check({"label": "small_truck", "xyxy": [0, 0, 5, 5]}, image_area, 0.015)
    assert pilot.needs_class_check({"label": "car", "xyxy": [0, 0, 100, 80]}, image_area, 0.015)
    assert not pilot.needs_class_check({"label": "car", "xyxy": [0, 0, 50, 40]}, image_area, 0.015)
    assert not pilot.needs_class_check({"label": "scooter", "xyxy": [0, 0, 300, 300]}, image_area, 0.015)


def test_frame_score_counts_uncertain_large_vehicle_and_person_boxes():
    boxes = [
        {"label": "car", "low_conf": True},
        {"label": "car", "low_conf": False},
        {"label": "bus", "low_conf": False},
        {"label": "person", "low_conf": True},
    ]
    # low_conf 2 x1, large vehicle 1 x3, person 1 x2
    assert pilot.frame_score(boxes) == 7


def make_round_pool() -> list[dict]:
    return ([frame("A", i, float(i)) for i in range(100)] + [frame("B", i, 0.0) for i in range(12)]
            + [frame("C", i, 0.0) for i in range(30)])


def test_round_takes_all_listed_cameras_floors_the_rest_and_fills_by_score():
    picked = pilot.select_active_round(make_round_pool(), n=50, per_camera_floor=5, take_all={"C"})
    per_camera = Counter(f["camera"] for f in picked)
    assert len(picked) == 50 and len({f["key"] for f in picked}) == 50
    assert per_camera["C"] == 30 and per_camera["B"] == 5 and per_camera["A"] == 15
    assert min(f["score"] for f in picked if f["camera"] == "A") == 85.0


def test_round_is_deterministic():
    assert pilot.select_active_round(make_round_pool(), 50, 5, {"C"}) == pilot.select_active_round(
        make_round_pool(), 50, 5, {"C"})


def test_round_too_small_for_take_all_and_floors_is_an_error():
    try:
        pilot.select_active_round(make_round_pool(), n=36, per_camera_floor=5, take_all={"C"})
    except SystemExit as error:
        assert "fit" in str(error)
    else:
        raise AssertionError("expected SystemExit")
