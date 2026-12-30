"""Frame selection for the pseudo-label pool: candidate frames per video and an even per-video cap."""

import importlib.util

from safetrajai.detection.pool import candidate_frames, cap_evenly, parse_frame_stem
from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "build_pseudo_pool", PROJECT_ROOT / "document" / "detection" / "scripts" / "data" / "build_pseudo_pool.py")
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


def test_skip_window_argument_is_inclusive_and_keyed_by_video() -> None:
    windows = script.parse_skip(["C000025:20251209145630:461-582"])
    window = windows[("C000025", "20251209145630")]
    assert 461 in window and 582 in window and 460 not in window and 583 not in window


def test_cap_argument_maps_camera_to_count() -> None:
    assert script.parse_caps(["C000054=2500", "C000011=10"]) == {"C000054": 2500, "C000011": 10}


def test_frame_stem_gives_camera_video_timestamp_and_frame_index() -> None:
    assert parse_frame_stem("C000054_20250623065608_000021.jpg") == ("C000054", "20250623065608", 21)
    assert parse_frame_stem("C000012_20250512065724_f000176.jpg") == ("C000012", "20250512065724", 176)
    assert parse_frame_stem("/data/images/train/m_C000256_20250512070015_000123.jpg") == (
        "C000256", "20250512070015", 123)


def test_names_without_a_frame_index_are_not_frame_stems() -> None:
    assert parse_frame_stem("README.md") is None
    assert parse_frame_stem("C000054_20250623065608.mp4") is None


def test_candidates_are_spaced_two_seconds_apart_with_a_half_step_offset() -> None:
    assert candidate_frames(frame_count=100, fps=10.0) == [10, 30, 50, 70, 90]


def test_frames_near_already_used_ones_are_dropped() -> None:
    assert candidate_frames(frame_count=100, fps=10.0, used={27}, margin=5) == [10, 50, 70, 90]
    assert candidate_frames(frame_count=100, fps=10.0, used={36}, margin=5) == [10, 30, 50, 70, 90]


def test_skip_window_is_inclusive_and_removes_frames() -> None:
    assert candidate_frames(frame_count=100, fps=10.0, skip=range(25, 56)) == [10, 70, 90]


def test_low_fps_video_keeps_a_step_of_at_least_one_frame() -> None:
    assert candidate_frames(frame_count=5, fps=0.2) == [0, 1, 2, 3, 4]


def test_cap_gives_small_videos_all_frames_and_splits_the_rest_evenly() -> None:
    frames = {"big_a": list(range(0, 1000, 10)), "big_b": list(range(0, 1000, 10)), "small": [1, 2, 3]}
    picked = cap_evenly(frames, cap=23)
    assert picked["small"] == [1, 2, 3]
    assert len(picked["big_a"]) == 10 and len(picked["big_b"]) == 10
    assert sum(len(v) for v in picked.values()) == 23


def test_cap_spreads_picks_across_the_video_and_keeps_order() -> None:
    picked = cap_evenly({"v": list(range(100))}, cap=4)["v"]
    assert picked == sorted(picked)
    assert picked[0] < 25 and picked[-1] >= 75


def test_cap_above_the_total_returns_everything() -> None:
    frames = {"a": [1, 2], "b": [5]}
    assert cap_evenly(frames, cap=100) == frames


def test_cap_is_deterministic() -> None:
    frames = {"a": list(range(50)), "b": list(range(30))}
    assert cap_evenly(frames, cap=20) == cap_evenly(frames, cap=20)
