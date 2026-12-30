"""Pseudo-labelling of the selected frames: confidence split, mask and gray painting, frame reading, outputs."""

import csv
import importlib.util
import json
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest

from safetrajai.detection.pool import evenly_spaced, split_by_confidence, summarize_labels
from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "build_pseudo_pool", PROJECT_ROOT / "document" / "detection" / "scripts" / "data" / "build_pseudo_pool.py")
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

PERSON, CAR, BUS = 0, 1, 4


def test_confidence_split_keeps_boundaries_on_the_stronger_side() -> None:
    detections = [
        (CAR, 0.50, 1.0, 2.0, 3.0, 4.0),
        (CAR, 0.25, 5.0, 6.0, 7.0, 8.0),
        (PERSON, 0.24, 1.0, 1.0, 2.0, 2.0),
        (BUS, 0.99, 9.0, 9.0, 19.0, 19.0),
    ]
    labels, gray = split_by_confidence(detections, label_conf=0.5, ignore_conf=0.25)
    assert labels == [(CAR, 1.0, 2.0, 3.0, 4.0), (BUS, 9.0, 9.0, 19.0, 19.0)]
    assert gray == [(CAR, 5.0, 6.0, 7.0, 8.0)]


def test_confidence_split_rejects_an_ignore_threshold_above_the_label_threshold() -> None:
    with pytest.raises(ValueError):
        split_by_confidence([], label_conf=0.3, ignore_conf=0.5)


def test_evenly_spaced_is_deterministic_and_spread() -> None:
    assert evenly_spaced(list(range(100)), 4) == [12, 37, 62, 87]
    assert evenly_spaced(list(range(100)), 4) == evenly_spaced(list(range(100)), 4)


def test_summary_counts_labels_gray_and_weak_class_frames() -> None:
    frames = [
        {"labels": [PERSON, CAR, CAR], "gray": [BUS]},
        {"labels": [CAR], "gray": []},
        {"labels": [BUS, PERSON], "gray": [PERSON]},
    ]
    summary = summarize_labels(frames)
    assert summary["label_boxes"] == {"person": 2, "car": 3, "bus": 1}
    assert summary["gray_boxes"] == {"bus": 1, "person": 1}
    assert summary["frames_with_label"] == {"person": 2, "car": 2, "bus": 1}
    assert summary["frames"] == 3
    assert summary["frames_without_any_label"] == 0


def test_label_frame_drops_masked_boxes_paints_gray_and_keeps_labelled_pixels() -> None:
    image = np.full((40, 40, 3), 200, np.uint8)
    canvas = np.zeros((40, 40), np.uint8)
    canvas[0:10, 0:10] = 1
    labels = [(CAR, 20.0, 20.0, 30.0, 30.0), (PERSON, 0.0, 0.0, 8.0, 8.0)]
    gray = [(BUS, 31.0, 31.0, 39.0, 39.0)]
    painted, kept, dropped = script.label_frame(image, canvas, labels, gray, mask_drop_ratio=0.5)
    assert kept == [(CAR, 20.0, 20.0, 30.0, 30.0)]
    assert dropped == {PERSON: 1}
    assert (painted[0:10, 0:10] == 114).all()
    assert (painted[31:39, 31:39] == 114).all()
    assert (painted[20:30, 20:30] == 200).all()


def test_label_frame_without_a_mask_changes_nothing_but_the_gray_boxes() -> None:
    image = np.full((40, 40, 3), 200, np.uint8)
    painted, kept, dropped = script.label_frame(image, None, [(CAR, 5.0, 5.0, 15.0, 15.0)], [], mask_drop_ratio=0.5)
    assert (painted == image).all() and len(kept) == 1 and dropped == {}


def _write_video(path: Path, frame_values: List[int]) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (64, 48))
    for value in frame_values:
        writer.write(np.full((48, 64, 3), value, np.uint8))
    writer.release()


def test_reading_picks_the_requested_frames_in_order(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video, [10 + 20 * index for index in range(10)])
    frames = dict(script.read_selected_frames(video, [2, 7]))
    assert sorted(frames) == [2, 7]
    assert abs(int(frames[2].mean()) - 50) <= 6
    assert abs(int(frames[7].mean()) - 150) <= 6


def test_reading_fails_loudly_when_a_frame_is_past_the_end(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    _write_video(video, [10, 30, 50])
    with pytest.raises(SystemExit):
        list(script.read_selected_frames(video, [1, 9]))


def test_duplicate_frame_names_are_refused() -> None:
    selection = {"videos": [
        {"camera": "C000054", "timestamp": "20250101000000", "file": "a.mp4", "frames": [5]},
        {"camera": "C000054", "timestamp": "20250101000000", "file": "b.mp4", "frames": [5]},
    ]}
    with pytest.raises(SystemExit):
        script.plan_items(selection, limit=None)


def test_plan_limit_spreads_over_all_selected_frames() -> None:
    selection = {"videos": [
        {"camera": "C000011", "timestamp": "20250101000000", "file": "a.mp4", "frames": list(range(0, 100, 10))},
        {"camera": "C000054", "timestamp": "20250202000000", "file": "b.mp4", "frames": list(range(0, 100, 10))},
    ]}
    items = script.plan_items(selection, limit=4)
    assert len(items) == 4
    assert {item["camera"] for item in items} == {"C000011", "C000054"}


def test_run_label_writes_images_labels_manifest_and_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    _write_video(video_dir / "C000099_20250101000000.avi", [40] * 6)
    selection = {"version": "t1", "videos": [
        {"camera": "C000099", "timestamp": "20250101000000", "file": "videos/C000099_20250101000000.avi",
         "frame_count": 6, "fps": 5.0, "frames": [1, 4]}]}
    monkeypatch.setattr(script, "PROJECT_ROOT", tmp_path)

    def fake_predict(image: np.ndarray) -> list:
        return [(CAR, 0.9, 5.0, 5.0, 25.0, 25.0), (PERSON, 0.3, 30.0, 30.0, 40.0, 40.0), (BUS, 0.1, 1.0, 1.0, 3.0, 3.0)]

    out_root = tmp_path / "out"
    record = script.run_label(selection, fake_predict, out_root, masks={}, label_conf=0.5, ignore_conf=0.25,
                              mask_drop_ratio=0.5, limit=None)
    assert sorted(path.name for path in (out_root / "images").iterdir()) == [
        "C000099_20250101000000_000001.jpg", "C000099_20250101000000_000004.jpg"]
    label_text = (out_root / "labels" / "C000099_20250101000000_000001.txt").read_text(encoding="utf-8").split("\n")
    assert [line.split()[0] for line in label_text if line] == ["1"]
    rows = list(csv.DictReader((out_root / "manifest.csv").open(encoding="utf-8")))
    assert [row["frame_idx"] for row in rows] == ["1", "4"]
    assert rows[0]["n_labels"] == "1" and rows[0]["n_gray"] == "1"
    saved = json.loads((out_root / "label_record.json").read_text(encoding="utf-8"))
    assert saved["frames"] == 2 and record["frames"] == 2
    assert saved["parameters"]["label_conf"] == 0.5 and saved["parameters"]["ignore_conf"] == 0.25
    assert saved["summary"]["label_boxes"] == {"car": 2}
