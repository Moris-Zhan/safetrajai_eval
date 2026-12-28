"""Detection cache: export format, refusal to overwrite, and CachedDetector reads (no weights loaded)."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from safetrajai.detection.det_cache import (
    CachedDetector,
    DetCacheError,
    export_det_cache,
    load_manifest,
)

FRAME_SHAPE = (48, 64, 3)
IMGSZ = 640
IOU = 0.5


def blank_frames(count: int) -> list[np.ndarray]:
    return [np.zeros(FRAME_SHAPE, dtype=np.uint8) for _ in range(count)]


def scripted_detect(frame_index: int) -> np.ndarray:
    """Rows of (x1, y1, x2, y2, conf, cls); frame 0 has no detections."""
    if frame_index == 0:
        return np.zeros((0, 6), dtype=np.float32)
    return np.array(
        [
            [1, 2, 11, 22, 0.90, 0],
            [5, 6, 15, 26, 0.20, 1],
            [8, 9, 18, 29, 0.05, 2],
        ],
        dtype=np.float32,
    )


class ScriptedDetectFrame:
    def __init__(self, fail_at: int | None = None) -> None:
        self.calls = 0
        self.fail_at = fail_at

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        index = self.calls
        self.calls += 1
        if self.fail_at is not None and index == self.fail_at:
            raise RuntimeError("detector crashed")
        return scripted_detect(0 if index == 0 else 1)


def export_two_sequences(root: Path, detector_id: str = "fake_det", weights: Path | None = None) -> Path:
    weights = weights or root / "fake.pt"
    weights.write_bytes(b"weights")
    return export_det_cache(
        output_root=root / "cache",
        detector_id=detector_id,
        weights_path=weights,
        frames_by_sequence={"seq_a": blank_frames(3), "seq_b": blank_frames(2)},
        detect_frame=ScriptedDetectFrame(),
        imgsz=IMGSZ,
        iou=IOU,
        conf_floor=0.01,
        conda_env="track_eval",
        ultralytics_version="8.3.141",
    )


def threshold_by_class(thresholds: dict[int, float]):
    return lambda cls_id: thresholds[int(cls_id)]


ALL_PASS = {0: 0.0, 1: 0.0, 2: 0.0}


def test_export_writes_one_file_per_sequence_and_a_manifest(tmp_path: Path) -> None:
    cache_dir = export_two_sequences(tmp_path)

    assert cache_dir == tmp_path / "cache" / "fake_det"
    assert sorted(path.name for path in cache_dir.iterdir()) == ["manifest.json", "seq_a.npz", "seq_b.npz"]
    with np.load(cache_dir / "seq_a.npz") as data:
        assert data["boxes"].dtype == np.float32
        assert data["boxes"].shape == (6, 6)  # frame 0 is empty, frames 1 and 2 have 3 detections each
        assert data["cls"].shape == (6,)
        assert sorted(set(data["boxes"][:, 0].astype(int))) == [1, 2]


def test_manifest_records_required_metadata(tmp_path: Path) -> None:
    weights = tmp_path / "weights.pt"
    cache_dir = export_two_sequences(tmp_path, weights=weights)

    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["detector_id"] == "fake_det"
    assert manifest["weights"]["path"] == str(weights)
    assert manifest["weights"]["size_bytes"] == len(b"weights")
    assert datetime.fromisoformat(manifest["weights"]["mtime_utc"]).utcoffset().total_seconds() == 0
    assert manifest["imgsz"] == IMGSZ
    assert manifest["iou"] == IOU
    assert manifest["conf_floor"] == 0.01
    assert manifest["ultralytics_version"] == "8.3.141"
    assert manifest["conda_env"] == "track_eval"
    assert datetime.fromisoformat(manifest["created_utc"]).utcoffset().total_seconds() == 0
    assert manifest["sequences"]["seq_a"]["frames"] == 3
    assert manifest["sequences"]["seq_b"]["frames"] == 2
    assert manifest["sequences"]["seq_a"]["height"] == FRAME_SHAPE[0]
    assert manifest["sequences"]["seq_a"]["width"] == FRAME_SHAPE[1]


def test_export_refuses_an_existing_cache_and_changes_nothing(tmp_path: Path) -> None:
    cache_dir = export_two_sequences(tmp_path)
    before = {path.name: path.stat().st_mtime_ns for path in cache_dir.iterdir()}

    with pytest.raises(DetCacheError, match=str(cache_dir)):
        export_two_sequences(tmp_path)

    assert {path.name: path.stat().st_mtime_ns for path in cache_dir.iterdir()} == before


def test_failed_export_leaves_no_finished_cache(tmp_path: Path) -> None:
    weights = tmp_path / "fake.pt"
    weights.write_bytes(b"weights")

    with pytest.raises(RuntimeError, match="detector crashed"):
        export_det_cache(
            output_root=tmp_path / "cache",
            detector_id="fake_det",
            weights_path=weights,
            frames_by_sequence={"seq_a": blank_frames(3)},
            detect_frame=ScriptedDetectFrame(fail_at=2),
            imgsz=IMGSZ,
            iou=IOU,
            conf_floor=0.01,
            conda_env="track_eval",
            ultralytics_version="8.3.141",
        )

    assert not (tmp_path / "cache" / "fake_det").exists()
    with pytest.raises(DetCacheError):
        load_manifest(tmp_path / "cache" / "fake_det.partial")


def test_export_refuses_when_a_stale_partial_directory_exists(tmp_path: Path) -> None:
    stale = tmp_path / "cache" / "fake_det.partial"
    stale.mkdir(parents=True)

    with pytest.raises(DetCacheError, match="fake_det.partial"):
        export_two_sequences(tmp_path)

    assert not (tmp_path / "cache" / "fake_det").exists()


def test_cached_detector_returns_the_stored_boxes_above_the_class_thresholds(tmp_path: Path) -> None:
    cache_dir = export_two_sequences(tmp_path)
    detector = CachedDetector(cache_dir, conf_thresh_for_class=threshold_by_class({0: 0.5, 1: 0.1, 2: 0.1}))
    detector.begin_sequence("seq_a", total_frames=3)

    first = detector.detect(blank_frames(1)[0], iou=IOU, imgsz=IMGSZ)
    second = detector.detect(blank_frames(1)[0], iou=IOU, imgsz=IMGSZ)

    assert len(first) == 0
    assert len(second) == 2  # class 2 at conf 0.05 is below its 0.1 threshold
    rows = second.cpu().numpy()
    # Not np.testing: importing the vendored TrackEval (grid_search) replaces np.bool, which breaks it.
    assert np.array_equal(rows.cls, np.array([0, 1], dtype=np.float32))
    assert np.array_equal(rows.conf, np.array([0.90, 0.20], dtype=np.float32))
    assert np.array_equal(rows.xyxy[0], np.array([1, 2, 11, 22], dtype=np.float32))
    assert np.array_equal(rows.xywh[0], np.array([6, 12, 10, 20], dtype=np.float32))


def test_cached_detector_restarts_frame_counting_for_each_sequence(tmp_path: Path) -> None:
    cache_dir = export_two_sequences(tmp_path)
    detector = CachedDetector(cache_dir, conf_thresh_for_class=threshold_by_class(ALL_PASS))

    detector.begin_sequence("seq_a", total_frames=3)
    for _ in range(3):
        detector.detect(blank_frames(1)[0], iou=IOU, imgsz=IMGSZ)
    detector.begin_sequence("seq_b", total_frames=2)

    assert len(detector.detect(blank_frames(1)[0], iou=IOU, imgsz=IMGSZ)) == 3
    assert len(detector.detect(blank_frames(1)[0], iou=IOU, imgsz=IMGSZ)) == 3


def test_cached_detector_fails_past_the_last_cached_frame(tmp_path: Path) -> None:
    cache_dir = export_two_sequences(tmp_path)
    detector = CachedDetector(cache_dir, conf_thresh_for_class=threshold_by_class(ALL_PASS))
    detector.begin_sequence("seq_b", total_frames=2)
    detector.detect(blank_frames(1)[0], iou=IOU, imgsz=IMGSZ)
    detector.detect(blank_frames(1)[0], iou=IOU, imgsz=IMGSZ)

    with pytest.raises(DetCacheError, match="seq_b"):
        detector.detect(blank_frames(1)[0], iou=IOU, imgsz=IMGSZ)


@pytest.mark.parametrize(
    ("field", "kwargs"),
    [("imgsz", {"iou": IOU, "imgsz": 1280}), ("iou", {"iou": 0.7, "imgsz": IMGSZ})],
)
def test_cached_detector_fails_when_inference_settings_differ(tmp_path: Path, field: str, kwargs: dict) -> None:
    cache_dir = export_two_sequences(tmp_path)
    detector = CachedDetector(cache_dir, conf_thresh_for_class=threshold_by_class(ALL_PASS))
    detector.begin_sequence("seq_a", total_frames=3)

    with pytest.raises(DetCacheError, match=field):
        detector.detect(blank_frames(1)[0], **kwargs)


def test_cached_detector_fails_for_a_sequence_missing_from_the_cache(tmp_path: Path) -> None:
    cache_dir = export_two_sequences(tmp_path)
    detector = CachedDetector(cache_dir, conf_thresh_for_class=threshold_by_class(ALL_PASS))

    with pytest.raises(DetCacheError, match="seq_missing"):
        detector.begin_sequence("seq_missing", total_frames=3)


def test_cached_detector_fails_when_the_video_frame_count_differs(tmp_path: Path) -> None:
    cache_dir = export_two_sequences(tmp_path)
    detector = CachedDetector(cache_dir, conf_thresh_for_class=threshold_by_class(ALL_PASS))

    with pytest.raises(DetCacheError, match="frames"):
        detector.begin_sequence("seq_a", total_frames=4)


def test_cached_detector_fails_before_any_sequence_is_started(tmp_path: Path) -> None:
    cache_dir = export_two_sequences(tmp_path)
    detector = CachedDetector(cache_dir, conf_thresh_for_class=threshold_by_class(ALL_PASS))

    with pytest.raises(DetCacheError, match="begin_sequence"):
        detector.detect(blank_frames(1)[0], iou=IOU, imgsz=IMGSZ)
