"""models.det_source: choosing live or cached detections, and telling the detector which sequence starts."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

import safetrajai.detection.factory as factory
import safetrajai.grid_search.core as grid_core
import safetrajai.pipeline.sequence_tracker as sequence_tracker
from safetrajai.detection.det_cache import CachedDetector, export_det_cache
from safetrajai.detection.detector import Detector
from safetrajai.detection.factory import create_detector
from safetrajai.evaluation.config_loader import AppConfig

FRAME_SHAPE = (48, 64, 3)
FRAME_COUNT = 3


def build_cache(root: Path) -> Path:
    weights = root / "fake.pt"
    weights.write_bytes(b"w")
    frames = [np.zeros(FRAME_SHAPE, dtype=np.uint8) for _ in range(FRAME_COUNT)]
    return export_det_cache(
        output_root=root / "cache",
        detector_id="fake_det",
        weights_path=weights,
        frames_by_sequence={"seq_x": frames},
        detect_frame=lambda frame: np.zeros((0, 6), dtype=np.float32),
        imgsz=640,
        iou=0.5,
        conf_floor=0.01,
        conda_env="track_eval",
        ultralytics_version="8.3.141",
    )


def write_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (FRAME_SHAPE[1], FRAME_SHAPE[0]))
    for _ in range(FRAME_COUNT):
        writer.write(np.zeros(FRAME_SHAPE, dtype=np.uint8))
    writer.release()


class EmptyBoxes:
    def __len__(self) -> int:
        return 0


class QuietDetector:
    """Detects nothing and remembers which sequences it was told about."""

    def __init__(self) -> None:
        self.started: list[tuple[str, int]] = []

    def begin_sequence(self, seq_name: str, total_frames: int) -> None:
        self.started.append((seq_name, total_frames))

    def detect(self, frame: np.ndarray, iou: float, imgsz: int) -> EmptyBoxes:
        return EmptyBoxes()


@pytest.mark.parametrize("det_source", [None, {"type": "live"}])
def test_live_sources_build_the_live_detector(det_source: dict | None) -> None:
    built: list[str] = []
    detector = create_detector("weights.pt", det_source, live_factory=lambda path: built.append(path) or "live")

    assert detector == "live"
    assert built == ["weights.pt"]


def test_cache_source_builds_a_cached_detector_from_an_absolute_path(tmp_path: Path) -> None:
    cache_dir = build_cache(tmp_path)

    detector = create_detector("unused.pt", {"type": "cache", "path": str(cache_dir)})

    assert isinstance(detector, CachedDetector)
    assert detector.cache_dir == cache_dir


def test_cache_source_resolves_a_relative_path_against_the_project_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache_dir = build_cache(tmp_path)
    monkeypatch.setattr(factory, "PROJECT_ROOT", tmp_path)

    detector = create_detector("unused.pt", {"type": "cache", "path": "cache/fake_det"})

    assert detector.cache_dir == cache_dir


@pytest.mark.parametrize(
    "det_source",
    [{"type": "magic"}, {"type": "cache"}, {"path": "x"}, "cache", ["cache"]],
)
def test_invalid_sources_fail_with_a_clear_error(det_source: Any) -> None:
    with pytest.raises(ValueError, match="det_source"):
        create_detector("weights.pt", det_source, live_factory=lambda path: "live")


def test_live_detector_accepts_begin_sequence_without_doing_anything() -> None:
    assert Detector.begin_sequence(object(), "seq", 10) is None


def test_app_config_reads_det_source_and_defaults_to_none() -> None:
    source = {"type": "cache", "path": "runs/tracking/det_cache/yolo11x_base"}

    assert AppConfig({"models": {"det_source": source}}).det_source == source
    assert AppConfig({}).det_source is None


def test_sequence_tracker_passes_det_source_to_the_detector_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, Any]] = []
    monkeypatch.setattr(
        sequence_tracker, "create_detector", lambda path, source: seen.append((path, source)) or QuietDetector()
    )
    monkeypatch.setattr(sequence_tracker, "create_tracker", lambda **kwargs: object())

    source = {"type": "cache", "path": "somewhere"}
    sequence_tracker.VideoSequenceTracker("weights.pt", det_source=source)

    assert seen == [("weights.pt", source)]


def test_sequence_tracker_starts_the_sequence_before_detecting(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    detector = QuietDetector()
    monkeypatch.setattr(sequence_tracker, "create_detector", lambda path, source: detector)
    monkeypatch.setattr(sequence_tracker, "create_tracker", lambda **kwargs: SimpleNamespace(update=lambda *a: None))
    video = tmp_path / "seq_x.mp4"
    write_video(video)

    tracker = sequence_tracker.VideoSequenceTracker("weights.pt", save_txt=False)
    tracker.run(str(video), tmp_path / "out")

    assert detector.started == [("seq_x", FRAME_COUNT)]


def test_grid_search_tracking_starts_the_sequence_before_detecting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    detector = QuietDetector()
    monkeypatch.setattr(grid_core, "create_tracker", lambda **kwargs: SimpleNamespace(update=lambda *a: None))
    video = tmp_path / "seq_x.mp4"
    write_video(video)
    labels, images = tmp_path / "labels", tmp_path / "images"
    labels.mkdir()
    images.mkdir()

    grid_core._run_tracking_for_video(
        detector=detector, video_path=str(video), labels_path=labels, images_path=images,
        tracker_type="bytetrack", conf=0.15, iou=0.5, imgsz=640, frame_rate=10,
        gmc_method="ecc", verbose=False,
    )

    assert detector.started == [("seq_x", FRAME_COUNT)]


def test_score_params_builds_its_detector_from_the_det_source(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[tuple[str, Any]] = []

    def fake_factory(path: str, source: Any, live_factory: Any = None) -> object:
        seen.append((path, source))
        raise RuntimeError("stop after the detector is built")

    monkeypatch.setattr(grid_core, "create_detector", fake_factory)
    source = {"type": "cache", "path": "somewhere"}
    cfg = SimpleNamespace(tracker_name="YOLO11x", benchmark_name="MOT", split_name="val")

    score = grid_core.score_params(
        params={}, target_class="scooter", video_paths=[str(tmp_path / "a.mp4")],
        model_path="weights.pt", cfg=cfg, det_source=source, output_root=tmp_path / "trial",
    )

    assert score == float("-inf")
    assert seen == [("weights.pt", source)]
