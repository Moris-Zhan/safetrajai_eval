"""conflict_analysis.bev_video.background: `plain` draws the bird's-eye outputs on a solid canvas, no satellite file needed."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from safetrajai.collision.conflict import optional_outputs
from safetrajai.collision.conflict.config import load_conflict_config
from safetrajai.collision.homography.camera_config import SatelliteParams

SATELLITE = SatelliteParams(provider="google_static", zoom=20, scale=2, size=(64, 48))   # canvas 128 x 96


def camera(satellite=SATELLITE) -> SimpleNamespace:
    return SimpleNamespace(satellite=satellite, camera_view_point=(10.0, 10.0))


def stage3_cfg(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        homography_camera_dir=tmp_path / "camera", homography_satellite_dir=tmp_path / "no_satellite",
        counting=SimpleNamespace(enabled=False), benchmark_name="CCTV", split_name="val", tracker_name="t",
    )


def conflict_cfg(background: str):
    return load_conflict_config({"enabled": True, "bev_video": {"enabled": True, "background": background},
                                 "blind_area": True})


def kinematics() -> list:
    frames = np.arange(1, 6)
    track = SimpleNamespace(class_name="car", track_id=1, frames=frames,
                            map_xy=np.stack([20.0 + 10 * frames, np.full(5, 50.0)], axis=1))
    return [SimpleNamespace(track=track, speed=np.full(5, 2.0))]


@pytest.fixture
def plain_camera(monkeypatch: pytest.MonkeyPatch):
    def use(satellite=SATELLITE):
        monkeypatch.setattr(optional_outputs, "load_camera_config_for_sequence", lambda *args: camera(satellite))
        monkeypatch.setattr(optional_outputs, "_satellite_background",
                            lambda *args: pytest.fail("plain must not read the satellite image"))
    return use


def test_plain_canvas_has_the_satellite_size_and_no_image_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plain_camera,
) -> None:
    plain_camera()
    seen = {}
    monkeypatch.setattr(optional_outputs, "write_bev_video",
                        lambda path, background, *args, **kwargs: seen.setdefault("background", background) is not None
                        and {"written": True})

    info = optional_outputs.bev_video_output(
        tmp_path, stage3_cfg(tmp_path), tmp_path / "C000999 x", kinematics(), [], conflict_cfg("plain"),
        5.0, (480, 640), np.eye(3))

    assert info == {"written": True}
    background = seen["background"]
    assert background.shape == (96, 128, 3)
    assert (background == optional_outputs.PLAIN_BACKGROUND_BGR).all()


def test_plain_writes_the_video_without_a_satellite_file(tmp_path: Path, plain_camera) -> None:
    plain_camera()

    info = optional_outputs.bev_video_output(
        tmp_path, stage3_cfg(tmp_path), tmp_path / "C000999 x", kinematics(), [], conflict_cfg("plain"),
        5.0, (480, 640), np.eye(3))

    assert info["written"] is True and info["size"] == [128, 96]
    assert (tmp_path / "bev.mp4").stat().st_size > 0


def test_plain_without_satellite_params_is_skipped(tmp_path: Path, plain_camera) -> None:
    plain_camera(satellite=None)

    info = optional_outputs.bev_video_output(
        tmp_path, stage3_cfg(tmp_path), tmp_path / "C000999 x", kinematics(), [], conflict_cfg("plain"),
        5.0, (480, 640), np.eye(3))

    assert info == {"written": False, "skipped_reason": "no_satellite_image"}


def test_satellite_default_still_skips_without_the_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(optional_outputs, "load_camera_config_for_sequence", lambda *args: camera())
    monkeypatch.setattr(optional_outputs, "_satellite_background", lambda *args: None)

    info = optional_outputs.bev_video_output(
        tmp_path, stage3_cfg(tmp_path), tmp_path / "C000999 x", kinematics(), [], conflict_cfg("satellite"),
        5.0, (480, 640), np.eye(3))

    assert info == {"written": False, "skipped_reason": "no_satellite_image"}


def test_blind_area_uses_the_same_plain_canvas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plain_camera) -> None:
    plain_camera()
    monkeypatch.setattr(optional_outputs, "load_tracks", lambda *args: [])
    roi = np.array([[0, 0], [100, 0], [100, 80], [0, 80]], dtype=np.float64)

    result = optional_outputs.blind_area_output(
        tmp_path, stage3_cfg(tmp_path), tmp_path / "C000999 x", conflict_cfg("plain"), 5.0, roi, np.eye(3), 0.1)

    assert result.summary["written"] is True
    assert result.drawn.roi.shape == (96, 128)


ROI = np.array([[0, 0], [100, 0], [100, 80], [0, 80]], dtype=np.float64)


def captured_outline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, background: str):
    seen = {}

    def fake_write(path, base, tracks, cfg, fps, events=(), counting=None, blind=None, roi_outline=None):
        seen["roi_outline"] = roi_outline
        return {"written": True}

    monkeypatch.setattr(optional_outputs, "write_bev_video", fake_write)
    optional_outputs.bev_video_output(
        tmp_path, stage3_cfg(tmp_path), tmp_path / "C000999 x", kinematics(), [], conflict_cfg(background),
        5.0, (480, 640), np.eye(3) * 2, roi=ROI)
    return seen["roi_outline"]


def test_plain_passes_the_projected_roi_outline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plain_camera) -> None:
    plain_camera()

    outline = captured_outline(tmp_path, monkeypatch, "plain")

    np.testing.assert_allclose(outline, ROI)                  # H = 2 I is projective: same points


def test_satellite_passes_no_roi_outline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(optional_outputs, "load_camera_config_for_sequence", lambda *args: camera())
    monkeypatch.setattr(optional_outputs, "_satellite_background", lambda *args: np.zeros((96, 128, 3), np.uint8))

    assert captured_outline(tmp_path, monkeypatch, "satellite") is None
