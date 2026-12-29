"""run_eval_pipeline must not load detector weights unless detection evaluation is requested.

Matrix runs replay cached detections in the track_eval environment; weights of a detector that needs another
environment (yolov13x) cannot be unpickled there, and tracking evaluation never uses the model.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from safetrajai.evaluation import pipeline


def make_cfg(*, run_det_eval: bool) -> SimpleNamespace:
    return SimpleNamespace(
        det_model_path="models/detection/does_not_exist.pt",
        base_dir=".",
        benchmark_name="C000025",
        split_name="all",
        tracker_name="t",
        run_det_eval=run_det_eval,
        run_track_eval=True,
        classes_to_run=["car"],
        trackeval_output_dir="unused",
    )


def fail_when_loaded(path: str):
    raise AssertionError(f"detector weights were loaded: {path}")


def test_tracking_only_evaluation_does_not_load_the_detector_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "YOLO", fail_when_loaded)
    monkeypatch.setattr(pipeline, "discover_sequences", lambda base_dir, cfg: [])

    pipeline.run_eval_pipeline(make_cfg(run_det_eval=False))


def test_detection_evaluation_still_loads_the_detector_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[str] = []
    monkeypatch.setattr(pipeline, "YOLO", lambda path: loaded.append(path) or SimpleNamespace(names={0: "car"}))
    monkeypatch.setattr(pipeline, "discover_sequences", lambda base_dir, cfg: [])

    pipeline.run_eval_pipeline(make_cfg(run_det_eval=True))

    assert loaded == ["models/detection/does_not_exist.pt"]
