"""
Per-frame detection cache shared across conda environments.

A cache directory holds one ``<sequence>.npz`` per sequence plus ``manifest.json``.
``export_det_cache`` writes it once (never overwriting); ``CachedDetector`` replays it with the
same ``detect()`` interface as ``Detector`` so trackers and grid search need no changes.

Cached rows keep every detection above ``conf_floor``; the per-class confidence thresholds of the
scenario config are applied at read time, so one cache serves configs with different thresholds.
"""

import json
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ultralytics.engine.results import Boxes

from safetrajai.tracking.config import get_conf_thresh_for_class

MANIFEST_NAME = "manifest.json"
PARTIAL_SUFFIX = ".partial"


class DetCacheError(RuntimeError):
    """Raised when a detection cache cannot be written, or does not match the requested run."""


def _utc_iso(timestamp: float | None = None) -> str:
    moment = datetime.now(timezone.utc) if timestamp is None else datetime.fromtimestamp(timestamp, timezone.utc)
    return moment.isoformat()


def _write_sequence(
    path: Path,
    frames: Iterable[np.ndarray],
    detect_frame: Callable[[np.ndarray], np.ndarray],
) -> dict[str, int]:
    """Run ``detect_frame`` on every frame; store rows of (frame, x1, y1, x2, y2, conf) and the class ids."""
    box_rows: list[np.ndarray] = []
    class_rows: list[np.ndarray] = []
    height = width = frame_count = 0
    for frame_index, frame in enumerate(frames):
        if frame_index == 0:
            height, width = frame.shape[:2]
        detections = np.asarray(detect_frame(frame), dtype=np.float32).reshape(-1, 6)
        frame_column = np.full(len(detections), frame_index, dtype=np.float32)
        box_rows.append(np.column_stack([frame_column, detections[:, :5]]))
        class_rows.append(detections[:, 5].astype(np.int32))
        frame_count = frame_index + 1
    if frame_count == 0:
        raise DetCacheError(f"sequence has no frames: {path.stem}")

    boxes = np.concatenate(box_rows).astype(np.float32)
    classes = np.concatenate(class_rows)
    np.savez(path, boxes=boxes, cls=classes)
    return {"frames": frame_count, "detections": len(boxes), "height": int(height), "width": int(width)}


def export_det_cache(
    *,
    output_root: Path,
    detector_id: str,
    weights_path: Path,
    frames_by_sequence: Mapping[str, Iterable[np.ndarray]],
    detect_frame: Callable[[np.ndarray], np.ndarray],
    imgsz: int,
    iou: float,
    conf_floor: float,
    conda_env: str,
    ultralytics_version: str,
) -> Path:
    """Write ``<output_root>/<detector_id>/`` through a ``.partial`` directory renamed on success."""
    final_dir = output_root / detector_id
    partial_dir = output_root / f"{detector_id}{PARTIAL_SUFFIX}"
    for existing in (final_dir, partial_dir):
        if existing.exists():
            raise DetCacheError(f"detection cache path already exists, refusing to overwrite: {existing}")

    partial_dir.mkdir(parents=True)
    sequences = {
        name: _write_sequence(partial_dir / f"{name}.npz", frames, detect_frame)
        for name, frames in frames_by_sequence.items()
    }
    weights_stat = weights_path.stat()
    manifest = {
        "schema_version": 1,
        "detector_id": detector_id,
        "weights": {
            "path": str(weights_path),
            "size_bytes": weights_stat.st_size,
            "mtime_utc": _utc_iso(weights_stat.st_mtime),
        },
        "imgsz": imgsz,
        "iou": iou,
        "conf_floor": conf_floor,
        "ultralytics_version": ultralytics_version,
        "conda_env": conda_env,
        "created_utc": _utc_iso(),
        "sequences": sequences,
    }
    (partial_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    partial_dir.rename(final_dir)
    return final_dir


def load_manifest(cache_dir: Path) -> dict:
    if cache_dir.name.endswith(PARTIAL_SUFFIX):
        raise DetCacheError(f"unfinished detection cache (partial directory): {cache_dir}")
    manifest_path = cache_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise DetCacheError(f"detection cache has no {MANIFEST_NAME}: {cache_dir}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _rows_by_frame(boxes: np.ndarray, classes: np.ndarray, frame_count: int) -> list[np.ndarray]:
    """Split stored rows into one (k, 6) float32 array per frame: x1, y1, x2, y2, conf, cls."""
    starts = np.searchsorted(boxes[:, 0], np.arange(frame_count + 1), side="left")
    detections = np.column_stack([boxes[:, 1:6], classes.astype(np.float32)]).astype(np.float32)
    return [detections[starts[index]:starts[index + 1]] for index in range(frame_count)]


class CachedDetector:
    """Replays a detection cache with the ``Detector.detect`` interface (one call advances one frame)."""

    def __init__(
        self,
        cache_dir: Path,
        conf_thresh_for_class: Callable[[int], float] = get_conf_thresh_for_class,
    ):
        self.cache_dir = Path(cache_dir)
        self.manifest = load_manifest(self.cache_dir)
        self._conf_thresh_for_class = conf_thresh_for_class
        self._sequence: str | None = None
        self._frames: list[np.ndarray] = []
        self._orig_shape: tuple[int, int] = (0, 0)
        self._next_frame = 0

    def begin_sequence(self, seq_name: str, total_frames: int) -> None:
        info = self.manifest["sequences"].get(seq_name)
        if info is None:
            raise DetCacheError(
                f"sequence {seq_name!r} is not in cache {self.cache_dir} (cached: {sorted(self.manifest['sequences'])})"
            )
        if info["frames"] != total_frames:
            raise DetCacheError(
                f"sequence {seq_name!r}: cache has {info['frames']} frames, the video has {total_frames} frames"
            )
        with np.load(self.cache_dir / f"{seq_name}.npz") as data:
            self._frames = _rows_by_frame(data["boxes"], data["cls"], info["frames"])
        self._orig_shape = (info["height"], info["width"])
        self._sequence = seq_name
        self._next_frame = 0

    def detect(self, frame: np.ndarray, iou: float, imgsz: int) -> Boxes:
        if self._sequence is None:
            raise DetCacheError("call begin_sequence() before detect()")
        for field, requested in (("imgsz", imgsz), ("iou", iou)):
            if requested != self.manifest[field]:
                raise DetCacheError(
                    f"{field} mismatch: cache was made with {self.manifest[field]}, the run asks for {requested}"
                )
        if self._next_frame >= len(self._frames):
            raise DetCacheError(
                f"sequence {self._sequence!r}: no cached detections for frame index {self._next_frame} "
                f"(cache has {len(self._frames)} frames)"
            )

        rows = self._frames[self._next_frame]
        self._next_frame += 1
        keep = np.fromiter(
            (float(row[4]) >= self._conf_thresh_for_class(int(row[5])) for row in rows),
            dtype=bool,
            count=len(rows),
        )
        return Boxes(rows[keep], orig_shape=self._orig_shape)
