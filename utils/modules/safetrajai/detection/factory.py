"""Choose where detections come from: live inference or a detection cache (``models.det_source``)."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from safetrajai.detection.det_cache import CachedDetector
from safetrajai.detection.detector import Detector
from safetrajai.paths import PROJECT_ROOT


def create_detector(
    model_path: str,
    det_source: Any,
    live_factory: Callable[[str], Any] = Detector,
) -> Any:
    """``None`` or ``{type: live}`` keeps the current behaviour; ``{type: cache, path}`` replays a cache."""
    if det_source is None:
        return live_factory(model_path)
    if not isinstance(det_source, dict):
        raise ValueError(f"det_source must be a mapping with a 'type' key, got {det_source!r}")

    source_type = det_source.get("type")
    if source_type == "live":
        return live_factory(model_path)
    if source_type == "cache":
        cache_path = det_source.get("path")
        if not cache_path:
            raise ValueError("det_source of type 'cache' needs a 'path' to the cache directory")
        resolved = Path(cache_path)
        return CachedDetector(resolved if resolved.is_absolute() else PROJECT_ROOT / resolved)
    raise ValueError(f"det_source type must be 'live' or 'cache', got {source_type!r}")
