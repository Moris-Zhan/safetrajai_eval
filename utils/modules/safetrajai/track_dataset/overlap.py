"""Locate clips inside a longer raw recording from tiny frame descriptors and test whether two clips overlap."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from safetrajai.track_dataset.naming import parse_legacy_name

DESCRIPTOR_SIZE = (32, 24)
MATCH_ERROR_LIMIT = 0.005  # a clip that really comes from the raw video matched at ~0.0005; an unrelated clip at ~0.02

DescriptorReader = Callable[[Path], np.ndarray]


@dataclass(frozen=True)
class ClipLocation:
    start: int
    length: int
    mean_error: float
    monotonic: bool

    @property
    def end(self) -> int:
        return self.start + self.length


def locate_clip(rawDescriptors: np.ndarray, clipDescriptors: np.ndarray) -> ClipLocation:
    rawFlat = rawDescriptors.reshape(len(rawDescriptors), -1)
    clipFlat = clipDescriptors.reshape(len(clipDescriptors), -1)
    errors = np.abs(clipFlat[:, None, :] - rawFlat[None, :, :]).mean(axis=2)
    nearest = errors.argmin(axis=1)
    meanError = float(errors[np.arange(len(clipFlat)), nearest].mean())
    start, end = int(nearest.min()), int(nearest.max()) + 1
    return ClipLocation(start, end - start, meanError, bool(np.all(np.diff(nearest) >= 0)))


def clip_ranges_overlap(a: ClipLocation, b: ClipLocation) -> bool:
    return a.start < b.end and b.start < a.end


def read_video_descriptors(path: Path) -> np.ndarray:
    import cv2

    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(cv2.resize(gray, DESCRIPTOR_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)
    capture.release()
    return np.stack(frames) if frames else np.zeros((0, DESCRIPTOR_SIZE[1], DESCRIPTOR_SIZE[0]), dtype=np.float32)


def check_segment_overlap(
    clipPaths: Mapping[str, Path],
    rawByTimestamp: Mapping[str, Path],
    readDescriptors: DescriptorReader = read_video_descriptors,
) -> list[dict[str, object]]:
    groups: dict[str, list[str]] = {}
    for name in sorted(clipPaths):
        groups.setdefault(parse_legacy_name(name).timestamp, []).append(name)
    results: list[dict[str, object]] = []
    for timestamp, names in sorted(groups.items()):
        if len(names) < 2:
            continue
        rawPath = rawByTimestamp.get(timestamp)
        if rawPath is None:
            results.append({"timestamp": timestamp, "sequences": names, "status": "undetermined", "detail": "no raw video for this timestamp"})
            continue
        rawDescriptors = readDescriptors(rawPath)
        located = {name: locate_clip(rawDescriptors, readDescriptors(clipPaths[name])) for name in names}
        unmatched = [name for name, location in located.items() if location.mean_error > MATCH_ERROR_LIMIT or not location.monotonic]
        overlapping = [(a, b) for a, b in combinations(names, 2) if clip_ranges_overlap(located[a], located[b])]
        status = "undetermined" if unmatched else ("overlap" if overlapping else "no_overlap")
        detail = {name: {"raw_frame_start": loc.start, "raw_frame_end": loc.end, "mean_error": round(loc.mean_error, 5), "monotonic": loc.monotonic} for name, loc in located.items()}
        results.append({"timestamp": timestamp, "sequences": names, "status": status, "raw_frames": len(rawDescriptors), "located": detail, "overlapping_pairs": overlapping, "unmatched": unmatched})
    return results
