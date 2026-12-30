"""Per-frame drawing of the bird's-eye video (spec F3): satellite base map, class-coloured trails and ids, speed.

Pure functions on numpy images; positions are satellite-image pixels and are scaled once by `scale`
(see `bev_scale`). The caller owns the video writing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import cv2
import numpy as np

from safetrajai.classes import CLASS_NAMES
from safetrajai.collision.counting.crossing import Crossing
from safetrajai.pipeline.video_io import VideoWriterWithFfmpeg

from .config import BevVideoConfig
from .kinematics import Kinematics

CLASS_ORDER: Tuple[str, ...] = tuple(CLASS_NAMES[i] for i in sorted(CLASS_NAMES))
# BGR, one fixed colour per class of the class contract.
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "person": (0, 140, 255), "car": (0, 200, 0), "scooter": (255, 0, 255),
    "small_truck": (255, 200, 0), "bus": (0, 0, 255), "truck": (255, 0, 0),
}
_WHITE = (255, 255, 255)
_EVENT_LINK_BGR = (0, 0, 255)
_COUNTING_LINE_BGR = (0, 255, 255)
_PANEL_BGR = (30, 30, 30)
ROI_OUTLINE_BGR = (200, 200, 200)
_SHADOW_KEEP = 0.5            # share of the base map that stays visible inside a blind-area shadow
_VIEWPOINT_BGR = _WHITE


@dataclass(frozen=True)
class BevTrack:
    class_name: str
    track_id: int
    frames: np.ndarray      # (N,) int, ascending
    map_xy: np.ndarray      # (N, 2) satellite-image pixels, unscaled
    speed_kmh: np.ndarray   # (N,) NaN where unknown


@dataclass(frozen=True)
class BevEvent:
    """A conflict event: tracks i and j (indices into the drawn tracks) are linked from start to end frame."""
    start_frame: int
    end_frame: int
    i: int
    j: int


@dataclass(frozen=True)
class BevCountingLine:
    name: str
    p1: Tuple[float, float]   # satellite-image pixels, unscaled
    p2: Tuple[float, float]
    forward_label: str
    backward_label: str


@dataclass(frozen=True)
class BevCounting:
    lines: Tuple[BevCountingLine, ...]
    crossings: Tuple[Crossing, ...]


@dataclass(frozen=True)
class BevBlindArea:
    viewpoint: Tuple[float, float]                  # satellite-image pixels, unscaled
    roi: np.ndarray                                 # (H, W) bool at the resolution of the frames drawn; shadows show only inside
    shadows: Mapping[int, Tuple[np.ndarray, ...]]   # frame -> shadow quads (4, 2), unscaled


def cumulative_counts(counting: BevCounting, frame: int) -> Dict[Tuple[str, str], int]:
    """Crossings up to and including `frame`, all classes, for every line and both directions."""
    counts = {(line.name, direction): 0 for line in counting.lines for direction in ("forward", "backward")}
    for crossing in counting.crossings:
        if crossing.frame <= frame:
            counts[(crossing.line, crossing.direction)] += 1
    return counts


def bev_scale(size_wh: Tuple[int, int], max_side_px: int) -> float:
    """Factor that fits the longest side into max_side_px; never enlarges."""
    return min(1.0, max_side_px / max(size_wh))


def _font_scale(image: np.ndarray) -> float:
    return max(0.3, min(image.shape[:2]) / 1800.0)


def place_label(
    origin: Tuple[int, int], size: Tuple[int, int], placed: Sequence[Tuple[int, int, int, int]],
    image_wh: Tuple[int, int],
) -> Tuple[int, int]:
    """Text origin (bottom-left) near `origin` whose box does not overlap any box in `placed`.

    Tries the default position first, then moves up and down in whole text heights; when nothing nearby is
    free (or fits in the image) the default position is kept.
    """
    x, y = origin
    width, height = size
    x = max(0, min(x, image_wh[0] - width))
    step = height + 2
    for k in range(0, 7):
        for dy in ((0,) if k == 0 else (k * step, -k * step)):
            top, bottom = y + dy - height, y + dy
            if top < 0 or bottom > image_wh[1]:
                continue
            if all(x + width <= p[0] or p[2] <= x or bottom <= p[1] or p[3] <= top for p in placed):
                return x, y + dy
    return origin


def _draw_legend(image: np.ndarray) -> None:
    font = _font_scale(image)
    row = int(30 * font) + 3
    text_width = max(cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, font, 1)[0][0] for name in CLASS_ORDER)
    cv2.rectangle(image, (0, 0), (12 + row + text_width, 8 + row * len(CLASS_ORDER)), _PANEL_BGR, -1)
    for index, class_name in enumerate(CLASS_ORDER):
        top = 4 + index * row
        cv2.rectangle(image, (4, top), (4 + row - 3, top + row - 3), CLASS_COLORS_BGR[class_name], -1)
        cv2.putText(image, class_name, (8 + row, top + row - 4), cv2.FONT_HERSHEY_SIMPLEX, font, _WHITE, 1, cv2.LINE_AA)


def _draw_blind_area(out: np.ndarray, scale: float, frame: int, blind: BevBlindArea) -> None:
    shadows = blind.shadows.get(frame, ())
    if shadows:
        mask = np.zeros(out.shape[:2], dtype=np.uint8)
        for quad in shadows:
            cv2.fillPoly(mask, [np.rint(quad * scale).astype(np.int32)], 1)
        covered = (mask & blind.roi.astype(np.uint8)).astype(bool)
        out[covered] = (out[covered] * _SHADOW_KEEP).astype(np.uint8)
    centre = tuple(int(v) for v in np.rint(np.array(blind.viewpoint) * scale))
    radius = max(3, int(round(14 * _font_scale(out))))
    cv2.circle(out, centre, radius, _VIEWPOINT_BGR, -1)
    cv2.circle(out, centre, radius, _PANEL_BGR, 1)


def _draw_counting(out: np.ndarray, scale: float, frame: int, counting: BevCounting) -> None:
    font = _font_scale(out)
    for line in counting.lines:
        p1 = tuple(int(v) for v in np.rint(np.array(line.p1) * scale))
        p2 = tuple(int(v) for v in np.rint(np.array(line.p2) * scale))
        cv2.line(out, p1, p2, _COUNTING_LINE_BGR, 2)
    counts = cumulative_counts(counting, frame)
    rows = [f"{l.name}  {l.forward_label} {counts[(l.name, 'forward')]} / {l.backward_label} {counts[(l.name, 'backward')]}"
            for l in counting.lines]
    sizes = [cv2.getTextSize(r, cv2.FONT_HERSHEY_SIMPLEX, font, 1)[0] for r in rows]
    row_h = int(30 * font) + 6
    width = max(w for w, _ in sizes) + 8
    left = out.shape[1] - width - 4
    cv2.rectangle(out, (left, 4), (left + width, 4 + row_h * len(rows) + 2), _PANEL_BGR, -1)
    for index, row in enumerate(rows):
        cv2.putText(out, row, (left + 4, 4 + row_h * (index + 1) - 3), cv2.FONT_HERSHEY_SIMPLEX, font, _WHITE, 1, cv2.LINE_AA)


def draw_bev_frame(
    image: np.ndarray, scale: float, frame: int, tracks: Sequence[BevTrack], tail_frames: int,
    *, events: Sequence[BevEvent] = (), counting: "BevCounting | None" = None, blind: "BevBlindArea | None" = None,
    roi_outline: "np.ndarray | None" = None,
) -> np.ndarray:
    """A copy of `image` with the tracks present at `frame` (trail of the last `tail_frames` frames, id, speed)."""
    out = image.copy()
    font = _font_scale(out)
    radius = max(2, int(round(10 * font)))
    if blind is not None:
        _draw_blind_area(out, scale, frame, blind)
    if roi_outline is not None:
        cv2.polylines(out, [np.rint(roi_outline * scale).astype(np.int32).reshape(-1, 1, 2)], True, ROI_OUTLINE_BGR, 1)
    if counting is not None:
        _draw_counting(out, scale, frame, counting)
    for event in events:
        if not event.start_frame <= frame <= event.end_frame:
            continue
        ends = []
        for track in (tracks[event.i], tracks[event.j]):
            at = np.flatnonzero(track.frames == frame)
            if len(at):
                ends.append(tuple(int(v) for v in np.rint(track.map_xy[at[0]] * scale)))
        if len(ends) == 2:
            cv2.line(out, ends[0], ends[1], _EVENT_LINK_BGR, 1)
    placed: list = []
    for track in tracks:
        current = np.flatnonzero(track.frames == frame)
        if not len(current):
            continue
        color = CLASS_COLORS_BGR[track.class_name]
        in_tail = (track.frames >= frame - tail_frames) & (track.frames <= frame)
        trail = np.rint(track.map_xy[in_tail] * scale).astype(np.int32)
        cv2.polylines(out, [trail.reshape(-1, 1, 2)], False, color, 1)
        x, y = (int(v) for v in np.rint(track.map_xy[current[0]] * scale))
        cv2.circle(out, (x, y), radius, color, -1)
        speed = track.speed_kmh[current[0]]
        label = f"{track.track_id}" if np.isnan(speed) else f"{track.track_id} {speed:.0f}km/h"
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, 1)
        box_h = text_h + baseline
        label_x, label_y = place_label((x + radius + 3, y - radius), (text_w, box_h), placed, (out.shape[1], out.shape[0]))
        placed.append((label_x, label_y - box_h, label_x + text_w, label_y))
        cv2.putText(out, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, font, color, 1, cv2.LINE_AA)
    _draw_legend(out)
    return out


def bev_tracks(kins: Sequence[Kinematics]) -> Tuple[BevTrack, ...]:
    """Tracks with the smoothed speed of the conflict analysis in km/h (NaN where it is undefined)."""
    return tuple(
        BevTrack(k.track.class_name, k.track.track_id, k.track.frames, k.track.map_xy, k.speed * 3.6) for k in kins)


def write_bev_video(
    out_path: Path, background: np.ndarray, tracks: Sequence[BevTrack], cfg: BevVideoConfig, fps: float,
    events: Sequence[BevEvent] = (), counting: "BevCounting | None" = None, blind: "BevBlindArea | None" = None,
    roi_outline: "np.ndarray | None" = None,
) -> Dict[str, Any]:
    """Write `out_path` from the first to the last frame that has a track; returns what was written."""
    if not tracks:
        return {"written": False, "skipped_reason": "no_tracks"}
    height, width = background.shape[:2]
    scale = bev_scale((width, height), cfg.max_side_px)
    out_w, out_h = int(round(width * scale)) // 2 * 2, int(round(height * scale)) // 2 * 2   # even sizes for H.264
    base = cv2.resize(background, (out_w, out_h)) if (out_w, out_h) != (width, height) else background
    if blind is not None and blind.roi.shape != (out_h, out_w):
        blind = replace(blind, roi=cv2.resize(blind.roi.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST))
    tail_frames = max(1, int(round(cfg.tail_s * fps)))
    first = int(min(t.frames[0] for t in tracks))
    last = int(max(t.frames[-1] for t in tracks))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = VideoWriterWithFfmpeg(out_path, 5, out_w, out_h)
    for frame in range(first, last + 1):
        writer.write(draw_bev_frame(base, scale, frame, tracks, tail_frames, events=events, counting=counting, blind=blind,
                                    roi_outline=roi_outline))
    writer.close()
    info = {"written": True, "frames": last - first + 1, "size": [out_w, out_h], "scale": scale,
            "tail_frames": tail_frames, "event_links": len(events)}
    if blind is not None:
        info["blind_area"] = {"frames_with_shadow": sum(1 for f in range(first, last + 1) if blind.shadows.get(f))}
    if counting is not None:
        final = cumulative_counts(counting, last)
        info["counting"] = {"lines": [l.name for l in counting.lines],
                            "final_counts": {l.name: {d: final[(l.name, d)] for d in ("forward", "backward")}
                                             for l in counting.lines}}
    return info
