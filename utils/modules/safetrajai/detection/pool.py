"""Frame selection for the pseudo-label pool (candidate frames per video and an even per-video cap)."""

import re
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from safetrajai.classes import CLASS_NAMES

CANDIDATE_SPACING_SEC = 2.0
_FRAME_STEM = re.compile(r"^(?:m_)?(C\d{6})_(\d{14})_f?(\d+)$")


def parse_frame_stem(name: str) -> Optional[Tuple[str, str, int]]:
    """(camera, video timestamp, frame index) of a training or evaluation image name, None for other names."""
    match = _FRAME_STEM.match(Path(name).stem)
    return (match[1], match[2], int(match[3])) if match else None


def candidate_frames(
    frame_count: int,
    fps: float,
    used: Iterable[int] = (),
    margin: int = 5,
    skip: Iterable[int] = (),
) -> List[int]:
    """Frame indices spaced about two seconds apart, offset by half a step.

    A frame within `margin` frames of an already used one, or inside `skip`, is dropped.
    """
    step = max(1, round(CANDIDATE_SPACING_SEC * fps))
    banned = {frame + shift for frame in used for shift in range(-margin, margin + 1)}
    banned.update(skip)
    return [index for index in range(step // 2, frame_count, step) if index not in banned]


def evenly_spaced(frames: Sequence, count: int) -> List:
    total = len(frames)
    return [frames[int((position + 0.5) * total / count)] for position in range(count)]


def cap_evenly(frames_by_video: Mapping[str, Sequence[int]], cap: int) -> Dict[str, List[int]]:
    """At most `cap` frames in total: small videos keep every frame, the rest is split evenly over the others."""
    if cap >= sum(len(frames) for frames in frames_by_video.values()):
        return {video: list(frames) for video, frames in frames_by_video.items()}
    picked: Dict[str, List[int]] = {}
    remaining = cap
    ordered = sorted(frames_by_video, key=lambda video: (len(frames_by_video[video]), video))
    for position, video in enumerate(ordered):
        frames = list(frames_by_video[video])
        share = remaining // (len(ordered) - position)
        picked[video] = frames if len(frames) <= share else evenly_spaced(frames, share)
        remaining -= len(picked[video])
    return {video: picked[video] for video in frames_by_video}


Detection = Tuple[int, float, float, float, float, float]  # class_id, confidence, x1, y1, x2, y2
Box = Tuple[int, float, float, float, float]  # class_id, x1, y1, x2, y2


def split_by_confidence(
    detections: Iterable[Detection], label_conf: float, ignore_conf: float
) -> Tuple[List[Box], List[Box]]:
    """Labels (conf >= label_conf) and gray ignore boxes (ignore_conf <= conf < label_conf); weaker boxes are unused."""
    if ignore_conf > label_conf:
        raise ValueError(f"ignore_conf {ignore_conf} is above label_conf {label_conf}")
    labels: List[Box] = []
    gray: List[Box] = []
    for class_id, confidence, x1, y1, x2, y2 in detections:
        if confidence >= label_conf:
            labels.append((class_id, x1, y1, x2, y2))
        elif confidence >= ignore_conf:
            gray.append((class_id, x1, y1, x2, y2))
    return labels, gray


def summarize_labels(frames: Sequence[Mapping[str, Sequence[int]]]) -> Dict[str, object]:
    """Per-class box counts and how many frames carry each class; `frames` hold class ids under labels and gray."""
    label_boxes: Dict[str, int] = {}
    gray_boxes: Dict[str, int] = {}
    frames_with_label: Dict[str, int] = {}
    for frame in frames:
        for class_id in frame["labels"]:
            label_boxes[CLASS_NAMES[class_id]] = label_boxes.get(CLASS_NAMES[class_id], 0) + 1
        for class_id in frame["gray"]:
            gray_boxes[CLASS_NAMES[class_id]] = gray_boxes.get(CLASS_NAMES[class_id], 0) + 1
        for class_id in set(frame["labels"]):
            frames_with_label[CLASS_NAMES[class_id]] = frames_with_label.get(CLASS_NAMES[class_id], 0) + 1
    return {
        "frames": len(frames),
        "frames_without_any_label": sum(1 for frame in frames if not frame["labels"]),
        "label_boxes": label_boxes,
        "gray_boxes": gray_boxes,
        "frames_with_label": frames_with_label,
    }
