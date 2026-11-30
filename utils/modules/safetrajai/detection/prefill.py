"""Prefill clean-up applied before model output is loaded into a CVAT task.

The base model runs NMS per class, so one object can come back as two boxes with different labels
(car/scooter, truck/small_truck). Each such pair costs a reviewer a manual fix, so the prefill keeps
only the more confident box and flags it `overlap` for review; the dropped box is returned so the
prefill file can record it.
"""
from __future__ import annotations

from typing import Mapping, Sequence

DEFAULT_OVERLAP_IOU = 0.7


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter_w = min(a[2], b[2]) - max(a[0], b[0])
    inter_h = min(a[3], b[3]) - max(a[1], b[1])
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def suppress_cross_class_overlaps(
    boxes: Sequence[Mapping], iou_thresh: float = DEFAULT_OVERLAP_IOU,
) -> tuple[list[dict], list[dict]]:
    """Greedy cross-class NMS over prefill boxes ({label, conf, xyxy, ...}).

    Boxes are visited by descending conf; a box whose IoU with an already kept box of another label is
    >= iou_thresh is removed. Same-label pairs are never touched. Returns (kept, removed): kept boxes in
    input order, each with `overlap` (True when it suppressed another box); removed boxes in input order
    with `suppressed_by` ({label, conf, xyxy} of the survivor) and `iou`. Inputs are not modified.
    """
    order = sorted(range(len(boxes)), key=lambda i: -boxes[i]["conf"])
    survivors: list[int] = []
    suppressed_by: dict[int, tuple[int, float]] = {}
    for i in order:
        match = next(
            ((j, iou) for j in survivors if boxes[j]["label"] != boxes[i]["label"]
             for iou in [box_iou(boxes[i]["xyxy"], boxes[j]["xyxy"])] if iou >= iou_thresh),
            None,
        )
        if match is None:
            survivors.append(i)
        else:
            suppressed_by[i] = match
    flagged = {j for j, _ in suppressed_by.values()}
    kept = [{**boxes[i], "overlap": i in flagged} for i in range(len(boxes)) if i not in suppressed_by]
    removed = [
        {**boxes[i], "suppressed_by": {key: boxes[j][key] for key in ("label", "conf", "xyxy")}, "iou": round(iou, 4)}
        for i, (j, iou) in sorted(suppressed_by.items())
    ]
    return kept, removed
