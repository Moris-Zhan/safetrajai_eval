"""Prefill clean-up applied before model output is loaded into a CVAT task.

The base model runs NMS per class, so one object can come back as two boxes with different labels
(car/scooter, truck/small_truck). Each such pair costs a reviewer a manual fix, so the prefill keeps
only the more confident box and flags it `overlap` for review; the dropped box is returned so the
prefill file can record it.

Label pairs in `keep_both_pairs` are never merged: a scooter and a person on the same spot may be a rider (labeled
scooter only) or a pedestrian beside a scooter, so both boxes stay, both flagged `overlap`, and the reviewer decides.
"""
from __future__ import annotations

from typing import Mapping, Sequence

DEFAULT_OVERLAP_IOU = 0.7
DEFAULT_KEEP_BOTH_PAIRS = frozenset({frozenset({"scooter", "person"})})


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter_w = min(a[2], b[2]) - max(a[0], b[0])
    inter_h = min(a[3], b[3]) - max(a[1], b[1])
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def suppress_cross_class_overlaps(
    boxes: Sequence[Mapping],
    iou_thresh: float = DEFAULT_OVERLAP_IOU,
    keep_both_pairs: frozenset[frozenset[str]] = DEFAULT_KEEP_BOTH_PAIRS,
) -> tuple[list[dict], list[dict]]:
    """Greedy cross-class NMS over prefill boxes ({label, conf, xyxy, ...}).

    Boxes are visited by descending conf; a box whose IoU with an already kept box of another label is
    >= iou_thresh is removed. Same-label pairs are never touched; a pair whose labels form an entry of
    keep_both_pairs keeps both boxes (it still does not shield either box from other labels). Returns
    (kept, removed): kept boxes in input order, each with `overlap` (True when it suppressed another box or
    sits in a kept keep_both pair); removed boxes in input order with `suppressed_by` ({label, conf, xyxy} of
    the survivor) and `iou`. Inputs are not modified.
    """
    order = sorted(range(len(boxes)), key=lambda i: -boxes[i]["conf"])
    survivors: list[int] = []
    suppressed_by: dict[int, tuple[int, float]] = {}
    kept_pairs: set[int] = set()
    for i in order:
        overlapping = [
            (j, iou) for j in survivors if boxes[j]["label"] != boxes[i]["label"]
            for iou in [box_iou(boxes[i]["xyxy"], boxes[j]["xyxy"])] if iou >= iou_thresh
        ]
        is_exempt = [frozenset({boxes[i]["label"], boxes[j]["label"]}) in keep_both_pairs for j, _ in overlapping]
        match = next((pair for pair, exempt in zip(overlapping, is_exempt) if not exempt), None)
        if match is None:
            survivors.append(i)
            partners = [j for (j, _), exempt in zip(overlapping, is_exempt) if exempt]
            kept_pairs.update(partners + [i] if partners else [])
        else:
            suppressed_by[i] = match
    flagged = {j for j, _ in suppressed_by.values()} | kept_pairs
    kept = [{**boxes[i], "overlap": i in flagged} for i in range(len(boxes)) if i not in suppressed_by]
    removed = [
        {**boxes[i], "suppressed_by": {key: boxes[j][key] for key in ("label", "conf", "xyxy")}, "iou": round(iou, 4)}
        for i, (j, iou) in sorted(suppressed_by.items())
    ]
    return kept, removed
