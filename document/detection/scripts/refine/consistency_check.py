#!/usr/bin/env python3
"""Consistency check of auto-label boxes (openspec change iterative-label-refinement, D3).

Every box the label-producing model predicts on a frame (confidence >= 0.1) gets a status:
  low      confidence 0.1 .. 0.3 (stays painted gray, nothing else is checked)
  stable   confidence >= 0.3, found with the same class and confidence >= 0.3 in every test-time-augmentation variant
           (IoU >= 0.6) and matched in the neighbouring frames
  suspect  anything else, with reasons: tta_partial (missing in some variant), tta_class (another class at the same
           place), temporal_class (a neighbouring frame, IoU >= 0.5, has another class), temporal_isolated (no
           neighbouring frame has the box), temporal_unchecked (no neighbouring frame could be decoded)

Variants: 640 (the label model's own boxes), 640 flipped horizontally, 512, 800 (not Ultralytics' augment=True).
Neighbours: +-2 frames of the same video, predicted at 640 with the same weights.

Usage (conda env track_eval; reads original video frames, prints the number of frames to decode first):
    python document/detection/scripts/refine/consistency_check.py --weights models/detection/yolo11x_base.pt --export ft_r1 \\
        --sequence C000043_20250514071352 --out runs/detection/finetune/refine/check/C000043_20250514071352.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Mapping, Optional, Sequence

from safetrajai.detection_layout import DETECTION_ROOT, HUMAN_LABELS_ROOT
from safetrajai.paths import PROJECT_ROOT
EXPORTS = DETECTION_ROOT
VIDEOS = PROJECT_ROOT / "dataset" / "raw" / "videos"

MIN_CONF = 0.1
STABLE_CONF = 0.3
TTA_IOU = 0.6
TEMPORAL_IOU = 0.5
NEIGHBOUR_OFFSETS = (-2, -1, 1, 2)
VARIANTS = (("flip", 640, True), ("s512", 512, False), ("s800", 800, False))

Box = Mapping  # {"xyxy": [x1, y1, x2, y2], "cls": int, "conf": float}


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _variant_view(target: Box, boxes: Sequence[Box]) -> Optional[dict]:
    """The box of one variant at the target's place (IoU >= TTA_IOU): the same class when there is one."""
    near = [b for b in boxes if iou(target["xyxy"], b["xyxy"]) >= TTA_IOU]
    same = [b for b in near if b["cls"] == target["cls"]]
    pool = same or near
    if not pool:
        return None
    best = max(pool, key=lambda b: b["conf"])
    return {"cls": best["cls"], "conf": best["conf"]}


def _tta_reasons(target: Box, variants: Sequence[Sequence[Box]]) -> tuple[list[str], list[Optional[dict]]]:
    views = [_variant_view(target, boxes) for boxes in variants]
    confident = [v for v in views if v is not None and v["conf"] >= STABLE_CONF]
    reasons = []
    if any(v is None or v["conf"] < STABLE_CONF for v in views):
        reasons.append("tta_partial")
    if any(v["cls"] != target["cls"] for v in confident):
        reasons.append("tta_class")
    return reasons, views


def _temporal_reasons(target: Box, neighbors: Optional[Sequence[Sequence[Box]]]) -> list[str]:
    if not neighbors:
        return ["temporal_unchecked"]
    matched = [[b for b in frame if b["conf"] >= MIN_CONF and iou(target["xyxy"], b["xyxy"]) >= TEMPORAL_IOU]
               for frame in neighbors]
    reasons = []
    if any(b["cls"] != target["cls"] and b["conf"] >= STABLE_CONF for frame in matched for b in frame):
        reasons.append("temporal_class")
    if not any(matched):
        reasons.append("temporal_isolated")
    return reasons


def classify(target: Box, tta: Sequence[Sequence[Box]], neighbors: Optional[Sequence[Sequence[Box]]]) -> dict:
    """Status and reasons of one box of the label model. `tta` holds the boxes of every other variant of the same
    frame, `neighbors` the boxes of each neighbouring frame (None or empty when none could be decoded)."""
    if target["conf"] < STABLE_CONF:
        return {"status": "low", "reasons": [], "tta": []}
    tta_reasons, views = _tta_reasons(target, tta)
    reasons = tta_reasons + _temporal_reasons(target, neighbors)
    return {"status": "suspect" if reasons else "stable", "reasons": reasons, "tta": views}


def summarize(records: Sequence[Mapping]) -> dict:
    boxes = [b for record in records for b in record["boxes"]]
    return {"frames": len(records), "boxes": len(boxes), "status": dict(Counter(b["status"] for b in boxes)),
            "reasons": dict(Counter(reason for b in boxes for reason in b["reasons"]))}


# --- inference side -------------------------------------------------------------------------------------------------

def predict(model, image, imgsz: int, flip: bool = False) -> list[dict]:
    """Boxes (confidence >= MIN_CONF) of one image, in the coordinates of the unflipped image."""
    import numpy as np

    source = np.ascontiguousarray(image[:, ::-1]) if flip else image
    result = model.predict(source, imgsz=imgsz, conf=MIN_CONF, verbose=False)[0]
    width = image.shape[1]
    boxes = []
    for (x1, y1, x2, y2), cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        xyxy = [width - x2, y1, width - x1, y2] if flip else [x1, y1, x2, y2]
        boxes.append({"xyxy": xyxy, "cls": int(cls), "conf": float(conf)})
    return boxes


def check_frame(model, image, neighbor_images: Sequence) -> dict:
    """Per-box classification of one frame given its decoded neighbouring frames."""
    base = predict(model, image, 640)
    tta = [predict(model, image, size, flip) for _, size, flip in VARIANTS]
    neighbors = [predict(model, other, 640) for other in neighbor_images]
    return {"boxes": [{**target, **classify(target, tta, neighbors)} for target in base]}


def video_for(stem: str) -> Path:
    tag = stem.removeprefix("m_").rpartition("_")[0]  # mined person frames carry an `m_` prefix
    camera, _, stamp = tag.partition("_")
    found = sorted((VIDEOS / camera).glob(f"{camera}*_{stamp}.mp4"))
    if len(found) != 1:
        raise SystemExit(f"cannot find the video of {stem}: {found}")
    return found[0]


def read_frames(video: Path, indices: Sequence[int]) -> dict:
    import cv2

    capture = cv2.VideoCapture(str(video))
    frames = {}
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = capture.read()
        if ok:
            frames[index] = image
    capture.release()
    return frames


def auto_frames(export: Path, sequence_tag: Optional[str]) -> list[str]:
    """Train frames of an export that are not human-labelled (the ones with auto labels), optionally of one sequence."""
    human = set(json.loads((export / "export_record.json").read_text(encoding="utf-8"))["replaced_stems"])
    stems = sorted(p.stem for p in (export / "images" / "train").glob("*.jpg") if p.stem not in human)
    return [s for s in stems if sequence_tag is None or s.removeprefix("m_").rpartition("_")[0] == sequence_tag]


def human_train_stems(human_labels: Path, sequence_tag: Optional[str]) -> list[str]:
    """Train-role frames of a human-label set (the calibration frames), optionally of one sequence."""
    frames = json.loads((human_labels / "labels.json").read_text(encoding="utf-8"))["frames"]
    roles = json.loads((human_labels / "split.json").read_text(encoding="utf-8"))["roles"]
    stems = sorted(Path(frames[key]["image"]).stem.replace("_f", "_", 1) for key, role in roles.items() if role == "train")
    return [s for s in stems if sequence_tag is None or s.rpartition("_")[0] == sequence_tag]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True, help="label-producing model")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--export", help="check the auto-label frames of this export")
    source.add_argument("--labels", help="check the train-role frames of this human-label set (calibration)")
    parser.add_argument("--sequence", help="only this sequence tag, e.g. C000043_20250514071352")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.labels:
        stems = human_train_stems(HUMAN_LABELS_ROOT / args.labels,
                                  args.sequence)
    else:
        stems = auto_frames(EXPORTS / args.export, args.sequence)
    if not stems:
        raise SystemExit("no auto-label frames selected")
    print(f"{len(stems)} frames to check; up to {len(stems) * (1 + len(NEIGHBOUR_OFFSETS))} video frames to decode "
          f"(+-2 neighbours), {len(stems) * (1 + len(VARIANTS) + len(NEIGHBOUR_OFFSETS))} inferences", flush=True)

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with args.out.open("w", encoding="utf-8") as handle:
        for stem in stems:
            index = int(stem.rpartition("_")[2])
            wanted = [index] + [index + offset for offset in NEIGHBOUR_OFFSETS if index + offset >= 0]
            frames = read_frames(video_for(stem), wanted)
            if index not in frames:
                raise SystemExit(f"cannot decode frame {index} of {stem}")
            record = {"stem": stem, **check_frame(model, frames[index], [frames[i] for i in wanted[1:] if i in frames])}
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(summarize(records), ensure_ascii=False))


if __name__ == "__main__":
    main()
