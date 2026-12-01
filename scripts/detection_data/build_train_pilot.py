#!/usr/bin/env python3
"""Sample the train-label correction pilot and build its base-model prefill (finetune-plan.md section 4.4).

Candidate frames are the pilot_v1 manifest frames of the training cameras (not the validation cameras C000012/C000056,
never the evaluation camera C000025), i.e. the non-mined train frames of the E0 export. Every candidate is run through
the base model (imgsz 640, conf >= --conf); two disjoint parts are then drawn:
  * active: frames most likely to hold label errors, scored by frame_score (low_conf boxes x1, bus/truck/small_truck
    x3, person x2). Each camera first gets min_per_camera // 2 of its best frames, the rest go by global score.
  * random: each camera is topped up to min_per_camera frames over both parts, the rest is drawn uniformly.
Keeping the parts separate (two CVAT jobs) lets the correction rate of each be measured on its own.

Prefill boxes: low_conf (conf < --low-conf, the boxes E0 painted gray), overlap (cross-class filter, as fair_val),
check_class (bus/truck/small_truck, or a car covering >= --large-car-frac of the image: midsize buses count as bus,
dataset-build-rules.md).

Output: dataset/detection/train_pilot/{images/<stem>.jpg, manifest.csv, prefill.json}
    python scripts/detection_data/build_train_pilot.py --active 75 --random 75
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter
from typing import Mapping, Sequence

from safetrajai.classes import CLASS_NAMES
from safetrajai.detection.prefill import DEFAULT_KEEP_BOTH_PAIRS, DEFAULT_OVERLAP_IOU, suppress_cross_class_overlaps
from safetrajai.paths import PROJECT_ROOT

DETECTION_ROOT = PROJECT_ROOT / "dataset" / "detection"
MANIFEST = DETECTION_ROOT / "splits" / "pilot_v1" / "manifest.csv"
OUT = DETECTION_ROOT / "train_pilot"
WEIGHTS = PROJECT_ROOT / "models" / "yolo" / "yolo11x_base.pt"
EXCLUDED_CAMERAS = ("C000012", "C000056", "C000025")
LARGE_VEHICLES = frozenset({"bus", "truck", "small_truck"})


def frame_score(boxes: Sequence[Mapping]) -> float:
    return (sum(1 for b in boxes if b["low_conf"])
            + 3 * sum(1 for b in boxes if b["label"] in LARGE_VEHICLES)
            + 2 * sum(1 for b in boxes if b["label"] == "person"))


def needs_class_check(box: Mapping, image_area: float, large_car_frac: float) -> bool:
    if box["label"] in LARGE_VEHICLES:
        return True
    x1, y1, x2, y2 = box["xyxy"]
    return box["label"] == "car" and (x2 - x1) * (y2 - y1) >= large_car_frac * image_area


def select_frames(pool: Sequence[Mapping], n_active: int, n_random: int, min_per_camera: int,
                  seed: int) -> tuple[list[Mapping], list[Mapping]]:
    """Disjoint (active, random) parts; pool entries need camera, key and score."""
    counts = Counter(f["camera"] for f in pool)
    short = sorted(camera for camera, n in counts.items() if n < min_per_camera)
    if short:
        raise SystemExit(f"cameras with fewer than {min_per_camera} frames: {short}")
    cameras = sorted(counts)
    active_floor = min_per_camera // 2
    if len(cameras) * active_floor > n_active or len(cameras) * (min_per_camera - active_floor) > n_random:
        raise SystemExit("per-camera minimum does not fit the requested part sizes")
    ranked = sorted(pool, key=lambda f: (-f["score"], f["key"]))
    active = [f for camera in cameras for f in [g for g in ranked if g["camera"] == camera][:active_floor]]
    taken = {f["key"] for f in active}
    active += [f for f in ranked if f["key"] not in taken][:n_active - len(active)]
    taken = {f["key"] for f in active}

    rng = random.Random(seed)
    rest = sorted((f for f in pool if f["key"] not in taken), key=lambda f: f["key"])
    have = Counter(f["camera"] for f in active)
    random_part: list[Mapping] = []
    for camera in cameras:
        own = [f for f in rest if f["camera"] == camera]
        random_part += rng.sample(own, max(0, min_per_camera - have[camera]))
    chosen = {f["key"] for f in random_part}
    if len(random_part) > n_random:
        raise SystemExit("per-camera minimum does not fit the random part")
    remaining = [f for f in rest if f["key"] not in chosen]
    random_part += rng.sample(remaining, n_random - len(random_part))
    return active, random_part


def stem_of(row: Mapping) -> str:
    return f"{row['camera']}_{row['seq'].rsplit('_', 1)[-1]}_f{int(row['frame_idx']):06d}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--active", type=int, default=75)
    parser.add_argument("--random", type=int, default=75)
    parser.add_argument("--min-per-camera", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.1, help="lowest base-model confidence kept in the prefill")
    parser.add_argument("--low-conf", type=float, default=0.3, help="prefill boxes below this are flagged low_conf")
    parser.add_argument("--large-car-frac", type=float, default=0.015,
                        help="car boxes covering at least this fraction of the image are flagged check_class")
    parser.add_argument("--overlap-iou", type=float, default=DEFAULT_OVERLAP_IOU)
    args = parser.parse_args()
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; the pilot is built once (move it aside first)")

    with MANIFEST.open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["camera"] not in EXCLUDED_CAMERAS]

    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS))
    pool = []
    for row in rows:
        result = model.predict(str(DETECTION_ROOT / "images" / row["image_path"]), imgsz=640, conf=args.conf,
                               verbose=False)[0]
        height, width = result.orig_shape
        boxes = [{"label": CLASS_NAMES[int(c)], "conf": round(float(s), 4), "xyxy": [round(v, 2) for v in b],
                  "low_conf": float(s) < args.low_conf}
                 for c, s, b in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist())]
        kept, removed = suppress_cross_class_overlaps(boxes, iou_thresh=args.overlap_iou)
        kept = [{**b, "check_class": needs_class_check(b, width * height, args.large_car_frac)} for b in kept]
        pool.append({"camera": row["camera"], "key": stem_of(row), "score": frame_score(kept), "row": row,
                     "width": width, "height": height, "boxes": kept, "removed_overlaps": removed})
    active, random_part = select_frames(pool, args.active, args.random, args.min_per_camera, args.seed)

    (OUT / "images").mkdir(parents=True)
    frames = []
    for part, picked in (("active", active), ("random", random_part)):
        for f in picked:
            shutil.copy2(DETECTION_ROOT / "images" / f["row"]["image_path"], OUT / "images" / f"{f['key']}.jpg")
            frames.append({"image": f"{f['key']}.jpg", "part": part, "score": f["score"], "width": f["width"],
                           "height": f["height"], "boxes": f["boxes"], "removed_overlaps": f["removed_overlaps"]})
    with (OUT / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "part", "camera", "seq", "frame_idx", "source_image"])
        for part, picked in (("active", active), ("random", random_part)):
            for f in picked:
                row = f["row"]
                writer.writerow([f"{f['key']}.jpg", part, row["camera"], row["seq"], row["frame_idx"], row["image_path"]])
    (OUT / "prefill.json").write_text(json.dumps({
        "weights": str(WEIGHTS.relative_to(PROJECT_ROOT)), "imgsz": 640, "conf": args.conf, "low_conf": args.low_conf,
        "large_car_frac": args.large_car_frac, "overlap_iou": args.overlap_iou,
        "overlap_keep_both": sorted(sorted(pair) for pair in DEFAULT_KEEP_BOTH_PAIRS), "seed": args.seed,
        "candidates": len(pool), "frames": frames}, indent=1, ensure_ascii=False), encoding="utf-8")
    per_camera = Counter(f["camera"] for f in active + random_part)
    n_boxes = sum(len(f["boxes"]) for f in frames)
    print(f"{len(pool)} candidates -> {len(active)} active + {len(random_part)} random frames, {n_boxes} prefill boxes; "
          f"per camera {dict(sorted(per_camera.items()))} -> {OUT}")


if __name__ == "__main__":
    main()
