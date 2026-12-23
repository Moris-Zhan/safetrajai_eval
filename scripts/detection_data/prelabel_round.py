"""Temporary pre-labeling model for a review round: train on the frames people already reviewed, check that it
needs fewer edits than the base model on held-out reviewed frames, then predict a new prefill for unopened frames.

Not a fine-tune candidate: the model only replaces the prefill of the round it was trained for.

  export   human labels of the pilot and of the round's done frames -> dataset/detection/exports/<name>/
           (ignore boxes painted gray, no label); about a fifth of each sequence's done round frames is held out as val
  compare  base model vs --weights on the held-out frames: prefill with the round's rules (conf, low_conf, cross-class
           overlap filter, default verdicts), edits needed to reach the person's final boxes -> runs/detection/finetune/<name>/
  prefill  --weights on the round's frames that have no answer yet -> dataset/detection/human/review/<round>/prefill_<name>.json

Usage (conda env track_eval):
    python scripts/detection_data/prelabel_round.py export --name r2_prelabel_v1
    python scripts/detection_data/train_finetune.py --export r2_prelabel_v1 --name r2_prelabel_v1 --optimizer AdamW --lr0 1e-4 --freeze 10 --epochs 30
    python scripts/detection_data/prelabel_round.py compare --name r2_prelabel_v1
    python scripts/detection_data/prelabel_round.py prefill --name r2_prelabel_v1
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

from safetrajai.classes import CLASS_NAMES
from safetrajai.detection.prefill import suppress_cross_class_overlaps
from safetrajai.paths import PROJECT_ROOT


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prop = _load("propagate_labels", PROJECT_ROOT / "cvat" / "review" / "propagate_labels.py")
review = prop.review
pilot = _load("build_train_pilot", Path(__file__).with_name("build_train_pilot.py"))

DETECTION_ROOT = PROJECT_ROOT / "dataset" / "detection"
EXPORTS = DETECTION_ROOT / "exports"
RUNS = PROJECT_ROOT / "runs" / "detection" / "finetune"
BASE_WEIGHTS = PROJECT_ROOT / "models" / "detection" / "yolo11x_base.pt"
GRAY = 114
MATCH_IOU = 0.5
RESIZE_OK_IOU = 0.85
CLASS_IDS = {name: cls for cls, name in CLASS_NAMES.items()}


def holdout_keys(frames: Sequence[Mapping], share: float, seed: int) -> set[str]:
    by_seq: dict[str, list[Mapping]] = defaultdict(list)
    for frame in frames:
        by_seq[frame["seq"]].append(frame)
    rng = random.Random(seed)
    held = set()
    for seq in sorted(by_seq):
        members = sorted(by_seq[seq], key=lambda f: f["frame_idx"])
        count = round(share * len(members)) if len(members) > 1 else 0
        held.update(f["key"] for f in rng.sample(members, count))
    return held


def edit_count(prefill: Sequence[Mapping], finals: Sequence[Mapping]) -> dict[str, int]:
    verdicts = review.default_verdicts(prefill)
    shown = [(verdicts[str(i)], s["xyxy"]) for i, s in enumerate(prefill) if verdicts[str(i)] != review.DELETE]
    pairs = sorted(((review.iou(a[1], b["xyxy"]), ai, bi) for ai, a in enumerate(shown) for bi, b in enumerate(finals)),
                   reverse=True)
    used_a, used_b, counts = set(), set(), Counter()
    for value, ai, bi in pairs:
        if value < MATCH_IOU or ai in used_a or bi in used_b:
            continue
        used_a.add(ai)
        used_b.add(bi)
        counts["relabel"] += shown[ai][0] != finals[bi]["label"]
        counts["resize"] += value < RESIZE_OK_IOU
    counts["delete"] = len(shown) - len(used_a)
    counts["add"] = len(finals) - len(used_b)
    result = {key: int(counts[key]) for key in ("add", "delete", "relabel", "resize")}
    return {**result, "total": sum(result.values())}


def training_sample(image: np.ndarray, boxes: Sequence[Mapping]) -> tuple[np.ndarray, list[str]]:
    painted = image.copy()
    height, width = image.shape[:2]
    lines = []
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        if box["label"] == review.IGNORE:
            painted[int(round(y1)):int(round(y2)), int(round(x1)):int(round(x2))] = GRAY
            continue
        lines.append(f"{CLASS_IDS[box['label']]} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                     f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return painted, lines


def image_path(frame: Mapping) -> Path:
    return DETECTION_ROOT / "human" / "review" / frame["round"] / "images" / frame["image"]


def reviewed_frames(round_name: str) -> tuple[list[dict], list[dict]]:
    done = [f for f in prop.round_frames(round_name, prop.stored_answers(round_name)) if f["final"] is not None]
    return prop.pilot_frames(), done


def export(args: argparse.Namespace) -> None:
    out = EXPORTS / args.name
    if out.exists():
        raise SystemExit(f"{out} exists; use a new --name")
    pilot_done, round_done = reviewed_frames(args.round)
    held = holdout_keys(round_done, args.holdout_share, args.seed)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
    counts = Counter()
    for frame in pilot_done + round_done:
        split = "val" if frame["key"] in held else "train"
        image = cv2.imread(str(image_path(frame)))
        painted, lines = training_sample(image, frame["final"])
        stem = f"{frame['round']}_f{frame['frame']}"
        cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), painted, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / "labels" / split / f"{stem}.txt").write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        counts[split] += 1
        counts[f"{split}_boxes"] += len(lines)
    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {cls}: {name}\n" for cls, name in sorted(CLASS_NAMES.items())), encoding="utf-8")
    (out / "export_record.json").write_text(json.dumps({
        "purpose": f"temporary pre-labeling model for {args.round}; not a fine-tune candidate",
        "round": args.round, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pilot_frames": len(pilot_done), "round_done_frames": len(round_done), "holdout_share": args.holdout_share,
        "seed": args.seed, "holdout": sorted(held), "counts": dict(counts), "ignore": "painted gray (114), no label"},
        indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"train {counts['train']} frames ({counts['train_boxes']} boxes), val {counts['val']} held-out frames "
          f"({counts['val_boxes']} boxes) -> {out}")


def prefill_settings(round_name: str) -> dict:
    data = json.loads((DETECTION_ROOT / "human" / "review" / round_name / "prefill.json").read_text(encoding="utf-8"))
    return {key: data[key] for key in ("imgsz", "conf", "low_conf", "large_car_frac", "overlap_iou")}


def predict_prefill(model, path: Path, settings: Mapping, device: str | None) -> tuple[list[dict], list[dict], int, int]:
    result = model.predict(str(path), imgsz=settings["imgsz"], conf=settings["conf"], device=device, verbose=False)[0]
    height, width = result.orig_shape
    boxes = [{"label": CLASS_NAMES[int(c)], "conf": round(float(s), 4), "xyxy": [round(v, 2) for v in b],
              "low_conf": float(s) < settings["low_conf"]}
             for c, s, b in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist())]
    kept, removed = suppress_cross_class_overlaps(boxes, iou_thresh=settings["overlap_iou"])
    kept = [{**b, "check_class": pilot.needs_class_check(b, width * height, settings["large_car_frac"])} for b in kept]
    return kept, removed, width, height


def weights_of(args: argparse.Namespace) -> Path:
    return args.weights or RUNS / args.name / "weights" / "last.pt"


def compare(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    record = json.loads((EXPORTS / args.name / "export_record.json").read_text(encoding="utf-8"))
    held = set(record["holdout"])
    _, round_done = reviewed_frames(record["round"])
    frames = [f for f in round_done if f["key"] in held]
    settings = prefill_settings(record["round"])
    report = {"round": record["round"], "frames": len(frames), "settings": settings, "models": {}}
    for label, weights in (("base", BASE_WEIGHTS), ("temp", weights_of(args))):
        model = YOLO(str(weights))
        totals, per_seq, per_frame = Counter(), defaultdict(Counter), {}
        for frame in frames:
            kept, _, _, _ = predict_prefill(model, image_path(frame), settings, args.device)
            counts = edit_count(kept, frame["final"])
            per_frame[frame["key"]] = counts
            totals.update(counts)
            per_seq[frame["seq"]].update(counts)
        report["models"][label] = {"weights": str(Path(weights).relative_to(PROJECT_ROOT)), "edits": dict(totals),
                                   "edits_per_frame": round(totals["total"] / max(1, len(frames)), 2),
                                   "per_seq": {seq: dict(c) for seq, c in sorted(per_seq.items())}, "per_frame": per_frame}
        print(f"{label:5} {weights}: {dict(totals)} -> {report['models'][label]['edits_per_frame']} edits per frame")
    target = RUNS / args.name / "prelabel_compare.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"-> {target}")


def prefill(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    record = json.loads((EXPORTS / args.name / "export_record.json").read_text(encoding="utf-8"))
    round_name = record["round"]
    answered = set(prop.stored_answers(round_name))
    current = json.loads((DETECTION_ROOT / "human" / "review" / round_name / "prefill.json").read_text(encoding="utf-8"))
    settings = prefill_settings(round_name)
    model = YOLO(str(weights_of(args)))
    frames = []
    for number, item in enumerate(current["frames"]):
        if f"f{number}" in answered:
            continue
        kept, removed, width, height = predict_prefill(model, DETECTION_ROOT / "human" / "review" / round_name / "images" / item["image"],
                                                       settings, args.device)
        frames.append({"frame": number, "image": item["image"], "width": width, "height": height,
                       "boxes": kept, "removed_overlaps": removed})
    target = DETECTION_ROOT / "human" / "review" / round_name / f"prefill_{args.name}.json"
    target.write_text(json.dumps({**settings, "weights": str(weights_of(args).relative_to(PROJECT_ROOT)),
                                  "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                  "skipped_answered": len(answered), "frames": frames}, indent=1, ensure_ascii=False),
                      encoding="utf-8")
    print(f"{len(frames)} unopened frames, {sum(len(f['boxes']) for f in frames)} prefill boxes "
          f"({len(answered)} answered frames kept) -> {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("export", "compare", "prefill"):
        sub = commands.add_parser(name)
        sub.add_argument("--name", required=True, help="export and run name, e.g. r2_prelabel_v1")
        if name == "export":
            sub.add_argument("--round", default="train_r2")
            sub.add_argument("--holdout-share", type=float, default=0.2)
            sub.add_argument("--seed", type=int, default=0)
        else:
            sub.add_argument("--weights", type=Path, help="default runs/detection/finetune/<name>/weights/last.pt")
            sub.add_argument("--device", help="e.g. cpu or 0 (Ultralytics default when unset)")
    args = parser.parse_args()
    {"export": export, "compare": compare, "prefill": prefill}[args.command](args)


if __name__ == "__main__":
    main()
