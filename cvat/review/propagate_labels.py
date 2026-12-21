#!/usr/bin/env python3
"""Suggest a train-label review answer for a frame from the reviewed frames of the same sequence
(fixed cameras: a static object keeps its place; finetune-plan.md section 4.4, round 2).

Rules, each one a kind of change a person made in a reviewed (source) frame:
  label   a model box at the same place (IoU >= MATCH_IOU) gets the label (or ignore) the person gave it
  delete  a model box at the same place is deleted
  resize  a model box at the same place gets the corrected corners
  add     a box the person kept or drew where the target frame has no model box (IoU < FREE_IOU) is added
The nearest source in time that saw the place decides; when the next one disagrees on the label nothing is
applied. Every change also needs the two image patches to look alike (zero-mean normalized cross-correlation
>= min_similarity), so an object that left or a different vehicle at the same place is not copied.

  backtest   leave-one-out over the pilot frames and the done round-2 frames: precision per rule and how much
             of the human work the correct suggestions cover -> runs/detection/label_review/<round>/propagate_backtest.json

    /mnt/moris/miniconda3/envs/track_eval/bin/python cvat/review/propagate_labels.py backtest
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location("train_pilot_review", Path(__file__).with_name("train_pilot_review.py"))
review = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(review)

MATCH_IOU = 0.7
FREE_IOU = 0.3
SAME_ADD_IOU = 0.5
REUSED_IOU = 0.5
RESIZE_OK_IOU = 0.85
PATCH_SIDE = 24
RULES = ("label", "delete", "resize", "add")
ROUND = os.environ.get("REVIEW_ROUND", "train_r2")

ImageLoader = Callable[[Mapping], np.ndarray]


def patch_similarity(image_a: np.ndarray, box_a: Sequence[float], image_b: np.ndarray, box_b: Sequence[float]) -> float:
    """Zero-mean normalized cross-correlation of two grayscale patches resized to PATCH_SIDE; -1 when empty/flat."""
    import cv2

    def patch(image: np.ndarray, box: Sequence[float]) -> np.ndarray | None:
        height, width = image.shape[:2]
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(width, int(round(box[2]))), min(height, int(round(box[3])))
        if x2 - x1 < 2 or y2 - y1 < 2:
            return None
        values = cv2.resize(image[y1:y2, x1:x2], (PATCH_SIDE, PATCH_SIDE), interpolation=cv2.INTER_AREA).astype(np.float64)
        values -= values.mean()
        norm = np.linalg.norm(values)
        return None if norm < 1e-6 else values / norm

    a, b = patch(image_a, box_a), patch(image_b, box_b)
    return -1.0 if a is None or b is None else float((a * b).sum())


def _verdict(frame: Mapping, index: int) -> dict:
    """What the person made of model box `index` of a reviewed frame: label (or delete) and corners. A box dragged
    to another place (IoU < REUSED_IOU with where it was) was reused for another object: deleted here."""
    shape = frame["shapes"][index]
    kept = [box for box in frame["final"] if box["source"] == shape["id"]]
    if not kept or review.iou(kept[0]["xyxy"], shape["xyxy"]) < REUSED_IOU:
        return {"label": review.DELETE, "xyxy": list(shape["xyxy"])}
    return {"label": kept[0]["label"], "xyxy": list(kept[0]["xyxy"])}


def _drawn_by_person(frame: Mapping, box: Mapping) -> bool:
    """A box the person drew, or a model box dragged to another place (reused for another object)."""
    if box["source"] is None:
        return True
    shape = next((s for s in frame["shapes"] if s["id"] == box["source"]), None)
    return shape is not None and review.iou(shape["xyxy"], box["xyxy"]) < REUSED_IOU


def _best_match(xyxy: Sequence[float], shapes: Sequence[Mapping], min_iou: float) -> int | None:
    scored = [(review.iou(xyxy, shape["xyxy"]), index) for index, shape in enumerate(shapes)]
    best = max(scored, default=(0.0, None))
    return best[1] if best[0] >= min_iou else None


def nearest_sources(target: Mapping, sources: Sequence[Mapping], limit: int | None = None) -> list[Mapping]:
    """Reviewed frames of the target's sequence, nearest in time first."""
    ordered = sorted((s for s in sources if s["seq"] == target["seq"] and s["key"] != target["key"] and s["final"] is not None),
                     key=lambda s: (abs(s["frame_idx"] - target["frame_idx"]), s["key"]))
    return ordered if limit is None else ordered[:limit]


def place_history(target: Mapping, sources: Sequence[Mapping], load_image: ImageLoader, min_similarity: float) -> dict:
    """For each model box of the target: how the reviewed frames labelled the same object at the same place."""
    ordered = nearest_sources(target, sources)
    target_image = load_image(target) if ordered else None
    history: dict[str, dict[str, int]] = {}
    for index, shape in enumerate(target["shapes"]):
        counts: Counter = Counter()
        for source in ordered:
            matched = _best_match(shape["xyxy"], source["shapes"], MATCH_IOU)
            if matched is not None and patch_similarity(load_image(source), source["shapes"][matched]["xyxy"],
                                                        target_image, shape["xyxy"]) >= min_similarity:
                counts[_verdict(source, matched)["label"]] += 1
        if counts:
            history[str(index)] = dict(counts)
    return history


def suggest(target: Mapping, sources: Sequence[Mapping], load_image: ImageLoader, min_similarity: float,
            rules: Sequence[str] = RULES, include_ignore_adds: bool = False) -> dict:
    """Answer-shaped suggestion for `target` ({"boxes", "corrections", "added", "origin"}); only changes against the
    target's default verdicts. Frames: {key, seq, frame_idx, shapes, defaults, final (sources only)}."""
    ordered = nearest_sources(target, sources)
    boxes, corrections, added, origin = {}, {}, [], {}
    target_image = load_image(target) if ordered else None

    for index, shape in enumerate(target["shapes"]):
        seen = [(source, matched) for source in ordered
                if (matched := _best_match(shape["xyxy"], source["shapes"], MATCH_IOU)) is not None][:2]
        if not seen:
            continue
        verdicts = [_verdict(source, matched) for source, matched in seen]
        if len(verdicts) == 2 and verdicts[0]["label"] != verdicts[1]["label"]:
            continue
        source, matched = seen[0]
        verdict, default = verdicts[0], target["defaults"][str(index)]
        relabel = verdict["label"] != default and (
            ("delete" in rules and verdict["label"] == review.DELETE) or ("label" in rules and verdict["label"] != review.DELETE))
        resize = "resize" in rules and verdict["label"] != review.DELETE and any(
            abs(a - b) > 0.5 for a, b in zip(verdict["xyxy"], source["shapes"][matched]["xyxy"]))
        if not (relabel or resize):
            continue
        if patch_similarity(load_image(source), source["shapes"][matched]["xyxy"], target_image, shape["xyxy"]) < min_similarity:
            continue
        if relabel:
            boxes[str(index)] = verdict["label"]
            origin[f"box:{index}"] = source["key"]
        if resize:
            corrections[str(index)] = [round(v, 1) for v in verdict["xyxy"]]
            origin[f"corr:{index}"] = source["key"]

    if "add" in rules:
        for source in ordered:
            for box in source["final"]:
                xyxy = box["xyxy"]
                if (box["label"] == review.IGNORE and not include_ignore_adds) or not _drawn_by_person(source, box):
                    continue
                if any(review.iou(xyxy, shape["xyxy"]) >= FREE_IOU for shape in target["shapes"]):
                    continue
                if any(review.iou(xyxy, other["xyxy"]) >= SAME_ADD_IOU for other in added):
                    continue
                if patch_similarity(load_image(source), xyxy, target_image, xyxy) < min_similarity:
                    continue
                origin[f"add:{len(added)}"] = source["key"]
                added.append({"label": box["label"], "xyxy": [round(v, 1) for v in xyxy]})
    return {"boxes": boxes, "corrections": corrections, "added": added, "origin": origin}


def score(target: Mapping, suggestion: Mapping) -> dict[str, Counter]:
    """Per rule: suggested, correct; plus the human changes of the target and how many a correct suggestion covers."""
    result = {rule: Counter() for rule in RULES}
    truth = {index: _verdict(target, index) for index in range(len(target["shapes"]))}
    for key, label in suggestion["boxes"].items():
        rule = "delete" if label == review.DELETE else "label"
        result[rule]["suggested"] += 1
        result[rule]["correct"] += truth[int(key)]["label"] == label
    for key, xyxy in suggestion["corrections"].items():
        result["resize"]["suggested"] += 1
        result["resize"]["correct"] += truth[int(key)]["label"] != review.DELETE and review.iou(truth[int(key)]["xyxy"], xyxy) >= RESIZE_OK_IOU
    human_added = [box for box in target["final"] if box["source"] is None]
    for box in suggestion["added"]:
        result["add"]["suggested"] += 1
        result["add"]["correct"] += any(other["label"] == box["label"] and review.iou(other["xyxy"], box["xyxy"]) >= SAME_ADD_IOU
                                        for other in target["final"])
    for index, shape in enumerate(target["shapes"]):
        verdict, default = truth[index], target["defaults"][str(index)]
        if verdict["label"] != default:
            rule = "delete" if verdict["label"] == review.DELETE else "label"
            result[rule]["human"] += 1
            result[rule]["covered"] += suggestion["boxes"].get(str(index)) == verdict["label"]
        if verdict["label"] != review.DELETE and any(abs(a - b) > 0.5 for a, b in zip(verdict["xyxy"], shape["xyxy"])):
            result["resize"]["human"] += 1
            hint = suggestion["corrections"].get(str(index))
            result["resize"]["covered"] += hint is not None and review.iou(verdict["xyxy"], hint) >= RESIZE_OK_IOU
    for box in human_added:
        result["add"]["human"] += 1
        result["add"]["covered"] += any(other["label"] == box["label"] and review.iou(other["xyxy"], box["xyxy"]) >= SAME_ADD_IOU
                                        for other in suggestion["added"])
    return result


# --- loading the reviewed frames -------------------------------------------------------------------------------

def _manifest(round_name: str) -> dict[str, dict]:
    path = PROJECT_ROOT / "dataset" / "detection" / "human" / "review" / round_name / "manifest.csv"
    with path.open(encoding="utf-8") as handle:
        return {row["image"]: row for row in csv.DictReader(handle)}


def _frame(round_name: str, item: Mapping, shapes: Sequence[Mapping], auto_ignore: bool, final: Sequence[Mapping] | None,
           meta: Mapping[str, dict]) -> dict:
    row = meta[item["image"]]
    return {"key": f"{round_name}:f{item['frame']}", "round": round_name, "frame": item["frame"], "image": item["image"],
            "seq": row["seq"], "frame_idx": int(row["frame_idx"]), "shapes": list(shapes),
            "defaults": review.default_verdicts(shapes, auto_ignore), "final": None if final is None else list(final)}


def pilot_frames() -> list[dict]:
    """The 150 pilot frames: shapes from the snapshot each sync planned against, final boxes as written to CVAT."""
    work = PROJECT_ROOT / "runs" / "detection" / "label_review" / "train_pilot"
    synced = set(json.loads((work / "synced.json").read_text(encoding="utf-8")))
    latest: dict[int, tuple[dict, str]] = {}
    for path in sorted(work.glob("final_*.json")):
        plan = json.loads(path.read_text(encoding="utf-8"))
        for item in plan["frames"]:
            latest[item["frame"]] = (item, plan["snapshot"])
    snapshots: dict[str, dict] = {}
    meta = _manifest("train_pilot")
    frames = []
    for number, (item, snapshot_name) in sorted(latest.items()):
        if number not in synced:
            continue
        if snapshot_name not in snapshots:
            snapshots[snapshot_name] = {f["frame"]: f for f in json.loads((work / snapshot_name).read_text(encoding="utf-8"))["frames"]}
        shapes = snapshots[snapshot_name][number]["shapes"]
        frames.append(_frame("train_pilot", item, shapes, not item.get("edited_in_cvat", False), item["boxes"], meta))
    return frames


def newest_snapshot(round_name: str) -> Path:
    return sorted((PROJECT_ROOT / "runs" / "detection" / "label_review" / round_name).glob("snapshot_*.json"))[-1]


def round_frames(round_name: str, answers: Mapping[str, Mapping], snapshot: Mapping | None = None,
                 meta: Mapping[str, dict] | None = None,
                 load_snapshot: Callable[[str], Mapping] | None = None) -> list[dict]:
    """Frames of a running round (newest snapshot unless given); done answers become sources (final), the rest targets.
    A done answer is read against the snapshot it was given on (its box numbers index that snapshot; a synced frame's
    newer snapshot already holds the person's boxes)."""
    work = PROJECT_ROOT / "runs" / "detection" / "label_review" / round_name
    snapshot = snapshot or json.loads(newest_snapshot(round_name).read_text(encoding="utf-8"))
    meta = meta or _manifest(round_name)
    load_snapshot = load_snapshot or (lambda name: json.loads((work / name).read_text(encoding="utf-8")))
    older: dict[str, dict] = {}
    frames = []
    for item in snapshot["frames"]:
        answer = answers.get(f"f{item['frame']}")
        if not (answer and answer.get("done")):
            frames.append(_frame(round_name, item, item["shapes"], True, None, meta))
            continue
        name = answer.get("snapshot")
        if name and name not in older:
            older[name] = {f["frame"]: f for f in load_snapshot(name)["frames"]}
        given = older[name][item["frame"]] if name else item
        frames.append(_frame(round_name, given, given["shapes"], True, review.final_boxes(given["shapes"], answer), meta))
    return frames


def stored_answers(round_name: str) -> dict[str, dict]:
    folder = PROJECT_ROOT / "runs" / "detection" / "label_review" / round_name / "db" / "answers"
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.json"))}


def image_loader() -> ImageLoader:
    import cv2

    @lru_cache(maxsize=256)
    def load(round_name: str, image: str) -> np.ndarray:
        found = cv2.imread(str(PROJECT_ROOT / "dataset" / "detection" / "human" / "review" / round_name / "images" / image), cv2.IMREAD_GRAYSCALE)
        if found is None:
            raise FileNotFoundError(image)
        return found

    return lambda frame: load(frame["round"], frame["image"])


def backtest(frames: Sequence[Mapping], load_image: ImageLoader, thresholds: Sequence[float]) -> dict:
    """Leave-one-out over frames with a final: each one is suggested from all the others."""
    reviewed = [frame for frame in frames if frame["final"] is not None]
    report = {}
    for threshold in thresholds:
        totals = {rule: Counter() for rule in RULES}
        for target in reviewed:
            result = score(target, suggest(target, reviewed, load_image, threshold))
            for rule in RULES:
                totals[rule].update(result[rule])
        report[f"{threshold:.2f}"] = {rule: {**counts, "precision": round(counts["correct"] / counts["suggested"], 3) if counts["suggested"] else None,
                                             "coverage": round(counts["covered"] / counts["human"], 3) if counts["human"] else None}
                                      for rule, counts in totals.items()}
    return {"frames": len(reviewed), "per_threshold": report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("backtest")
    run.add_argument("--round", default=ROUND)
    run.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8, 0.9])
    args = parser.parse_args()
    frames = pilot_frames() + round_frames(args.round, stored_answers(args.round))
    report = backtest(frames, image_loader(), args.thresholds)
    target = PROJECT_ROOT / "runs" / "detection" / "label_review" / args.round / "propagate_backtest.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for threshold, rules in report["per_threshold"].items():
        print(threshold, {rule: (v["suggested"], v["precision"], v["coverage"]) for rule, v in rules.items()})
    print(f"{report['frames']} frames -> {target}")


if __name__ == "__main__":
    main()
