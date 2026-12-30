"""Select the raw-video frames for the pseudo-label pool (CPU only, no model is loaded).

`select` picks frames about two seconds apart from every raw video, drops frames that
training, validation, the fair-camera evaluation or the refine evaluation already use, drops whole
evaluation cameras, drops a window around an evaluation clip, and caps cameras that would dominate
the pool. It writes dataset/detection/sources/pseudo/<version>/selection.json for the labelling step.

`label` runs the teacher detector on the selected frames (this loads the model and uses the GPU): a box at or above
--label-conf becomes a label, a weaker box down to --ignore-conf is painted gray (114) and left unlabelled, labels
inside the camera mask are dropped, and the mask is painted. It writes images/, labels/, manifest.csv and
label_record.json under dataset/detection/sources/pseudo/<version>/<name>/.

Usage:
    python document/detection/scripts/data/build_pseudo_pool.py select --version pl1 \
        --exclude-camera C000012 C000056 --skip C000025:20251209145630:461-582 --cap C000054=2500
    python document/detection/scripts/data/build_pseudo_pool.py label --version pl1 --limit 50 --name probe
"""

import argparse
import csv
import importlib.util
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from safetrajai.classes import CLASS_NAMES
from safetrajai.detection.pool import (
    Box, Detection, candidate_frames, cap_evenly, evenly_spaced, parse_frame_stem, split_by_confidence,
    summarize_labels)
from safetrajai.detection_layout import FAIR_VAL_ROOT, PSEUDO_ROOT, REFINE_VAL_ROOT
from safetrajai.paths import PROJECT_ROOT

_export_spec = importlib.util.spec_from_file_location(
    "export_training_set", Path(__file__).with_name("export_training_set.py"))
export = importlib.util.module_from_spec(_export_spec)
_export_spec.loader.exec_module(export)

VIDEO_ROOT = PROJECT_ROOT / "dataset" / "raw" / "videos"
DETECTION_ROOT = PROJECT_ROOT / "dataset" / "detection"
USED_SOURCES: Dict[str, Path] = {
    "train_list": PROJECT_ROOT / "runs" / "detection" / "finetune" / "refine" / "lists" / "r2_t2.txt",
    "val": DETECTION_ROOT / "ft_r2" / "images" / "val",
    "fair_val": FAIR_VAL_ROOT / "images",
    "refine_val": REFINE_VAL_ROOT / "images" / "val",
}

VideoKey = Tuple[str, str]


def read_used_frames() -> Tuple[Dict[VideoKey, Set[int]], Dict[str, int]]:
    used: Dict[VideoKey, Set[int]] = {}
    counts: Dict[str, int] = {}
    for name, source in USED_SOURCES.items():
        entries = source.read_text(encoding="utf-8").split() if source.is_file() else [p.name for p in source.iterdir()]
        counts[name] = len(entries)
        for entry in entries:
            parsed = parse_frame_stem(entry)
            if parsed:
                used.setdefault((parsed[0], parsed[1]), set()).add(parsed[2])
    return used, counts


def parse_skip(values: Sequence[str]) -> Dict[VideoKey, range]:
    windows: Dict[VideoKey, range] = {}
    for value in values:
        camera, timestamp, span = value.split(":")
        start, end = span.split("-")
        windows[(camera, timestamp)] = range(int(start), int(end) + 1)
    return windows


def parse_caps(values: Sequence[str]) -> Dict[str, int]:
    return {camera: int(cap) for camera, cap in (value.split("=") for value in values)}


def list_videos() -> List[Tuple[str, str, Path]]:
    videos = []
    for camera_dir in sorted(p for p in VIDEO_ROOT.iterdir() if p.is_dir() and p.name.startswith("C")):
        for path in sorted(camera_dir.glob("*.mp4")):
            stamp = re.search(r"_(\d{14})", path.stem)
            if stamp:
                videos.append((camera_dir.name, stamp[1], path))
    return videos


def build_selection(args: argparse.Namespace) -> dict:
    used, used_counts = read_used_frames()
    skip = parse_skip(args.skip)
    caps = parse_caps(args.cap)
    candidates: Dict[str, List[int]] = {}
    meta: Dict[str, dict] = {}
    for camera, timestamp, path in list_videos():
        if camera in args.exclude_camera:
            continue
        capture = cv2.VideoCapture(str(path))
        frame_count, fps = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), float(capture.get(cv2.CAP_PROP_FPS))
        capture.release()
        key = f"{camera}_{timestamp}"
        candidates[key] = candidate_frames(
            frame_count, fps, used.get((camera, timestamp), ()), args.margin, skip.get((camera, timestamp), ()))
        meta[key] = {"camera": camera, "timestamp": timestamp, "file": str(path.relative_to(PROJECT_ROOT)),
                     "frame_count": frame_count, "fps": round(fps, 3)}
    chosen: Dict[str, List[int]] = {}
    for camera in sorted({m["camera"] for m in meta.values()}):
        keys = [key for key, m in meta.items() if m["camera"] == camera]
        group = {key: candidates[key] for key in keys}
        chosen.update(cap_evenly(group, caps[camera]) if camera in caps else group)
    per_camera = Counter()
    for key, frames in chosen.items():
        per_camera[meta[key]["camera"]] += len(frames)
    return {
        "version": args.version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parameters": {"spacing_sec": 2.0, "margin": args.margin, "exclude_camera": args.exclude_camera,
                       "skip": args.skip, "cap": args.cap},
        "used_sources": used_counts,
        "videos": [{**meta[key], "frames": chosen[key]} for key in sorted(chosen) if chosen[key]],
        "summary": {"per_camera": dict(sorted(per_camera.items())), "total": sum(per_camera.values())},
    }


def label_frame(
    image: np.ndarray,
    canvas: Optional[np.ndarray],
    labels: Sequence[Box],
    gray: Sequence[Box],
    mask_drop_ratio: float,
) -> Tuple[np.ndarray, List[Box], Dict[int, int]]:
    """Drop labels inside the camera mask, paint mask and gray boxes with 114, and keep labelled pixels intact."""
    kept: List[Box] = []
    dropped: Counter = Counter()
    for box in labels:
        if canvas is not None and export.masked_fraction(canvas, box) >= mask_drop_ratio:
            dropped[box[0]] += 1
        else:
            kept.append(box)
    painted_canvas = canvas
    if gray:
        height, width = image.shape[:2]
        painted_canvas = export.add_boxes_to_canvas(
            canvas if canvas is not None else export.mask_canvas([], width, height), gray)
    painted = export.apply_mask(image, painted_canvas, kept) if painted_canvas is not None else image
    return painted, kept, dict(dropped)


def read_selected_frames(path: Path, indices: Sequence[int]) -> Iterator[Tuple[int, np.ndarray]]:
    """Decode the video once, front to back, and yield the requested frames in order."""
    wanted = sorted(set(indices))
    capture = cv2.VideoCapture(str(path))
    try:
        position = 0
        for index in wanted:
            while position < index:
                if not capture.grab():
                    sys.exit(f"{path}: video ends before frame {index}")
                position += 1
            ok, image = capture.read()
            if not ok:
                sys.exit(f"{path}: cannot read frame {index}")
            position += 1
            yield index, image
    finally:
        capture.release()


def plan_items(selection: dict, limit: Optional[int]) -> List[dict]:
    """Flatten the selection into one entry per frame; refuse duplicate frame names; spread a probe `limit`."""
    items = [
        {"camera": video["camera"], "timestamp": video["timestamp"], "file": video["file"], "frame": frame,
         "stem": f"{video['camera']}_{video['timestamp']}_{frame:06d}"}
        for video in selection["videos"] for frame in video["frames"]
    ]
    duplicates = [stem for stem, count in Counter(item["stem"] for item in items).items() if count > 1]
    if duplicates:
        sys.exit(f"{len(duplicates)} frame names occur more than once, e.g. {duplicates[0]}")
    return evenly_spaced(items, limit) if limit and limit < len(items) else items


def run_label(
    selection: dict,
    predict: Callable[[np.ndarray], List[Detection]],
    out_root: Path,
    masks: Dict[str, dict],
    label_conf: float,
    ignore_conf: float,
    mask_drop_ratio: float,
    limit: Optional[int],
    weights: str = "",
) -> dict:
    items = plan_items(selection, limit)
    by_file: Dict[str, List[dict]] = {}
    for item in items:
        by_file.setdefault(item["file"], []).append(item)
    for kind in ("images", "labels"):
        (out_root / kind).mkdir(parents=True, exist_ok=True)
    canvases: Dict[str, Optional[np.ndarray]] = {}
    rows: List[dict] = []
    frame_classes: List[dict] = []
    dropped_by_mask: Counter = Counter()
    for file, group in by_file.items():
        stems = {item["frame"]: item for item in group}
        for frame_idx, image in read_selected_frames(PROJECT_ROOT / file, list(stems)):
            item = stems[frame_idx]
            height, width = image.shape[:2]
            camera = item["camera"]
            if camera not in canvases:
                mask = masks.get(camera)
                if mask is not None and mask["image_size"] != [width, height]:
                    sys.exit(f"{camera}: mask image_size {mask['image_size']} != frame {[width, height]}")
                canvases[camera] = export.mask_canvas(mask["polygons"], width, height) if mask is not None else None
            labels, gray = split_by_confidence(predict(image), label_conf, ignore_conf)
            painted, kept, dropped = label_frame(image, canvases[camera], labels, gray, mask_drop_ratio)
            cv2.imwrite(str(out_root / "images" / f"{item['stem']}.jpg"), painted, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out_root / "labels" / f"{item['stem']}.txt").write_text(
                "".join(export.yolo_line(box, width, height) + "\n" for box in kept), encoding="utf-8")
            dropped_by_mask.update({CLASS_NAMES[class_id]: count for class_id, count in dropped.items()})
            frame_classes.append({"labels": [box[0] for box in kept], "gray": [box[0] for box in gray]})
            rows.append({"stem": item["stem"], "camera": camera, "video_file": file, "frame_idx": frame_idx,
                         "n_labels": len(kept), "n_gray": len(gray), "n_dropped_by_mask": sum(dropped.values())})
    with (out_root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["stem"])
        writer.writeheader()
        writer.writerows(rows)
    record = {
        "version": selection.get("version"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parameters": {"label_conf": label_conf, "ignore_conf": ignore_conf, "mask_drop_ratio": mask_drop_ratio,
                       "limit": limit, "weights": weights, "imgsz": 640},
        "frames": len(rows),
        "per_camera": dict(sorted(Counter(row["camera"] for row in rows).items())),
        "dropped_by_mask": dict(dropped_by_mask),
        "summary": summarize_labels(frame_classes),
    }
    (out_root / "label_record.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return record


def make_predictor(weights: Path, ignore_conf: float) -> Callable[[np.ndarray], List[Detection]]:
    from ultralytics import YOLO

    model = YOLO(str(weights))

    def predict(image: np.ndarray) -> List[Detection]:
        boxes = model.predict(image, imgsz=640, conf=ignore_conf, verbose=False)[0].boxes
        return [(int(cls), float(conf), *map(float, xyxy))
                for cls, conf, xyxy in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())]

    return predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("select", help="write selection.json (CPU only)")
    select.add_argument("--version", required=True, help="folder name under dataset/detection/sources/pseudo/")
    select.add_argument("--exclude-camera", nargs="*", default=[], help="cameras whose videos are never used")
    select.add_argument("--skip", nargs="*", default=[], metavar="CAMERA:TIMESTAMP:START-END",
                        help="inclusive frame window of one video to drop (evaluation clip plus a buffer)")
    select.add_argument("--cap", nargs="*", default=[], metavar="CAMERA=N", help="most frames taken from a camera")
    select.add_argument("--margin", type=int, default=5, help="drop frames this close to an already used frame")
    select.add_argument("--overwrite", action="store_true")
    label = sub.add_parser("label", help="label the selected frames with the base model (loads the model, uses the GPU)")
    label.add_argument("--version", required=True, help="folder under dataset/detection/sources/pseudo/ holding selection.json")
    label.add_argument("--name", default="labelled", help="output folder inside the version folder")
    label.add_argument("--weights", type=Path, default=export.WEIGHTS, help="teacher detector weights")
    label.add_argument("--label-conf", type=float, default=0.5, help="confidence from which a box becomes a label")
    label.add_argument("--ignore-conf", type=float, default=0.25, help="confidence from which a weaker box is painted gray")
    label.add_argument("--mask-drop-ratio", type=float, default=0.5, help="drop a label whose area is this much inside the camera mask")
    label.add_argument("--limit", type=int, default=None, help="label only this many frames, spread over the selection (speed probe)")
    label.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.command == "label":
        version_dir = PSEUDO_ROOT / args.version
        out_root = version_dir / args.name
        if out_root.exists() and not args.overwrite:
            sys.exit(f"{out_root} exists; pass --overwrite to replace it")
        selection = json.loads((version_dir / "selection.json").read_text(encoding="utf-8"))
        record = run_label(
            selection, make_predictor(args.weights, args.ignore_conf), out_root, export.load_masks(export.MASK_DIR),
            args.label_conf, args.ignore_conf, args.mask_drop_ratio, args.limit, weights=str(args.weights))
        print(json.dumps({"frames": record["frames"], "summary": record["summary"]}, ensure_ascii=False))
        print(f"wrote {out_root}")
        return
    out = PSEUDO_ROOT / args.version / "selection.json"
    if out.exists() and not args.overwrite:
        sys.exit(f"{out} exists; pass --overwrite to replace it")
    selection = build_selection(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(selection, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(selection["summary"], ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
