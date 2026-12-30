#!/usr/bin/env python3
"""Snapshot the train-pilot CVAT task for the review page (finetune-plan.md section 4.4).

Reads the task id from dataset/detection/sources/annotated/review/train_pilot/cvat_task.json and writes
runs/detection/label_review/train_pilot/snapshot_<UTC>.json:
  {"task_id", "fetched_at", "frames": [{"frame", "image", "part", "width", "height",
                                         "shapes": [{"id", "label", "xyxy", "low_conf", "overlap", "check_class", "conf"}]}]}
conf and the flags come from prefill.json (matched by box, IoU >= 0.99), since a shape rewritten by
apply_train_pilot_review.py loses its CVAT flag attributes; unmatched boxes get conf None and their CVAT flags.
sync_train_pilot_review.py builds the artifact review data from this snapshot; apply_train_pilot_review.py only writes frames that still match it.

    cvat/deploy/cvat_client_venv/bin/python cvat/review/fetch_train_pilot.py
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from cvat_sdk import make_client

from create_fair_val_task import PROJECT_ROOT, _setting
from create_train_pilot_task import FLAGS, PILOT, ROUND
from train_pilot_review import iou

SNAPSHOT_DIR = PROJECT_ROOT / "runs" / "detection" / "label_review" / ROUND


def fetch_frames(client, task_id: int, prefill_frames: list) -> list:
    task = client.tasks.retrieve(task_id)
    labels = {label.id: label for label in task.get_labels()}
    names = {label_id: label.name for label_id, label in labels.items()}
    flag_ids = {label_id: {attr.id: attr.name for attr in label.attributes} for label_id, label in labels.items()}
    shapes_by_frame: dict = {}
    for item in task.get_annotations().shapes:
        if item.type.value != "rectangle":
            continue
        flags = {flag_ids[item.label_id].get(attr.spec_id): attr.value == "true" for attr in item.attributes}
        x1, y1, x2, y2 = item.points
        shapes_by_frame.setdefault(item.frame, []).append({
            "id": item.id, "label": names[item.label_id],
            "xyxy": [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)],
            **{flag: bool(flags.get(flag, False)) for flag in FLAGS}})
    frames = []
    for index, prefill in enumerate(prefill_frames):
        shapes = sorted(shapes_by_frame.get(index, []), key=lambda s: s["id"])
        for item in shapes:
            match = max(prefill["boxes"], key=lambda b: iou(b["xyxy"], item["xyxy"]), default=None)
            if match and iou(match["xyxy"], item["xyxy"]) >= 0.99:  # flags from the prefill, not CVAT attributes
                item.update({"conf": match["conf"], **{flag: bool(match.get(flag, False)) for flag in FLAGS}})
            else:
                item["conf"] = None
        frames.append({"frame": index, "image": prefill["image"], "part": prefill["part"],
                       "width": prefill["width"], "height": prefill["height"], "shapes": shapes})
    return frames


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    task_id = json.loads((PILOT / "cvat_task.json").read_text(encoding="utf-8"))["task_id"]
    prefill_frames = json.loads((PILOT / "prefill.json").read_text(encoding="utf-8"))["frames"]
    url = urlsplit(_setting("CVAT_URL"))
    with make_client(host=f"{url.scheme}://{url.hostname}", port=url.port,
                     credentials=(_setting("CVAT_USERNAME"), _setting("CVAT_PASSWORD"))) as client:
        frames = fetch_frames(client, task_id, prefill_frames)
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc)
    target = SNAPSHOT_DIR / f"snapshot_{stamp:%Y%m%dT%H%M%SZ}.json"
    target.write_text(json.dumps({"task_id": task_id, "fetched_at": stamp.isoformat(), "frames": frames},
                                 ensure_ascii=False), encoding="utf-8")
    print(f"task {task_id}: {len(frames)} frames, {sum(len(f['shapes']) for f in frames)} shapes -> {target}")


if __name__ == "__main__":
    main()
