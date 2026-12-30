#!/usr/bin/env python3
"""Local half of the train-pilot artifact review (finetune-plan.md section 4.4); Claude reads the artifact's db.

  plan --answers <dump.json>   answers dumped from the artifact db ({"answers": {"f<n>": {...}}, "overlaps":
                               {"f<n>": {"<a>-<b>": "a"|"b"|"both"}}}) -> final_<UTC>.json for
                               apply_train_pilot_review.py: done frames without an open cross-class overlap;
                               frames waiting for an overlap decision and stale answers are listed, not written.
  build-data                   newest snapshot + synced frames + last plan -> artifact/data.json (frames, boxes,
                               default verdicts, pending overlaps, cumulative stats) and artifact/img/*.jpg.

    python cvat/scripts/review/sync_train_pilot_review.py plan --answers cvat/outputs/review/train_pilot/db_dump_<UTC>.json
    python cvat/scripts/review/sync_train_pilot_review.py build-data
The whole sync (plan -> apply -> fetch -> build-data) is cvat/scripts/review/sync_train_pilot.sh.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from safetrajai.detection_layout import REVIEW_ROOT
from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location("train_pilot_review", Path(__file__).with_name("train_pilot_review.py"))
review = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(review)  # sibling module shared with the cvat/.venv scripts

ROUND = os.environ.get("REVIEW_ROUND", "train_pilot")  # same variable as create_train_pilot_task.py
WORK_DIR = PROJECT_ROOT / "cvat" / "outputs" / "review" / ROUND
PILOT = REVIEW_ROOT / ROUND
ARTIFACT_DIR = WORK_DIR / "artifact"
SYNCED = WORK_DIR / "synced.json"


def snapshots() -> list[Path]:
    found = sorted(WORK_DIR.glob("snapshot_*.json"))
    if not found:
        raise SystemExit(f"no snapshot in {WORK_DIR}; run fetch_train_pilot.py first")
    return found


def load_frames(snapshot_path: Path) -> list[dict]:
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    prefill = json.loads((PILOT / "prefill.json").read_text(encoding="utf-8"))["frames"]
    return [{**frame, "edited": not review.same_shapes(frame["shapes"], original["boxes"])}
            for frame, original in zip(snapshot["frames"], prefill)]


def unchanged_since(current: list[dict], older: list[Path]) -> dict[str, set]:
    result = {}
    for path in older:
        old = json.loads(path.read_text(encoding="utf-8"))["frames"]
        result[path.name] = {a["frame"] for a, b in zip(old, current) if review.same_shapes(a["shapes"], b["shapes"])}
    return result


def synced_frames() -> set:
    return set(json.loads(SYNCED.read_text(encoding="utf-8"))) if SYNCED.exists() else set()


def plan(answers_path: Path) -> Path:
    dump = json.loads(answers_path.read_text(encoding="utf-8"))
    paths = snapshots()
    frames = load_frames(paths[-1])
    result = review.plan_sync(frames, dump.get("answers", {}), dump.get("overlaps", {}), paths[-1].name,
                              synced_frames(), unchanged_since(frames, paths[:-1]))
    stamp = datetime.now(timezone.utc)
    target = WORK_DIR / f"final_{stamp:%Y%m%dT%H%M%SZ}.json"
    target.write_text(json.dumps({"snapshot": paths[-1].name, "answers": answers_path.name, "planned_at": stamp.isoformat(),
                                  "stats": review.part_stats(result["final"]), "frames": result["final"],
                                  "pending_overlaps": result["pending_overlaps"], "stale": result["stale"]},
                                 ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(result['final'])} frames to write, {len(result['pending_overlaps'])} waiting for an overlap decision, "
          f"{len(result['stale'])} stale answers -> {target}")
    return target


def cumulative_stats() -> dict:
    written, latest = synced_frames(), {}
    for path in sorted(WORK_DIR.glob("final_*.json")):
        for item in json.loads(path.read_text(encoding="utf-8"))["frames"]:
            if item["frame"] in written:
                latest[item["frame"]] = item
    return review.part_stats(list(latest.values()))


def build_data() -> Path:
    paths = snapshots()
    frames = load_frames(paths[-1])
    finals = sorted(WORK_DIR.glob("final_*.json"))
    last = json.loads(finals[-1].read_text(encoding="utf-8")) if finals else {}
    synced = synced_frames()
    with (PILOT / "manifest.csv").open(encoding="utf-8") as handle:
        order = {row["image"]: (row["seq"], int(row["frame_idx"])) for row in csv.DictReader(handle)}
    (ARTIFACT_DIR / "img").mkdir(parents=True, exist_ok=True)
    for frame in frames:
        target = ARTIFACT_DIR / "img" / frame["image"]
        if not target.exists():
            shutil.copy2(PILOT / "images" / frame["image"], target)
    data = {"snapshot": paths[-1].name, "built_at": datetime.now(timezone.utc).isoformat(),
            "classes": list(review.CLASSES), "stats": cumulative_stats(),
            "pending_overlaps": last.get("pending_overlaps", {}), "stale": last.get("stale", []),
            "frames": [{"id": f"f{f['frame']}", "frame": f["frame"], "image": f["image"], "part": f["part"],
                        "width": f["width"], "height": f["height"], "edited": f["edited"], "synced": f["frame"] in synced,
                        "seq": order[f["image"]][0], "frame_idx": order[f["image"]][1],
                        "shapes": [{"label": s["label"], "xyxy": [round(v, 1) for v in s["xyxy"]],
                                    "conf": s.get("conf"), "low_conf": s.get("low_conf", False),
                                    "overlap": s.get("overlap", False), "check_class": s.get("check_class", False)}
                                   for s in f["shapes"]],
                        "defaults": review.default_verdicts(f["shapes"], auto_ignore=not f["edited"])} for f in frames]}
    target = ARTIFACT_DIR / "data.json"
    target.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"data.json: {len(frames)} frames ({len(synced)} synced), {len(data['pending_overlaps'])} pending overlaps -> {target}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan").add_argument("--answers", type=Path, required=True)
    commands.add_parser("build-data")
    args = parser.parse_args()
    if args.command == "plan":
        plan(args.answers)
    else:
        build_data()


if __name__ == "__main__":
    main()
