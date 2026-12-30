#!/usr/bin/env python3
"""Replace the prefill of a round's unopened frames in CVAT with a temporary model's prefill.

Input: dataset/detection/sources/annotated/review/<round>/prefill_<name>.json from document/detection/scripts/data/prelabel_round.py prefill.
Steps: skip frames that now have an answer in runs/detection/label_review/<round>/db/answers -> back up the task
(backup_cvat_task.py --task <id>) -> fetch the current shapes -> for each frame whose CVAT shapes still equal its
prefill.json boxes (nobody edited it), delete them and create the new boxes with their flags -> fetch again and
verify -> rewrite prefill.json (the first original is kept as prefill_base.json; written frames get part
active_prelabel and prefill_source <name>, so their correction rate is counted apart from the base model's).
Afterwards run fetch_train_pilot.py and sync_train_pilot_review.py build-data (REVIEW_ROUND=<round>).
Report: runs/detection/label_review/<round>/apply_prelabel_<UTC>.json.

    REVIEW_ROUND=train_r2 cvat/deploy/cvat_client_venv/bin/python cvat/review/apply_prelabel.py --name r2_prelabel_v1 [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from cvat_sdk import make_client, models
from cvat_sdk.core.proxies.annotations import AnnotationUpdateAction

from create_fair_val_task import _setting
from create_train_pilot_task import FLAGS, PILOT
from fetch_train_pilot import SNAPSHOT_DIR, fetch_frames
from train_pilot_review import replace_prefill, same_shapes

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="temporary model name, e.g. r2_prelabel_v1")
    parser.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    args = parser.parse_args()
    source = json.loads((PILOT / f"prefill_{args.name}.json").read_text(encoding="utf-8"))
    prefill_path = PILOT / "prefill.json"
    prefill = json.loads(prefill_path.read_text(encoding="utf-8"))
    task_id = json.loads((PILOT / "cvat_task.json").read_text(encoding="utf-8"))["task_id"]
    answered = {path.stem for path in (SNAPSHOT_DIR / "db" / "answers").glob("*.json")}
    targets = [f for f in source["frames"] if f"f{f['frame']}" not in answered]
    opened_since = sorted(f["frame"] for f in source["frames"] if f"f{f['frame']}" in answered)
    if not targets:
        print("nothing to write")
        return
    if not args.dry_run:
        subprocess.run([sys.executable, str(HERE / "backup_cvat_task.py"), "--task", str(task_id)], check=True)
    url = urlsplit(_setting("CVAT_URL"))
    with make_client(host=f"{url.scheme}://{url.hostname}", port=url.port,
                     credentials=(_setting("CVAT_USERNAME"), _setting("CVAT_PASSWORD"))) as client:
        task = client.tasks.retrieve(task_id)
        labels = {label.name: label for label in task.get_labels()}
        current = {f["frame"]: f for f in fetch_frames(client, task_id, prefill["frames"])}
        conflicts, to_delete, to_create, written = [], [], [], []
        for frame in targets:
            index = frame["frame"]
            before = current[index]["shapes"]
            if not same_shapes(before, prefill["frames"][index]["boxes"]):
                conflicts.append(index)
                continue
            to_delete += [models.LabeledShapeRequest(id=item["id"], type="rectangle", frame=index,
                                                     label_id=labels[item["label"]].id, points=item["xyxy"])
                          for item in before]
            for box in frame["boxes"]:
                label = labels[box["label"]]
                attributes = [models.AttributeValRequest(spec_id=attr.id, value=str(bool(box.get(attr.name))).lower())
                              for attr in label.attributes if attr.name in FLAGS]
                to_create.append(models.LabeledShapeRequest(type="rectangle", frame=index, label_id=label.id,
                                                            points=[round(v, 2) for v in box["xyxy"]], attributes=attributes))
            written.append(index)
        print(f"{len(written)} frames to write ({len(to_delete)} shapes removed, {len(to_create)} created); "
              f"opened since the prediction (kept): {opened_since}; conflicts (edited in CVAT, skipped): {conflicts}")
        verify_failed = []
        if not args.dry_run and written:
            if to_delete:
                task.update_annotations(models.PatchedLabeledDataRequest(shapes=to_delete), action=AnnotationUpdateAction.DELETE)
            if to_create:
                task.update_annotations(models.PatchedLabeledDataRequest(shapes=to_create), action=AnnotationUpdateAction.CREATE)
            merged = replace_prefill(prefill, [f for f in targets if f["frame"] in written], args.name, source["weights"])
            after = {f["frame"]: f for f in fetch_frames(client, task_id, merged["frames"])}
            verify_failed = [i for i in written if not same_shapes(after[i]["shapes"], merged["frames"][i]["boxes"])]
            print(f"verified {len(written) - len(verify_failed)}/{len(written)} frames; mismatched: {verify_failed}")
            base_copy = PILOT / "prefill_base.json"
            if not base_copy.exists():
                shutil.copy2(prefill_path, base_copy)
            prefill_path.write_text(json.dumps(merged, indent=1, ensure_ascii=False), encoding="utf-8")
    stamp = datetime.now(timezone.utc)
    report = SNAPSHOT_DIR / f"apply_prelabel_{stamp:%Y%m%dT%H%M%SZ}{'_dryrun' if args.dry_run else ''}.json"
    report.write_text(json.dumps({"name": args.name, "task_id": task_id, "written": written, "conflicts": conflicts,
                                  "opened_since": opened_since, "verify_failed": verify_failed,
                                  "shapes_removed": len(to_delete), "shapes_created": len(to_create)}, indent=1),
                      encoding="utf-8")
    print(f"-> {report}")
    if conflicts or verify_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
