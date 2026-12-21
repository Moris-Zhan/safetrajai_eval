#!/usr/bin/env python3
"""Write the reviewed train-pilot frames back to CVAT.

Input: final_<UTC>.json from sync_train_pilot_review.py plan (key "frames": [{"frame", "boxes"}]).
Steps: back up the task (backup_cvat_task.py --task <id>) -> fetch the current shapes -> for each exported frame
whose current CVAT shapes still equal the snapshot the review page showed, replace that frame's shapes with the
final boxes (shapes unchanged by the review are left untouched) -> fetch again and verify every written frame.
A frame changed in CVAT after the snapshot is skipped and listed as a conflict, never overwritten. Verified frames
are added to runs/detection/label_review/train_pilot/synced.json (the artifact shows them as written back).
Report: runs/detection/label_review/train_pilot/apply_<UTC>.json.

    cvat/deploy/cvat_client_venv/bin/python cvat/review/apply_train_pilot_review.py [--final <final_*.json>] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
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
from train_pilot_review import same_shapes

HERE = Path(__file__).resolve().parent


def _unchanged(box: dict, by_id: dict) -> bool:
    source = by_id.get(box["source"])
    return source is not None and same_shapes([source], [box])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", type=Path, default=None, help="default: newest final_*.json")
    parser.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    args = parser.parse_args()
    final_path = args.final or sorted(SNAPSHOT_DIR.glob("final_*.json"))[-1]
    final = json.loads(final_path.read_text(encoding="utf-8"))
    snapshot = json.loads((SNAPSHOT_DIR / final["snapshot"]).read_text(encoding="utf-8"))
    task_id = snapshot["task_id"]
    if task_id != json.loads((PILOT / "cvat_task.json").read_text(encoding="utf-8"))["task_id"]:
        raise SystemExit("snapshot task id differs from train_pilot/cvat_task.json")
    prefill_frames = json.loads((PILOT / "prefill.json").read_text(encoding="utf-8"))["frames"]
    snapshot_frames = {f["frame"]: f for f in snapshot["frames"]}

    if not final["frames"]:
        print("nothing to write")
        return
    if not args.dry_run:
        subprocess.run([sys.executable, str(HERE / "backup_cvat_task.py"), "--task", str(task_id)], check=True)
    url = urlsplit(_setting("CVAT_URL"))
    with make_client(host=f"{url.scheme}://{url.hostname}", port=url.port,
                     credentials=(_setting("CVAT_USERNAME"), _setting("CVAT_PASSWORD"))) as client:
        task = client.tasks.retrieve(task_id)
        labels = {label.name: label for label in task.get_labels()}
        current = {f["frame"]: f for f in fetch_frames(client, task_id, prefill_frames)}
        conflicts, to_delete, to_create, written = [], [], [], []
        for frame in final["frames"]:
            index = frame["frame"]
            before = snapshot_frames[index]["shapes"]
            if not same_shapes(current[index]["shapes"], before):
                conflicts.append(index)
                continue
            by_id = {s["id"]: s for s in before}
            keep_ids = {box["source"] for box in frame["boxes"] if _unchanged(box, by_id)}
            for item in before:
                if item["id"] not in keep_ids:
                    to_delete.append(models.LabeledShapeRequest(
                        id=item["id"], type="rectangle", frame=index, label_id=labels[item["label"]].id,
                        points=item["xyxy"]))
            for box in frame["boxes"]:
                if box["source"] in keep_ids:
                    continue
                label = labels[box["label"]]
                source_flags = by_id.get(box["source"], {})
                attributes = [models.AttributeValRequest(spec_id=attr.id, value=str(bool(source_flags.get(attr.name))).lower())
                              for attr in label.attributes if attr.name in FLAGS]
                to_create.append(models.LabeledShapeRequest(type="rectangle", frame=index, label_id=label.id,
                                                            points=[round(v, 2) for v in box["xyxy"]], attributes=attributes))
            written.append(index)
        print(f"{len(written)} frames to write ({len(to_delete)} shapes removed, {len(to_create)} created); "
              f"conflicts (changed in CVAT since the snapshot, skipped): {conflicts}")
        verify_failed = []
        if not args.dry_run and written:
            if to_delete:
                task.update_annotations(models.PatchedLabeledDataRequest(shapes=to_delete), action=AnnotationUpdateAction.DELETE)
            if to_create:
                task.update_annotations(models.PatchedLabeledDataRequest(shapes=to_create), action=AnnotationUpdateAction.CREATE)
            after = {f["frame"]: f for f in fetch_frames(client, task_id, prefill_frames)}
            expected = {f["frame"]: f["boxes"] for f in final["frames"]}
            verify_failed = [index for index in written if not same_shapes(after[index]["shapes"], expected[index])]
            print(f"verified {len(written) - len(verify_failed)}/{len(written)} frames; mismatched: {verify_failed}")
            synced_path = SNAPSHOT_DIR / "synced.json"
            synced = set(json.loads(synced_path.read_text(encoding="utf-8"))) if synced_path.exists() else set()
            synced |= {index for index in written if index not in verify_failed}
            synced_path.write_text(json.dumps(sorted(synced)), encoding="utf-8")
    stamp = datetime.now(timezone.utc)
    report = SNAPSHOT_DIR / f"apply_{stamp:%Y%m%dT%H%M%SZ}{'_dryrun' if args.dry_run else ''}.json"
    report.write_text(json.dumps({"final": final_path.name, "snapshot": final["snapshot"], "task_id": task_id,
                                  "written": written, "conflicts": conflicts, "verify_failed": verify_failed,
                                  "shapes_removed": len(to_delete), "shapes_created": len(to_create)}, indent=1),
                      encoding="utf-8")
    print(f"-> {report}")
    if conflicts or verify_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
