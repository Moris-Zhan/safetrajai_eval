#!/usr/bin/env python3
"""Create the train-label correction pilot CVAT task (finetune-plan.md section 4.4).

Input: dataset/detection/sources/annotated/review/train_pilot/{images/, prefill.json} from document/detection/scripts/build_train_pilot.py.
The frames are uploaded active part first, then random, with segment size = active part size, so job 1 is the active
part and job 2 the random part; their correction rates and working times are measured separately.
Each of the 6 labels carries three checkbox attributes for filtering: low_conf (E0 painted these gray), overlap
(cross-class filter survivor) and check_class (large vehicle: midsize buses are bus). A 7th label, ignore, marks
unidentifiable objects (painted gray at export). Writes the task id to
dataset/detection/sources/annotated/review/<round>/cvat_task.json; the round is the REVIEW_ROUND environment variable (default train_pilot).

    cvat/deploy/cvat_client_venv/bin/python cvat/review/create_train_pilot_task.py
    REVIEW_ROUND=train_r2 cvat/deploy/cvat_client_venv/bin/python cvat/review/create_train_pilot_task.py \
        --name "safetrajai train round 2" --segment-size 100

CVAT connection from environment variables or the repo-root .env (CVAT_URL / CVAT_USERNAME / CVAT_PASSWORD);
the password is never printed.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from cvat_sdk import make_client, models

from create_fair_val_task import LABELS, PROJECT_ROOT, _setting

ROUND = os.environ.get("REVIEW_ROUND", "train_pilot")  # dataset/detection/sources/annotated/review/<round>, runs/detection/label_review/<round>
PILOT = PROJECT_ROOT / "dataset" / "detection" / "sources" / "annotated" / "review" / ROUND
FLAGS = ("low_conf", "overlap", "check_class")
IGNORE_LABEL = "ignore"  # training tasks only (labeling rules section 2 in document/detection/guide.md); never in evaluation GT tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="safetrajai train pilot v1")
    parser.add_argument("--segment-size", type=int, default=None,
                        help="frames per CVAT job (default: the active part size, so active and random are two jobs)")
    args = parser.parse_args()
    record = PILOT / "cvat_task.json"
    if record.exists():
        raise SystemExit(f"{record} exists; the task was already created")
    frames = json.loads((PILOT / "prefill.json").read_text(encoding="utf-8"))["frames"]
    parts = [f["part"] for f in frames]
    if parts != sorted(parts):  # "active" < "random"
        raise SystemExit("prefill frames must list the active part before the random part")
    n_active = parts.count("active")

    url = urlsplit(_setting("CVAT_URL"))
    with make_client(host=f"{url.scheme}://{url.hostname}", port=url.port,
                     credentials=(_setting("CVAT_USERNAME"), _setting("CVAT_PASSWORD"))) as client:
        spec = models.TaskWriteRequest(name=args.name, segment_size=args.segment_size or n_active, labels=[
            models.PatchedLabelRequest(name=name, type="rectangle", attributes=[
                models.AttributeRequest(name=flag, mutable=False, input_type="checkbox",
                                        default_value="false", values=["false"])
                for flag in FLAGS])
            for name in LABELS] + [models.PatchedLabelRequest(name=IGNORE_LABEL, type="rectangle", color="#808080")])
        task = client.tasks.create_from_data(spec=spec, resources=[str(PILOT / "images" / f["image"]) for f in frames],
                                             data_params={"image_quality": 95, "sorting_method": "predefined"})
        labels = {label.name: label for label in task.get_labels()}
        frame_index = {Path(meta.name).name: i for i, meta in enumerate(task.get_meta().frames)}
        if [frame_index[f["image"]] for f in frames] != list(range(len(frames))):
            raise SystemExit("CVAT frame order differs from prefill order")
        shapes = []
        for frame in frames:
            for box in frame["boxes"]:
                label = labels[box["label"]]
                spec_ids = {attr.name: attr.id for attr in label.attributes}
                shapes.append(models.LabeledShapeRequest(
                    type="rectangle", frame=frame_index[frame["image"]], label_id=label.id, points=box["xyxy"],
                    attributes=[models.AttributeValRequest(spec_id=spec_ids[flag],
                                                           value=str(bool(box.get(flag, False))).lower())
                                for flag in FLAGS]))
        task.update_annotations(models.PatchedLabeledDataRequest(shapes=shapes))
        jobs = [{"job_id": job.id, "start_frame": job.start_frame, "stop_frame": job.stop_frame,
                 "part": "active" if job.start_frame < n_active else "random"}
                for job in sorted(task.get_jobs(), key=lambda j: j.start_frame)]
        record.write_text(json.dumps({"task_id": task.id, "name": args.name, "frames": len(frames),
                                      "prefill_shapes": len(shapes), "jobs": jobs}, indent=1), encoding="utf-8")
        print(f"task {task.id}: {len(frames)} frames, {len(shapes)} prefill shapes, jobs {jobs}")


if __name__ == "__main__":
    main()
