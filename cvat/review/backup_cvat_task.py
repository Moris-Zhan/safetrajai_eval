#!/usr/bin/env python3
"""Download CVAT task backups (annotations + images, CVAT's own backup format) to the mounted disk.

The in-pod Docker keeps CVAT's database in ephemeral storage, so a pod restart loses every task
(2026-11-26 and 2026-12-04). Run this after every labeling session; a backup restores with
"Create from backup" in the CVAT UI (or client.tasks.create_from_backup).

    cvat/deploy/cvat_client_venv/bin/python cvat/review/backup_cvat_task.py            # every task
    cvat/deploy/cvat_client_venv/bin/python cvat/review/backup_cvat_task.py --task 2   # one task

Output: dataset/detection/cvat_backups/task<id>_<UTC>.zip (one file per run, never overwritten).
CVAT connection from environment variables or the repo-root .env; the password is never printed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from urllib.parse import urlsplit

from cvat_sdk import make_client

from create_fair_val_task import PROJECT_ROOT, _setting

BACKUP_DIR = PROJECT_ROOT / "dataset" / "detection" / "cvat_backups"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", type=int, action="append", help="task id (repeatable); default every task")
    args = parser.parse_args()
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    url = urlsplit(_setting("CVAT_URL"))
    with make_client(host=f"{url.scheme}://{url.hostname}", port=url.port,
                     credentials=(_setting("CVAT_USERNAME"), _setting("CVAT_PASSWORD"))) as client:
        tasks = [client.tasks.retrieve(task_id) for task_id in args.task] if args.task else client.tasks.list()
        for task in tasks:
            target = BACKUP_DIR / f"task{task.id}_{stamp}.zip"
            task.download_backup(target)
            shapes = len(task.get_annotations().shapes)
            print(f"task {task.id} ({task.name}): {shapes} shapes -> {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
