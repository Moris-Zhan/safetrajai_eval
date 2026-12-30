#!/usr/bin/env python3
"""Download CVAT task backups (annotations + images, CVAT's own backup format) to the mounted disk.

The in-pod Docker keeps CVAT's database in ephemeral storage, so a pod restart loses every task
(2026-11-26 and 2026-12-04). A backup restores with "Create from backup" in the CVAT UI.

    cvat/deploy/cvat_client_venv/bin/python cvat/review/backup_cvat_task.py            # every task, now
    cvat/deploy/cvat_client_venv/bin/python cvat/review/backup_cvat_task.py --task 2   # one task, now
    cvat/deploy/cvat_client_venv/bin/python cvat/review/backup_cvat_task.py --watch    # loop (cvat/bin/ensure_backup_watch.sh)

--watch checks every --interval seconds and backs up a task only when its updated_date changed since the last
backup (state.json). Files: dataset/detection/sources/annotated/cvat_backups/task<id>_<created UTC>_<backup UTC>.zip. Each task
instance (id + creation time, since a fresh CVAT database reuses ids) keeps its --keep most recent backups plus
the last backup of every day. Every backup and error goes to backup.log; a failed backup writes BACKUP_FAILED
(removed by the next successful round); an unreachable CVAT is logged and skipped.
CVAT connection from environment variables or the repo-root .env; the password is never printed.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKUP_DIR = PROJECT_ROOT / "dataset" / "detection" / "sources" / "annotated" / "cvat_backups"
STATE = BACKUP_DIR / "state.json"
LOG = BACKUP_DIR / "backup.log"
FAILED = BACKUP_DIR / "BACKUP_FAILED"
_NAME = re.compile(r"^(task\d+_\d{8}T\d{6}Z)_(\d{8}T\d{6}Z)\.zip$")


def compact_utc(value: datetime | str) -> str:
    moment = datetime.fromisoformat(value) if isinstance(value, str) else value
    return moment.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def instance_key(task_id: int, created: datetime | str) -> str:
    return f"task{task_id}_{compact_utc(created)}"


def backup_name(task_id: int, created: datetime | str, stamp: str) -> str:
    return f"{instance_key(task_id, created)}_{stamp}.zip"


def parse_backup_name(name: str) -> tuple[str, str] | None:
    """(task instance key, backup stamp) of a watcher backup file name, None for anything else."""
    match = _NAME.match(name)
    return (match.group(1), match.group(2)) if match else None


def needs_backup(key: str, updated: str, state: Mapping[str, str]) -> bool:
    return state.get(key) != updated


def files_to_delete(names: Sequence[str], keep_recent: int) -> list[str]:
    """Backups beyond the keep_recent newest of each task instance that are not the last of their day."""
    by_instance: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for name in names:
        parsed = parse_backup_name(name)
        if parsed:
            by_instance[parsed[0]].append((parsed[1], name))
    doomed = []
    for backups in by_instance.values():
        ordered = sorted(backups)
        last_of_day = {stamp[:8]: name for stamp, name in ordered}
        keep = {name for _, name in ordered[-keep_recent:]} | set(last_of_day.values())
        doomed += [name for _, name in ordered if name not in keep]
    return sorted(doomed)


def _log(message: str) -> None:
    line = f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _backup_round(client, task_ids: Sequence[int] | None, force: bool, keep_recent: int) -> None:
    for leftover in BACKUP_DIR.glob("*.partial*"):  # an interrupted download (killed watcher)
        if time.time() - leftover.stat().st_mtime > 3600:
            leftover.unlink()
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    tasks = [client.tasks.retrieve(task_id) for task_id in task_ids] if task_ids else client.tasks.list()
    for task in tasks:
        key, updated = instance_key(task.id, task.created_date), task.updated_date.isoformat()
        if not force and not needs_backup(key, updated, state):
            continue
        target = BACKUP_DIR / backup_name(task.id, task.created_date, compact_utc(datetime.now(timezone.utc)))
        partial = target.with_suffix(".partial")
        task.download_backup(partial)
        partial.rename(target)
        state[key] = updated
        STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")
        _log(f"task {task.id} ({task.name}) updated {updated} -> {target.name} ({target.stat().st_size / 1e6:.1f} MB)")
    for name in files_to_delete([p.name for p in BACKUP_DIR.glob("*.zip")], keep_recent):
        (BACKUP_DIR / name).unlink()
        _log(f"retention: removed {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", type=int, action="append", help="task id (repeatable); default every task")
    parser.add_argument("--watch", action="store_true", help="loop: back up changed tasks every --interval seconds")
    parser.add_argument("--interval", type=int, default=600)
    parser.add_argument("--keep", type=int, default=10, help="newest backups kept per task instance")
    args = parser.parse_args()

    from urllib.parse import urlsplit

    from cvat_sdk import make_client
    from create_fair_val_task import _setting  # sibling script, importable when this file is run directly
    from urllib3.exceptions import MaxRetryError

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    url = urlsplit(_setting("CVAT_URL"))
    credentials = (_setting("CVAT_USERNAME"), _setting("CVAT_PASSWORD"))
    while True:
        try:
            with make_client(host=f"{url.scheme}://{url.hostname}", port=url.port, credentials=credentials) as client:
                _backup_round(client, args.task, force=not args.watch, keep_recent=args.keep)
            FAILED.unlink(missing_ok=True)
        except (MaxRetryError, ConnectionError) as error:
            _log(f"CVAT unreachable, skipped ({type(error).__name__})")
        except Exception as error:  # keep the watcher alive; the marker surfaces the failure
            _log(f"BACKUP FAILED: {type(error).__name__}: {error}")
            FAILED.write_text(f"{datetime.now(timezone.utc).isoformat()} {type(error).__name__}: {error}\n",
                              encoding="utf-8")
            if not args.watch:
                raise
        if not args.watch:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
