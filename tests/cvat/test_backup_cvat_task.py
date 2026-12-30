"""Naming, change detection and retention of the CVAT backup watcher (pure parts only, no cvat_sdk)."""

import importlib.util

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "backup_cvat_task", PROJECT_ROOT / "cvat" / "scripts" / "review" / "backup_cvat_task.py")
backup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(backup)


def name(task_id: int, created: str, stamp: str) -> str:
    return f"task{task_id}_{created}_{stamp}.zip"


def test_backup_name_round_trips_through_parse():
    built = backup.backup_name(3, "2026-12-08T00:29:55.123456+00:00", "20261208T101500Z")
    assert built == "task3_20261208T002955Z_20261208T101500Z.zip"
    assert backup.parse_backup_name(built) == ("task3_20261208T002955Z", "20261208T101500Z")


def test_parse_ignores_files_that_are_not_watcher_backups():
    assert backup.parse_backup_name("task1_20261208T003000Z.zip") is None
    assert backup.parse_backup_name("backup.log") is None


def test_needs_backup_only_when_the_task_changed():
    state = {"task1_20261208T002955Z": "2026-12-08T01:00:00+00:00"}
    assert not backup.needs_backup("task1_20261208T002955Z", "2026-12-08T01:00:00+00:00", state)
    assert backup.needs_backup("task1_20261208T002955Z", "2026-12-08T01:05:00+00:00", state)
    assert backup.needs_backup("task2_20261208T030000Z", "2026-12-08T03:00:00+00:00", state)


def test_retention_keeps_recent_and_last_of_each_day():
    names = [name(1, "20261208T002955Z", f"202612{day:02d}T{hour:02d}0000Z")
             for day in (8, 9) for hour in range(10, 22)]  # 24 backups, 12 per day
    doomed = set(backup.files_to_delete(names, keep_recent=10))
    kept = set(names) - doomed
    assert len(kept) == 11  # 10 most recent (all on day 9) + last of day 8
    assert name(1, "20261208T002955Z", "20261208T210000Z") in kept
    assert name(1, "20261208T002955Z", "20261208T200000Z") in doomed
    assert name(1, "20261208T002955Z", "20261209T210000Z") in kept


def test_retention_counts_each_task_instance_separately():
    old = [name(1, "20261126T000000Z", f"20261127T{hour:02d}0000Z") for hour in range(3)]
    new = [name(1, "20261208T002955Z", f"20261208T{hour:02d}0000Z") for hour in range(12)]
    doomed = set(backup.files_to_delete(old + new, keep_recent=10))
    assert not doomed & set(old)  # a reused task id never pushes out the old database's backups
    assert doomed == {new[0], new[1]}  # 10 most recent are new[2:]; the day's last (new[11]) is among them
