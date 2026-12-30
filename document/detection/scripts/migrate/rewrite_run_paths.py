"""Rewrite the old dataset/detection paths inside the text records under runs/detection after migrate_detection_layout_v2.py.

The rules come from sources/migration_moves_v2.json (every folder that was moved, in its absolute and its
"dataset/detection/..." form). Only .json, .yaml, .yml, .txt and .csv files are touched, by exact string replacement at a path
boundary (the next character must not continue a name, so ft_r2 never hits ft_r2_auto); logs, caches and binary files are left as they are.
The default is a preview. --apply first copies each file it changes to runs/detection/path_rewrite_backup/<UTC time>/ (same relative
path) and writes rewrite_record.json there with the replacement counts and the sha256 before and after. --revert puts the files back.

    python document/detection/scripts/migrate/rewrite_run_paths.py                       # preview: files and replacement counts
    python document/detection/scripts/migrate/rewrite_run_paths.py --apply               # back up, then rewrite
    python document/detection/scripts/migrate/rewrite_run_paths.py --revert runs/detection/path_rewrite_backup/<UTC time>
    python document/detection/scripts/migrate/rewrite_run_paths.py --names-record            # name mode preview (add --apply to rewrite)
"""

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from safetrajai.detection_layout import DETECTION_ROOT
from safetrajai.paths import PROJECT_ROOT

BACKUP_DIR_NAME = "path_rewrite_backup"
RECORD_NAME = "rewrite_record.json"
MOVES_RECORD = DETECTION_ROOT / "sources" / "migration_moves_v2.json"
TEXT_SUFFIXES = {".json", ".yaml", ".yml", ".txt", ".csv"}
NAME_SUFFIXES = TEXT_SUFFIXES | {".md", ".py", ".sh", ".html", ".svg", ".jsonl", ".toml", ".cfg"}
RELATIVE_PREFIX = "dataset/detection"
SKIPPED_DIRS = {"__pycache__", ".git", "node_modules"}
NAME_INCLUDE = ("runs/detection", "models", "openspec", "document", "cvat/review", "cvat/HOW-to-USE.md", "utils", "config", "tests", ".claude",
                "CLAUDE.md", "README.md", "dataset/detection/temp", "dataset/detection/sources")
NAME_EXCLUDE = ("openspec/changes/detection-dataset-layout-v2", "dataset/detection/sources/migration_moves_v2.json",
                "dataset/detection/sources/rename_versions_v2.json", "dataset/detection/sources/rename_versions_v2.reverted.json",
                "document/detection/scripts/migrate/rename_detection_versions.py", "document/detection/scripts/migrate/rewrite_run_paths.py",
                "tests/detection/test_rename_detection_versions.py", "tests/detection/test_rewrite_run_paths.py", "tests/detection/test_version_readme.py")
NAME_RECORD = DETECTION_ROOT / "sources" / "rename_versions_v2.json"
BOUNDARY_BEFORE = r"(?<![A-Za-z0-9_])"
BOUNDARY_AFTER = r"(?![A-Za-z0-9_])"


def build_rules(moves: list[dict], detection_root: Path, relative_prefix: str = RELATIVE_PREFIX) -> dict[str, str]:
    rules: dict[str, str] = {}
    for move in moves:
        rules[f"{detection_root}/{move['source']}"] = f"{detection_root}/{move['target']}"
        rules[f"{relative_prefix}/{move['source']}"] = f"{relative_prefix}/{move['target']}"
    return rules


def compile_rules(rules: dict[str, str], names: bool = False) -> re.Pattern[str]:
    olds = sorted(rules, key=len, reverse=True)
    alternatives = "|".join(re.escape(old) for old in olds)
    if names:
        return re.compile(f"{BOUNDARY_BEFORE}({alternatives}){BOUNDARY_AFTER}")
    return re.compile("(" + alternatives + r")(?![^/\"'\s,;:)\]}])")


def rewrite_text(text: str, rules: dict[str, str], names: bool = False) -> tuple[str, int]:
    if not rules:
        return text, 0
    return compile_rules(rules, names).subn(lambda match: rules[match.group(1)], text)


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_excluded(relative: str, exclude: tuple[str, ...]) -> bool:
    return any(relative == item or relative.startswith(item + "/") for item in exclude)


def candidate_files(root: Path, include: tuple[str, ...], exclude: tuple[str, ...]):
    starts = [root / item for item in include] if include else [root]
    for start in starts:
        if start.is_file():
            yield start
            continue
        for folder, dirs, files in os.walk(start):
            dirs[:] = sorted(name for name in dirs if name != BACKUP_DIR_NAME and name not in SKIPPED_DIRS
                             and not is_excluded((Path(folder) / name).relative_to(root).as_posix(), exclude))
            for name in sorted(files):
                path = Path(folder) / name
                if not is_excluded(path.relative_to(root).as_posix(), exclude):
                    yield path


def plan(runs_root: Path, rules: dict[str, str], names: bool = False, include: tuple[str, ...] = (), exclude: tuple[str, ...] = ()) -> dict:
    pattern = compile_rules(rules, names) if rules else None
    suffixes = NAME_SUFFIXES if names else TEXT_SUFFIXES
    changes: list[dict] = []
    skipped: list[str] = []
    for path in candidate_files(runs_root, include, exclude):
        if path.suffix.lower() not in suffixes or pattern is None:
            continue
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            skipped.append(path.relative_to(runs_root).as_posix())
            continue
        count = len(pattern.findall(text))
        if count:
            changes.append({"file": path.relative_to(runs_root).as_posix(), "replacements": count})
    return {"changes": changes, "skipped": skipped}


def scan(runs_root: Path, rules: dict[str, str], names: bool = False, include: tuple[str, ...] = (), exclude: tuple[str, ...] = ()) -> list[dict]:
    return plan(runs_root, rules, names, include, exclude)["changes"]


def run(runs_root: Path, rules: dict[str, str], apply: bool, stamp: str, names: bool = False, include: tuple[str, ...] = (),
        exclude: tuple[str, ...] = (), backup_parent: Path | None = None) -> dict:
    result = plan(runs_root, rules, names, include, exclude)
    result["backup"] = None
    if not apply or not result["changes"]:
        return result
    backup = (backup_parent or runs_root / BACKUP_DIR_NAME) / stamp
    if backup.exists():
        raise FileExistsError(f"backup folder already exists: {backup}")
    files: list[dict] = []
    for change in result["changes"]:
        path = runs_root / change["file"]
        original = path.read_bytes()
        rewritten, count = rewrite_text(original.decode("utf-8"), rules, names)
        copy = backup / change["file"]
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(original)
        if copy.read_bytes() != original:
            raise OSError(f"backup copy differs from the original: {path}")
        new_bytes = rewritten.encode("utf-8")
        path.write_bytes(new_bytes)
        files.append({"file": change["file"], "replacements": count, "sha256_before": sha256_of(original), "sha256_after": sha256_of(new_bytes)})
        (backup / RECORD_NAME).write_text(json.dumps({"stamp": stamp, "root": str(runs_root), "files": files}, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    result["backup"] = backup
    return result


def revert(backup: Path, runs_root: Path) -> int:
    record_path = backup / RECORD_NAME
    if not record_path.is_file():
        raise FileNotFoundError(f"no rewrite record at {record_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    root = Path(record.get("root", runs_root))
    files = record["files"]
    for entry in files:
        current = (root / entry["file"]).read_bytes()
        if sha256_of(current) != entry["sha256_after"]:
            raise ValueError(f"{root / entry['file']} changed after the rewrite; nothing was restored")
    for entry in files:
        original = (backup / entry["file"]).read_bytes()
        if sha256_of(original) != entry["sha256_before"]:
            raise ValueError(f"backup copy of {entry['file']} does not match the record; nothing was restored")
    for entry in files:
        (root / entry["file"]).write_bytes((backup / entry["file"]).read_bytes())
    return len(files)


def load_rules(moves_record: Path) -> dict[str, str]:
    if not moves_record.is_file():
        raise SystemExit(f"no migration record at {moves_record}; run migrate_detection_layout_v2.py --apply first")
    moves = json.loads(moves_record.read_text(encoding="utf-8"))["moves"]
    return build_rules(moves, DETECTION_ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path, default=PROJECT_ROOT / "runs" / "detection", help="folder whose text records are rewritten")
    parser.add_argument("--moves-record", type=Path, default=MOVES_RECORD, help="record written by migrate_detection_layout_v2.py")
    parser.add_argument("--names-record", type=Path, nargs="?", const=NAME_RECORD, default=None,
                        help="name mode: use name_rules from the record written by rename_detection_versions.py")
    parser.add_argument("--apply", action="store_true", help="back up and rewrite (default: preview)")
    parser.add_argument("--revert", type=Path, metavar="BACKUP_DIR", help="restore the files saved in this backup folder")
    args = parser.parse_args()
    if args.revert and args.apply:
        parser.error("--apply and --revert cannot be combined")
    if args.revert:
        print(f"REVERTED: {revert(args.revert, args.runs_root)} files restored from {args.revert}")
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if args.names_record:
        if not args.names_record.is_file():
            raise SystemExit(f"no rename record at {args.names_record}; run rename_detection_versions.py --apply first")
        rules = json.loads(args.names_record.read_text(encoding="utf-8"))["name_rules"]
        result = run(PROJECT_ROOT, rules, apply=args.apply, stamp=stamp, names=True, include=NAME_INCLUDE, exclude=NAME_EXCLUDE,
                     backup_parent=PROJECT_ROOT / "runs" / "detection" / BACKUP_DIR_NAME)
    else:
        result = run(args.runs_root, load_rules(args.moves_record), apply=args.apply, stamp=stamp)
    changes = result["changes"]
    print(("APPLIED" if args.apply else "PREVIEW") + f": {len(changes)} files, {sum(change['replacements'] for change in changes)} replacements")
    for change in changes[:20]:
        print(f"{change['replacements']:>6}  {change['file']}")
    if len(changes) > 20:
        print(f"... and {len(changes) - 20} more files")
    if result["skipped"]:
        print(f"skipped (not UTF-8): {', '.join(result['skipped'])}")
    if result["backup"]:
        print(f"originals and record: {result['backup']}")
    if not args.apply and changes:
        print("re-run with --apply to back up and rewrite")
    if not changes:
        print("nothing to rewrite")


if __name__ == "__main__":
    main()
