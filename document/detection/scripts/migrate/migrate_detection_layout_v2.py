"""Migrate dataset/detection/ from the 2026-12-23 version layout to the task-first, version-centric layout.

Before                              After
  ft_*                              -> datasets/ft_*            (each a self-contained YOLO dataset)
  eval/fair_val, eval/refine_val    -> benchmarks/fair_val, benchmarks/refine_val
  sources/cvat_backups              -> sources/annotated/cvat_backups
  sources/human_labels              -> sources/annotated/human_labels
  sources/review                    -> sources/annotated/review
  sources/pseudo                    -> sources/pseudo_labeled
  temp/ and the earlier migration reports stay where they are

Only same-disk renames (os.rename); nothing is copied or deleted, and no image is read. Two small text edits go with the moves:
export_record.json inside each version is renamed to manifest.json (content unchanged), and the "path:" line of every
data*.yaml in datasets/ and benchmarks/ is rewritten to the folder's new absolute location. An old directory that ends up
empty is removed with rmdir; anything unplanned that remains is only reported. Every step is written to
sources/migration_moves_v2.json, which --revert reads to undo the migration exactly. The default is a dry run.

    python document/detection/scripts/migrate/migrate_detection_layout_v2.py             # dry run, prints the plan and file counts
    python document/detection/scripts/migrate/migrate_detection_layout_v2.py --apply     # perform the moves, renames and path rewrites
    python document/detection/scripts/migrate/migrate_detection_layout_v2.py --revert    # undo an applied migration from the record
"""

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from safetrajai.detection_layout import DETECTION_ROOT, RESERVED_NAMES

MOVES_RECORD = Path("sources") / "migration_moves_v2.json"
REVERTED_RECORD = Path("sources") / "migration_moves_v2.reverted.json"
OLD_ROOT_DIRS = ("eval",)
OLD_MANIFEST_NAME = "export_record.json"
MANIFEST_NAME = "manifest.json"
CREATED_DIRS = ("datasets", "benchmarks", "sources/annotated")
PATH_LINE = re.compile(r"^path:[^\r\n]*", re.MULTILINE)
FIXED_MOVES = (
    ("eval/fair_val", "benchmarks/fair_val"),
    ("eval/refine_val", "benchmarks/refine_val"),
    ("sources/cvat_backups", "sources/annotated/cvat_backups"),
    ("sources/human_labels", "sources/annotated/human_labels"),
    ("sources/review", "sources/annotated/review"),
    ("sources/pseudo", "sources/pseudo_labeled"),
)


@dataclass(frozen=True)
class Move:
    source: Path
    target: Path


def plan_moves(root: Path) -> list[Move]:
    moves: list[Move] = []
    if root.is_dir():
        for entry in sorted(root.iterdir()):
            if entry.is_dir() and entry.name not in RESERVED_NAMES and entry.name not in OLD_ROOT_DIRS and (entry / "data.yaml").is_file():
                moves.append(Move(entry, root / "datasets" / entry.name))
    moves.extend(Move(root / source, root / target) for source, target in FIXED_MOVES if (root / source).exists())
    return moves


def count_files(path: Path) -> int:
    if path.is_file():
        return 1
    return sum(len(files) for _, _, files in os.walk(path))


def check_plan(root: Path, moves: list[Move]) -> None:
    targets = [move.target for move in moves]
    if len(set(targets)) != len(targets):
        raise ValueError("two moves share the same target")
    for move in moves:
        if move.target.exists():
            raise FileExistsError(f"target already exists: {move.target}")
        existing_parent = next(parent for parent in move.target.parents if parent.exists())
        if move.source.stat().st_dev != existing_parent.stat().st_dev:
            raise OSError(f"not on the same disk: {move.source}")


def folder_pairs(root: Path, moves: list[Move], parent_name: str) -> list[tuple[Path, Path]]:
    """(current, final) location of every folder that is, or will be, a direct child of root/parent_name."""
    parent = root / parent_name
    moved = {move.target: move.source for move in moves if move.target.parent == parent}
    pairs = [(source, target) for target, source in moved.items()]
    if parent.is_dir():
        pairs += [(entry, entry) for entry in sorted(parent.iterdir()) if entry.is_dir() and entry not in moved]
    return sorted(pairs, key=lambda pair: pair[1])


def plan_renames(root: Path, moves: list[Move]) -> list[Path]:
    """Final folders of versions whose export_record.json still has to become manifest.json."""
    finals: list[Path] = []
    for current, final in folder_pairs(root, moves, "datasets"):
        if not (current / OLD_MANIFEST_NAME).is_file():
            continue
        if (current / MANIFEST_NAME).exists():
            raise FileExistsError(f"{current} has both {OLD_MANIFEST_NAME} and {MANIFEST_NAME}")
        finals.append(final)
    return finals


def yaml_names(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.glob("data*.yaml") if path.name == "data.yaml" or path.name.startswith("data_"))


def plan_yaml_paths(root: Path, moves: list[Move]) -> list[dict]:
    plan: list[dict] = []
    for parent_name in ("datasets", "benchmarks"):
        for current, final in folder_pairs(root, moves, parent_name):
            for name in yaml_names(current):
                match = PATH_LINE.search((current / name).read_bytes().decode("utf-8"))
                after = f"path: {final}"
                if match and match.group(0) != after:
                    plan.append({"file": (final / name).relative_to(root).as_posix(), "before": match.group(0), "after": after})
    return plan


def remove_empty_old_dirs(root: Path) -> list[str]:
    leftovers: list[str] = []
    for name in OLD_ROOT_DIRS:
        path = root / name
        if not path.is_dir():
            continue
        if any(path.iterdir()):
            leftovers.extend(sorted(child.relative_to(root).as_posix() for child in path.iterdir()))
        else:
            path.rmdir()
    return leftovers


def load_record(root: Path) -> dict:
    path = root / MOVES_RECORD
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"moves": [], "renames": [], "yaml_paths": [], "leftovers": []}


def write_record(root: Path, record: dict) -> None:
    (root / MOVES_RECORD).parent.mkdir(parents=True, exist_ok=True)
    (root / MOVES_RECORD).write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")


def replace_path_line(path: Path, expected: str, replacement: str) -> None:
    text = path.read_bytes().decode("utf-8")
    match = PATH_LINE.search(text)
    if match is None or match.group(0) != expected:
        raise ValueError(f"{path}: expected the line {expected!r}")
    path.write_bytes((text[:match.start()] + replacement + text[match.end():]).encode("utf-8"))


def run_full(root: Path, apply: bool) -> dict:
    moves = plan_moves(root)
    renames = plan_renames(root, moves)
    check_plan(root, moves)
    yaml_paths = plan_yaml_paths(root, moves)
    move_records = [{"source": move.source.relative_to(root).as_posix(), "target": move.target.relative_to(root).as_posix(),
                     "files_before": count_files(move.source)} for move in moves]
    rename_records = [{"directory": final.relative_to(root).as_posix()} for final in renames]
    if not apply:
        return {"moves": [{**record, "files_after": record["files_before"]} for record in move_records],
                "renames": rename_records, "yaml_paths": yaml_paths, "leftovers": []}
    if not (move_records or rename_records or yaml_paths):
        return {"moves": [], "renames": [], "yaml_paths": [], "leftovers": []}

    record = load_record(root)
    done_moves: list[dict] = []
    for move, entry in zip(moves, move_records):
        move.target.parent.mkdir(parents=True, exist_ok=True)
        os.rename(move.source, move.target)
        done_moves.append({**entry, "files_after": count_files(move.target)})
        write_record(root, {**record, "moves": record["moves"] + done_moves})
    record = {**record, "moves": record["moves"] + done_moves}
    for final in renames:
        os.rename(final / OLD_MANIFEST_NAME, final / MANIFEST_NAME)
        record = {**record, "renames": record["renames"] + [{"directory": final.relative_to(root).as_posix()}]}
        write_record(root, record)
    for entry in yaml_paths:
        replace_path_line(root / entry["file"], entry["before"], entry["after"])
        record = {**record, "yaml_paths": record["yaml_paths"] + [entry]}
        write_record(root, record)
    leftovers = remove_empty_old_dirs(root)
    write_record(root, {**record, "leftovers": leftovers})
    return {"moves": done_moves, "renames": rename_records, "yaml_paths": yaml_paths, "leftovers": leftovers}


def run(root: Path, apply: bool) -> list[dict]:
    return run_full(root, apply)["moves"]


def check_revert(root: Path, record: dict) -> None:
    for move in record["moves"]:
        if (root / move["source"]).exists():
            raise FileExistsError(f"original location is occupied: {root / move['source']}")
        if not (root / move["target"]).exists():
            raise FileNotFoundError(f"moved folder is missing: {root / move['target']}")
    for rename in record["renames"]:
        folder = root / rename["directory"]
        if not (folder / MANIFEST_NAME).is_file() or (folder / OLD_MANIFEST_NAME).exists():
            raise FileExistsError(f"cannot undo the rename in {folder}")
    for entry in record["yaml_paths"]:
        match = PATH_LINE.search((root / entry["file"]).read_bytes().decode("utf-8"))
        if match is None or match.group(0) != entry["after"]:
            raise ValueError(f"{root / entry['file']}: the path line no longer matches the record")


def revert(root: Path) -> dict:
    record_path = root / MOVES_RECORD
    if not record_path.is_file():
        raise FileNotFoundError(f"no migration record at {record_path}")
    record = load_record(root)
    check_revert(root, record)
    for entry in reversed(record["yaml_paths"]):
        replace_path_line(root / entry["file"], entry["after"], entry["before"])
    for rename in reversed(record["renames"]):
        folder = root / rename["directory"]
        os.rename(folder / MANIFEST_NAME, folder / OLD_MANIFEST_NAME)
    for move in reversed(record["moves"]):
        (root / move["source"]).parent.mkdir(parents=True, exist_ok=True)
        os.rename(root / move["target"], root / move["source"])
    for name in CREATED_DIRS:
        folder = root / name
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    os.replace(record_path, root / REVERTED_RECORD)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="perform the moves, renames and path rewrites (default: dry run)")
    parser.add_argument("--revert", action="store_true", help="undo an applied migration using sources/migration_moves_v2.json")
    parser.add_argument("--root", type=Path, default=DETECTION_ROOT, help="dataset/detection directory to migrate")
    args = parser.parse_args()
    if args.revert and args.apply:
        parser.error("--apply and --revert cannot be combined")
    if args.revert:
        record = revert(args.root)
        print(f"REVERTED: {len(record['moves'])} moves, {len(record['renames'])} renames, {len(record['yaml_paths'])} path rewrites")
        return
    result = run_full(args.root, apply=args.apply)
    print(("APPLIED" if args.apply else "DRY RUN") + f": {len(result['moves'])} moves, {len(result['renames'])} manifest renames, "
          f"{len(result['yaml_paths'])} data.yaml path rewrites")
    for entry in result["moves"]:
        print(f"{entry['files_before']:>7} -> {entry['files_after']:>7}  {entry['source']}  =>  {entry['target']}")
    for entry in result["renames"]:
        print(f"{'':>20}  {entry['directory']}/{OLD_MANIFEST_NAME}  =>  {MANIFEST_NAME}")
    for entry in result["yaml_paths"]:
        print(f"{'':>20}  {entry['file']}:  {entry['before']}  =>  {entry['after']}")
    if result["leftovers"]:
        print("left in place (not planned): " + ", ".join(result["leftovers"]))
    if not (result["moves"] or result["renames"] or result["yaml_paths"]):
        print("nothing to do (already migrated)")
    if not args.apply and (result["moves"] or result["renames"] or result["yaml_paths"]):
        print("re-run with --apply to perform the migration")


if __name__ == "__main__":
    main()
