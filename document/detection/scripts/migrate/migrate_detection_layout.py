"""Migrate dataset/detection/ from the function-based layout to the version-based layout.

Before                              After
  exports/ft_*        -> ft_*                   (each a self-contained YOLO dataset)
  exports/temp/*      -> temp/*                 (quarantined versions)
  human/fair_val      -> eval/fair_val
  refine/refine_val   -> eval/refine_val
  human/cvat_backups  -> sources/cvat_backups
  human/review        -> sources/review
  refine/human_labels -> sources/human_labels
  pseudo              -> sources/pseudo

Only same-disk directory renames (os.rename); nothing is copied, deleted or read. The default is a dry run.
Old directories that end up empty are removed with rmdir; anything unplanned that remains is only reported.

    python document/detection/scripts/migrate/migrate_detection_layout.py                # dry run, prints the plan and file counts
    python document/detection/scripts/migrate/migrate_detection_layout.py --apply        # perform the moves, write sources/migration_moves.json
"""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

from safetrajai.detection_layout import DETECTION_ROOT

MOVES_RECORD = Path("sources") / "migration_moves.json"
LEGACY_DIRS = ("exports/temp", "exports", "human", "refine", "pseudo")


@dataclass(frozen=True)
class Move:
    source: Path
    target: Path


def plan_moves(root: Path) -> list[Move]:
    moves: list[Move] = []
    exports = root / "exports"
    if exports.is_dir():
        for entry in sorted(exports.iterdir()):
            if entry.name != "temp":
                moves.append(Move(entry, root / entry.name))
                continue
            for item in sorted(entry.iterdir()):
                target = root / "temp" / ("DO_NOT_USE_exports_legacy.md" if item.name == "DO_NOT_USE.md" else item.name)
                moves.append(Move(item, target))
    fixed = (
        ("human/fair_val", "eval/fair_val"),
        ("refine/refine_val", "eval/refine_val"),
        ("human/cvat_backups", "sources/cvat_backups"),
        ("human/review", "sources/review"),
        ("refine/human_labels", "sources/human_labels"),
        ("pseudo", "sources/pseudo"),
    )
    moves.extend(Move(root / source, root / target) for source, target in fixed if (root / source).exists())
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
        if move.source.stat().st_dev != (move.target.parent if move.target.parent.exists() else root).stat().st_dev:
            raise OSError(f"not on the same disk: {move.source}")


def remove_empty_legacy_dirs(root: Path) -> list[str]:
    leftovers: list[str] = []
    for name in LEGACY_DIRS:
        path = root / name
        if not path.is_dir():
            continue
        if any(path.iterdir()):
            leftovers.extend(sorted(child.relative_to(root).as_posix() for child in path.iterdir()))
        else:
            path.rmdir()
    return leftovers


def run(root: Path, apply: bool) -> list[dict]:
    moves = plan_moves(root)
    check_plan(root, moves)
    records = []
    for move in moves:
        before = count_files(move.source)
        record = {"source": move.source.relative_to(root).as_posix(), "target": move.target.relative_to(root).as_posix(), "files_before": before}
        if apply:
            move.target.parent.mkdir(parents=True, exist_ok=True)
            os.rename(move.source, move.target)
            record["files_after"] = count_files(move.target)
        else:
            record["files_after"] = before
        records.append(record)
    if apply and records:
        leftovers = remove_empty_legacy_dirs(root)
        (root / MOVES_RECORD).parent.mkdir(parents=True, exist_ok=True)
        (root / MOVES_RECORD).write_text(json.dumps({"moves": records, "leftovers": leftovers}, indent=2, ensure_ascii=False), encoding="utf-8")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="perform the moves (default: dry run)")
    parser.add_argument("--root", type=Path, default=DETECTION_ROOT, help="dataset/detection directory to migrate")
    args = parser.parse_args()
    records = run(args.root, apply=args.apply)
    print(("APPLIED" if args.apply else "DRY RUN") + f": {len(records)} moves")
    for record in records:
        print(f"{record['files_before']:>7} -> {record['files_after']:>7}  {record['source']}  =>  {record['target']}")
    if not records:
        print("nothing to move (already migrated)")
    if not args.apply and records:
        print("re-run with --apply to perform the moves")


if __name__ == "__main__":
    main()
