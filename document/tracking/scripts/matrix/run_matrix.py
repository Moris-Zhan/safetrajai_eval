"""
Run the generated matrix configs one at a time (stage1 tracking + stage2 TrackEval) and record each result.

Needs a passed parity gate (runs/tracking/model_matrix/parity.json) and an explicit --approved: running the matrix or a
smoke test uses the GPU and needs the user's go-ahead. Results go to <run_id>/results.jsonl, one line per attempt; a
failed combo is recorded and the others keep running, and running the command again skips the combos already done.
"""

import argparse
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

from safetrajai.matrix.configs import MODEL_MATRIX_ROOT, list_combos
from safetrajai.matrix.definition import MatrixDefinitionError, load_matrix_definition
from safetrajai.matrix.runner import (
    MatrixRunError,
    check_free_space,
    check_parity,
    latest_statuses,
    pending_combos,
    run_matrix,
    run_track_eval,
    scores_for_config,
)
from safetrajai.paths import PROJECT_ROOT

DEFAULT_MATRIX = PROJECT_ROOT / "config" / "tracking" / "matrix" / "detector_reid_matrix.yaml"
DEFAULT_MIN_FREE_GB = 20.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True, help="run directory created by generate_matrix_configs.py")
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX, help="matrix definition YAML")
    parser.add_argument("--output-root", type=Path, default=MODEL_MATRIX_ROOT, help="parent of the run directory (also holds parity.json)")
    parser.add_argument("--only", nargs="+", metavar="COMBO_ID", help="run only these combo ids (smoke test)")
    parser.add_argument("--approved", action="store_true", help="the user has approved this run (required unless --dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and the parity status without running anything")
    parser.add_argument("--python", default=sys.executable, help="python used to run track_eval.py (default: the current one)")
    parser.add_argument("--min-free-gb", type=float, default=DEFAULT_MIN_FREE_GB, help="stop before a combo if the disk has less free space than this")
    return parser.parse_args(argv)


def select_combos(args: argparse.Namespace) -> list[tuple[str, Path]]:
    try:
        definition = load_matrix_definition(args.matrix)
    except MatrixDefinitionError as error:
        raise SystemExit(str(error))
    config_dir = args.output_root / args.run_id / "configs"
    if not config_dir.is_dir():
        raise SystemExit(f"no configs found for run {args.run_id!r}: {config_dir}; run generate_matrix_configs.py first")

    known = [combo.combo_id for combo in list_combos(definition)]
    if args.only:
        unknown = sorted(set(args.only) - set(known))
        if unknown:
            raise SystemExit(f"unknown combo ids: {unknown}")
        known = [combo_id for combo_id in known if combo_id in set(args.only)]
    pairs = [(combo_id, config_dir / f"{combo_id}.yaml") for combo_id in known]
    missing = [path.name for _, path in pairs if not path.is_file()]
    if missing:
        raise SystemExit(f"configs missing in {config_dir}: {missing}")
    return pairs


def parity_status(parity_path: Path) -> str:
    try:
        check_parity(parity_path)
    except MatrixRunError as error:
        return f"NOT passed ({error})"
    return "passed"


def main(
    argv: list[str] | None = None,
    *,
    run_combo: Callable[[Path, Path], None] | None = None,
    read_scores: Callable[[Path], dict] = scores_for_config,
) -> None:
    args = parse_args(argv)
    combos = select_combos(args)
    run_dir = args.output_root / args.run_id
    results_path = run_dir / "results.jsonl"
    parity_path = args.output_root / "parity.json"
    pending = pending_combos(combos, latest_statuses(results_path))

    print(f"run id        : {args.run_id}")
    print(f"combos        : {len(combos)} selected, {len(combos) - len(pending)} already done, {len(pending)} to run")
    print(f"parity gate   : {parity_status(parity_path)}")
    print(f"disk          : {shutil.disk_usage(args.output_root).free / 1e9:.1f} GB free (stops below {args.min_free_gb:g} GB)")
    if args.dry_run:
        for combo_id, _ in pending:
            print(f"  {combo_id}")
        return

    if not args.approved:
        raise SystemExit("not approved: running the matrix uses the GPU; pass --approved only after the user has agreed")
    try:
        check_parity(parity_path)
    except MatrixRunError as error:
        raise SystemExit(str(error))
    if not pending:
        print("nothing to run: every selected combo is already done")
        return

    def run_one(config_path: Path) -> None:
        position = [combo_id for combo_id, _ in pending].index(config_path.stem) + 1
        print(f"[{position}/{len(pending)}] {config_path.stem}", flush=True)
        log_path = run_dir / "logs" / f"{config_path.stem}.log"
        if run_combo is not None:
            run_combo(config_path, log_path)
        else:
            run_track_eval(config_path, log_path, python=args.python)

    try:
        records = run_matrix(
            combos, results_path, run_one, read_scores,
            before_each=lambda: check_free_space(args.output_root, args.min_free_gb),
        )
    except MatrixRunError as error:
        raise SystemExit(str(error))
    failed = [record["combo_id"] for record in records if record["status"] == "failed"]
    total = sum(record["elapsed_s"] for record in records)
    print(f"finished: {len(records) - len(failed)} done, {len(failed)} failed, {total:.0f}s total; results in {results_path}")
    if failed:
        raise SystemExit(f"{len(failed)} combo(s) failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
