"""
Parity gate for the detection cache: run the same tracking scenario with live detections and with the cached ones.

The gate passes only when the combined HOTA and every per-class HOTA differ by at most 0.01 points (0-100 scale). The result is
written to <output-root>/parity.json, which run_matrix.py requires before it starts. A failed or crashed attempt is recorded too.
Needs a built cache (export_det_cache.py) and --approved, because the two tracking runs use the GPU.
"""

import argparse
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import yaml

from safetrajai.matrix.configs import MODEL_MATRIX_ROOT
from safetrajai.matrix.definition import MatrixDefinitionError, load_matrix_definition
from safetrajai.matrix.parity import build_parity_configs, compare_scores, write_parity_record
from safetrajai.matrix.runner import MatrixRunError, check_free_space, run_track_eval, scores_for_config
from safetrajai.paths import PROJECT_ROOT

DEFAULT_MATRIX = PROJECT_ROOT / "config" / "tracking" / "matrix" / "detector_reid_matrix.yaml"
DEFAULT_MIN_FREE_GB = 20.0
ERROR_SUMMARY_CHARS = 500
CODE_PATHS = ("utils", "document", "config", "track_eval.py")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector", default="yolo11x_base", help="detector id whose cache is checked (default: yolo11x_base)")
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX, help="matrix definition YAML")
    parser.add_argument("--output-root", type=Path, default=MODEL_MATRIX_ROOT, help="where parity.json and the attempt folders go")
    parser.add_argument("--cache-root", type=Path, help="detection cache root (default: cache.root of the definition)")
    parser.add_argument("--python", default=None, help="python used to run track_eval.py (default: the current one)")
    parser.add_argument("--approved", action="store_true", help="the user has approved this GPU run (required unless --dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit without running anything")
    parser.add_argument("--min-free-gb", type=float, default=DEFAULT_MIN_FREE_GB, help="stop if the disk has less free space than this")
    return parser.parse_args(argv)


def code_revision() -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        changed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS],
            cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{head}+uncommitted" if changed else head


def main(
    argv: list[str] | None = None,
    *,
    run_combo: Callable[[Path, Path], None] | None = None,
    read_scores: Callable[[Path], dict] = scores_for_config,
) -> None:
    args = parse_args(argv)
    try:
        definition = load_matrix_definition(args.matrix)
    except MatrixDefinitionError as error:
        raise SystemExit(str(error))
    if args.detector not in definition.detectors:
        raise SystemExit(f"unknown detector {args.detector!r}; known: {sorted(definition.detectors)}")

    cache_root = args.cache_root or PROJECT_ROOT / definition.cache_root
    if not (cache_root / args.detector / "manifest.json").is_file():
        raise SystemExit(f"detection cache not found: {cache_root / args.detector}; run export_det_cache.py --detector {args.detector} first")

    attempt_dir = args.output_root / "parity" / f"attempt_{datetime.now():%Y%m%d_%H%M%S}"
    record_path = args.output_root / "parity.json"
    print(f"detector     : {args.detector}")
    print(f"cache        : {cache_root / args.detector}")
    print(f"attempt dir  : {attempt_dir}")
    print("runs         : live, then cache (botsort_reid_timm base, Re-ID off)")
    if args.dry_run:
        return
    if not args.approved:
        raise SystemExit("not approved: the parity gate uses the GPU; pass --approved only after the user has agreed")

    args.output_root.mkdir(parents=True, exist_ok=True)
    try:
        check_free_space(args.output_root, args.min_free_gb)
    except MatrixRunError as error:
        raise SystemExit(str(error))

    python = args.python or sys.executable
    history_path = args.output_root / "parity_history.jsonl"
    base = yaml.safe_load((PROJECT_ROOT / definition.base_configs["botsort"]).read_text(encoding="utf-8"))
    configs = dict(zip(("live", "cache"), build_parity_configs(base, definition, args.detector, cache_root, attempt_dir)))
    config_dir = attempt_dir / "configs"
    config_dir.mkdir(parents=True)
    paths = {name: config_dir / f"{name}.yaml" for name in configs}
    for name, config in configs.items():
        paths[name].write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")

    header = {
        "detector": args.detector,
        "base_config": definition.base_configs["botsort"],
        "attempt_dir": str(attempt_dir),
        "code_revision": code_revision(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    results: dict[str, dict] = {}
    elapsed: dict[str, float] = {}
    for name in ("live", "cache"):
        print(f"running {name} ...", flush=True)
        started = time.monotonic()
        try:
            log_path = attempt_dir / "logs" / f"{name}.log"
            if run_combo is not None:
                run_combo(paths[name], log_path)
            else:
                run_track_eval(paths[name], log_path, python=python)
            results[name] = read_scores(paths[name])
        except Exception as error:
            message = f"{name}: {type(error).__name__}: {error}"[-ERROR_SUMMARY_CHARS:]
            write_parity_record(record_path, history_path, {**header, "passed": False, "error": message})
            raise SystemExit(f"parity gate did not finish ({message}); recorded in {record_path}")
        elapsed[name] = round(time.monotonic() - started, 1)

    comparison = compare_scores(results["live"], results["cache"])
    record = {
        **header,
        **comparison,
        "live": {"config": str(paths["live"]), "elapsed_s": elapsed["live"], "overall": results["live"]["overall"]},
        "cache": {"config": str(paths["cache"]), "elapsed_s": elapsed["cache"], "overall": results["cache"]["overall"]},
    }
    write_parity_record(record_path, history_path, record)

    combined = comparison["combined"]
    print(f"combined HOTA: live {combined['live']} cache {combined['cache']} gap {combined['gap']}")
    for class_name, values in comparison["per_class"].items():
        print(f"  {class_name:12s} live {values['live']} cache {values['cache']} gap {values['gap']}")
    print(f"elapsed      : live {elapsed['live']}s, cache {elapsed['cache']}s; record: {record_path}")
    if not comparison["passed"]:
        raise SystemExit(f"parity gate FAILED: gap above {comparison['threshold']} for {', '.join(comparison['failures'])}; details in {record_path}")
    print("parity gate PASSED")


if __name__ == "__main__":
    main()
