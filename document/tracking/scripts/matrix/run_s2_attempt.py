"""
Run one S2 attempt for a matrix combo: grid search of one class, a full evaluation of the candidate, the accept decision.

An attempt tunes ONE class with the Re-ID BoTSORT grid search (only the thresholds in --params-subset, everything else
including the Re-ID weights stays as in the combo config), writes a candidate config with the best parameters, runs the full
6-sequence evaluation on it and compares it with the ORIGINAL result of the combo (decide_s2). Accepted parameters become the
starting point of the next attempt. --finalize copies the accepted config to config/tracking/matrix/accepted/<combo>.yaml.
Uses the GPU, so it needs --approved. At most 8 attempts per combo.
"""

import argparse
import copy
import csv
import json
import math
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import yaml

from safetrajai.matrix.configs import MODEL_MATRIX_ROOT
from safetrajai.matrix.report import latest_results
from safetrajai.matrix.runner import MatrixRunError, check_free_space, run_track_eval, scores_for_config
from safetrajai.matrix.s2 import MAX_ATTEMPTS, S2Error, attempts_used, decide_s2, record_trial, write_accepted_config
from safetrajai.paths import PROJECT_ROOT

GRID_SCRIPT = PROJECT_ROOT / "document" / "tracking" / "scripts" / "grid_search" / "grid_search_botsort_reid.py"
DEFAULT_ACCEPTED_DIR = PROJECT_ROOT / "config" / "tracking" / "matrix" / "accepted"
DEFAULT_SUBSET = "match_thresh,second_match_thresh,unconfirmed_match_thresh"
SUPPORTED_COLUMNS = ("botsort_native", "botsort_dinov2")
DEFAULT_MIN_FREE_GB = 20.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True, help="matrix run id (its configs and results.jsonl are the starting point)")
    parser.add_argument("--combo", required=True, help="combo id, e.g. yolo11x_base__botsort_dinov2")
    parser.add_argument("--target-class", help="class to tune (default: the not-yet-tried class with the lowest HOTA)")
    parser.add_argument("--params-subset", default=DEFAULT_SUBSET, help="parameters the grid search may change")
    parser.add_argument("--output-root", type=Path, default=MODEL_MATRIX_ROOT, help="folder holding the matrix run folders")
    parser.add_argument("--accepted-dir", type=Path, default=DEFAULT_ACCEPTED_DIR, help="where --finalize writes the accepted config")
    parser.add_argument("--python", default=sys.executable, help="python used for the grid search and track_eval.py")
    parser.add_argument("--min-free-gb", type=float, default=DEFAULT_MIN_FREE_GB, help="stop if the disk has less free space than this")
    parser.add_argument("--approved", action="store_true", help="the user has approved this GPU run (required unless --dry-run/--finalize)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    parser.add_argument("--finalize", action="store_true", help="write the accepted config file instead of running an attempt")
    return parser.parse_args(argv)


def resolve_frame_rate(setting: Any, read_fps: Callable[[], float]) -> int:
    if isinstance(setting, str) and setting.strip().lower() == "auto":
        return round(read_fps())
    return int(setting)


def first_video_fps(config: dict[str, Any]) -> float:
    root = Path(config["paths"]["OUTPUT_ROOT"])
    root = root if root.is_absolute() else PROJECT_ROOT / root
    videos = sorted(root.glob("annotations_all8/*/*.mp4"))
    if not videos:
        raise SystemExit(f"frame_rate is auto but no stage1 video was found under {root}")
    capture = cv2.VideoCapture(str(videos[0]))
    try:
        return capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()


def best_grid_row(csv_path: Path) -> tuple[float, dict[str, Any]] | None:
    if not csv_path.is_file():
        return None
    best: tuple[float, dict[str, Any]] | None = None
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            score = float(row["score"])
            if math.isfinite(score) and (best is None or score > best[0]):
                best = (score, json.loads(row["params"]))
    return best


def run_grid_command(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode != 0:
        raise MatrixRunError(f"grid search exited with code {result.returncode}; see {log_path}")


def pick_target_class(reference: dict[str, Any], tried: set[str], requested: str | None) -> str:
    if requested:
        return requested
    ranked = sorted((values["HOTA"], name) for name, values in reference["per_class"].items() if values.get("HOTA") is not None and name not in tried)
    if not ranked:
        raise SystemExit("every class with ground truth has already been tried for this combo")
    return ranked[0][1]


def finalize(args: argparse.Namespace, combo_dir: Path) -> None:
    best_path = combo_dir / "best_config.yaml"
    if not best_path.is_file():
        raise SystemExit(f"no accepted attempt for {args.combo}: {best_path} does not exist")
    config = yaml.safe_load(best_path.read_text(encoding="utf-8"))
    try:
        target = write_accepted_config(args.accepted_dir, args.combo, config)
    except S2Error as error:
        raise SystemExit(str(error))
    print(f"accepted config written: {target}")


def main(
    argv: list[str] | None = None,
    *,
    run_grid: Callable[[list[str], Path], None] = run_grid_command,
    run_combo: Callable[[Path, Path], None] | None = None,
    read_scores: Callable[[Path], dict] = scores_for_config,
) -> None:
    args = parse_args(argv)
    run_dir = args.output_root / args.run_id
    combo_dir = run_dir / "s2" / args.combo
    if args.finalize:
        finalize(args, combo_dir)
        return

    column = args.combo.split("__", 1)[1] if "__" in args.combo else ""
    if column not in SUPPORTED_COLUMNS:
        raise SystemExit(f"combo {args.combo} is not supported: S2 attempts need a Re-ID BoTSORT combo ({', '.join(SUPPORTED_COLUMNS)})")
    record = latest_results(run_dir / "results.jsonl").get(args.combo)
    if record is None or record.get("status") != "done":
        raise SystemExit(f"no finished result for {args.combo} in {run_dir / 'results.jsonl'}")
    reference = record["scores"]

    state_path, trials_path = run_dir / "s2_state.json", run_dir / "s2_trials.jsonl"
    attempt_number = attempts_used(state_path, args.combo) + 1
    if attempt_number > MAX_ATTEMPTS:
        raise SystemExit(f"{args.combo} has used all {MAX_ATTEMPTS} attempts; S2 is finished for this combo")
    tried = {json.loads(line)["target_class"] for line in trials_path.read_text(encoding="utf-8").splitlines() if json.loads(line)["combo_id"] == args.combo} if trials_path.is_file() else set()
    target_class = pick_target_class(reference, tried, args.target_class)

    original_path = run_dir / "configs" / f"{args.combo}.yaml"
    best_path = combo_dir / "best_config.yaml"
    start_path = best_path if best_path.is_file() else original_path
    start = yaml.safe_load(start_path.read_text(encoding="utf-8"))
    original_output_root = yaml.safe_load(original_path.read_text(encoding="utf-8"))["paths"]["OUTPUT_ROOT"]
    tracking = start["tracking_params"]
    frame_rate = resolve_frame_rate(tracking["frame_rate"], lambda: first_video_fps(start))

    attempt_dir = combo_dir / f"attempt_{attempt_number}"
    result_csv = attempt_dir / "grid.csv"
    command = [
        args.python, str(GRID_SCRIPT), "--config", str(start_path), "--target-class", target_class, "--tracker", "botsort",
        "--params-subset", args.params_subset, "--imgsz", str(tracking["imgsz"]), "--iou", str(tracking["iou"]),
        "--frame_rate", str(frame_rate), "--output-root", str(attempt_dir / "grid"), "--result-csv", str(result_csv),
    ]
    print(f"combo     : {args.combo}\nattempt   : {attempt_number} of {MAX_ATTEMPTS}\nclass     : {target_class}\nstart from: {start_path}")
    print(f"grid      : {args.params_subset} (imgsz {tracking['imgsz']}, iou {tracking['iou']}, frame_rate {frame_rate})")
    if args.dry_run:
        return
    if not args.approved:
        raise SystemExit("not approved: an S2 attempt uses the GPU; pass --approved only after the user has agreed")
    try:
        check_free_space(args.output_root, args.min_free_gb)
    except MatrixRunError as error:
        raise SystemExit(str(error))

    started = time.monotonic()
    attempt_dir.mkdir(parents=True, exist_ok=True)
    base_record = {"combo_id": args.combo, "target_class": target_class, "params_subset": args.params_subset.split(",")}
    try:
        run_grid(command, attempt_dir / "grid.log")
        best = best_grid_row(result_csv)
    except MatrixRunError as error:
        best = None
        print(f"grid search failed: {error}")
    if best is None:
        outcome = record_trial(state_path, trials_path, {**base_record, "params": None, "accepted": False,
                                                          "failed_conditions": ["grid_search_failed"], "elapsed_s": round(time.monotonic() - started, 1)})
        print(f"attempt {outcome['attempt']}: grid search produced no usable score; recorded as not accepted")
        return
    grid_score, best_params = best

    candidate = copy.deepcopy(start)
    candidate["class_tracking"]["class_tracking_params"][target_class].update(best_params)
    candidate["paths"]["OUTPUT_ROOT"] = str(attempt_dir / "track_eval")
    candidate_path = attempt_dir / "candidate.yaml"
    candidate_path.write_text(yaml.safe_dump(candidate, sort_keys=False, allow_unicode=True), encoding="utf-8")
    if run_combo is not None:
        run_combo(candidate_path, attempt_dir / "evaluate.log")
    else:
        run_track_eval(candidate_path, attempt_dir / "evaluate.log", python=args.python)
    candidate_scores = read_scores(candidate_path)

    decision = decide_s2(candidate_scores, reference)
    outcome = record_trial(state_path, trials_path, {
        **base_record, "params": best_params, "grid_score": grid_score, "scores": candidate_scores,
        "accepted": decision["accepted"], "failed_conditions": decision["failed_conditions"],
        "combined_gain": decision["combined_gain"], "idsw_delta": decision["idsw_delta"], "class_drops": decision["class_drops"],
        "candidate_config": str(candidate_path), "elapsed_s": round(time.monotonic() - started, 1),
    })
    if decision["accepted"]:
        candidate["paths"]["OUTPUT_ROOT"] = original_output_root
        combo_dir.mkdir(parents=True, exist_ok=True)
        best_path.write_text(yaml.safe_dump(candidate, sort_keys=False, allow_unicode=True), encoding="utf-8")
    verdict = "ACCEPTED" if decision["accepted"] else f"not accepted ({', '.join(decision['failed_conditions'])})"
    print(f"attempt {outcome['attempt']}: {target_class} {json.dumps(best_params)} -> HOTA {candidate_scores['overall']['HOTA']:.4f} "
          f"(gain {decision['combined_gain']:+.4f}), IDSW {candidate_scores['overall']['IDSW']} ({decision['idsw_delta']:+d}): {verdict}")


if __name__ == "__main__":
    main()
