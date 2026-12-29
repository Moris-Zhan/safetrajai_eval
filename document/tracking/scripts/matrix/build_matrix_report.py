"""
Build the matrix report (markdown, a HOTA heatmap and a mAP-versus-HOTA scatter plot) from a finished matrix run.

Reads <output-root>/<run-id>/results.jsonl, <output-root>/parity.json, the optional <output-root>/<run-id>/s2_trials.jsonl,
the detection cache manifests and the detection fair_val mAP50-95 files (same source as the README detection table).
Failed and not-run combos are printed as words, never as zero. An existing report is never overwritten.
"""

import argparse
import importlib.util
import json
from datetime import date
from pathlib import Path
from typing import Any

from safetrajai.matrix.configs import MODEL_MATRIX_ROOT, list_combos
from safetrajai.matrix.definition import MatrixDefinitionError, load_matrix_definition
from safetrajai.matrix.report import (
    COLUMNS,
    latest_results,
    render_heatmap_svg,
    render_markdown,
    render_scatter_svg,
    result_rows,
)
from safetrajai.paths import PROJECT_ROOT

DEFAULT_MATRIX = PROJECT_ROOT / "config" / "tracking" / "matrix" / "detector_reid_matrix.yaml"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "document" / "tracking" / "reports"
DEFAULT_FINETUNE_ROOT = PROJECT_ROOT / "runs" / "detection" / "finetune"
EVAL_REPORT_SCRIPT = PROJECT_ROOT / "document" / "detection" / "scripts" / "train" / "build_eval_report.py"
UNKNOWN = "未知"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True, help="matrix run id (the folder name under --output-root)")
    parser.add_argument("--date", default=date.today().isoformat(), help="report date used in the file names (default: today)")
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX, help="matrix definition YAML")
    parser.add_argument("--output-root", type=Path, default=MODEL_MATRIX_ROOT, help="where run folders and parity.json live")
    parser.add_argument("--cache-root", type=Path, help="detection cache root (default: cache.root of the definition)")
    parser.add_argument("--finetune-root", type=Path, default=DEFAULT_FINETUNE_ROOT, help="folder holding the detection eval JSON files")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR, help="where the report and figures are written")
    return parser.parse_args(argv)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_eval_report_module() -> Any:
    spec = importlib.util.spec_from_file_location("build_eval_report_for_matrix", EVAL_REPORT_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fair_val_map(finetune_root: Path, detector_id: str) -> float | None:
    eval_report = load_eval_report_module()
    relative = eval_report.SCORE_FILES_83.get(detector_id)
    if relative is None:
        return None
    try:
        scores = eval_report.load_eval_scores(finetune_root / relative)
    except (KeyError, StopIteration, TypeError):
        return None
    return None if scores is None else scores["fair_val"]["map50_95"]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        definition = load_matrix_definition(args.matrix)
    except MatrixDefinitionError as error:
        raise SystemExit(str(error))

    run_dir = args.output_root / args.run_id
    results = latest_results(run_dir / "results.jsonl")
    if not results:
        raise SystemExit(f"no results found: {run_dir / 'results.jsonl'}")
    base_name = f"{args.date}-detector-reid-tracking-matrix"
    report_path = args.reports_dir / f"{base_name}.md"
    heatmap_path = args.reports_dir / f"{base_name}-heatmap.svg"
    scatter_path = args.reports_dir / f"{base_name}-scatter.svg"
    existing = [path for path in (report_path, heatmap_path, scatter_path) if path.exists()]
    if existing:
        raise SystemExit(f"report exists, refusing to overwrite: {existing[0]}")

    rows = result_rows([combo.combo_id for combo in list_combos(definition)], results)
    cache_root = args.cache_root or PROJECT_ROOT / definition.cache_root
    facts: dict[str, dict[str, str]] = {}
    map_scores: dict[str, float | None] = {}
    for detector_id, spec in definition.detectors.items():
        manifest = read_json(cache_root / detector_id / "manifest.json") or {}
        facts[detector_id] = {
            "ultralytics": manifest.get("ultralytics_version", UNKNOWN),
            "environment": manifest.get("conda_env", Path(spec.python).parts[-3]),
        }
        map_scores[detector_id] = fair_val_map(args.finetune_root, detector_id)

    trials_path = run_dir / "s2_trials.jsonl"
    s2_trials = [json.loads(line) for line in trials_path.read_text(encoding="utf-8").splitlines()] if trials_path.is_file() else []
    text = render_markdown(
        run_id=args.run_id, report_date=args.date, rows=rows, parity=read_json(args.output_root / "parity.json"),
        s2_trials=s2_trials, detector_facts=facts, map_scores=map_scores,
    )

    detectors = list(definition.detectors)
    best_hota = {d: max((r["hota"] for r in rows if r["detector"] == d and r["status"] == "done"), default=None) for d in detectors}
    points = [(d, None if map_scores[d] is None else map_scores[d] * 100, best_hota[d]) for d in detectors if best_hota[d] is not None]

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    render_heatmap_svg(rows, detectors, heatmap_path)
    omitted = render_scatter_svg(points, scatter_path)
    report_path.write_text(text, encoding="utf-8")
    print(f"report  : {report_path}")
    print(f"heatmap : {heatmap_path}")
    print(f"scatter : {scatter_path}" + (f" (left out, no mAP: {', '.join(omitted)})" if omitted else ""))
    print(f"columns : {', '.join(COLUMNS)}")


if __name__ == "__main__":
    main()
