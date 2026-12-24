"""Command line entry for migrate_track_dataset.py and validate_track_dataset.py."""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

from safetrajai.paths import PROJECT_ROOT
from safetrajai.track_dataset.migration import (
    DATASET_ID,
    MigrationError,
    MigrationPlan,
    apply_plan,
    build_plan,
    scan_legacy_tree,
)
from safetrajai.track_dataset.reporting import render_migration_report, render_validation_report, validation_json
from safetrajai.track_dataset.validation_runner import ValidationResult, validate_destination, validate_legacy

TRACKING_SCRIPTS = PROJECT_ROOT / "document" / "tracking" / "scripts"
TOOL_SCRIPTS = {
    "migrate_track_dataset.py": TRACKING_SCRIPTS / "migrate" / "migrate_track_dataset.py",
    "validate_track_dataset.py": TRACKING_SCRIPTS / "track_dataset" / "validate_track_dataset.py",
}


def probe_video(path: Path) -> dict[str, float]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    meta = {
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "frame_count": float(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": float(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    capture.release()
    return meta


def read_image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def build_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description="cctv_all8 -> cctv_all8_v1 dataset restructuring (hardlinks only, never deletes)")
    parser.add_argument("--source", type=Path, default=PROJECT_ROOT / "dataset" / "track", help="legacy root containing cctv_all8/ and cctv_all8_subsets/")
    parser.add_argument("--destination", type=Path, default=None, help=f"default: <source>/{DATASET_ID}")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the migration plan and write nothing (default)")
    mode.add_argument("--apply", action="store_true", help="execute the plan; refuses when the destination exists")
    mode.add_argument("--validate", action="store_true", help="read-only validation of the destination (if it exists) or the legacy tree")
    parser.add_argument("--preview-dir", type=Path, default=None, help="dry run: write plan.tsv and generated draft files here (must be outside the destination)")
    parser.add_argument("--compare-source-pairs", action="store_true", help="validate destination: byte-compare every img1 image with its sources/annotations image (reads all images once)")
    parser.add_argument("--raw-video", type=Path, action="append", default=[], help="validate destination: raw recording whose name contains _<14-digit timestamp>_; used to check _1/_2 segment overlap (repeatable)")
    parser.add_argument("--report-dir", type=Path, default=None, help="validate: write validation_report.md/json here")
    return parser


def _raw_by_timestamp(paths: Sequence[Path]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for path in paths:
        match = re.search(r"_(\d{14})_", path.name)
        if match is None:
            raise MigrationError(f"raw video name has no 14-digit timestamp: {path.name}")
        found[match.group(1)] = path
    return found


def _write_preview(plan: MigrationPlan, previewDir: Path) -> None:
    if previewDir.resolve().is_relative_to(plan.destination.resolve()):
        raise MigrationError("preview dir must be outside the destination")
    generated = previewDir / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    lines = []
    for op in plan.ops:
        rel = op.dst.relative_to(plan.destination).as_posix()
        lines.append(f"{op.kind}\t{op.src or ''}\t{rel}")
        if op.kind == "write":
            target = generated / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(op.text or "", encoding="utf-8")
    (previewDir / "plan.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _print_validation(result: ValidationResult, target: str) -> None:
    counts = {severity: sum(1 for f in result.findings if f.severity == severity) for severity in ("error", "warning", "info")}
    print(f"validate {target}: {counts}")
    for finding in result.findings:
        if finding.severity != "info":
            print(f"  [{finding.severity}] {finding.check} {finding.sequence}: {finding.detail}")


def main(argv: Sequence[str] | None = None, prog: str = "migrate_track_dataset.py") -> int:
    args = build_parser(prog).parse_args(argv)
    source = args.source.resolve()
    destination = (args.destination or source / DATASET_ID).resolve()
    try:
        if args.validate:
            if (destination / "dataset.yaml").is_file():
                result, target = validate_destination(destination, probe_video, read_image_size, args.compare_source_pairs, _raw_by_timestamp(args.raw_video) if args.raw_video else None), str(destination)
            else:
                _, result = validate_legacy(source, probe_video, read_image_size)
                target = str(source)
            _print_validation(result, target)
            if args.report_dir:
                args.report_dir.mkdir(parents=True, exist_ok=True)
                (args.report_dir / "validation_report.md").write_text(render_validation_report(result, target), encoding="utf-8")
                (args.report_dir / "validation_report.json").write_text(validation_json(result), encoding="utf-8")
            return 1 if result.error_count else 0

        scan = scan_legacy_tree(source)
        toolFiles = {name: path for name, path in TOOL_SCRIPTS.items() if path.is_file()}
        plan = build_plan(scan, destination, probe_video, toolFiles)
        print(f"plan: {plan.summary}; destination exists: {destination.exists()}; unassigned: {scan.unassigned}")
        if not args.apply:
            if args.preview_dir:
                _write_preview(plan, args.preview_dir)
                print(f"preview written to {args.preview_dir}")
            print("dry run: nothing was written under the destination")
            return 0

        _, preCheck = validate_legacy(source, probe_video, read_image_size)
        blocking = [f for f in preCheck.findings if f.check in {"name_conflict", "split_overlap", "frame_image_mapping", "split_reference"}]
        if blocking:
            raise MigrationError(f"blocking findings in the legacy tree, aborting: {blocking[:3]}")
        done = apply_plan(plan)
        result = validate_destination(destination, probe_video, read_image_size)
        reports = destination / "reports"
        (reports / "migration_report.md").write_text(render_migration_report(plan, scan, done), encoding="utf-8")
        (reports / "validation_report.md").write_text(render_validation_report(result, str(destination)), encoding="utf-8")
        (reports / "validation_report.json").write_text(validation_json(result), encoding="utf-8")
        _print_validation(result, str(destination))
        return 0
    except MigrationError as error:
        print(f"error: {error}")
        return 2
