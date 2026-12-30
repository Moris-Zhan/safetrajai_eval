#!/usr/bin/env python3
"""
Catch-up judgement of a detector against the reference detector (openspec change detection-v3-training-acceptance).

A candidate passes when, on evaluation files written by eval_finetune.py with the SAME Ultralytics version:
  - fair_val mAP50-95 is at least the reference's minus 0.02, and
  - on refine_val every class's mAP50 is at least the reference's minus 0.05 (classes without ground truth are skipped).
The tune set is only reported. Different or unknown Ultralytics versions are refused: the same weights score very
differently across versions, so such a comparison would not mean anything.

Exit code: 0 a judgement was written (passed or not), 2 refused (nothing written).

Usage:
    python document/detection/scripts/train/accept_catch_up.py \
        --candidate yolo11x_coco=runs/detection/finetune/bench/yolo11x_coco__v3_s0/eval.json \
        --reference yolo11x_base=runs/detection/finetune/v3/baseline/eval_8.3.141.json \
        --out runs/detection/finetune/v3/judgements/yolo11x_coco__v3_s0.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Optional, Sequence

FAIR_MARGIN = 0.02
CLASS_MARGIN = 0.05
EPS = 1e-9
UNKNOWN_VERSIONS = (None, "", "unknown")


def load_scores(eval_json: Path, name: str, imgsz: str) -> dict:
    """The scores of one weights entry of an eval_finetune.py --sets file, in the shape decide_catch_up reads."""
    entries = json.loads(eval_json.read_text(encoding="utf-8"))
    if name not in entries:
        raise ValueError(f"{eval_json} has no entry {name!r} (found: {sorted(entries)})")
    entry = entries[name]
    if imgsz not in entry["sizes"]:
        raise ValueError(f"{eval_json}: {name} was not evaluated at imgsz {imgsz} (found: {sorted(entry['sizes'])})")
    sets = entry["sizes"][imgsz]
    return {"ultralytics": entry.get("ultralytics"), "weights": entry["weights"],
            "fair_val": {"map50_95": sets["fair_val"]["all"]["map50_95"], "map50": sets["fair_val"]["all"]["map50"]},
            "refine_val": {"per_class_map50": sets["refine_val"]["all"]["per_class_ap50"]},
            "tune": {"map50_95": sets["tune"]["all"]["map50_95"], "map50": sets["tune"]["all"]["map50"]}}


def decide_catch_up(candidate: Mapping, reference: Mapping) -> dict:
    """Judgement of one candidate against the reference; both are the dicts load_scores returns."""
    version = candidate.get("ultralytics")
    if version in UNKNOWN_VERSIONS or reference.get("ultralytics") in UNKNOWN_VERSIONS:
        raise ValueError(f"Ultralytics version unknown (candidate {version!r}, reference {reference.get('ultralytics')!r})")
    if version != reference["ultralytics"]:
        raise ValueError(f"different Ultralytics versions: candidate {version}, reference {reference['ultralytics']}")
    fair_delta = candidate["fair_val"]["map50_95"] - reference["fair_val"]["map50_95"]
    deltas: dict[str, float] = {}
    for name, ref_value in reference["refine_val"]["per_class_map50"].items():
        if ref_value is None:
            continue
        cand_value = candidate["refine_val"]["per_class_map50"].get(name)
        if cand_value is None:
            raise ValueError(f"class {name} has a reference score but the candidate has none")
        deltas[name] = cand_value - ref_value
    if not deltas:
        raise ValueError("no comparable class on refine_val")
    below = {name: delta for name, delta in deltas.items() if delta < -CLASS_MARGIN - EPS}
    checks = {
        "fair_val_total": {"passed": fair_delta >= -FAIR_MARGIN - EPS, "value": fair_delta, "threshold": -FAIR_MARGIN},
        "refine_val_classes": {"passed": not below, "value": min(deltas.values()), "threshold": -CLASS_MARGIN,
                               "classes": below, "compared": sorted(deltas)}}
    failed = [name for name, check in checks.items() if not check["passed"]]
    return {"passed": not failed, "failed": failed, "checks": checks, "ultralytics": version,
            "reported": {"tune": {"map50_95": candidate["tune"]["map50_95"] - reference["tune"]["map50_95"],
                                  "map50": candidate["tune"]["map50"] - reference["tune"]["map50"]}}}


def parse_pair(item: str) -> tuple[str, Path]:
    name, separator, path = item.partition("=")
    if not separator or not name or not Path(path).exists():
        raise ValueError(f"bad argument {item!r} (expected name=existing_eval_json)")
    return name, Path(path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", required=True, help="name=eval.json of the candidate")
    parser.add_argument("--reference", required=True, help="name=eval.json of the reference detector")
    parser.add_argument("--out", type=Path, required=True, help="judgement file to create (never overwritten)")
    parser.add_argument("--imgsz", default="640")
    args = parser.parse_args(argv)
    try:
        candidate_name, candidate_file = parse_pair(args.candidate)
        reference_name, reference_file = parse_pair(args.reference)
        candidate = load_scores(candidate_file, candidate_name, args.imgsz)
        reference = load_scores(reference_file, reference_name, args.imgsz)
        decision = decide_catch_up(candidate, reference)
        judgement = {**decision, "imgsz": args.imgsz,
                     "candidate": {"name": candidate_name, "eval": str(candidate_file), "weights": candidate["weights"]},
                     "reference": {"name": reference_name, "eval": str(reference_file), "weights": reference["weights"]},
                     "thresholds": {"fair_val_map50_95": FAIR_MARGIN, "refine_val_class_map50": CLASS_MARGIN},
                     "decided_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(judgement, indent=1, ensure_ascii=False))
    except (ValueError, KeyError, FileExistsError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    print(f"{candidate_name}: {'PASSED' if judgement['passed'] else 'NOT PASSED'} "
          f"{judgement['failed'] or ''} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
