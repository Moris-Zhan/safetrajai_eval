"""Read per-class and overall tracking scores from stage2 TrackEval summaries, always on a 0-100 scale.

Overall scores follow the convention already used by the refinement and Re-ID acceptance reports: HOTA, DetA and AssA
are averaged over classes and sequences weighted by ground-truth boxes, IDSW is summed, and IDF1 is recomputed from the
summed IDTP, IDFN and IDFP. TrackEval's own cross-sequence combination is not available because stage2 evaluates one
sequence and one class per run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from safetrajai.reid.acceptance import parse_summary

Scale = Literal["unit", "percent"]

RATE_METRICS = ("HOTA", "DetA", "AssA", "IDF1")
REQUIRED_METRICS = ("HOTA", "DetA", "AssA", "IDSW", "IDTP", "IDFN", "IDFP", "GT_Dets")


class ScoreReadError(ValueError):
    """A stage2 summary is missing, unreadable or lacks a metric the matrix needs."""


def to_percent_scale(value: float, source: Scale) -> float:
    if source == "percent":
        return value
    if source == "unit":
        return value * 100
    raise ValueError(f"source scale must be 'unit' or 'percent', got {source!r}")


def normalize_metrics(metrics: Mapping[str, float], source: Scale) -> dict[str, float]:
    return {name: to_percent_scale(value, source) if name in RATE_METRICS else value for name, value in metrics.items()}


def combine_scores(rows: Sequence[Mapping[str, float]]) -> dict[str, float | int | None]:
    ground_truth = sum(row["GT_Dets"] for row in rows)

    def weighted(metric: str) -> float | None:
        return sum(row[metric] * row["GT_Dets"] for row in rows) / ground_truth if ground_truth else None

    id_true_positives = sum(row["IDTP"] for row in rows)
    id_false_negatives = sum(row["IDFN"] for row in rows)
    id_false_positives = sum(row["IDFP"] for row in rows)
    id_denominator = id_true_positives + 0.5 * id_false_negatives + 0.5 * id_false_positives
    return {
        "HOTA": weighted("HOTA"),
        "DetA": weighted("DetA"),
        "AssA": weighted("AssA"),
        "IDF1": 100 * id_true_positives / id_denominator if id_denominator else None,
        "IDSW": int(sum(row["IDSW"] for row in rows)),
        "GT_Dets": int(ground_truth),
    }


def _read_summary(path: Path, class_name: str, sequence: str, source: Scale) -> dict[str, float]:
    if not path.is_file():
        raise ScoreReadError(f"summary for class {class_name}, sequence {sequence} not found: {path}")
    try:
        metrics = parse_summary(path)
    except (ValueError, OSError) as error:
        raise ScoreReadError(f"summary for class {class_name}, sequence {sequence} is unreadable ({error}): {path}") from error
    missing = [name for name in REQUIRED_METRICS if name not in metrics]
    if missing:
        raise ScoreReadError(f"summary for class {class_name}, sequence {sequence} lacks {', '.join(missing)}: {path}")
    return normalize_metrics(metrics, source)


def read_combo_scores(
    stage2_dir: Path,
    sequences: Sequence[str] | None,
    tracker_name: str,
    split_dir: str,
    class_names: Sequence[str],
    *,
    source_scale: Scale = "percent",
) -> dict:
    stage2_dir = Path(stage2_dir)
    names = list(sequences) if sequences is not None else sorted(path.name for path in stage2_dir.iterdir() if path.is_dir())
    rows_by_class = {
        class_name: [
            _read_summary(
                stage2_dir / sequence / "trackers" / "mot_challenge" / split_dir / f"{tracker_name}__{class_name}" / f"{class_name}_summary.txt",
                class_name,
                sequence,
                source_scale,
            )
            for sequence in names
        ]
        for class_name in class_names
    }
    return {
        "sequences": names,
        "overall": combine_scores([row for rows in rows_by_class.values() for row in rows]),
        "per_class": {class_name: combine_scores(rows) for class_name, rows in rows_by_class.items()},
    }
