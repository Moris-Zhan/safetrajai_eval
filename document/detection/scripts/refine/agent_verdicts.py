"""Claude sub-agent verdicts on suspect auto-label boxes (openspec change iterative-label-refinement, D4).

prepare: suspect boxes of the consistency check -> montages of 12 cells (4 x 3, every cell is the box plus 50% context,
         short side enlarged to at least 96 px, target in red) and one batch_<k>.json per montage.
collect: verdict_<k>.json written by a sub-agent -> validated records appended to agent_cache.jsonl; anything missing or
         outside the legal options is undecided (painted gray later, counted in the report).

The pure functions are tested in tests/detection/test_agent_verdicts.py; refine_round.py agent-prepare / agent-collect call them.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import numpy as np

from safetrajai.classes import CLASS_NAMES

EVALUATION_CAMERAS = ("C000025", "C000012", "C000056")
CLASS_OPTIONS = tuple(CLASS_NAMES.values())
CLASS_NAMES_TO_ID = {name: cls for cls, name in CLASS_NAMES.items()}
VERDICT_OPTIONS = CLASS_OPTIONS + ("ignore", "delete")

COLS, ROWS = 4, 3
CELLS = COLS * ROWS
CELL_PX = 256
EXPAND = 0.5
MIN_SHORT_SIDE = 96


def camera_of_stem(stem: str) -> str:
    return stem.removeprefix("m_").split("_")[0]


def box_key(weights_tag: str, stem: str, xyxy: Sequence[float]) -> str:
    return f"{weights_tag}|{stem}|" + ",".join(str(int(round(v))) for v in xyxy)


def select_boxes(records: Sequence[Mapping], weights_tag: str, blocked_stems: set[str], cached_keys: set[str],
                 limit: Optional[int], seed: Optional[int] = None) -> tuple[list[dict], dict]:
    """Suspect boxes that may be sent: not from an evaluation camera or a blocked frame, not cached, within `limit`.
    With a `seed` the suspects are shuffled first, so a larger limit later extends an earlier random sample."""
    suspects = [(record["stem"], box) for record in records for box in record["boxes"] if box["status"] == "suspect"]
    if seed is not None:
        random.Random(seed).shuffle(suspects)
    allowed = [(stem, box) for stem, box in suspects
               if camera_of_stem(stem) not in EVALUATION_CAMERAS and stem not in blocked_stems]
    fresh = [(stem, box, box_key(weights_tag, stem, box["xyxy"])) for stem, box in allowed]
    fresh = [item for item in fresh if item[2] not in cached_keys]
    kept = fresh if limit is None else fresh[:limit]
    chosen = [{"key": key, "stem": stem, "xyxy": [float(v) for v in box["xyxy"]], "cls": box["cls"],
               "conf": box["conf"], "reasons": list(box["reasons"])} for stem, box, key in kept]
    report = {"suspect": len(suspects), "blocked": len(suspects) - len(allowed), "cached": len(allowed) - len(fresh),
              "over_budget": len(fresh) - len(kept), "selected": len(kept)}
    return chosen, report


def chunk(items: Sequence, size: int) -> list[list]:
    return [list(items[i:i + size]) for i in range(0, len(items), size)]


def crop_window(xyxy: Sequence[float], shape: tuple[int, int], expand: float = EXPAND) -> tuple[int, int, int, int]:
    """Box grown by `expand` of its size on every side, clipped to an image of shape (height, width)."""
    x1, y1, x2, y2 = xyxy
    pad_x, pad_y = (x2 - x1) * expand, (y2 - y1) * expand
    height, width = shape
    return (max(0, int(round(x1 - pad_x))), max(0, int(round(y1 - pad_y))),
            min(width, int(round(x2 + pad_x))), min(height, int(round(y2 + pad_y))))


def scale_for(width: int, height: int) -> float:
    """Enlarge the short side to MIN_SHORT_SIDE, but never past what fits into a cell."""
    wanted = max(1.0, MIN_SHORT_SIDE / max(1, min(width, height)))
    return min(wanted, CELL_PX / max(1, max(width, height)))


def render_cell(image: np.ndarray, xyxy: Sequence[float], number: int) -> np.ndarray:
    import cv2

    x1, y1, x2, y2 = crop_window(xyxy, image.shape[:2])
    crop = image[y1:y2, x1:x2]
    scale = scale_for(x2 - x1, y2 - y1)
    size = (max(1, int(round(crop.shape[1] * scale))), max(1, int(round(crop.shape[0] * scale))))
    resized = cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC)
    top_left = (int(round((xyxy[0] - x1) * scale)), int(round((xyxy[1] - y1) * scale)))
    bottom_right = (int(round((xyxy[2] - x1) * scale)), int(round((xyxy[3] - y1) * scale)))
    cv2.rectangle(resized, top_left, bottom_right, (0, 0, 255), 2)
    cell = np.full((CELL_PX, CELL_PX, 3), 114, dtype=np.uint8)
    offset_y, offset_x = (CELL_PX - resized.shape[0]) // 2, (CELL_PX - resized.shape[1]) // 2
    cell[offset_y:offset_y + resized.shape[0], offset_x:offset_x + resized.shape[1]] = resized
    cv2.rectangle(cell, (0, 0), (34, 24), (0, 0, 0), -1)
    cv2.putText(cell, str(number), (3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return cell


def build_montage(cells: Sequence[np.ndarray]) -> np.ndarray:
    sheet = np.zeros((ROWS * CELL_PX, COLS * CELL_PX, 3), dtype=np.uint8)
    for index, cell in enumerate(cells[:CELLS]):
        row, col = divmod(index, COLS)
        sheet[row * CELL_PX:(row + 1) * CELL_PX, col * CELL_PX:(col + 1) * CELL_PX] = cell
    return sheet


def write_batches(out_dir: Path, chosen: Sequence[Mapping], read_image: Callable[[str], np.ndarray]) -> list[Path]:
    """batch_<k>.png + batch_<k>.json per 12 boxes; k continues after the batches already in `out_dir`."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    first = len(list(out_dir.glob("batch_*.json")))
    written = []
    for offset, group in enumerate(chunk(chosen, CELLS)):
        index = first + offset
        cells = [render_cell(read_image(item["stem"]), item["xyxy"], number) for number, item in enumerate(group, 1)]
        cv2.imwrite(str(out_dir / f"batch_{index}.png"), build_montage(cells))
        batch = {"batch": index, "image": f"batch_{index}.png", "cells": [
            {"cell": number, "key": item["key"], "stem": item["stem"], "xyxy": item["xyxy"],
             "model_class": CLASS_NAMES[item["cls"]], "conf": round(item["conf"], 3), "reasons": item["reasons"]}
            for number, item in enumerate(group, 1)]}
        path = out_dir / f"batch_{index}.json"
        path.write_text(json.dumps(batch, ensure_ascii=False, indent=1), encoding="utf-8")
        written.append(path)
    return written


def _legal(entry: object, cells: set[int]) -> bool:
    return (isinstance(entry, dict) and entry.get("cell") in cells and entry.get("verdict") in VERDICT_OPTIONS
            and isinstance(entry.get("reason"), str) and bool(entry["reason"].strip()))


def collect_verdicts(batch: Mapping, verdict: object) -> tuple[list[dict], dict]:
    """One record per cell of the batch; a cell with a missing, duplicate or illegal reply gets verdict None."""
    entries = verdict.get("verdicts") if isinstance(verdict, dict) else None
    entries = entries if isinstance(entries, list) else []
    cells = {cell["cell"] for cell in batch["cells"]}
    numbers = [entry.get("cell") for entry in entries if isinstance(entry, dict)]
    accepted = {entry["cell"]: entry for entry in entries if _legal(entry, cells) and numbers.count(entry["cell"]) == 1}
    records = []
    for cell in batch["cells"]:
        entry = accepted.get(cell["cell"])
        records.append({"key": cell["key"], "verdict": entry["verdict"] if entry else None,
                        "reason": entry["reason"].strip() if entry else "", "batch": batch["batch"]})
    valid = sum(1 for record in records if record["verdict"] is not None)
    return records, {"valid": valid, "undecided": len(records) - valid}


def append_cache(cache: Path, records: Sequence[Mapping]) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_cache(cache: Path) -> list[dict]:
    if not cache.exists():
        return []
    return [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()]


def cached_keys(cache: Path) -> set[str]:
    """Keys with a decided verdict; undecided ones are sent again."""
    return {record["key"] for record in read_cache(cache) if record["verdict"] is not None}


HUMAN_MATCH_IOU = 0.5


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def human_answer(xyxy: Sequence[float], human_boxes: Sequence[Mapping]) -> str:
    """The calibration answer of a model box: the class (or ignore) of the best-overlapping human box, else delete."""
    best = max(human_boxes, key=lambda box: _iou(xyxy, box["xyxy"]), default=None)
    if best is None or _iou(xyxy, best["xyxy"]) < HUMAN_MATCH_IOU:
        return "delete"
    return best["label"]


MIN_AGREEMENT = 0.80
MIN_SAMPLES = 30


def calibrate(records: Sequence[Mapping], model_classes: Mapping[str, str], human_answers: Mapping[str, str],
              min_rate: float = MIN_AGREEMENT, min_samples: int = MIN_SAMPLES) -> dict:
    """Agreement with the human answer per judgment type. `change` is a class other than the model's, `keep` the
    model's own class (not a judgment type, only counted). A type is adopted at rate >= min_rate and samples >= min_samples."""
    totals: dict[str, list[int]] = {"change": [0, 0], "ignore": [0, 0], "delete": [0, 0], "keep": [0, 0]}
    undecided = unknown = 0
    for record in records:
        key, verdict = record["key"], record["verdict"]
        if key not in human_answers:
            unknown += 1
            continue
        if verdict is None:
            undecided += 1
            continue
        kind = "keep" if verdict == model_classes[key] else verdict if verdict in ("ignore", "delete") else "change"
        totals[kind][0] += 1
        totals[kind][1] += int(verdict == human_answers[key])
    result: dict = {"keep": {"samples": totals["keep"][0], "agree": totals["keep"][1]}}
    for kind in ("change", "ignore", "delete"):
        samples, agree = totals[kind]
        rate = agree / samples if samples else None
        note = "too few samples" if samples < min_samples else "below threshold" if rate < min_rate else ""
        result[kind] = {"samples": samples, "agree": agree, "rate": round(rate, 3) if rate is not None else None,
                        "adopted": note == "", "note": note}
    return {**result, "undecided": undecided, "unknown_keys": unknown}


def adopted_kinds(calibration: Mapping) -> set[str]:
    """Judgment kinds whose agreement with the human answer reaches the thresholds. `keep` is not a judgment type in
    the calibration file, so its rate is computed here with the same thresholds."""
    adopted = {kind for kind in ("change", "ignore", "delete") if calibration.get(kind, {}).get("adopted")}
    keep = calibration.get("keep", {})
    if keep.get("samples", 0) >= MIN_SAMPLES and keep["agree"] / keep["samples"] >= MIN_AGREEMENT:
        adopted.add("keep")
    return adopted


def verdict_kind(verdict: str, model_class_name: str) -> str:
    if verdict in ("ignore", "delete"):
        return verdict
    return "keep" if verdict == model_class_name else "change"


def treat_frame(record: Mapping, weights_tag: str, verdicts: Mapping[str, str], adopted: set[str],
                budget_exhausted: bool) -> tuple[list[tuple], list[tuple], Counter]:
    """Final treatment of every box of one checked frame: (labels, gray boxes, counts by (class name, treatment)).
    Stable boxes are labels and low-confidence boxes gray. A suspect box follows its cached verdict when the verdict's
    kind is adopted (class -> label, delete -> dropped, ignore -> gray); an unadopted kind is gray ("not_adopted"), no
    verdict is gray ("undecided", or "over_budget" once the sub-agent budget is used up)."""
    labels: list[tuple] = []
    gray: list[tuple] = []
    counts: Counter = Counter()
    for box in record["boxes"]:
        name = CLASS_NAMES[box["cls"]]
        entry = (box["cls"], *map(float, box["xyxy"]))
        if box["status"] == "stable":
            labels.append(entry)
            counts[(name, "stable")] += 1
        elif box["status"] == "low":
            gray.append(entry)
            counts[(name, "low")] += 1
        else:
            verdict = verdicts.get(box_key(weights_tag, record["stem"], box["xyxy"]))
            if verdict is None:
                gray.append(entry)
                counts[(name, "over_budget" if budget_exhausted else "undecided")] += 1
                continue
            kind = verdict_kind(verdict, name)
            if kind not in adopted:
                gray.append(entry)
                counts[(name, "not_adopted")] += 1
                continue
            counts[(name, "adopted")] += 1
            if kind == "ignore":
                gray.append(entry)
            elif kind != "delete":
                labels.append((CLASS_NAMES_TO_ID[verdict], *entry[1:]))
    return labels, gray, counts


def gray_ratio(labels: Sequence, gray: Sequence) -> float:
    total = len(labels) + len(gray)
    return round(len(gray) / total, 4) if total else 0.0
