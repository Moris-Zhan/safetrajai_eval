"""Parity gate between live and cached detections: both runs must give the same HOTA within 0.01 points."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from safetrajai.matrix.configs import BOTSORT, MatrixCombo, build_combo_config
from safetrajai.matrix.definition import MatrixDefinition

PARITY_THRESHOLD = 0.01
_FLOAT_SLACK = 1e-9
_NO_REID_LEVEL = "none"


def _gap(live: float | None, cache: float | None) -> tuple[float | None, bool]:
    if live is None and cache is None:
        return None, True
    if live is None or cache is None:
        return None, False
    gap = abs(live - cache)
    return gap, gap <= PARITY_THRESHOLD + _FLOAT_SLACK


def compare_scores(live: Mapping[str, Any], cache: Mapping[str, Any]) -> dict[str, Any]:
    failures: list[str] = []

    live_hota, cache_hota = live["overall"]["HOTA"], cache["overall"]["HOTA"]
    combined_gap, combined_ok = _gap(live_hota, cache_hota)
    if not combined_ok:
        failures.append("combined")

    per_class: dict[str, dict[str, float | None]] = {}
    for class_name in sorted(set(live["per_class"]) | set(cache["per_class"])):
        live_value = live["per_class"].get(class_name, {}).get("HOTA")
        cache_value = cache["per_class"].get(class_name, {}).get("HOTA")
        gap, ok = _gap(live_value, cache_value)
        per_class[class_name] = {"live": live_value, "cache": cache_value, "gap": gap}
        if not ok:
            failures.append(class_name)

    return {
        "passed": not failures,
        "threshold": PARITY_THRESHOLD,
        "combined": {"live": live_hota, "cache": cache_hota, "gap": combined_gap},
        "per_class": per_class,
        "failures": failures,
    }


def build_parity_configs(
    base: Mapping[str, Any],
    definition: MatrixDefinition,
    detector_id: str,
    cache_root: Path,
    parity_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    combo = MatrixCombo(f"parity_{detector_id}", BOTSORT, detector_id, _NO_REID_LEVEL)
    live = build_combo_config(base, combo, definition, run_id="parity")
    cache = build_combo_config(base, combo, definition, run_id="parity")

    live["models"]["det_source"] = {"type": "live"}
    cache["models"]["det_source"] = {"type": "cache", "path": str(cache_root / detector_id)}
    live["paths"]["OUTPUT_ROOT"] = str(parity_dir / "track_eval" / "live")
    cache["paths"]["OUTPUT_ROOT"] = str(parity_dir / "track_eval" / "cache")
    return live, cache


def write_parity_record(record_path: Path, history_path: Path, record: Mapping[str, Any]) -> None:
    text = json.dumps(record, ensure_ascii=False, indent=2)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    staging = record_path.with_name(record_path.name + ".tmp")
    staging.write_text(text + "\n", encoding="utf-8")
    os.replace(staging, record_path)
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
