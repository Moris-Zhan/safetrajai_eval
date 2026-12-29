"""S2 retuning of the top combos: the accept decision, the attempt cap and the trial records."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

MAX_ATTEMPTS = 8
MIN_COMBINED_GAIN = 0.5
MAX_CLASS_DROP = 0.5
_FLOAT_SLACK = 1e-9


class S2Error(RuntimeError):
    """An S2 rule would be broken: attempt cap reached or an accepted file would be overwritten."""


def decide_s2(candidate: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, Any]:
    combined_gain = candidate["overall"]["HOTA"] - reference["overall"]["HOTA"]
    idsw_delta = candidate["overall"]["IDSW"] - reference["overall"]["IDSW"]
    failed: list[str] = []
    if combined_gain < MIN_COMBINED_GAIN - _FLOAT_SLACK:
        failed.append("combined_gain")

    class_drops: dict[str, float | None] = {}
    for class_name in sorted(set(reference["per_class"]) | set(candidate["per_class"])):
        before = reference["per_class"].get(class_name, {}).get("HOTA")
        after = candidate["per_class"].get(class_name, {}).get("HOTA")
        if before is None and after is None:
            class_drops[class_name] = None
        elif before is None or after is None:
            class_drops[class_name] = None
            failed.append(f"class_drop:{class_name}")
        else:
            class_drops[class_name] = before - after
            if before - after > MAX_CLASS_DROP + _FLOAT_SLACK:
                failed.append(f"class_drop:{class_name}")

    if idsw_delta > 0:
        failed.append("idsw")

    return {
        "accepted": not failed,
        "failed_conditions": failed,
        "combined_gain": combined_gain,
        "class_drops": class_drops,
        "idsw_delta": idsw_delta,
    }


def _read_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {}
    return json.loads(state_path.read_text(encoding="utf-8"))


def attempts_used(state_path: Path, combo_id: str) -> int:
    return _read_state(state_path).get(combo_id, {}).get("attempts", 0)


def record_trial(state_path: Path, trials_path: Path, trial: Mapping[str, Any]) -> dict[str, Any]:
    combo_id = trial["combo_id"]
    state = _read_state(state_path)
    entry = dict(state.get(combo_id, {"attempts": 0}))
    if entry["attempts"] >= MAX_ATTEMPTS:
        raise S2Error(f"{combo_id} has used all {MAX_ATTEMPTS} attempts; no more S2 trials are allowed")

    entry["attempts"] += 1
    if trial.get("accepted") and "accepted_attempt" not in entry:
        entry["accepted_attempt"] = entry["attempts"]
    record = {**trial, "attempt": entry["attempts"], "recorded_at": datetime.now(timezone.utc).isoformat()}

    trials_path.parent.mkdir(parents=True, exist_ok=True)
    with trials_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    staging = state_path.with_name(state_path.name + ".tmp")
    staging.write_text(json.dumps({**state, combo_id: entry}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(staging, state_path)
    return record


def write_accepted_config(accepted_dir: Path, combo_id: str, config: Mapping[str, Any]) -> Path:
    target = accepted_dir / f"{combo_id}.yaml"
    if target.exists():
        raise S2Error(f"accepted config exists, refusing to overwrite: {target}")
    accepted_dir.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(target.name + ".tmp")
    staging.write_text(yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=True), encoding="utf-8")
    os.replace(staging, target)
    return target
