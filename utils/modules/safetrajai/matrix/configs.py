"""Generate one tracking config per detector x Re-ID x tracker combination, each differing from its base only in allowed fields."""

from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from safetrajai.matrix.definition import MatrixDefinition
from safetrajai.paths import PROJECT_ROOT

MODEL_MATRIX_ROOT = PROJECT_ROOT / "runs" / "tracking" / "model_matrix"
BOTSORT = "botsort"
BYTETRACK = "bytetrack"

_ALWAYS_ALLOWED = frozenset({"models.det_source", "models.det_model_path", "paths.OUTPUT_ROOT"})
_CLASS_PARAMS_PREFIX = "class_tracking.class_tracking_params"


class MatrixConfigError(ValueError):
    """A generated config breaks the single-variable rule, or the run directory cannot be written."""


@dataclass(frozen=True)
class MatrixCombo:
    combo_id: str
    tracker: str
    detector_id: str
    reid_level: str | None


def list_combos(definition: MatrixDefinition) -> tuple[MatrixCombo, ...]:
    combos: list[MatrixCombo] = []
    for detector_id in definition.detectors:
        for level_name in definition.reid_levels:
            combos.append(MatrixCombo(f"{detector_id}__{BOTSORT}_{level_name}", BOTSORT, detector_id, level_name))
        combos.append(MatrixCombo(f"{detector_id}__{BYTETRACK}", BYTETRACK, detector_id, None))
    return tuple(combos)


def _class_params(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return config["class_tracking"]["class_tracking_params"]


def build_combo_config(
    base: Mapping[str, Any],
    combo: MatrixCombo,
    definition: MatrixDefinition,
    run_id: str,
) -> dict[str, Any]:
    config = copy.deepcopy(dict(base))
    config["models"]["det_model_path"] = definition.detectors[combo.detector_id].weights
    config["models"]["det_source"] = {"type": "cache", "path": f"{definition.cache_root}/{combo.detector_id}"}
    config["paths"]["OUTPUT_ROOT"] = f"./runs/tracking/model_matrix/{run_id}/track_eval/{combo.combo_id}"

    if combo.reid_level is not None:
        level = definition.reid_levels[combo.reid_level]
        for params in _class_params(config).values():
            params["use_reid"] = level.use_reid
            if level.model is not None:
                params["model"] = level.model
    return config


def _leaf_diff(base: Mapping[Any, Any], derived: Mapping[Any, Any], prefix: str) -> Iterator[str]:
    for key in base.keys() | derived.keys():
        path = f"{prefix}.{key}" if prefix else str(key)
        if key not in base or key not in derived:
            yield path
        elif isinstance(base[key], Mapping) and isinstance(derived[key], Mapping):
            yield from _leaf_diff(base[key], derived[key], path)
        elif base[key] != derived[key]:
            yield path


def diff_config_paths(base: Mapping[str, Any], derived: Mapping[str, Any]) -> frozenset[str]:
    return frozenset(_leaf_diff(base, derived, ""))


def _allowed_paths(base: Mapping[str, Any], combo: MatrixCombo) -> frozenset[str]:
    if combo.tracker != BOTSORT:
        return _ALWAYS_ALLOWED
    per_class = {
        f"{_CLASS_PARAMS_PREFIX}.{class_name}.{field}"
        for class_name in _class_params(base)
        for field in ("use_reid", "model")
    }
    return _ALWAYS_ALLOWED | per_class


def _check_uniform_reid_writing(derived: Mapping[str, Any], combo: MatrixCombo) -> None:
    params_by_class = _class_params(derived)
    first_class = next(iter(params_by_class))
    first_writing = params_by_class[first_class]["use_reid"]
    first_model = params_by_class[first_class].get("model")
    for class_name, params in params_by_class.items():
        if params["use_reid"] != first_writing:
            raise MatrixConfigError(
                f"{combo.combo_id}: class {class_name} has use_reid={params['use_reid']} but class {first_class} "
                f"has use_reid={first_writing}; the Re-ID level must be written the same way for all classes"
            )
        if first_writing and params.get("model") != first_model:
            raise MatrixConfigError(
                f"{combo.combo_id}: class {class_name} uses Re-ID model {params.get('model')!r} but class "
                f"{first_class} uses {first_model!r}; the Re-ID level must be written the same way for all classes"
            )


def check_single_variable(base: Mapping[str, Any], derived: Mapping[str, Any], combo: MatrixCombo) -> None:
    unexpected = sorted(diff_config_paths(base, derived) - _allowed_paths(base, combo))
    if unexpected:
        raise MatrixConfigError(
            f"{combo.combo_id}: fields outside the allowed set differ from the base config: {', '.join(unexpected)}"
        )
    if combo.tracker == BOTSORT:
        _check_uniform_reid_writing(derived, combo)


def _render(config: Mapping[str, Any], combo: MatrixCombo, base_path: str) -> str:
    header = f"# Generated for combo {combo.combo_id} from {base_path}. Do not edit by hand.\n"
    return header + yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=True)


def generate_matrix_configs(
    definition: MatrixDefinition,
    run_id: str,
    *,
    model_matrix_root: Path = MODEL_MATRIX_ROOT,
) -> list[tuple[MatrixCombo, Path]]:
    config_dir = model_matrix_root / run_id / "configs"
    partial_dir = config_dir.with_name("configs.partial")
    if config_dir.exists() or partial_dir.exists():
        raise MatrixConfigError(f"configs for run {run_id!r} already exist under {config_dir.parent}; choose a new run id")

    bases = {
        tracker: yaml.safe_load((PROJECT_ROOT / path).read_text(encoding="utf-8"))
        for tracker, path in definition.base_configs.items()
    }
    rendered: list[tuple[MatrixCombo, str]] = []
    for combo in list_combos(definition):
        base = bases[combo.tracker]
        derived = build_combo_config(base, combo, definition, run_id)
        check_single_variable(base, derived, combo)
        rendered.append((combo, _render(derived, combo, definition.base_configs[combo.tracker])))

    partial_dir.mkdir(parents=True)
    for combo, text in rendered:
        (partial_dir / f"{combo.combo_id}.yaml").write_text(text, encoding="utf-8")
    partial_dir.rename(config_dir)
    return [(combo, config_dir / f"{combo.combo_id}.yaml") for combo, _ in rendered]
