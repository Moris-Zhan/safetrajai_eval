"""
Matrix definition: which detectors, Re-ID levels and base configs make up the detector x Re-ID x tracker comparison.

The definition lives in ``config/tracking/matrix/detector_reid_matrix.yaml``; this module only loads and validates it.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

TOP_LEVEL_KEYS = frozenset({"cache", "base_configs", "reid_levels", "detectors"})
CACHE_KEYS = frozenset({"root", "conf_floor", "imgsz", "iou"})
DETECTOR_KEYS = frozenset({"weights", "conda_env", "python"})
REID_KEYS = frozenset({"use_reid", "model"})


class MatrixDefinitionError(ValueError):
    """Raised when the matrix definition file is missing or does not follow the schema."""


@dataclass(frozen=True)
class DetectorSpec:
    detector_id: str
    weights: str
    conda_env: str
    python: str


@dataclass(frozen=True)
class ReidLevel:
    name: str
    use_reid: bool
    model: str | None


@dataclass(frozen=True)
class MatrixDefinition:
    cache_root: str
    conf_floor: float
    cache_imgsz: int
    cache_iou: float
    base_configs: Mapping[str, str]
    reid_levels: Mapping[str, ReidLevel]
    detectors: Mapping[str, DetectorSpec]


def _require_mapping(value: object, where: str) -> Mapping:
    if not isinstance(value, Mapping) or not value:
        raise MatrixDefinitionError(f"{where} must be a non-empty mapping")
    return value


def _reject_unknown_keys(raw: Mapping, allowed: frozenset[str], where: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise MatrixDefinitionError(f"unknown keys in {where}: {unknown}")


def _parse_detector(detector_id: str, raw: object) -> DetectorSpec:
    where = f"detectors.{detector_id}"
    fields = _require_mapping(raw, where)
    _reject_unknown_keys(fields, DETECTOR_KEYS, where)
    missing = sorted(DETECTOR_KEYS - set(fields))
    if missing:
        raise MatrixDefinitionError(f"{where} is missing {missing}")
    return DetectorSpec(detector_id, str(fields["weights"]), str(fields["conda_env"]), str(fields["python"]))


def _parse_reid_level(name: str, raw: object) -> ReidLevel:
    where = f"reid_levels.{name}"
    fields = _require_mapping(raw, where)
    _reject_unknown_keys(fields, REID_KEYS, where)
    if not isinstance(fields.get("use_reid"), bool):
        raise MatrixDefinitionError(f"{where}.use_reid must be true or false")
    model = fields.get("model")
    if fields["use_reid"] and not model:
        raise MatrixDefinitionError(f"{where} enables Re-ID but names no model")
    if not fields["use_reid"] and model:
        raise MatrixDefinitionError(f"{where} disables Re-ID but names a model")
    return ReidLevel(name, fields["use_reid"], str(model) if model else None)


def _parse_cache(raw: object) -> tuple[str, float, int, float]:
    cache = _require_mapping(raw, "cache")
    _reject_unknown_keys(cache, CACHE_KEYS, "cache")
    missing = sorted(CACHE_KEYS - set(cache))
    if missing:
        raise MatrixDefinitionError(f"cache is missing {missing}")
    conf_floor = float(cache["conf_floor"])
    if not 0 < conf_floor < 1:
        raise MatrixDefinitionError(f"cache.conf_floor must be between 0 and 1 (exclusive), got {conf_floor}")
    return str(cache["root"]), conf_floor, int(cache["imgsz"]), float(cache["iou"])


def load_matrix_definition(path: Path) -> MatrixDefinition:
    if not path.is_file():
        raise MatrixDefinitionError(f"matrix definition not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    top = _require_mapping(raw, "matrix definition")
    _reject_unknown_keys(top, TOP_LEVEL_KEYS, "matrix definition")
    missing = sorted(TOP_LEVEL_KEYS - set(top))
    if missing:
        raise MatrixDefinitionError(f"matrix definition is missing sections: {missing}")

    cache_root, conf_floor, imgsz, iou = _parse_cache(top["cache"])
    base_configs = {str(name): str(config) for name, config in _require_mapping(top["base_configs"], "base_configs").items()}
    reid_levels = {str(name): _parse_reid_level(str(name), raw_level) for name, raw_level in _require_mapping(top["reid_levels"], "reid_levels").items()}
    detectors = {str(name): _parse_detector(str(name), raw_detector) for name, raw_detector in _require_mapping(top["detectors"], "detectors").items()}
    return MatrixDefinition(cache_root, conf_floor, imgsz, iou, base_configs, reid_levels, detectors)
