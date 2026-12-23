from pathlib import Path

from safetrajai.paths import PROJECT_ROOT

DETECTION_ROOT: Path = PROJECT_ROOT / "dataset" / "detection"
EVAL_ROOT: Path = DETECTION_ROOT / "eval"
SOURCES_ROOT: Path = DETECTION_ROOT / "sources"
TEMP_ROOT: Path = DETECTION_ROOT / "temp"

FAIR_VAL_ROOT: Path = EVAL_ROOT / "fair_val"
REFINE_VAL_ROOT: Path = EVAL_ROOT / "refine_val"

CVAT_BACKUPS_ROOT: Path = SOURCES_ROOT / "cvat_backups"
REVIEW_ROOT: Path = SOURCES_ROOT / "review"
PSEUDO_ROOT: Path = SOURCES_ROOT / "pseudo"
HUMAN_LABELS_ROOT: Path = SOURCES_ROOT / "human_labels"

RESERVED_NAMES: tuple[str, ...] = ("eval", "sources", "temp")


def version_root(version: str) -> Path:
    if version in RESERVED_NAMES or "/" in version or version in ("", ".", ".."):
        raise ValueError(f"invalid training-set version name: {version!r}")
    return DETECTION_ROOT / version


def list_versions(root: Path = DETECTION_ROOT) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(
        entry.name for entry in root.iterdir() if entry.is_dir() and entry.name not in RESERVED_NAMES and (entry / "data.yaml").is_file()
    )
