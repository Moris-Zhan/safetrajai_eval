from pathlib import Path

from safetrajai.paths import PROJECT_ROOT

DETECTION_ROOT: Path = PROJECT_ROOT / "dataset" / "detection"
DATASETS_ROOT: Path = DETECTION_ROOT / "datasets"
BENCHMARKS_ROOT: Path = DETECTION_ROOT / "benchmarks"
SOURCES_ROOT: Path = DETECTION_ROOT / "sources"
STAGING_ROOT: Path = DETECTION_ROOT / "staging"
TEMP_ROOT: Path = DETECTION_ROOT / "temp"

FAIR_VAL_ROOT: Path = BENCHMARKS_ROOT / "fair_val"
REFINE_VAL_ROOT: Path = BENCHMARKS_ROOT / "refine_val"

ANNOTATED_ROOT: Path = SOURCES_ROOT / "annotated"
CVAT_BACKUPS_ROOT: Path = ANNOTATED_ROOT / "cvat_backups"
REVIEW_ROOT: Path = ANNOTATED_ROOT / "review"
HUMAN_LABELS_ROOT: Path = ANNOTATED_ROOT / "human_labels"
PSEUDO_ROOT: Path = SOURCES_ROOT / "pseudo_labeled"

RESERVED_NAMES: tuple[str, ...] = ("datasets", "benchmarks", "sources", "staging", "temp")


def version_root(version: str) -> Path:
    if version in RESERVED_NAMES or "/" in version or version in ("", ".", ".."):
        raise ValueError(f"invalid training-set version name: {version!r}")
    return DATASETS_ROOT / version


def list_versions(root: Path = DATASETS_ROOT) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(
        entry.name for entry in root.iterdir() if entry.is_dir() and entry.name not in RESERVED_NAMES and (entry / "data.yaml").is_file()
    )
