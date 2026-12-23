"""Path conventions of the version-centric Re-ID dataset (dataset/reid/<version>/...).

Each dataset version owns: bounding_box_train/, bounding_box_test/ (gallery), query/, crops/ (pointer to the shared
physical crop tree), metadata/, splits/, dataset.yaml, README.md. Unversioned working files live in _workspace/working/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from safetrajai.paths import PROJECT_ROOT

REID_ROOT: Path = PROJECT_ROOT / "dataset" / "reid"
WORKSPACE_DIR = "_workspace"
SPLITS_DIR = "splits"
METADATA_DIR = "metadata"
CROPS_DIR = "crops"
TRAIN_DIR = "bounding_box_train"
GALLERY_DIR = "bounding_box_test"
QUERY_DIR = "query"
IMAGE_LIST = "images.csv"
DATASET_YAML = "dataset.yaml"
ROLE_DIRS = {"train": TRAIN_DIR, "gallery": GALLERY_DIR, "query": QUERY_DIR}
METADATA_FILES = ("auto_exclusions.csv", "exclusions.csv", "fragment_merges.csv")


def dataset_dir(version: str, root: Path = REID_ROOT) -> Path:
    return Path(root) / version


def manifest_path(version: str, root: Path = REID_ROOT) -> Path:
    return dataset_dir(version, root) / SPLITS_DIR / "manifest.csv"


def resolve_manifest(version: str, root: Path | None, splits_root: Path | str | None) -> Path:
    if splits_root:
        return Path(splits_root) / version / "manifest.csv"
    return manifest_path(version, root or REID_ROOT)


def ensure_version_unfrozen(version: str | None, root: Path = REID_ROOT) -> None:
    if version and manifest_path(version, root).exists():
        raise SystemExit(f"資料集版本 {version} 已凍結（{manifest_path(version, root)} 已存在），不可改寫 metadata；要調整請建立新版本")


def working_dir(root: Path = REID_ROOT) -> Path:
    return Path(root) / WORKSPACE_DIR / "working"


def metadata_file(name: str, version: str | None, root: Path = REID_ROOT) -> Path:
    if version:
        return dataset_dir(version, root) / METADATA_DIR / name
    return working_dir(root) / name


def image_list_path(version: str, role: str, root: Path = REID_ROOT) -> Path:
    return dataset_dir(version, root) / ROLE_DIRS[role] / IMAGE_LIST


def resolve_crop_root(version: str | None, root: Path | None = None) -> Path:
    base = Path(root or REID_ROOT)
    config = dataset_dir(version, base) / DATASET_YAML if version else None
    if config is not None and config.exists():
        crop_root = yaml.safe_load(config.read_text(encoding="utf-8")).get("crop_root")
        if crop_root:
            return (config.parent / crop_root).resolve()
    return base / CROPS_DIR


def add_dataset_args(parser: argparse.ArgumentParser, *, version_required: bool) -> None:
    parser.add_argument("--dataset-version", "--version", dest="dataset_version", required=version_required,
                        default=None, help="資料集版本名稱（dataset/reid/<version>/），例如 v3；--version 為舊名稱")
    parser.add_argument("--dataset-root", default=str(REID_ROOT), help="Re-ID 資料集根目錄（預設 dataset/reid）")
    parser.add_argument("--splits-root", default=None,
                        help="（舊版面）<splits-root>/<version>/manifest.csv；指定時覆寫 --dataset-root 的版面")


def manifest_from_args(args: argparse.Namespace) -> Path:
    return resolve_manifest(args.dataset_version, Path(args.dataset_root), args.splits_root)


def add_metadata_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-version", dest="dataset_version", default=None,
                        help="清單檔預設放在 dataset/reid/<version>/metadata/；不指定時用 dataset/reid/_workspace/working/")
    parser.add_argument("--dataset-root", default=str(REID_ROOT), help="Re-ID 資料集根目錄（預設 dataset/reid）")


def fill_metadata_defaults(args: argparse.Namespace, names: dict[str, str]) -> None:
    for attr, filename in names.items():
        if getattr(args, attr) is None:
            setattr(args, attr, str(metadata_file(filename, args.dataset_version, Path(args.dataset_root))))
