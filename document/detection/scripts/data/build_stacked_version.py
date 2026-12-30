"""Stack a pseudo-label pool onto a finished dataset version and publish the result as a new, self-contained version.

The new version holds a full copy (no links) of every base train and val frame plus every pool frame whose file name does not start with
an evaluation-camera id; the validation set is byte-identical to the base. Everything is validated before the first byte is written:
image/label pairs in the base and the pool, class ids 0..5, five fields per label line, stem collisions between base and pool, the
version name, and free disk space. The copy goes into staging/<name>.tmp, every copied file is compared with its source (size and
sha256), and only then is the folder renamed to datasets/<name>. A failed copy leaves the staging folder in place as evidence and never
touches datasets/. The base version and the pool are only read.

manifest.json inherits the base manifest (human frames, replaced_stems, val sequences) and adds alias, base, frames, created_at and a
"pseudo" block (pool name, teacher weights, thresholds, selection parameters, frames added, boxes per class, excluded frames).

    python document/detection/scripts/data/build_stacked_version.py --base v2.1.0 --pool pl1 --name v3.0.0 --alias new_base_line            # dry run
    python document/detection/scripts/data/build_stacked_version.py --base v2.1.0 --pool pl1 --name v3.0.0 --alias new_base_line --apply    # build
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from safetrajai.classes import CLASS_NAMES
from safetrajai.detection_layout import DATASETS_ROOT, PSEUDO_ROOT, RESERVED_NAMES, STAGING_ROOT

EVALUATION_CAMERAS: tuple[str, ...] = ("C000025", "C000012", "C000056")
SPLITS: tuple[str, ...] = ("train", "val")
INHERITED_DROPPED_KEYS: tuple[str, ...] = ("previous_name", "legacy_base")
GIGABYTE = 1024**3


class StackError(Exception):
    """Raised when the stack cannot be built; nothing in datasets/ has been touched."""


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_name(name: str, datasets_root: Path) -> None:
    if name in RESERVED_NAMES or name in ("", ".", "..") or "/" in name:
        raise StackError(f"invalid version name {name!r}: reserved or unsafe name")
    if (datasets_root / name).exists():
        raise StackError(f"version {name} already exists in {datasets_root}; it is never overwritten")


def stems_of(directory: Path, suffix: str) -> dict[str, Path]:
    return {path.stem: path for path in sorted(directory.glob(f"*{suffix}"))} if directory.is_dir() else {}


def pairing_errors(label: str, images: dict[str, Path], labels: dict[str, Path]) -> list[str]:
    return [f"{label}: image without label: {stem}" for stem in sorted(set(images) - set(labels))] + [
        f"{label}: label without image: {stem}" for stem in sorted(set(labels) - set(images))
    ]


def label_errors(stem: str, path: Path) -> tuple[list[str], Counter]:
    errors: list[str] = []
    boxes: Counter = Counter()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        try:
            class_id = int(fields[0])
            values = [float(value) for value in fields[1:]]
        except ValueError:
            errors.append(f"pool label {stem} line {number}: not numeric")
            continue
        if len(fields) != 5 or len(values) != 4:
            errors.append(f"pool label {stem} line {number}: expected 5 fields, got {len(fields)}")
        elif class_id not in CLASS_NAMES:
            errors.append(f"pool label {stem} line {number}: class id {class_id} outside 0..{max(CLASS_NAMES)}")
        else:
            boxes[CLASS_NAMES[class_id]] += 1
    return errors, boxes


def read_json(path: Path, what: str) -> dict:
    if not path.is_file():
        raise StackError(f"missing {what}: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def plan_stack(base_root: Path, pool_dir: Path, exclude_prefixes: tuple[str, ...]) -> dict:
    if not (base_root / "manifest.json").is_file():
        raise StackError(f"base version not found: {base_root}")
    labelled = pool_dir / "labelled"
    record = read_json(labelled / "label_record.json", "label_record.json")
    selection = read_json(pool_dir / "selection.json", "selection.json")
    base = {split: (stems_of(base_root / "images" / split, ".jpg"), stems_of(base_root / "labels" / split, ".txt")) for split in SPLITS}
    pool_images, pool_labels = stems_of(labelled / "images", ".jpg"), stems_of(labelled / "labels", ".txt")
    errors = [message for split in SPLITS for message in pairing_errors(f"base {split}", *base[split])]
    errors += pairing_errors("pool", pool_images, pool_labels)
    excluded = sorted(stem for stem in pool_images if stem.startswith(exclude_prefixes))
    kept = [stem for stem in sorted(pool_images) if stem not in excluded]
    taken = set(base["train"][0]) | set(base["val"][0])
    errors += [f"stem in both the base and the pool: {stem}" for stem in kept if stem in taken]
    boxes: Counter = Counter()
    for stem in kept:
        if stem in pool_labels:
            found, counted = label_errors(stem, pool_labels[stem])
            errors += found
            boxes += counted
    if errors:
        raise StackError("cannot stack, nothing was written:\n  " + "\n  ".join(errors))
    return {"base": base, "pool_images": pool_images, "pool_labels": pool_labels, "kept": kept, "excluded": excluded, "boxes": boxes,
            "record": record, "selection": selection}


def copy_jobs(plan: dict, target: Path) -> list[tuple[Path, Path]]:
    jobs = []
    for split in SPLITS:
        for kind, files in zip(("images", "labels"), plan["base"][split]):
            jobs += [(path, target / kind / split / path.name) for path in files.values()]
    for stem in plan["kept"]:
        jobs.append((plan["pool_images"][stem], target / "images" / "train" / plan["pool_images"][stem].name))
        jobs.append((plan["pool_labels"][stem], target / "labels" / "train" / plan["pool_labels"][stem].name))
    return jobs


def stacked_manifest(base_manifest: dict, plan: dict, base_name: str, pool_name: str, name: str, alias: str | None, prefixes: tuple[str, ...]) -> dict:
    manifest = {key: value for key, value in base_manifest.items() if key not in INHERITED_DROPPED_KEYS}
    manifest["version"] = name
    if alias:
        manifest["alias"] = alias
    manifest["base"] = base_name
    manifest["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest["frames"] = {"train": len(plan["base"]["train"][0]) + len(plan["kept"]), "val": len(plan["base"]["val"][0])}
    parameters = plan["record"].get("parameters", {})
    manifest["pseudo"] = {
        "source": pool_name,
        "weights": parameters.get("weights"),
        "label_conf": parameters.get("label_conf"),
        "ignore_conf": parameters.get("ignore_conf"),
        "mask_drop_ratio": parameters.get("mask_drop_ratio"),
        "imgsz": parameters.get("imgsz"),
        "selection": plan["selection"].get("parameters"),
        "frames_added": len(plan["kept"]),
        "boxes_per_class": dict(plan["boxes"]),
        "excluded_prefixes": list(prefixes),
        "excluded_stems": plan["excluded"],
    }
    return manifest


def data_yaml_text(base_root: Path, target: Path) -> str:
    lines = (base_root / "data.yaml").read_text(encoding="utf-8").splitlines()
    return "\n".join(f"path: {target}" if line.startswith("path:") else line for line in lines) + "\n"


def verify_copies(jobs: list[tuple[Path, Path]]) -> None:
    for source, copy in jobs:
        if not copy.is_file() or copy.stat().st_size != source.stat().st_size or sha256_of(copy) != sha256_of(source):
            raise StackError(f"copy differs from its source: {source.name}")


def build_stacked(base_root: Path, pool_dir: Path, datasets_root: Path, staging_root: Path, name: str, alias: str | None,
                  exclude_prefixes: tuple[str, ...], apply: bool, min_free_gb: float) -> dict:
    check_name(name, datasets_root)
    plan = plan_stack(base_root, pool_dir, exclude_prefixes)
    target = datasets_root / name
    staging = staging_root / f"{name}.tmp"
    jobs = copy_jobs(plan, staging)
    needed = sum(source.stat().st_size for source, _ in jobs)
    free = shutil.disk_usage(datasets_root).free
    if free - needed < min_free_gb * GIGABYTE:
        raise StackError(f"not enough free disk space: need {needed / GIGABYTE:.2f} GB and keep {min_free_gb} GB, {free / GIGABYTE:.2f} GB free")
    frames = {"train": len(plan["base"]["train"][0]) + len(plan["kept"]), "val": len(plan["base"]["val"][0])}
    report = {"name": name, "frames": frames, "added": len(plan["kept"]), "excluded_stems": plan["excluded"], "bytes": needed, "applied": False,
              "path": str(target)}
    if not apply:
        return report
    if staging.exists():
        raise StackError(f"staging folder already exists: {staging}; inspect it and move it away first")
    for _, copy in jobs:
        copy.parent.mkdir(parents=True, exist_ok=True)
    for source, copy in jobs:
        shutil.copyfile(source, copy)
    verify_copies(jobs)
    base_manifest = json.loads((base_root / "manifest.json").read_text(encoding="utf-8"))
    manifest = stacked_manifest(base_manifest, plan, base_root.name, pool_dir.name, name, alias, exclude_prefixes)
    (staging / "data.yaml").write_text(data_yaml_text(base_root, target), encoding="utf-8")
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for split in SPLITS:
        images = len(list((staging / "images" / split).glob("*.jpg")))
        labels = len(list((staging / "labels" / split).glob("*.txt")))
        if images != frames[split] or labels != frames[split]:
            raise StackError(f"{split} has {images} images and {labels} labels, expected {frames[split]} of each")
    staging.rename(target)
    if not any(staging_root.iterdir()):
        staging_root.rmdir()
    report["applied"] = True
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="base version folder name under dataset/detection/datasets/, for example v2.1.0")
    parser.add_argument("--pool", required=True, help="pseudo-label pool under dataset/detection/sources/pseudo_labeled/, for example pl1")
    parser.add_argument("--name", required=True, help="name of the new version, for example v3.0.0; must not exist yet")
    parser.add_argument("--alias", default=None, help="optional alias recorded in manifest.json, for example new_base_line")
    parser.add_argument("--exclude-prefix", action="append", default=None,
                        help="drop pool frames whose name starts with this camera id (repeatable); default: the three evaluation cameras")
    parser.add_argument("--min-free-gb", type=float, default=20.0, help="free disk space to keep after the copy")
    parser.add_argument("--apply", action="store_true", help="copy and publish (default: validate and report only)")
    args = parser.parse_args()
    prefixes = tuple(args.exclude_prefix) if args.exclude_prefix else EVALUATION_CAMERAS
    try:
        report = build_stacked(DATASETS_ROOT / args.base, PSEUDO_ROOT / args.pool, DATASETS_ROOT, STAGING_ROOT, args.name, args.alias, prefixes,
                               args.apply, args.min_free_gb)
    except StackError as error:
        raise SystemExit(f"ERROR: {error}")
    print(("BUILT" if report["applied"] else "DRY RUN") + f": {report['name']} train {report['frames']['train']:,} (+{report['added']:,} pseudo) "
          f"val {report['frames']['val']:,}, {report['bytes'] / GIGABYTE:.2f} GB, excluded {len(report['excluded_stems'])} frames")
    print(f"path: {report['path']}")
    if not report["applied"]:
        print("re-run with --apply to copy and publish")


if __name__ == "__main__":
    main()
