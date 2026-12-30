"""Copy a fine-tune export and replace the frames people reviewed with their human labels (E2).

Every reviewed frame of the pilot and of --round must already be in the base export's train split. Replaced frames
are rebuilt from the original review image: ignore boxes painted gray (114), no label. All other images and labels
are hard links into the base export (same disk, no data copied).

With --labels <hl_version> --split train (openspec change iterative-label-refinement) the human frames come from a frozen
human-label set instead: only its train-role frames are painted over the base, and every base train frame that is a
refinement validation frame or closer than 30 s to one is removed. Evaluation cameras are refused.

Usage (conda env track_eval):
    python document/detection/scripts/data/export_human_override.py --base ft_e0 --name v1.0.0 --round train_r2
    python document/detection/scripts/data/export_human_override.py --base v1.0.0 --name v1.1.0 --labels hl_v1 --split train
    python document/detection/scripts/train/train_finetune.py --export v1.0.0 --name v1.0.0_s0 --optimizer AdamW --lr0 1e-5 \
        --freeze 10 --epochs 50 --freeze-bn --seed 0
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

from safetrajai.detection_layout import DATASETS_ROOT, version_root
from safetrajai.paths import PROJECT_ROOT
DETECTION_SCRIPTS = PROJECT_ROOT / "document" / "detection" / "scripts"

EXPORTS = DATASETS_ROOT


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def base_stem(review_image: str) -> str:
    return Path(review_image).stem.replace("_f", "_", 1)


def _refine():
    return _load("refine_round", DETECTION_SCRIPTS / "refine" / "refine_round.py")


def stem_tag(stem: str) -> str:
    """<camera>_<timestamp> of a base frame; mined person frames carry an `m_` prefix."""
    return stem.removeprefix("m_").rpartition("_")[0]


def human_train_frames(human_labels: Path) -> list[dict]:
    """Train-role frames of a human-label set (validation and 30 s gap frames are not training data)."""
    frames = json.loads((human_labels / "labels.json").read_text(encoding="utf-8"))["frames"]
    roles = json.loads((human_labels / "split.json").read_text(encoding="utf-8"))["roles"]
    return [{"key": key, **frames[key]} for key in sorted(frames) if roles[key] == "train"]


def refinement_removals(train_stems: Sequence[str], human_labels: Path) -> set[str]:
    """Base train frames that may not be trained on: refinement validation frames and frames of the same sequence
    closer than the gap to one. Evaluation cameras never belong in a training export."""
    refine = _refine()
    banned = sorted({stem_tag(stem).split("_", 1)[0] for stem in train_stems} & set(refine.EVALUATION_CAMERAS))
    if banned:
        raise ValueError(f"evaluation cameras in the training frames: {banned}")
    frames = json.loads((human_labels / "labels.json").read_text(encoding="utf-8"))["frames"]
    roles = json.loads((human_labels / "split.json").read_text(encoding="utf-8"))["roles"]
    validation: dict[str, list[tuple[int, float]]] = {}
    for key, role in roles.items():
        if role == "val":
            frame = frames[key]
            validation.setdefault(refine.sequence_tag(frame["seq"]), []).append((frame["frame_idx"], frame["fps"]))
    removed = set()
    for stem in train_stems:
        index = stem.rpartition("_")[2]
        tag = stem_tag(stem)
        if any(abs(int(index) - idx) < refine.GAP_SECONDS * fps for idx, fps in validation.get(tag, [])):
            removed.add(stem)
    return removed


def export_override(base: Path, out: Path,
                    overrides: Mapping[str, tuple[np.ndarray, Sequence[Mapping]]],
                    remove: set[str] = frozenset()) -> dict[str, int]:
    if out.exists():
        raise SystemExit(f"{out} exists; use a new --name")
    prelabel = _load("prelabel_round", Path(__file__).with_name("prelabel_round.py"))
    train_stems = {path.stem for path in (base / "images" / "train").glob("*.jpg")}
    missing = sorted(set(overrides) - train_stems)
    if missing:
        raise ValueError(f"{len(missing)} reviewed frames are not in {base.name} train: {missing[:5]}")
    clash = sorted(set(overrides) & set(remove))
    if clash:
        raise ValueError(f"{len(clash)} frames are both replaced and removed: {clash[:5]}")
    counts = {"train": 0, "val": 0, "replaced": 0, "removed": 0}
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        for image_path in sorted((base / "images" / split).glob("*.jpg")):
            stem = image_path.stem
            if split == "train" and stem in remove:
                counts["removed"] += 1
                continue
            counts[split] += 1
            if split == "train" and stem in overrides:
                image, boxes = overrides[stem]
                painted, lines = prelabel.training_sample(image, boxes)
                cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), painted, [cv2.IMWRITE_JPEG_QUALITY, 95])
                (out / "labels" / split / f"{stem}.txt").write_text("".join(f"{line}\n" for line in lines),
                                                                     encoding="utf-8")
                counts["replaced"] += 1
                continue
            os.link(image_path, out / "images" / split / image_path.name)
            label = base / "labels" / split / f"{stem}.txt"
            if label.exists():
                os.link(label, out / "labels" / split / label.name)
    data_yaml = (base / "data.yaml").read_text(encoding="utf-8").splitlines()
    (out / "data.yaml").write_text("\n".join([f"path: {out}"] + [line for line in data_yaml
                                                                 if not line.startswith("path:")]) + "\n",
                                   encoding="utf-8")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="v1.0.0", help="base export under dataset/detection/")
    parser.add_argument("--name", required=True, help="new export name, e.g. v1.0.0")
    parser.add_argument("--round", default=None, help="review round whose done frames are used with the pilot "
                                                      "(default train_r2 when --labels is not given)")
    parser.add_argument("--labels", help="frozen human-label version under dataset/detection/sources/annotated/human_labels/")
    parser.add_argument("--split", choices=["train"], help="with --labels: use its train-role frames")
    args = parser.parse_args()
    if args.labels and (args.round or args.split != "train"):
        parser.error("--labels needs --split train and cannot be combined with --round")
    if not args.labels and args.split:
        parser.error("--split is only used with --labels")

    prelabel = _load("prelabel_round", Path(__file__).with_name("prelabel_round.py"))
    base, out = EXPORTS / args.base, version_root(args.name)
    remove: set[str] = set()
    if args.labels:
        labels_dir = _refine().HUMAN_LABELS / args.labels
        frames = human_train_frames(labels_dir)
        overrides = {base_stem(frame["image"]): (cv2.imread(str(prelabel.image_path(frame))), frame["boxes"])
                     for frame in frames}
        remove = refinement_removals(sorted(path.stem for path in (base / "images" / "train").glob("*.jpg")), labels_dir)
        source = {"labels": args.labels, "split": args.split, "human_frames": {"train": len(frames)}}
    else:
        round_name = args.round or "train_r2"
        pilot_done, round_done = prelabel.reviewed_frames(round_name)
        frames = pilot_done + round_done
        overrides = {base_stem(frame["image"]): (cv2.imread(str(prelabel.image_path(frame))), frame["final"])
                     for frame in frames}
        source = {"round": round_name, "human_frames": {"pilot": len(pilot_done), round_name: len(round_done)}}
    if len(overrides) != len(frames):
        raise SystemExit("two reviewed frames map to the same base frame")
    try:
        counts = export_override(base, out, overrides, remove)
    except Exception:
        if out.exists():
            shutil.rmtree(out)
        raise
    base_record = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    (out / "manifest.json").write_text(json.dumps({
        "version": args.name, "base": args.base, **source,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "frames": {"train": counts["train"], "val": counts["val"]}, "replaced": counts["replaced"],
        "removed": counts["removed"], "removed_stems": sorted(remove),
        "ignore": "painted gray (114), no label", "val": base_record.get("val"),
        "replaced_stems": sorted(overrides)}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{args.name}: train {counts['train']} (human {counts['replaced']}, removed {counts['removed']}), "
          f"val {counts['val']} -> {out}")


if __name__ == "__main__":
    main()
