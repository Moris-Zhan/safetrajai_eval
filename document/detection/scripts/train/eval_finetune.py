#!/usr/bin/env python3
"""
Compare detector weights on the validation split of an export, per camera and combined.

Evaluation protocol (document/detection/dataset-build-rules.md section 8): use the weights of the
last epoch (weights/last.pt), never pick a checkpoint on the fair cameras, and report per-class
mAP50-95 for each validation camera and for all of them together.

Output: <out>/results.json ({"<subset>/<name>": {"frames", "map50", "map50_95", "per_class_ap50_95"}}),
<out>/val_<subset>.txt and data_<subset>.yaml (Ultralytics image lists), <out>/runs/ (Ultralytics val folders).

Usage (conda env track_eval):
    python document/detection/scripts/train/eval_finetune.py --export ft_v3 --out runs/detection/finetune/eval_v3c \\
        base=models/detection/yolo11x_base.pt v3=runs/detection/finetune/ft_v3_e0/weights/last.pt

Three-set mode (openspec change iterative-label-refinement, D2): --sets evaluates the C000025 tune subset, the
refinement validation frames and fair_val in one command, mAP50-95 and mAP50 overall and per class (per sequence /
camera as extra subsets), at every --imgsz, into one JSON (--out is a file here):
    python document/detection/scripts/train/eval_finetune.py --sets tune refine_val fair_val --imgsz 640 \\
        --out runs/detection/finetune/refine/eval/base.json base=models/detection/yolo11x_base.pt
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import yaml

from safetrajai.classes import CLASS_NAMES
from safetrajai.detection_layout import DATASETS_ROOT, FAIR_VAL_ROOT, REFINE_VAL_ROOT

from safetrajai.paths import PROJECT_ROOT
EXPORTS = DATASETS_ROOT
TUNE_DATA = PROJECT_ROOT / "runs" / "detection" / "finetune" / "all8_tune_data.yaml"
TRACK_DATASET = PROJECT_ROOT / "dataset" / "track" / "cctv_all8_v1"
EVAL_SETS = ("tune", "refine_val", "fair_val")


def camera_of(image: Path) -> str:
    return image.name.split("_", 1)[0]


def write_subsets(export_root: Path, out: Path) -> Dict[str, Path]:
    images = sorted((export_root / "images" / "val").glob("*.jpg"))
    if not images:
        raise SystemExit(f"no validation images in {export_root / 'images' / 'val'}")
    groups: Dict[str, List[Path]] = defaultdict(list)
    for image in images:
        groups[camera_of(image)].append(image)
    groups["combined"] = images
    names = yaml.safe_load((export_root / "data.yaml").read_text(encoding="utf-8"))["names"]
    data_files = {}
    for subset, members in groups.items():
        listing = out / f"val_{subset}.txt"
        listing.write_text("\n".join(str(path) for path in members) + "\n", encoding="utf-8")
        data = out / f"data_{subset}.yaml"
        data.write_text(yaml.safe_dump({"path": str(export_root), "train": "images/train", "val": str(listing),
                                        "names": names}, sort_keys=False, allow_unicode=True), encoding="utf-8")
        data_files[subset] = data
    return data_files


def summarize_metrics(metrics) -> dict:
    """mAP50-95, mAP50 and the per-class AP of one Ultralytics val result; classes without ground truth are None."""
    box = metrics.box
    ap_all = dict(zip((int(cls) for cls in box.ap_class_index), (float(v) for v in box.ap)))
    ap_50 = dict(zip((int(cls) for cls in box.ap_class_index), (float(v) for v in box.ap50)))
    names = {int(cls): name for cls, name in metrics.names.items()}
    return {"map50_95": float(box.map), "map50": float(box.map50),
            "per_class_ap50_95": {name: ap_all.get(cls) for cls, name in sorted(names.items())},
            "per_class_ap50": {name: ap_50.get(cls) for cls, name in sorted(names.items())}}


def write_tune_data(out: Path = TUNE_DATA, track_dataset: Path = TRACK_DATASET) -> Path:
    """Ultralytics data yaml of the tuning sequences (splits/tune.txt) from the dataset's own YOLO annotations."""
    sequences = (track_dataset / "splits" / "tune.txt").read_text(encoding="utf-8").split()
    images = [str(track_dataset / "sources" / "annotations" / sequence / "images") for sequence in sequences]
    names = dict(sorted(CLASS_NAMES.items()))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump({"train": images, "val": images, "names": names}, sort_keys=False, allow_unicode=True),
                   encoding="utf-8")
    return out


def set_data_files(name: str, work: Path, fair_val_root: Path = FAIR_VAL_ROOT,
                   refine_val_root: Path = REFINE_VAL_ROOT) -> Dict[str, Path]:
    """Ultralytics data yaml of each subset of an evaluation set, "all" first; the extra subsets (fair_val cameras,
    refinement validation sequences) are for reporting only."""
    if name == "tune":
        return {"all": write_tune_data()}
    if name == "refine_val":
        extra = sorted(path for path in refine_val_root.glob("data_*.yaml"))
        return {"all": refine_val_root / "data.yaml", **{path.stem[len("data_"):]: path for path in extra}}
    if name == "fair_val":
        images = sorted((fair_val_root / "images").glob("*.jpg"))
        names = dict(sorted(CLASS_NAMES.items()))
        groups: Dict[str, List[Path]] = {"all": images}
        for image in images:
            groups.setdefault(camera_of(image), []).append(image)
        work.mkdir(parents=True, exist_ok=True)
        files = {}
        for subset, members in groups.items():
            listing = work / f"fair_val_{subset}.txt"
            listing.write_text("\n".join(str(path) for path in members) + "\n", encoding="utf-8")
            data = work / f"fair_val_{subset}.yaml"
            data.write_text(yaml.safe_dump({"path": str(fair_val_root), "train": str(listing), "val": str(listing),
                                            "names": names}, sort_keys=False, allow_unicode=True), encoding="utf-8")
            files[subset] = data
        return files
    raise ValueError(f"unknown evaluation set {name!r}")


def evaluate_weights(run_val: Callable[[Path, int], object], sets: Mapping[str, Mapping[str, Path]],
                     image_sizes: Sequence[int]) -> dict:
    """{imgsz: {set: {subset: summary}}} for one set of weights; run_val(data_yaml, imgsz) -> Ultralytics metrics."""
    return {str(size): {name: {subset: summarize_metrics(run_val(data, size)) for subset, data in files.items()}
                        for name, files in sets.items()} for size in image_sizes}


def weights_entry(weights: Path, ultralytics_version: str, sizes: Mapping[str, object]) -> dict:
    """One weights entry of the --sets output; the Ultralytics version lets a judgement refuse to compare scores
    that came from different validation programs."""
    return {"weights": str(weights), "ultralytics": ultralytics_version, "sizes": sizes}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", help="export version whose images/val is the evaluation set (export mode)")
    parser.add_argument("--sets", nargs="+", choices=EVAL_SETS,
                        help="evaluate these sets (tune, refine_val, fair_val) into one JSON; --out is that file")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, nargs="+", default=[640])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("weights", nargs="+", help="name=path pairs, e.g. base=models/detection/yolo11x_base.pt")
    args = parser.parse_args(argv)
    if args.sets is None and not args.export:
        parser.error("--export is required unless --sets is given")
    if args.sets is None and len(args.imgsz) != 1:
        parser.error("several --imgsz values are only supported with --sets")
    return args


def parse_weights(items: Sequence[str]) -> List[tuple]:
    pairs = []
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not Path(path).exists():
            raise SystemExit(f"bad weights argument {item!r} (expected name=existing_path)")
        pairs.append((name, Path(path).resolve()))
    return pairs


def run_sets(args: argparse.Namespace) -> None:
    import ultralytics
    from ultralytics import YOLO

    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.parent / f"{out.stem}_work"
    sets = {name: set_data_files(name, work) for name in args.sets}
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for name, weights in parse_weights(args.weights):
        model = YOLO(str(weights))

        def run_val(data: Path, imgsz: int):
            return model.val(data=str(data), imgsz=imgsz, batch=args.batch, workers=0, verbose=False, plots=False,
                             project=str(work / "runs"), name=f"{name}_{data.stem}_{imgsz}", exist_ok=True)

        results[name] = weights_entry(weights, ultralytics.__version__, evaluate_weights(run_val, sets, args.imgsz))
        out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
        for size, per_set in results[name]["sizes"].items():
            print(name, size, {key: round(value["all"]["map50_95"], 4) for key, value in per_set.items()}, flush=True)


def main() -> None:
    args = parse_args()
    if args.sets:
        run_sets(args)
        return
    args.imgsz = args.imgsz[0]

    pairs = parse_weights(args.weights)

    args.out.mkdir(parents=True, exist_ok=True)
    data_files = write_subsets(EXPORTS / args.export, args.out.resolve())
    results_path = args.out / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}

    from ultralytics import YOLO

    for name, weights in pairs:
        model = YOLO(str(weights))
        for subset, data in data_files.items():
            metrics = model.val(data=str(data), split="val", imgsz=args.imgsz, batch=args.batch, workers=0,
                                verbose=False, plots=False, project=str(args.out.resolve() / "runs"),
                                name=f"{name}_{subset}", exist_ok=True)
            per_class = {model.names[int(cls)]: float(metrics.box.maps[int(cls)]) for cls in metrics.box.ap_class_index}
            results[f"{subset}/{name}"] = {
                "weights": str(weights), "frames": len(data.with_name(f"val_{subset}.txt").read_text().split()),
                "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map), "per_class_ap50_95": per_class}
            results_path.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"{subset}/{name}: mAP50-95 {metrics.box.map:.4f}", flush=True)


if __name__ == "__main__":
    main()
