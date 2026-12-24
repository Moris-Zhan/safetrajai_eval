#!/usr/bin/env python3
"""
Multi-architecture detector benchmark (openspec change iterative-label-refinement, design D7).

Every model is trained and evaluated by the shared scripts train_finetune.py and eval_finetune.py, run with the
Python of the model's own conda environment (YOLOv13 needs its forked ultralytics in det_bench_v13; the others run in
det_bench). track_eval is never used or changed here. This file only orchestrates and records:

  run      fetch the COCO weights, train, evaluate the three sets, measure parameters and latency, write the record
  measure  (internal, runs inside the model's environment) package versions, parameter count, batch-1 latency

Output: runs/detection/finetune/bench/<model>/{eval.json,bench_record.json} next to the Ultralytics run folder.

Usage (any environment that has PyYAML-free stdlib; the work happens in the model's environment):
    python document/detection/scripts/train/bench_detectors.py run --model yolo12n_smoke --export ft_r2 \
        --train-list runs/detection/finetune/refine/lists/r2_t2.txt
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Mapping, NamedTuple, Optional, Sequence

from safetrajai.detection_layout import DETECTION_ROOT
from safetrajai.paths import PROJECT_ROOT
DETECTION_SCRIPTS = PROJECT_ROOT / "document" / "detection" / "scripts"
BENCH_RUNS = PROJECT_ROOT / "runs" / "detection" / "finetune" / "bench"
BENCH_WEIGHTS = PROJECT_ROOT / "models" / "detection" / "bench"
CONDA_ENVS = Path("/mnt/moris/miniconda3/envs")
EVAL_SETS = ("tune", "refine_val", "fair_val")
COCO_CLASSES = 80
YOLOV13_RELEASE = "https://github.com/iMoonLab/yolov13/releases/download/yolov13"

ENVIRONMENTS = ("det_bench", "det_bench_v13")


class BenchModel(NamedTuple):
    name: str
    env: str
    weights_file: str
    epochs: int
    freeze: Optional[int] = None
    weights_url: Optional[str] = None


BENCH_MODELS: Mapping[str, BenchModel] = {
    model.name: model for model in (
        BenchModel("yolo11x_coco", "det_bench", "yolo11x.pt", 100),
        BenchModel("yolo12x", "det_bench", "yolo12x.pt", 100),
        BenchModel("yolo26x", "det_bench", "yolo26x.pt", 100),
        BenchModel("rtdetr_x", "det_bench", "rtdetr-x.pt", 100),
        BenchModel("yolov13x", "det_bench_v13", "yolov13x.pt", 100, weights_url=f"{YOLOV13_RELEASE}/yolov13x.pt"),
        BenchModel("yolo12n_smoke", "det_bench", "yolo12n.pt", 1),
    )
}


def environment_python(env: str) -> Path:
    if env not in ENVIRONMENTS:
        raise KeyError(f"unknown benchmark environment {env!r}; expected one of {ENVIRONMENTS}")
    return CONDA_ENVS / env / "bin" / "python"


def run_name(model: BenchModel) -> str:
    return f"bench/{model.name}"


def train_command(model: BenchModel, export: str, train_list: Path, imgsz: int, weights: Path,
                  batch: int = 16, seed: int = 0) -> list[str]:
    command = [str(environment_python(model.env)), str(DETECTION_SCRIPTS / "train" / "train_finetune.py"), "--export", export,
               "--name", run_name(model), "--train-list", str(train_list), "--weights", str(weights),
               "--epochs", str(model.epochs), "--patience", "0", "--imgsz", str(imgsz), "--batch", str(batch),
               "--seed", str(seed)]
    if model.freeze is not None:
        command += ["--freeze", str(model.freeze)]
    return command


def eval_command(model: BenchModel, weights: Path, out: Path, imgsz: int) -> list[str]:
    return [str(environment_python(model.env)), str(DETECTION_SCRIPTS / "train" / "eval_finetune.py"), "--sets", *EVAL_SETS,
            "--imgsz", str(imgsz), "--out", str(out), f"{model.name}={weights}"]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def mean_latency_ms(speeds: Sequence[Mapping[str, float]]) -> dict:
    """Mean per-image milliseconds: preprocess, inference, postprocess (NMS included where the model has it), total."""
    if not speeds:
        raise ValueError("no latency measurements")
    parts = {key: sum(item[key] for item in speeds) / len(speeds) for key in ("preprocess", "inference", "postprocess")}
    return {**parts, "total": sum(parts.values())}


def build_record(model: BenchModel, packages: Mapping[str, str], weights_source: str, weights_sha256: str,
                 trained_weights_sha256: str, parameters: int, latency_ms: Mapping[str, float], eval_json: Path,
                 export: str) -> dict:
    return {"model": model.name, "environment": model.env, "export": export, "epochs": model.epochs,
            "freeze": model.freeze, "packages": dict(packages),
            "weights": {"source": weights_source, "sha256": weights_sha256, "trained_sha256": trained_weights_sha256},
            "parameters": parameters, "latency_ms": dict(latency_ms), "eval_json": str(eval_json)}


def fetch_weights(model: BenchModel) -> tuple[Path, str]:
    """The model's COCO weights file and where it came from; downloads into models/detection/bench/ when it is not there yet."""
    target = BENCH_WEIGHTS / model.weights_file
    if model.weights_url is not None:
        source = model.weights_url
        if not target.exists():
            BENCH_WEIGHTS.mkdir(parents=True, exist_ok=True)
            subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(target), source], check=True)
        return target, source
    source = f"ultralytics-assets:{model.weights_file}"
    if not target.exists():
        BENCH_WEIGHTS.mkdir(parents=True, exist_ok=True)
        code = "from ultralytics.utils.downloads import attempt_download_asset as get; import sys; get(sys.argv[1])"
        subprocess.run([str(environment_python(model.env)), "-c", code, str(target)], check=True, cwd=PROJECT_ROOT)
    if not target.exists():
        raise SystemExit(f"{model.weights_file} was not downloaded into {BENCH_WEIGHTS}")
    return target, source


def require_coco_classes(class_count: int, weights: Path) -> None:
    if class_count != COCO_CLASSES:
        raise ValueError(f"{weights.name} has {class_count} classes; a COCO start checkpoint has {COCO_CLASSES}")


def run_class_count(args: argparse.Namespace) -> None:
    """Runs inside the model's environment: prints the number of classes of a checkpoint."""
    from ultralytics import RTDETR, YOLO

    loader = RTDETR if "rtdetr" in args.weights.name.lower() else YOLO
    print(len(loader(str(args.weights)).names))


def check_start_weights(model: BenchModel, weights: Path) -> None:
    counted = subprocess.run([str(environment_python(model.env)), str(Path(__file__).resolve()), "class-count",
                              "--weights", str(weights)], check=True, capture_output=True, text=True, cwd=PROJECT_ROOT)
    require_coco_classes(int(counted.stdout.strip().splitlines()[-1]), weights)


def run_measure(args: argparse.Namespace) -> None:
    """Runs inside the model's environment: prints one JSON object on stdout."""
    import torch
    import ultralytics
    from ultralytics import RTDETR, YOLO

    loader = RTDETR if "rtdetr" in args.weights.name.lower() else YOLO
    model = loader(str(args.weights))
    images = sorted(args.images_dir.glob("*.jpg"))[:args.count + args.warmup]
    if len(images) <= args.warmup:
        raise SystemExit(f"{args.images_dir} holds too few images for {args.warmup} warm-up + measurements")
    speeds = [model.predict(str(image), imgsz=args.imgsz, batch=1, verbose=False, device=0)[0].speed
              for image in images]
    print(json.dumps({"packages": {"ultralytics": ultralytics.__version__, "torch": torch.__version__},
                      "parameters": sum(parameter.numel() for parameter in model.model.parameters()),
                      "speeds": speeds[args.warmup:]}))


def load_refine_round():
    spec = importlib.util.spec_from_file_location("refine_round", DETECTION_SCRIPTS / "refine" / "refine_round.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_model(args: argparse.Namespace) -> None:
    model = BENCH_MODELS[args.model]
    refine = load_refine_round()
    weights, source = fetch_weights(model)
    check_start_weights(model, weights)
    run_dir = BENCH_RUNS / model.name
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    log = BENCH_RUNS / f"{model.name}.log"

    def launch(resume: bool) -> int:
        refine.wait_for_gpu()
        command = train_command(model, args.export, args.train_list.resolve(), args.imgsz, weights, args.batch, args.seed)
        if resume:
            command.append("--resume")
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"# launch resume={resume}\n")
            handle.flush()
            return subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT).returncode

    refine.train_until_done(launch, run_dir, model.epochs, discard=shutil.rmtree)
    trained = run_dir / "weights" / "last.pt"
    eval_json = run_dir / "eval.json"
    refine.wait_for_gpu()
    subprocess.run(eval_command(model, trained, eval_json, args.imgsz), check=True, cwd=PROJECT_ROOT)
    measured = subprocess.run(
        [str(environment_python(model.env)), str(Path(__file__).resolve()), "measure", "--weights", str(trained),
         "--images-dir", str(DETECTION_ROOT / args.export / "images" / "val"),
         "--imgsz", str(args.imgsz)], check=True, capture_output=True, text=True, cwd=PROJECT_ROOT)
    measurement = json.loads(measured.stdout.strip().splitlines()[-1])
    record = build_record(model, measurement["packages"], source, sha256_of(weights), sha256_of(trained),
                          measurement["parameters"], mean_latency_ms(measurement["speeds"]), eval_json, args.export)
    (run_dir / "bench_record.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{model.name}: done -> {run_dir / 'bench_record.json'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="train, evaluate and record one model")
    run.add_argument("--model", required=True, choices=sorted(BENCH_MODELS))
    run.add_argument("--export", required=True, help="training export version under dataset/detection/")
    run.add_argument("--train-list", type=Path, required=True, help="training image list shared by every model")
    run.add_argument("--imgsz", type=int, default=640)
    run.add_argument("--batch", type=int, default=16)
    run.add_argument("--seed", type=int, default=0)
    count = commands.add_parser("class-count", help="internal: number of classes of a checkpoint")
    count.add_argument("--weights", type=Path, required=True)
    measure = commands.add_parser("measure", help="internal: versions, parameter count and latency in this environment")
    measure.add_argument("--weights", type=Path, required=True)
    measure.add_argument("--images-dir", type=Path, required=True)
    measure.add_argument("--imgsz", type=int, default=640)
    measure.add_argument("--count", type=int, default=100)
    measure.add_argument("--warmup", type=int, default=10)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    {"run": run_model, "measure": run_measure, "class-count": run_class_count}[args.command](args)


if __name__ == "__main__":
    main()
