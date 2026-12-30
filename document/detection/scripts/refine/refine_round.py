"""Iterative label refinement driver (openspec change iterative-label-refinement).

  labels   freeze the reviewed pilot + round-2 frames as a human-label set and split off the refinement validation frames
           -> dataset/detection/sources/annotated/human_labels/<name>/{labels.json,split.json,record.json}
  train / eval / decide   one strategy trial: train (resumes after crashes), evaluate on the three sets, judge it
  reference  record the reference detector's scores in runs/detection/finetune/refine/state.json
  refine-val  build the Ultralytics validation dataset of the refinement validation frames (ignore painted gray)
           -> dataset/detection/benchmarks/refine_val/

Usage (conda env track_eval):
    python document/detection/scripts/refine/refine_round.py labels --name hl_v1
    python document/detection/scripts/refine/refine_round.py refine-val --labels hl_v1
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
import yaml

from safetrajai.classes import CLASS_NAMES
from safetrajai.paths import PROJECT_ROOT
DETECTION_SCRIPTS = PROJECT_ROOT / "document" / "detection" / "scripts"
from safetrajai.evaluation.dataset_layout import load_dataset_registry, stage2_seq_dir
from safetrajai.detection_layout import DATASETS_ROOT, HUMAN_LABELS_ROOT, REFINE_VAL_ROOT, version_root
from safetrajai.paths import CONFIG_DIR, PROJECT_ROOT
from safetrajai.reid.acceptance import parse_summary
from safetrajai.tracking.config import load_track_config

HUMAN_LABELS = HUMAN_LABELS_ROOT
VIDEOS = PROJECT_ROOT / "dataset" / "raw" / "videos"

EVALUATION_CAMERAS = ("C000025", "C000012", "C000056")
WHOLE_VALIDATION_SEQUENCES = ("C000054 民族一路 天祥二路_20250629082435",)
VALIDATION_FRACTION = 0.2
GAP_SECONDS = 30.0
ROUNDS = ("train_pilot", "train_r2")

RUN_ROOT = PROJECT_ROOT / "runs" / "detection" / "finetune" / "refine"
GROUP_SNAPSHOT = PROJECT_ROOT / "runs" / "detection" / "label_review" / "backups" / "task3_pre_corrections_20261113T033126Z.json"
STATE_FILE = RUN_ROOT / "state.json"
NOISE_FLOOR = 0.005
REFINE_MARGIN = 2 * NOISE_FLOOR
TUNE_MEAN_DROP = 0.05
TUNE_CLASS_DROP = 0.08
MAX_TRIALS = 8
MAX_HOLDOUT = 3
EPS = 1e-9


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def camera_of(sequence: str) -> str:
    return sequence.split(" ", 1)[0].split("_", 1)[0]


def split_frames(frames: Sequence[Mapping], fps_by_sequence: Mapping[str, float],
                 whole_sequences: Sequence[str] = WHOLE_VALIDATION_SEQUENCES,
                 fraction: float = VALIDATION_FRACTION, gap_seconds: float = GAP_SECONDS) -> dict:
    """Role of every frame: "val" (whole named sequences, plus the last `fraction` of every other sequence by
    frame_idx), "gap" (a train frame closer than `gap_seconds` to a validation frame of its sequence) or "train"."""
    by_sequence: dict[str, list[Mapping]] = defaultdict(list)
    for frame in frames:
        by_sequence[frame["seq"]].append(frame)
    roles: dict[str, str] = {}
    per_sequence: dict[str, dict[str, int]] = {}
    for sequence, members in by_sequence.items():
        ordered = sorted(members, key=lambda frame: (frame["frame_idx"], frame["key"]))
        count = len(ordered) if sequence in whole_sequences else max(1, round(fraction * len(ordered)))
        validation = ordered[len(ordered) - count:]
        validation_idx = [frame["frame_idx"] for frame in validation]
        gap_frames = gap_seconds * fps_by_sequence[sequence]
        tally = Counter()
        for frame in ordered:
            if frame in validation:
                role = "val"
            elif any(abs(frame["frame_idx"] - idx) < gap_frames for idx in validation_idx):
                role = "gap"
            else:
                role = "train"
            roles[frame["key"]] = role
            tally[role] += 1
        per_sequence[sequence] = {role: tally[role] for role in ("train", "val", "gap")}
    return {"roles": roles, "per_sequence": per_sequence}


def create_human_labels(frames: Sequence[Mapping], fps_by_sequence: Mapping[str, float], out: Path,
                        sources: Mapping) -> dict:
    """Write the frozen human-label set; nothing is written when a frame is unfinished, belongs to an evaluation
    camera, or `out` already exists."""
    if out.exists():
        raise ValueError(f"{out} exists; a human-label version is never rewritten")
    unfinished = [frame["key"] for frame in frames if frame.get("final") is None]
    if unfinished:
        raise ValueError(f"{len(unfinished)} unfinished frames: {unfinished[:10]}")
    evaluation = sorted({camera_of(frame["seq"]) for frame in frames} & set(EVALUATION_CAMERAS))
    if evaluation:
        raise ValueError(f"evaluation cameras may not enter the human-label set: {evaluation}")
    split = split_frames(frames, fps_by_sequence)
    counts = Counter(split["roles"].values())
    record = {"version": out.name, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "sources": dict(sources), "frames": len(frames), "counts": {role: counts[role] for role in ("train", "val", "gap")},
              "per_sequence": split["per_sequence"], "validation_fraction": VALIDATION_FRACTION,
              "gap_seconds": GAP_SECONDS, "whole_validation_sequences": list(WHOLE_VALIDATION_SEQUENCES)}
    labels = {"frames": {frame["key"]: {
        "round": frame["round"], "frame": frame["frame"], "image": frame["image"], "seq": frame["seq"],
        "frame_idx": frame["frame_idx"], "fps": fps_by_sequence[frame["seq"]],
        "boxes": [{"label": box["label"], "xyxy": [float(v) for v in box["xyxy"]]} for box in frame["final"]]}
        for frame in frames}}
    out.mkdir(parents=True)
    for name, content in (("labels.json", labels), ("split.json", {"roles": split["roles"]}), ("record.json", record)):
        (out / name).write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
    return record


def frame_stem(image: str) -> str:
    return Path(image).stem.replace("_f", "_", 1)


def sequence_tag(sequence: str) -> str:
    return f"{camera_of(sequence)}_{sequence.rsplit('_', 1)[-1]}"


def build_refine_val(human_labels: Path, out: Path, read_image: Callable[[Mapping], np.ndarray]) -> dict:
    """Ultralytics val dataset of the refinement validation frames: original frames, ignore boxes painted gray (114),
    YOLO labels, an overall yaml and one yaml (image list) per sequence."""
    import cv2

    if out.exists():
        raise ValueError(f"{out} exists; the refinement validation set is never rewritten")
    prelabel = _load("prelabel_round", DETECTION_SCRIPTS / "data" / "prelabel_round.py")
    frames = json.loads((human_labels / "labels.json").read_text(encoding="utf-8"))["frames"]
    roles = json.loads((human_labels / "split.json").read_text(encoding="utf-8"))["roles"]
    (out / "images" / "val").mkdir(parents=True)
    (out / "labels" / "val").mkdir(parents=True)
    (out / "lists").mkdir()
    listings: dict[str, list[str]] = defaultdict(list)
    boxes = 0
    for key in sorted(key for key, role in roles.items() if role == "val"):
        frame = frames[key]
        painted, lines = prelabel.training_sample(read_image(frame), frame["boxes"])
        stem = frame_stem(frame["image"])
        image_file = out / "images" / "val" / f"{stem}.jpg"
        cv2.imwrite(str(image_file), painted, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / "labels" / "val" / f"{stem}.txt").write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        listings[sequence_tag(frame["seq"])].append(str(image_file))
        boxes += len(lines)
    names = {cls: name for cls, name in sorted(CLASS_NAMES.items())}
    (out / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(out), "train": "images/val", "val": "images/val", "names": names},
        sort_keys=False, allow_unicode=True), encoding="utf-8")
    for tag, images in listings.items():
        listing = out / "lists" / f"{tag}.txt"
        listing.write_text("\n".join(images) + "\n", encoding="utf-8")
        (out / f"data_{tag}.yaml").write_text(yaml.safe_dump(
            {"path": str(out), "train": str(listing), "val": str(listing), "names": names},
            sort_keys=False, allow_unicode=True), encoding="utf-8")
    return {"frames": sum(len(images) for images in listings.values()), "boxes": boxes,
            "per_sequence": {tag: len(images) for tag, images in sorted(listings.items())}}


def _class_deltas(candidate: Mapping, reference: Mapping) -> dict[str, float]:
    return {name: candidate[name] - reference[name] for name in reference
            if reference.get(name) is not None and candidate.get(name) is not None}


def decide(candidate: Mapping, reference: Mapping, previous_best: Mapping | None = None) -> dict:
    """Acceptance of one training trial against the reference detector. refine_val and tune are judged on mAP50 (their
    ground truth keeps the reference detector's own box geometry, which mAP50-95 would reward); fair_val, whose labels
    are independent, on mAP50-95. `candidate`, `reference` and `previous_best` are {set: {"map50_95", "per_class",
    "map50", "per_class_map50"}} for the sets refine_val, fair_val and tune; per-class values may be None. Classes
    without ground truth are skipped. From round 2 on, `previous_best` (the best accepted model of the earlier rounds)
    adds a condition on the refinement validation mean."""
    checks: dict[str, dict] = {}

    def check(name: str, value: float, threshold: float, passed: bool, **extra) -> None:
        checks[name] = {"passed": passed, "value": value, "threshold": threshold, **extra}

    refine_delta = candidate["refine_val"]["map50"] - reference["refine_val"]["map50"]
    check("refine_val_mean", refine_delta, REFINE_MARGIN, refine_delta >= REFINE_MARGIN - EPS)
    lower = {name: delta for name, delta in _class_deltas(candidate["refine_val"]["per_class_map50"],
                                                          reference["refine_val"]["per_class_map50"]).items() if delta < -EPS}
    check("refine_val_classes", min(lower.values(), default=0.0), 0.0, not lower, classes=lower)
    fair_delta = candidate["fair_val"]["map50_95"] - reference["fair_val"]["map50_95"]
    check("fair_val_total", fair_delta, 0.0, fair_delta >= -EPS)
    tune_delta = candidate["tune"]["map50"] - reference["tune"]["map50"]
    check("tune_mean", tune_delta, -TUNE_MEAN_DROP, tune_delta >= -TUNE_MEAN_DROP - EPS)
    collapsed = {name: delta for name, delta in _class_deltas(candidate["tune"]["per_class_map50"],
                                                              reference["tune"]["per_class_map50"]).items()
                 if delta < -TUNE_CLASS_DROP - EPS}
    check("tune_classes", min(collapsed.values(), default=0.0), -TUNE_CLASS_DROP, not collapsed, classes=collapsed)
    if previous_best is not None:
        gain = candidate["refine_val"]["map50"] - previous_best["refine_val"]["map50"]
        check("previous_round", gain, REFINE_MARGIN, gain >= REFINE_MARGIN - EPS)
    failed = [name for name, result in checks.items() if not result["passed"]]
    return {"accepted": not failed, "failed": failed, "checks": checks}


def scores_from_eval(entry: Mapping, imgsz: str = "640") -> dict:
    """The decide() input of one model entry of an eval_finetune.py --sets result."""
    sets = entry["sizes"][imgsz]
    return {name: {"map50_95": sets[name]["all"]["map50_95"], "per_class": sets[name]["all"]["per_class_ap50_95"],
                   "map50": sets[name]["all"]["map50"], "per_class_map50": sets[name]["all"]["per_class_ap50"]}
            for name in ("refine_val", "fair_val", "tune")}


def new_state() -> dict:
    return {"round": 1, "attempts": 0, "accepted": [], "reference": None, "holdout_used": 0, "seed1_passed": [],
            "agent_usage": {"boxes": 0, "tokens": 0}}


def begin_trial(state: Mapping) -> dict:
    if state["attempts"] >= MAX_TRIALS:
        raise ValueError(f"round {state['round']} already used its {MAX_TRIALS} trials")
    return {**state, "attempts": state["attempts"] + 1}


def accept_trial(state: Mapping, trial: str, weights: str, scores: Mapping) -> dict:
    """An accepted trial ends the round: the next round starts with a fresh attempt count."""
    entry = {"round": state["round"], "trial": trial, "weights": weights, "scores": dict(scores)}
    return {**state, "round": state["round"] + 1, "attempts": 0, "accepted": [*state["accepted"], entry]}


def begin_holdout(state: Mapping, model: str) -> dict:
    """One formal acceptance on the holdout sequences (three tracking scenarios) counts once."""
    if model not in state["seed1_passed"]:
        raise ValueError(f"{model}: seed 1 has not passed the acceptance gate; run it before the holdout")
    if state["holdout_used"] >= MAX_HOLDOUT:
        raise ValueError(f"the holdout was already used {MAX_HOLDOUT} times")
    return {**state, "holdout_used": state["holdout_used"] + 1}


def load_state(path: Path = STATE_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else new_state()


def save_state(path: Path, state: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")


def append_trial(path: Path, record: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_trials(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_train_list(export: Path, human_repeat: int, auto_ratio: float, seed: int) -> list[str]:
    """Image list of one training trial from a full export: every human frame (the export's replaced_stems) repeated
    `human_repeat` times and a seeded sample of `auto_ratio` of the other train frames, in file order."""
    if human_repeat < 1:
        raise ValueError(f"human_repeat must be at least 1, got {human_repeat}")
    if not 0.0 <= auto_ratio <= 1.0:
        raise ValueError(f"auto_ratio must be within 0..1, got {auto_ratio}")
    human = set(json.loads((export / "manifest.json").read_text(encoding="utf-8"))["replaced_stems"])
    images = sorted((export / "images" / "train").glob("*.jpg"))
    automatic = [path for path in images if path.stem not in human]
    keep = set(random.Random(seed).sample(range(len(automatic)), round(auto_ratio * len(automatic))))
    chosen = {path for index, path in enumerate(automatic) if index in keep}
    lines: list[str] = []
    for path in images:
        if path.stem in human:
            lines += [str(path.resolve())] * human_repeat
        elif path in chosen:
            lines.append(str(path.resolve()))
    return lines


def training_completed(run_dir: Path, epochs: int) -> bool:
    """A trial counts as trained only when results.csv holds every epoch and train_finetune.py wrote its record."""
    results = run_dir / "results.csv"
    if not results.exists() or not (run_dir / "train_record.json").exists():
        return False
    return len(results.read_text(encoding="utf-8").splitlines()) - 1 >= epochs


def epochs_done(run_dir: Path) -> int:
    results = run_dir / "results.csv"
    return len(results.read_text(encoding="utf-8").splitlines()) - 1 if results.exists() else 0


def recover_record(run_dir: Path) -> None:
    """The process died after the last epoch and before train_finetune.py wrote its record; the weights are complete."""
    (run_dir / "train_record.json").write_text(json.dumps({"recovered_after_crash": True}, indent=1), encoding="utf-8")


def train_until_done(run_train: Callable[[bool], int], run_dir: Path, epochs: int, discard: Callable[[Path], None],
                     max_launches: int = 30) -> dict:
    """Launch training until every epoch is done: after a crash (the known random segfault) continue from
    weights/last.pt; without a checkpoint the partial run is discarded and training starts again from scratch.
    A run with every epoch and its weights but no record (crash after the last epoch) is recovered, not resumed:
    Ultralytics refuses to resume a finished run."""
    launches = scratch = 0
    finished_without_record = lambda: (epochs_done(run_dir) >= epochs and (run_dir / "weights" / "last.pt").exists()
                                       and not (run_dir / "train_record.json").exists())
    while launches < max_launches:
        if finished_without_record():
            recover_record(run_dir)
            return {"launches": launches, "restarts_from_scratch": scratch, "recovered": True}
        resume = (run_dir / "weights" / "last.pt").exists()
        launches += 1
        code = run_train(resume)
        if training_completed(run_dir, epochs):
            return {"launches": launches, "restarts_from_scratch": scratch, "recovered": False}
        if finished_without_record():
            continue
        if code == 0:
            raise RuntimeError(f"{run_dir.name}: training ended cleanly but is not complete ({epochs} epochs expected)")
        if not (run_dir / "weights" / "last.pt").exists():
            discard(run_dir)
            scratch += 1
    raise RuntimeError(f"{run_dir.name}: training not complete after {max_launches} launches")


def gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return max(int(line) for line in out.split())


def wait_for_gpu(read_used_mib: Callable[[], int] = gpu_used_mib, sleep: Callable[[float], None] = time.sleep,
                 poll_seconds: float = 60.0, free_mib: int = 2000) -> float:
    """Wait (never stop anything) until the GPU memory in use by other work drops below `free_mib`."""
    waited = 0.0
    while read_used_mib() >= free_mib:
        sleep(poll_seconds)
        waited += poll_seconds
    return waited


def video_fps(sequence: str) -> float:
    import cv2

    capture = cv2.VideoCapture(str(VIDEOS / camera_of(sequence) / f"{sequence}.mp4"))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    if not fps or math.isnan(fps) or fps <= 0:
        raise ValueError(f"cannot read fps of {sequence}")
    return float(fps)


def reviewed_frames() -> tuple[list[dict], dict]:
    """Done and written-back (synced) frames of the pilot and of round 2, plus the problems found; the sources record
    names the snapshot files the answers were read against."""
    prelabel = _load("prelabel_round", DETECTION_SCRIPTS / "data" / "prelabel_round.py")
    prop = prelabel.prop
    work = PROJECT_ROOT / "runs" / "detection" / "label_review"
    problems: list[str] = []
    frames: list[dict] = []
    sources: dict = {}
    for round_name in ROUNDS:
        synced = set(json.loads((work / round_name / "synced.json").read_text(encoding="utf-8")))
        manifest_rows = len(prop._manifest(round_name))
        if round_name == "train_pilot":
            found = prop.pilot_frames()
            sources[round_name] = {"final_files": sorted(p.name for p in (work / round_name).glob("final_*.json")),
                                   "synced": len(synced)}
        else:
            snapshot = prop.newest_snapshot(round_name)
            found = prop.round_frames(round_name, prop.stored_answers(round_name))
            sources[round_name] = {"snapshot": snapshot.name, "synced": len(synced)}
        if len(found) != manifest_rows:
            problems.append(f"{round_name}: {len(found)} frames read, manifest lists {manifest_rows}")
        if len(synced) != manifest_rows:
            problems.append(f"{round_name}: {len(synced)} frames written back to CVAT, manifest lists {manifest_rows}")
        problems += [f"{frame['key']} not done" for frame in found if frame["final"] is None]
        frames += found
    if problems:
        raise ValueError("; ".join(problems))
    return frames, sources


def run_labels(args: argparse.Namespace) -> None:
    out = HUMAN_LABELS / args.name
    if out.exists():
        raise SystemExit(f"{out} exists; a human-label version is never rewritten")
    try:
        frames, sources = reviewed_frames()
        fps = {sequence: video_fps(sequence) for sequence in sorted({frame["seq"] for frame in frames})}
        record = create_human_labels(frames, fps, out, sources)
    except ValueError as error:
        raise SystemExit(f"refused: {error}")
    print(f"{args.name}: {record['frames']} frames -> {out}")
    print(f"  train {record['counts']['train']}, validation {record['counts']['val']}, "
          f"dropped by the {GAP_SECONDS:.0f} s gap {record['counts']['gap']}")
    for sequence, tally in sorted(record["per_sequence"].items()):
        print(f"  {sequence}: {tally}")


def run_refine_val(args: argparse.Namespace) -> None:
    import cv2

    prelabel = _load("prelabel_round", DETECTION_SCRIPTS / "data" / "prelabel_round.py")

    def read_image(frame: Mapping) -> np.ndarray:
        image = cv2.imread(str(prelabel.image_path(frame)))
        if image is None:
            raise SystemExit(f"cannot read {prelabel.image_path(frame)}")
        return image

    out = REFINE_VAL_ROOT
    try:
        result = build_refine_val(HUMAN_LABELS / args.labels, out, read_image)
    except ValueError as error:
        raise SystemExit(f"refused: {error}")
    print(f"refine_val: {result['frames']} frames, {result['boxes']} boxes -> {out}")
    for tag, count in result["per_sequence"].items():
        print(f"  {tag}: {count}")


SCENARIOS = ("bytetrack", "botsort_noreid", "botsort_reid")
SUBSETS = ("tune", "holdout")
TRACK_ROOT = RUN_ROOT / "track"
HOLDOUT_MARGIN = 0.02
TRACK_KEYS = ("HOTA", "DetA", "AssA")
CLASS_ORDER = tuple(CLASS_NAMES.values())


def track_config(scenario_config: Mapping, weights: str, subset: str, output_root: str) -> dict:
    """The scenario config with only the detector weights, the dataset split and the output folder replaced."""
    config = copy.deepcopy(dict(scenario_config))
    config["models"]["det_model_path"] = weights
    config["paths"]["SPLIT"] = subset
    config["paths"]["OUTPUT_ROOT"] = output_root
    return config


def write_track_configs(weights: str, name: str, subset: str, scenarios: Sequence[str] = SCENARIOS,
                        out_root: Path = TRACK_ROOT) -> dict[str, Path]:
    """One config per scenario under <out_root>/configs/, outputs under <out_root>/<name>/<scenario>/<subset>/;
    each is validated with load_track_config() after it is written."""
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {SUBSETS}, got {subset!r}")
    files: dict[str, Path] = {}
    for scenario in scenarios:
        base = yaml.safe_load((CONFIG_DIR / "tracking" / f"{scenario}.yaml").read_text(encoding="utf-8"))
        config = track_config(base, weights, subset, str(out_root / name / scenario / subset))
        path = out_root / "configs" / f"{name}_{scenario}_{subset}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        load_track_config(path)
        files[scenario] = path
    return files


def collect_track_metrics(track_dir: Path, split: str, tracker: str) -> dict:
    """Overall and per-class HOTA, DetA, AssA (weighted by ground-truth boxes, TrackEval's percent scaled to 0..1)
    and IDSW (summed) over the sequences in a stage2 folder."""
    sequences = sorted(path.name for path in Path(track_dir).iterdir() if path.is_dir())
    rows = {cls: [parse_summary(stage2_seq_dir(Path(track_dir), seq) / "trackers" / "mot_challenge" / split
                                / f"{tracker}__{cls}" / f"{cls}_summary.txt") for seq in sequences]
            for cls in CLASS_ORDER}

    def combine(group: list[dict]) -> dict:
        gt = sum(row["GT_Dets"] for row in group)
        return {**{key: (sum(row[key] * row["GT_Dets"] for row in group) / gt / 100 if gt else None) for key in TRACK_KEYS},
                "IDSW": int(sum(row["IDSW"] for row in group)), "GT_Dets": int(gt)}

    return {"sequences": sequences, "overall": combine([row for group in rows.values() for row in group]),
            "per_class": {cls: combine(group) for cls, group in rows.items()}}


def decide_holdout(candidate_hota: float, reference_hota: float) -> dict:
    """Formal acceptance: ByteTrack overall HOTA within HOLDOUT_MARGIN of the reference detector (the other two
    scenarios and the per-class results are only reported)."""
    gap = candidate_hota - reference_hota
    return {"passed": gap >= -HOLDOUT_MARGIN - EPS, "gap": gap, "threshold": -HOLDOUT_MARGIN}


EXPORTS = DATASETS_ROOT


def trial_name(state: Mapping) -> str:
    return f"r{state['round']}_t{state['attempts']}"


def eval_summary(entry: Mapping) -> dict:
    return {imgsz: {name: {"map50_95": values["all"]["map50_95"], "map50": values["all"]["map50"]}
                    for name, values in sets.items()} for imgsz, sets in entry["sizes"].items()}


def decide_trial(state: Mapping, name: str, config: Mapping, entry: Mapping) -> tuple[dict, dict]:
    """Judge an evaluated trial: (new state, trials.jsonl record). The scores at the trial's training image size are
    what is compared with the reference (a 960-trained model is not judged at 640); every size is recorded."""
    size = str(config["imgsz"])
    scores = scores_from_eval(entry, size)
    previous = state["accepted"][-1]["scores"] if state["accepted"] else None
    decision = decide(scores, state["reference"]["scores"], previous)
    record = {"trial": name, "round": state["round"], "status": "done", "config": dict(config),
              "decided_at_imgsz": int(size), "accepted": decision["accepted"], "failed": decision["failed"],
              "checks": decision["checks"],
              "eval": eval_summary(entry)}
    new_state = accept_trial(state, name, entry["weights"], scores) if decision["accepted"] else dict(state)
    return new_state, record


def decide_seed1(state: Mapping, model: str, config: Mapping, entry: Mapping) -> tuple[dict, dict]:
    """Judge the second-seed retraining of an accepted model with the gate it passed (the reference detector and the
    best accepted model of the rounds before it). A pass is recorded in `seed1_passed`; the round and the attempts of
    the state never change."""
    accepted = state["accepted"]
    position = next((index for index, item in enumerate(accepted) if item["trial"] == model), None)
    if position is None:
        raise ValueError(f"{model}: not an accepted model; only an accepted model gets a seed 1 run")
    size = str(config["imgsz"])
    previous = accepted[position - 1]["scores"] if position else None
    decision = decide(scores_from_eval(entry, size), state["reference"]["scores"], previous)
    record = {"trial": f"{model}_s1", "round": accepted[position]["round"], "status": "done", "seed": 1,
              "config": dict(config), "decided_at_imgsz": int(size), "accepted": decision["accepted"],
              "failed": decision["failed"], "checks": decision["checks"], "eval": eval_summary(entry)}
    passed = [*state["seed1_passed"], model] if decision["accepted"] and model not in state["seed1_passed"] else state["seed1_passed"]
    return {**state, "seed1_passed": list(passed)}, record


def judge_holdout(candidate: Mapping, reference: Mapping) -> dict:
    """decide_holdout() on the ByteTrack overall HOTA of two track_eval.json summaries' holdout blocks."""
    return decide_holdout(candidate["holdout"]["bytetrack"]["overall"]["HOTA"],
                          reference["holdout"]["bytetrack"]["overall"]["HOTA"])


def run_train(args: argparse.Namespace) -> None:
    state = load_state()
    if state["reference"] is None:
        raise SystemExit("no reference scores in the state file; run `reference` first")
    if args.smoke:
        name = f"smoke_{args.smoke}"
    else:
        try:
            state = begin_trial(state)
        except ValueError as error:
            raise SystemExit(f"refused: {error}")
        name = trial_name(state)
    export = EXPORTS / args.export
    lines = build_train_list(export, args.human_repeat, args.auto_ratio, args.seed)
    list_path = RUN_ROOT / "lists" / f"{name}.txt"
    list_path.parent.mkdir(parents=True, exist_ok=True)
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = {"export": args.export, "optimizer": "AdamW", "lr0": args.lr0, "freeze": args.freeze,
              "freeze_bn": args.freeze_bn, "epochs": args.epochs, "imgsz": args.imgsz, "seed": args.seed,
              "human_repeat": args.human_repeat, "auto_ratio": args.auto_ratio, "train_list_frames": len(lines)}
    (RUN_ROOT / "configs").mkdir(parents=True, exist_ok=True)
    (RUN_ROOT / "configs" / f"{name}.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    if not args.smoke:
        save_state(STATE_FILE, state)
    train_run(name, args.export, list_path, config)


def train_run(name: str, export: str, list_path: Path, config: Mapping) -> None:
    run_dir = RUN_ROOT / name
    log = RUN_ROOT / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    def launch(resume: bool) -> int:
        waited = wait_for_gpu()
        command = [sys.executable, str(DETECTION_SCRIPTS / "train" / "train_finetune.py"), "--export", export,
                   "--name", f"refine/{name}", "--train-list", str(list_path), "--epochs", str(config["epochs"]),
                   "--patience", "0", "--optimizer", "AdamW", "--lr0", str(config["lr0"]), "--imgsz", str(config["imgsz"]),
                   "--seed", str(config["seed"])]
        if config["freeze"] is not None:
            command += ["--freeze", str(config["freeze"])]
        if config["freeze_bn"]:
            command.append("--freeze-bn")
        if resume:
            command.append("--resume")
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"# launch resume={resume} waited_for_gpu={waited:.0f}s\n")
            handle.flush()
            return subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT).returncode

    result = train_until_done(launch, run_dir, config["epochs"], discard=shutil.rmtree)
    print(f"{name}: trained {config['epochs']} epochs ({result['launches']} launches, "
          f"{result['restarts_from_scratch']} restarts from scratch) -> {run_dir}")


def run_seed1(args: argparse.Namespace) -> None:
    state = load_state()
    if args.trial not in {item["trial"] for item in state["accepted"]}:
        raise SystemExit(f"refused: {args.trial} is not an accepted model")
    config, _ = _trial_files(args.trial)
    config = {**config, "seed": 1}
    name = f"{args.trial}_s1"
    (RUN_ROOT / "configs" / f"{name}.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    # same train list as seed 0: only the training seed changes
    train_run(name, config["export"], RUN_ROOT / "lists" / f"{args.trial}.txt", config)


def run_decide_seed1(args: argparse.Namespace) -> None:
    name = f"{args.model}_s1"
    config, run_dir = _trial_files(name)
    entry = json.loads((run_dir / "eval.json").read_text(encoding="utf-8"))[name]
    state, record = decide_seed1(load_state(), args.model, config, entry)
    append_trial(RUN_ROOT / f"r{record['round']}" / "trials.jsonl", record)
    save_state(STATE_FILE, state)
    print(f"{name}: {'PASSED' if record['accepted'] else 'not passed'}; failed: {record['failed'] or '-'}")
    for check, result in record["checks"].items():
        print(f"  {check}: {result['value']:+.4f} (threshold {result['threshold']:+.4f}) {'ok' if result['passed'] else 'FAIL'}")


def run_accept(args: argparse.Namespace) -> None:
    state = load_state()
    candidate = next((item for item in state["accepted"] if item["trial"] == args.model), None)
    if candidate is None:
        raise SystemExit(f"refused: {args.model} is not an accepted model")
    try:
        state = begin_holdout(state, args.model)
    except ValueError as error:
        raise SystemExit(f"refused: {error}")
    save_state(STATE_FILE, state)  # counted before the run: an interrupted acceptance still used one look at the holdout
    reference_weights = state["reference"]["weights"]
    for name, weights in (("reference", reference_weights), (args.model, candidate["weights"])):
        track_models(weights, name, "holdout", list(SCENARIOS), configs_only=False)
    summaries = {name: json.loads((TRACK_ROOT / name / "track_eval.json").read_text(encoding="utf-8"))
                 for name in ("reference", args.model)}
    verdict = judge_holdout(summaries[args.model], summaries["reference"])
    record = {"model": args.model, "attempt": state["holdout_used"], "passed": verdict["passed"], "gap": verdict["gap"],
              "threshold": verdict["threshold"],
              "scenarios": {scenario: {name: summaries[name]["holdout"][scenario]["overall"] for name in summaries}
                            for scenario in SCENARIOS},
              "decided_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    append_trial(RUN_ROOT / "holdout.jsonl", record)
    print(f"holdout acceptance {state['holdout_used']}/{MAX_HOLDOUT} for {args.model}: "
          f"{'PASSED' if verdict['passed'] else 'NOT PASSED'} (ByteTrack HOTA gap {verdict['gap']:+.4f}, threshold {verdict['threshold']:+.4f})")


def _trial_files(name: str) -> tuple[dict, Path]:
    config = json.loads((RUN_ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8"))
    return config, RUN_ROOT / name


def run_eval(args: argparse.Namespace) -> None:
    config, run_dir = _trial_files(args.trial)
    if not training_completed(run_dir, config["epochs"]):
        round_no = args.trial.split("_")[0].lstrip("r")
        append_trial(RUN_ROOT / f"r{round_no}" / "trials.jsonl", {"trial": args.trial, "status": "incomplete",
                                                                  "config": config})
        raise SystemExit(f"{args.trial}: training is not complete; not evaluated, recorded as incomplete")
    sizes = sorted({640, config["imgsz"]})
    wait_for_gpu()
    command = [sys.executable, str(DETECTION_SCRIPTS / "train" / "eval_finetune.py"), "--sets", *EVAL_SET_NAMES, "--imgsz",
               *[str(size) for size in sizes], "--out", str(run_dir / "eval.json"),
               f"{args.trial}={run_dir / 'weights' / 'last.pt'}"]
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)
    print(f"{args.trial}: evaluated at {sizes} -> {run_dir / 'eval.json'}")


def run_decide(args: argparse.Namespace) -> None:
    config, run_dir = _trial_files(args.trial)
    entry = json.loads((run_dir / "eval.json").read_text(encoding="utf-8"))[args.trial]
    state = load_state()
    state, record = decide_trial(state, args.trial, config, entry)
    round_no = args.trial.split("_")[0].lstrip("r")
    append_trial(RUN_ROOT / f"r{round_no}" / "trials.jsonl", record)
    save_state(STATE_FILE, state)
    print(f"{args.trial}: {'ACCEPTED' if record['accepted'] else 'not accepted'}; failed: {record['failed'] or '-'}")
    for check, result in record["checks"].items():
        print(f"  {check}: {result['value']:+.4f} (threshold {result['threshold']:+.4f}) {'ok' if result['passed'] else 'FAIL'}")
    if record["accepted"] and not args.no_track:
        # a trial that passes the detection gate gets its tracking comparison (tune subset, three scenarios) right away
        run_track(argparse.Namespace(model=str(run_dir / "weights" / "last.pt"), name=args.trial, subset="tune",
                                     scenarios=list(SCENARIOS), configs_only=False))


EVAL_SET_NAMES = ("tune", "refine_val", "fair_val")


def default_model_name(weights: Path) -> str:
    """Folder name for a model's tracking outputs: the training run's name for .../<run>/weights/last.pt."""
    return weights.parent.parent.name if weights.parent.name == "weights" else weights.stem


def scenario_metrics(output_root: Path, config: Mapping) -> dict:
    registry = load_dataset_registry()
    track_dir = output_root / registry[config["paths"]["dataset"]]["run_track_eval_dir"]
    trackeval = config["trackeval"]
    return collect_track_metrics(track_dir, f"{trackeval['benchmark_name']}-{trackeval['split_name']}",
                                 trackeval["tracker_name"])


def run_track(args: argparse.Namespace) -> None:
    if args.subset == "holdout":
        raise SystemExit("refused: the holdout is only used by the formal acceptance (`accept`), never by trials")
    track_models(args.model, args.name or default_model_name(Path(args.model)), args.subset, args.scenarios, args.configs_only)


def track_models(weights: str, name: str, subset: str, scenarios: Sequence[str], configs_only: bool) -> None:
    files = write_track_configs(weights, name, subset, scenarios)
    if configs_only:
        print("\n".join(f"{scenario}: {path}" for scenario, path in files.items()))
        return
    summary_file = TRACK_ROOT / name / "track_eval.json"
    summary = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {}
    for scenario, path in files.items():
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        output = Path(config["paths"]["OUTPUT_ROOT"])
        marker = output / "run.done"
        if marker.exists():
            print(f"{name}/{scenario}/{subset}: cached")
        else:
            output.mkdir(parents=True, exist_ok=True)
            wait_for_gpu()
            with (output / "run.log").open("w", encoding="utf-8") as handle:
                code = subprocess.run([sys.executable, str(PROJECT_ROOT / "track_eval.py"), "--config", str(path)],
                                      stdout=handle, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT).returncode
            if code != 0:
                raise SystemExit(f"{name}/{scenario}/{subset}: track_eval.py failed ({code}); see {output / 'run.log'}")
            marker.write_text(datetime.now(timezone.utc).isoformat(timespec="seconds"), encoding="utf-8")
        metrics = scenario_metrics(output, config)
        summary.setdefault(subset, {})[scenario] = {"weights": weights, **metrics}
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        overall = metrics["overall"]
        print(f"{name}/{scenario}/{subset}: HOTA {overall['HOTA']:.4f} DetA {overall['DetA']:.4f} "
              f"AssA {overall['AssA']:.4f} IDSW {overall['IDSW']}")


def check_plan(export: Path) -> dict:
    """What `check` would read: auto-label frames per sequence, video frames to decode (the frame and its +-2
    neighbours) and model inferences (4 variants of the frame and the 4 neighbours)."""
    consistency = _load("consistency_check", DETECTION_SCRIPTS / "refine" / "consistency_check.py")
    stems = consistency.auto_frames(export, None)
    sequences = Counter(stem.removeprefix("m_").rpartition("_")[0] for stem in stems)
    per_frame_decode = 1 + len(consistency.NEIGHBOUR_OFFSETS)
    per_frame_infer = 1 + len(consistency.VARIANTS) + len(consistency.NEIGHBOUR_OFFSETS)
    return {"sequences": dict(sorted(sequences.items())), "frames": len(stems),
            "video_frames": len(stems) * per_frame_decode, "inferences": len(stems) * per_frame_infer}


def label_model(state: Mapping) -> tuple[str, str]:
    """(weights, source) of the model that produces the auto labels: the latest accepted model, else the reference."""
    if state["accepted"]:
        latest = state["accepted"][-1]
        return latest["weights"], f"accepted {latest['trial']}"
    return state["reference"]["weights"], "reference"


def check_dir_for(base_export: str, weights: Path) -> Path:
    """Consistency-check records of one export made by one model; the model is part of the name so that a new round's
    model never reuses the cached records of an earlier one."""
    return RUN_ROOT / "check" / f"{base_export}__{default_model_name(Path(weights))}"


def treatment_report(check_dir: Path, weights_tag: str, cache: Path, calibration: Path,
                     budget_boxes: Optional[int]) -> dict:
    """What the export would do with every checked box: frames, adopted judgment kinds, counts per class and treatment."""
    verdict_module = _load("agent_verdicts", DETECTION_SCRIPTS / "refine" / "agent_verdicts.py")
    verdicts = {entry["key"]: entry["verdict"] for entry in verdict_module.read_cache(cache) if entry.get("verdict")}
    adopted = verdict_module.adopted_kinds(json.loads(calibration.read_text(encoding="utf-8")) if calibration.exists() else {})
    exhausted = budget_boxes is not None and len(verdicts) >= budget_boxes
    counts: Counter = Counter()
    frames = 0
    for path in sorted(check_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                frames += 1
                counts.update(verdict_module.treat_frame(json.loads(line), weights_tag, verdicts, adopted, exhausted)[2])
    per_class: dict[str, dict[str, int]] = {}
    for (name, kind), number in counts.items():
        per_class.setdefault(name, {})[kind] = number
    return {"frames": frames, "adopted_kinds": sorted(adopted), "verdicts_cached": len(verdicts),
            "budget_exhausted": exhausted, "per_class": per_class}


def run_check(args: argparse.Namespace) -> None:
    export = EXPORTS / args.export
    plan = check_plan(export)
    print(f"{args.export}: {plan['frames']} auto-label frames in {len(plan['sequences'])} sequences; "
          f"{plan['video_frames']} video frames to decode (+-2 neighbours), {plan['inferences']} inferences")
    for sequence, count in plan["sequences"].items():
        print(f"  {sequence}: {count}")
    if not args.execute:
        print("preview only; add --run to read the videos and write the results")
        return
    out = RUN_ROOT / "check" / (getattr(args, "out_name", None) or args.export)
    for sequence in plan["sequences"]:
        target = out / f"{sequence}.jsonl"
        if target.exists():
            print(f"{sequence}: cached")
            continue
        wait_for_gpu()
        subprocess.run([sys.executable, str(DETECTION_SCRIPTS / "refine" / "consistency_check.py"), "--weights", args.weights,
                        "--export", args.export, "--sequence", sequence, "--out", str(target)],
                       check=True, cwd=PROJECT_ROOT)


def run_export(args: argparse.Namespace) -> None:
    try:
        version_root(args.name)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if not args.group_snapshot.exists():
        raise SystemExit(f"{args.group_snapshot} not found; the base export ft_e0 was built with it (--restore-group-deleted)")
    state = load_state()
    if state["reference"] is None:
        raise SystemExit("no reference scores in the state file; run `reference` first")
    weights, source = label_model(state)
    weights_path = Path(weights)
    base = EXPORTS / args.base
    plan = check_plan(base)
    check_dir = check_dir_for(args.base, weights_path)
    cache, calibration = _agent_paths("")[1], RUN_ROOT / "agent" / "calibration.json"
    human = len(_load("export_human_override", DETECTION_SCRIPTS / "data" / "export_human_override.py").human_train_frames(HUMAN_LABELS / args.labels))
    done = len(list(check_dir.glob("*.jsonl")))
    print(f"label model: {source} ({weights}); new export {args.name} on base {args.base} "
          f"(auto frames of the base: {plan['frames']}, human frames of {args.labels}: {human})")
    print(f"consistency check records: {check_dir} ({done} of {len(plan['sequences'])} sequences cached)")
    if done == len(plan["sequences"]):
        report = treatment_report(check_dir, default_model_name(weights_path), cache, calibration, args.budget_boxes)
        print(f"adopted judgment kinds: {report['adopted_kinds'] or 'none'}; verdicts cached {report['verdicts_cached']}; "
              f"budget exhausted: {report['budget_exhausted']}")
        for name, kinds in sorted(report["per_class"].items()):
            print(f"  {name}: " + ", ".join(f"{kind} {number}" for kind, number in sorted(kinds.items())))
    else:
        print("treatment counts need the consistency check first; --run performs it (GPU, reads the original videos)")
    if not args.execute:
        print("preview only; add --run to check, label and export")
        return
    check_args = argparse.Namespace(export=args.base, weights=weights, execute=True, out_name=check_dir.name)
    run_check(check_args)
    auto_name = f"{args.name}_auto"
    subprocess.run([sys.executable, str(DETECTION_SCRIPTS / "data" / "export_training_set.py"), "--version", auto_name, "--val", *args.val,
                    "--no-masks", "--mined-person-frames", "--overwrite", "--restore-group-deleted", str(args.group_snapshot), "--skip-stems-of", str(base),
                    "--labels-weights", weights, "--weights-tag", default_model_name(weights_path), "--check-dir", str(check_dir),
                    "--agent-cache", str(cache), "--calibration", str(calibration),
                    *(["--agent-budget-boxes", str(args.budget_boxes)] if args.budget_boxes is not None else [])],
                   check=True, cwd=PROJECT_ROOT)
    subprocess.run([sys.executable, str(DETECTION_SCRIPTS / "data" / "export_human_override.py"), "--base", auto_name, "--name", args.name,
                    "--labels", args.labels, "--split", "train"], check=True, cwd=PROJECT_ROOT)


def non_train_stems(human_labels: Path) -> set[str]:
    """Frame stems of a human-label set that are validation or gap frames; they never go to a sub-agent."""
    frames = json.loads((human_labels / "labels.json").read_text(encoding="utf-8"))["frames"]
    roles = json.loads((human_labels / "split.json").read_text(encoding="utf-8"))["roles"]
    return {frame_stem(frames[key]["image"]) for key, role in roles.items() if role != "train"}


def _agent_paths(name: str) -> tuple[Path, Path]:
    return RUN_ROOT / "agent" / name, RUN_ROOT / "agent" / "agent_cache.jsonl"


def run_agent_prepare(args: argparse.Namespace) -> None:
    verdicts = _load("agent_verdicts", DETECTION_SCRIPTS / "refine" / "agent_verdicts.py")
    consistency = _load("consistency_check", DETECTION_SCRIPTS / "refine" / "consistency_check.py")
    out, cache = _agent_paths(args.name)
    records = [json.loads(line) for path in args.check for line in path.read_text(encoding="utf-8").splitlines() if line]
    blocked = non_train_stems(HUMAN_LABELS / args.labels)
    chosen, report = verdicts.select_boxes(records, default_model_name(args.weights), blocked, verdicts.cached_keys(cache), args.limit,
                                          args.seed)
    batches = math.ceil(len(chosen) / verdicts.CELLS)
    print(f"suspect boxes {report['suspect']}: blocked {report['blocked']} (evaluation cameras, validation/gap frames), "
          f"already judged {report['cached']}, over budget {report['over_budget']}, to send {report['selected']} "
          f"in {batches} montages (rough estimate {batches * 3000} tokens of images and text, plus the prompt)")
    if not args.execute:
        print("preview only; add --run to decode the frames and write the montages")
        return
    current: dict = {}

    def read_image(stem: str) -> np.ndarray:
        if current.get("stem") != stem:
            index = int(stem.rpartition("_")[2])
            frame = consistency.read_frames(consistency.video_for(stem), [index]).get(index)
            if frame is None:
                raise SystemExit(f"cannot decode frame {index} of {stem}")
            current.update(stem=stem, image=frame)
        return current["image"]

    chosen = sorted(chosen, key=lambda item: item["stem"])
    for path in verdicts.write_batches(out, chosen, read_image):
        print(path)


def run_agent_collect(args: argparse.Namespace) -> None:
    verdicts = _load("agent_verdicts", DETECTION_SCRIPTS / "refine" / "agent_verdicts.py")
    out, cache = _agent_paths(args.name)
    totals = Counter()
    for batch_path in sorted(out.glob("batch_*.json")):
        verdict_path = batch_path.with_name(batch_path.name.replace("batch_", "verdict_"))
        marker = batch_path.with_name(batch_path.name.replace("batch_", "collected_").replace(".json", ".done"))
        if not verdict_path.exists() or marker.exists():
            totals["waiting" if not verdict_path.exists() else "already_collected"] += 1
            continue
        try:
            verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            verdict = None
        records, report = verdicts.collect_verdicts(json.loads(batch_path.read_text(encoding="utf-8")), verdict)
        verdicts.append_cache(cache, records)
        marker.write_text("done\n", encoding="utf-8")
        totals.update(report)
        totals["collected"] += 1
    print(dict(totals))


def run_agent_calibrate(args: argparse.Namespace) -> None:
    verdicts = _load("agent_verdicts", DETECTION_SCRIPTS / "refine" / "agent_verdicts.py")
    _, cache = _agent_paths("")
    frames = json.loads((HUMAN_LABELS / args.labels / "labels.json").read_text(encoding="utf-8"))["frames"]
    humans = {frame_stem(frame["image"]): frame["boxes"] for frame in frames.values()}
    model_classes: dict[str, str] = {}
    human_answers: dict[str, str] = {}
    for path in args.check:
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            for box in record["boxes"]:
                if box["status"] == "suspect":
                    key = verdicts.box_key(default_model_name(args.weights), record["stem"], box["xyxy"])
                    model_classes[key] = CLASS_NAMES[box["cls"]]
                    human_answers[key] = verdicts.human_answer(box["xyxy"], humans[record["stem"]])
    decided = {}
    for record in verdicts.read_cache(cache):
        decided[record["key"]] = record
    in_set = [record for record in decided.values() if record["key"] in human_answers]
    result = verdicts.calibrate(in_set, model_classes, human_answers)
    result.update(weights=default_model_name(args.weights), labels=args.labels, boxes_judged=len(in_set))
    target = RUN_ROOT / "agent" / "calibration.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))


def run_reference(args: argparse.Namespace) -> None:
    """Store the reference detector's three scores in the state file; they are what every trial is compared with."""
    entry = json.loads(args.eval.read_text(encoding="utf-8"))[args.model]
    state = load_state()
    state["reference"] = {"model": args.model, "weights": entry["weights"], "eval": str(args.eval),
                          "scores": scores_from_eval(entry)}
    save_state(STATE_FILE, state)
    scores = state["reference"]["scores"]
    print(f"reference {args.model}: " + ", ".join(f"{name} {value['map50_95']:.4f}" for name, value in scores.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    labels = commands.add_parser("labels", help="freeze the human-label set and split the validation frames")
    labels.add_argument("--name", required=True, help="version name, e.g. hl_v1")
    labels.set_defaults(run=run_labels)
    refine_val = commands.add_parser("refine-val", help="build the refinement validation dataset from a human-label set")
    refine_val.add_argument("--labels", default="hl_v1", help="human-label version")
    refine_val.set_defaults(run=run_refine_val)
    reference = commands.add_parser("reference", help="record the reference detector's scores in the state file")
    reference.add_argument("--eval", type=Path, required=True, help="eval_finetune.py --sets result JSON")
    reference.add_argument("--model", default="base", help="entry name of the reference detector in that JSON")
    reference.set_defaults(run=run_reference)
    train = commands.add_parser("train", help="one training trial (counts against the 8 trials of the round)")
    train.add_argument("--export", required=True, help="export version, e.g. v1.1.0")
    train.add_argument("--lr0", type=float, default=1e-5)
    train.add_argument("--freeze", type=int, default=10)
    train.add_argument("--freeze-bn", action="store_true")
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--imgsz", type=int, default=640)
    train.add_argument("--human-repeat", type=int, default=1)
    train.add_argument("--auto-ratio", type=float, default=1.0)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--smoke", metavar="NAME", help="pipeline check: no trial is counted and no state is written")
    train.set_defaults(run=run_train)
    track = commands.add_parser("track", help="tracking validation: the three scenarios on a subset, HOTA into track_eval.json")
    track.add_argument("--model", required=True, help="detector weights")
    track.add_argument("--name", help="output folder name (default: the training run's name)")
    track.add_argument("--subset", choices=SUBSETS, default="tune")
    track.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    track.add_argument("--configs-only", action="store_true", help="only write and validate the configs")
    track.set_defaults(run=run_track)
    check = commands.add_parser("check", help="consistency check of an export's auto-label frames (preview unless --run)")
    check.add_argument("--export", required=True)
    check.add_argument("--weights", default=str(PROJECT_ROOT / "models" / "detection" / "yolo11x_base.pt"),
                       help="label-producing model (the latest accepted YOLO11x, else the reference detector)")
    check.add_argument("--run", dest="execute", action="store_true", help="read the original videos and write the results")
    check.set_defaults(run=run_check)
    export = commands.add_parser("export", help="next round's training export: auto labels from the label model, "
                                               "sub-agent treatments and the human frames (preview unless --run)")
    export.add_argument("--name", required=True, help="new export version, e.g. v2.1.0")
    export.add_argument("--base", default="v1.0.0", help="export whose train frames are re-labelled")
    export.add_argument("--labels", default="hl_v1", help="human-label set")
    export.add_argument("--val", nargs="+", default=["C000012", "C000056"], help="validation cameras of the export")
    export.add_argument("--group-snapshot", type=Path, default=GROUP_SNAPSHOT,
                        help="pre-correction CVAT snapshot whose deleted group boxes are kept as gray regions (as in ft_e0)")
    export.add_argument("--budget-boxes", type=int, help="sub-agent verdict budget in boxes")
    export.add_argument("--run", dest="execute", action="store_true", help="check, label and export")
    export.set_defaults(run=run_export)
    prepare = commands.add_parser("agent-prepare", help="montages of suspect boxes for the sub-agents (preview unless --run)")
    prepare.add_argument("--check", type=Path, nargs="+", required=True, help="consistency-check .jsonl files")
    prepare.add_argument("--weights", type=Path, required=True, help="the label model that produced the boxes")
    prepare.add_argument("--labels", default="hl_v1", help="human-label set whose validation and gap frames are blocked")
    prepare.add_argument("--name", required=True, help="batch directory under runs/.../refine/agent/")
    prepare.add_argument("--limit", type=int, help="budget: at most this many boxes")
    prepare.add_argument("--seed", type=int, help="shuffle the suspect boxes first (random sample; a larger --limit extends it)")
    prepare.add_argument("--run", dest="execute", action="store_true")
    prepare.set_defaults(run=run_agent_prepare)
    collect = commands.add_parser("agent-collect", help="validate verdict_<k>.json files into agent_cache.jsonl")
    collect.add_argument("--name", required=True)
    collect.set_defaults(run=run_agent_collect)
    calibrate = commands.add_parser("agent-calibrate", help="agreement of the sub-agent verdicts with the human labels -> calibration.json")
    calibrate.add_argument("--check", type=Path, nargs="+", required=True)
    calibrate.add_argument("--weights", type=Path, required=True)
    calibrate.add_argument("--labels", default="hl_v1")
    calibrate.set_defaults(run=run_agent_calibrate)
    evaluate = commands.add_parser("eval", help="evaluate a finished trial on the three sets")
    evaluate.add_argument("--trial", required=True, help="e.g. r1_t1")
    evaluate.set_defaults(run=run_eval)
    seed1 = commands.add_parser("seed1", help="retrain an accepted model with seed 1 (not a trial; needed before the formal acceptance)")
    seed1.add_argument("--trial", required=True, help="the accepted model, e.g. r2_t2")
    seed1.set_defaults(run=run_seed1)
    decide_seed1_cmd = commands.add_parser("decide-seed1", help="judge the evaluated seed 1 run of an accepted model")
    decide_seed1_cmd.add_argument("--model", required=True, help="the accepted model, e.g. r2_t2")
    decide_seed1_cmd.set_defaults(run=run_decide_seed1)
    accept = commands.add_parser("accept", help="formal acceptance: three tracking scenarios on the holdout (counts once of 3)")
    accept.add_argument("--model", required=True, help="the accepted model whose seed 1 passed, e.g. r2_t2")
    accept.set_defaults(run=run_accept)
    decide_cmd = commands.add_parser("decide", help="judge an evaluated trial and update the state and trials.jsonl")
    decide_cmd.add_argument("--trial", required=True)
    decide_cmd.add_argument("--no-track", action="store_true",
                            help="do not run the tracking comparison of an accepted trial")
    decide_cmd.set_defaults(run=run_decide)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
