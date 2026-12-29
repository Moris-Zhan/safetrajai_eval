"""
Export per-frame detections of one detector into the detection cache.

Run it with the python of the detector's own conda env (listed in config/tracking/matrix/detector_reid_matrix.yaml);
the tracking runs then replay the cache from the track_eval env. The cache directory is never overwritten.
"""

import argparse
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np

from safetrajai.detection.det_cache import export_det_cache
from safetrajai.evaluation import dataset_layout
from safetrajai.evaluation.config_loader import load_config
from safetrajai.matrix.definition import DetectorSpec, MatrixDefinition, MatrixDefinitionError, load_matrix_definition
from safetrajai.paths import PROJECT_ROOT

DEFAULT_MATRIX = PROJECT_ROOT / "config" / "tracking" / "matrix" / "detector_reid_matrix.yaml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector", required=True, help="detector id from the matrix definition, e.g. yolo11x_base")
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX, help="matrix definition YAML")
    parser.add_argument("--base-config", default="bytetrack", help="base config name (from the definition) that lists the sequences")
    parser.add_argument("--sequences", nargs="+", help="only these sequence names (default: every sequence of the base config)")
    parser.add_argument("--output-root", type=Path, help="cache root (default: cache.root of the definition)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit without loading the model")
    return parser.parse_args(argv)


def select_detector(definition: MatrixDefinition, detector_id: str) -> DetectorSpec:
    if detector_id not in definition.detectors:
        raise SystemExit(f"unknown detector {detector_id!r}; known: {sorted(definition.detectors)}")
    return definition.detectors[detector_id]


def check_environment(spec: DetectorSpec, running_prefix: Path | None = None) -> None:
    prefix = Path(sys.prefix) if running_prefix is None else running_prefix
    expected_prefix = Path(spec.python).parents[1]
    if expected_prefix != prefix:
        raise SystemExit(
            f"detector {spec.detector_id} must run in conda env {spec.conda_env} "
            f"(use {spec.python}); this process runs in {prefix}"
        )


def list_sequences(definition: MatrixDefinition, base_config: str, only: list[str] | None) -> dict[str, Path]:
    if base_config not in definition.base_configs:
        raise SystemExit(f"unknown base config {base_config!r}; known: {sorted(definition.base_configs)}")
    cfg = load_config(PROJECT_ROOT / definition.base_configs[base_config])
    videos = dataset_layout.discover_source_sequences(
        cfg.SOURCE_VIDEO_DIR, cfg.run_det_eval_dir, cfg.dataset_layout, cfg.dataset_cameras, cfg.split,
    )
    by_name = {dataset_layout.seq_name_from_video_path(path): path for path in videos}
    if only is None:
        return by_name
    missing = sorted(set(only) - set(by_name))
    if missing:
        raise SystemExit(f"sequences not found in {base_config}: {missing}; available: {sorted(by_name)}")
    return {name: by_name[name] for name in only}


def read_frames(video_path: Path) -> Iterator[np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield frame
    finally:
        capture.release()


def build_detect_frame(model, conf_floor: float, iou: float, imgsz: int) -> Callable[[np.ndarray], np.ndarray]:
    def detect_frame(frame: np.ndarray) -> np.ndarray:
        boxes = model.predict(frame, conf=conf_floor, iou=iou, imgsz=imgsz, verbose=False)[0].boxes
        if len(boxes) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        return np.column_stack([boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()])

    return detect_frame


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        definition = load_matrix_definition(args.matrix)
    except MatrixDefinitionError as error:
        raise SystemExit(str(error))
    spec = select_detector(definition, args.detector)
    check_environment(spec)

    weights_path = PROJECT_ROOT / spec.weights
    if not weights_path.is_file():
        raise SystemExit(f"weights not found: {weights_path}")
    sequences = list_sequences(definition, args.base_config, args.sequences)
    output_root = args.output_root or PROJECT_ROOT / definition.cache_root

    print(f"detector   : {spec.detector_id} ({spec.conda_env})")
    print(f"weights    : {weights_path}")
    print(f"sequences  : {len(sequences)} -> {sorted(sequences)}")
    print(f"imgsz/iou  : {definition.cache_imgsz} / {definition.cache_iou}, conf floor {definition.conf_floor}")
    print(f"cache dir  : {output_root / spec.detector_id}")
    if args.dry_run:
        return

    import ultralytics
    from ultralytics import YOLO

    detect_frame = build_detect_frame(YOLO(str(weights_path)), definition.conf_floor, definition.cache_iou, definition.cache_imgsz)
    cache_dir = export_det_cache(
        output_root=output_root,
        detector_id=spec.detector_id,
        weights_path=weights_path,
        frames_by_sequence={name: read_frames(path) for name, path in sequences.items()},
        detect_frame=detect_frame,
        imgsz=definition.cache_imgsz,
        iou=definition.cache_iou,
        conf_floor=definition.conf_floor,
        conda_env=spec.conda_env,
        ultralytics_version=ultralytics.__version__,
    )
    print(f"wrote {cache_dir}")


if __name__ == "__main__":
    main()
