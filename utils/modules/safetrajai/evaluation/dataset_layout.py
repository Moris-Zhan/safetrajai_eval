# evaluation/dataset_layout.py
"""
Dataset 路徑組裝：集中 SOURCE 掃描與 OUTPUT 序列目錄命名，供
track_eval.py、document/tracking/scripts/grid_search/grid_search_*.py、safetrajai/collision/ 共用。

命名慣例：
    SOURCE（唯讀，既有資料，命名不變）：
        SOURCE_VIDEO_DIR/<run_det_eval_dir>/annotation_<seq>/<seq>.mp4
        SOURCE_VIDEO_DIR/mot_annotations_all8/mot_annotation_<seq>/gt/
    SOURCE（layout: mot_v1，cctv_all8_v1，序列名稱為 {camera}_{timestamp}_{duration}_{segment}）：
        SOURCE_VIDEO_DIR/sources/videos/<seq>.mp4、sources/annotations/<seq>/{images,labels}、sequences/<seq>/gt/
        SOURCE_VIDEO_DIR/splits/<split>.txt（paths.SPLIT 選 split，預設 all）
    OUTPUT（本專案產生，無前綴）：
        OUTPUT_ROOT/<run_det_eval_dir>/<seq>/...      （stage1）
        OUTPUT_ROOT/<run_track_eval_dir>/<seq>/...    （stage2）
"""

from __future__ import annotations

import glob
from pathlib import Path

import yaml

from safetrajai.paths import CONFIG_DIR

_DATASETS_YAML_PATH = CONFIG_DIR / "datasets.yaml"


def load_dataset_registry(path: Path | str = _DATASETS_YAML_PATH) -> dict[str, dict]:
    """讀取 config/datasets.yaml，回傳 {dataset_id: {root, run_det_eval_dir, run_track_eval_dir}}。
    檔案不存在時回傳空 dict（呼叫端自行決定是否視為錯誤）。"""
    p = Path(path)
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return raw.get("datasets", {}) or {}


def seq_name_from_video_path(video_path: str | Path) -> str:
    """序列名稱的單一來源：影片檔名（不含副檔名）。"""
    return Path(video_path).stem


def short_label_stem(seq_name: str) -> str:
    """Stem used for per-frame label/image file names: drops the evaluation camera's place name."""
    return seq_name.replace(" 中華三路 民生二路(東北角)_", "_")


def camera_id_from_seq_name(seq_name: str) -> str:
    """鏡頭編號（見 CONTEXT.md）：序列名稱第一個空白之前的字串，不限定格式。
    新命名 `{camera}_{timestamp}_{duration}_{segment}` 沒有空白，改取第一個底線之前的欄位。"""
    parts = seq_name.strip().split(maxsplit=1)
    if len(parts) == 2:
        return parts[0]
    fields = seq_name.strip().split("_")
    if len(fields) < 2 or not fields[0]:
        raise ValueError(f"無法從序列名稱取得鏡頭編號（沒有空白，也不是 <camera>_<...> 格式）：{seq_name!r}")
    return fields[0]


def read_split_names(dataset_root: Path, split: str) -> list[str]:
    """mot_v1 資料集的 split 清單：<root>/splits/<split>.txt，每行一個序列名稱（唯一的 split 紀錄）。"""
    path = Path(dataset_root) / "splits" / f"{split}.txt"
    if not path.is_file():
        raise ValueError(f"未知的 split：{split!r}（找不到 {path}）")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def discover_source_sequences(
    source_video_dir: Path,
    run_det_eval_dir: str,
    layout: str = "annotated",
    cameras: list[str] | None = None,
    split: str | None = None,
) -> list[Path]:
    """依 dataset registry 的 layout 列出來源影片，跳過 Demo.mp4。

    - annotated：SOURCE_VIDEO_DIR/<run_det_eval_dir>/annotation_*/**/*.mp4
    - raw：SOURCE_VIDEO_DIR/<camera>/*.mp4，只列 cameras 清單內的鏡頭
    - mot_v1：SOURCE_VIDEO_DIR/sources/videos/*.mp4，可用 cameras 篩鏡頭、split 篩 splits/<split>.txt 的序列
    split 只適用於 mot_v1。
    """
    if split is not None and layout != "mot_v1":
        raise ValueError(f"split 只適用於 layout: mot_v1，目前 layout 是 {layout!r}")
    if layout == "annotated":
        pattern = str(Path(source_video_dir) / run_det_eval_dir / "annotation_*" / "**" / "*.mp4")
        candidates = [Path(p) for p in glob.glob(pattern, recursive=True)]
    elif layout == "raw":
        if not cameras:
            raise ValueError("layout: raw 的資料集必須在 datasets.yaml 列出 cameras")
        candidates = [p for cam in cameras for p in (Path(source_video_dir) / cam).glob("*.mp4")]
    elif layout == "mot_v1":
        candidates = [p for p in (Path(source_video_dir) / "sources" / "videos").glob("*.mp4") if not p.stem.startswith("Demo")]
        if cameras:
            candidates = [p for p in candidates if camera_id_from_seq_name(p.stem) in cameras]
        members = set(read_split_names(Path(source_video_dir), split or "all"))
        candidates = [p for p in candidates if p.stem in members]
    else:
        raise ValueError(f"未知的 dataset layout：{layout!r}（只支援 annotated、raw、mot_v1）")
    return sorted(p for p in candidates if not p.stem.startswith("Demo"))


def stage1_seq_dir(det_output_dir: Path, seq_name: str) -> Path:
    """OUTPUT_ROOT/<run_det_eval_dir>/<seq_name>/"""
    return Path(det_output_dir) / seq_name


def stage2_seq_dir(track_output_dir: Path, seq_name: str) -> Path:
    """OUTPUT_ROOT/<run_track_eval_dir>/<seq_name>/"""
    return Path(track_output_dir) / seq_name


def source_gt_dir(source_video_dir: Path, run_track_eval_dir: str, seq_name: str, layout: str = "annotated") -> Path:
    """SOURCE_VIDEO_DIR/<run_track_eval_dir>/mot_annotation_<seq_name>/gt/
    （SOURCE 端既有命名不變，此函式只是讀取，不產生新命名。回傳值已含尾端 /gt。
    <run_track_eval_dir> 來自 dataset registry 該筆的 run_track_eval_dir 欄位，
    不同 dataset 可能是不同子目錄名稱（例：cctv_all8 是 mot_annotations_all8，
    reid_sources 是 mot_annotations_video）——呼叫端不可再硬編碼 "mot_annotations_all8"。
    注意：並非所有 dataset 都有 GT（例如 reid_sources 是沒有人工 GT 的來源資料集），回傳的路徑
    不保證存在，呼叫端需自行判斷是否要略過。）"""
    if layout == "mot_v1":
        return Path(source_video_dir) / "sequences" / seq_name / "gt"
    return Path(source_video_dir) / run_track_eval_dir / f"mot_annotation_{seq_name}" / "gt"


def source_detection_dirs(source_video_dir: Path, run_det_eval_dir: str, seq_name: str, layout: str = "annotated") -> tuple[Path, Path]:
    """來源人工 GT 的 (影像目錄, YOLO label 目錄)；回傳值不保證存在。
    annotated：annotation_<seq>/{images,labels}/<seq>；mot_v1：sources/annotations/<seq>/{images,labels}。"""
    if layout == "mot_v1":
        base = Path(source_video_dir) / "sources" / "annotations" / seq_name
        return base / "images", base / "labels"
    base = Path(source_video_dir) / run_det_eval_dir / f"annotation_{seq_name}"
    return base / "images" / seq_name, base / "labels" / seq_name


def list_stage1_sequences(det_output_dir: Path) -> list[Path]:
    """列舉 OUTPUT_ROOT/<run_det_eval_dir>/ 下所有已產生的序列目錄（無前綴，直接是子目錄）。
    目錄不存在時回傳空清單，不拋例外。"""
    det_output_dir = Path(det_output_dir)
    if not det_output_dir.is_dir():
        return []
    return sorted(p for p in det_output_dir.iterdir() if p.is_dir())
