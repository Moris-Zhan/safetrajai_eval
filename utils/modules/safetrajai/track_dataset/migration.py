"""Migration planning and application: legacy cctv_all8 tree -> versioned MOTChallenge-style dataset (hardlinks only)."""

from __future__ import annotations

import csv
import io
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

from safetrajai.classes import CLASS_NAMES, MOT_CLASS_ID
from safetrajai.track_dataset.naming import SequenceName, find_name_conflicts, parse_legacy_name

DATASET_ID = "cctv_all8_v1"
BENCHMARK = "CCTV"
SPLIT_ORDER = ("tune", "holdout")
ANNOTATION_PREFIX = "annotation_"
MOT_PREFIX = "mot_annotation_"

VideoProbe = Callable[[Path], Mapping[str, float]]


class MigrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class LegacySequence:
    legacy_name: str
    name: SequenceName
    annotation_dir: Path
    mot_dir: Path
    image_count: int
    has_seqinfo: bool


@dataclass(frozen=True)
class LegacyScan:
    root: Path
    sequences: list[LegacySequence]
    splits: dict[str, list[str]]
    unassigned: list[str]


@dataclass(frozen=True)
class Op:
    kind: str  # mkdir | link | write
    dst: Path
    src: Path | None = None
    text: str | None = None


@dataclass(frozen=True)
class MigrationPlan:
    destination: Path
    ops: list[Op]
    summary: dict[str, int] = field(default_factory=dict)


def _names_in(directory: Path, prefix: str) -> dict[str, Path]:
    if not directory.is_dir():
        return {}
    return {entry.name[len(prefix):]: entry for entry in sorted(directory.iterdir()) if entry.name.startswith(prefix)}


def scan_legacy_tree(root: Path) -> LegacyScan:
    root = Path(root)
    annotations = _names_in(root / "cctv_all8" / "annotations_all8", ANNOTATION_PREFIX)
    mots = _names_in(root / "cctv_all8" / "mot_annotations_all8", MOT_PREFIX)
    if set(annotations) != set(mots):
        raise MigrationError(f"annotation and mot_annotation sequences differ: {sorted(set(annotations) ^ set(mots))}")
    sequences = []
    for legacy in annotations:
        mot = mots[legacy]
        images = list((mot / "img1").glob("*.jpg")) if (mot / "img1").is_dir() else []
        sequences.append(
            LegacySequence(legacy, parse_legacy_name(legacy), annotations[legacy], mot, len(images), (mot / "seqinfo.ini").is_file())
        )
    sequences.sort(key=lambda seq: seq.name.new)
    newByLegacy = {seq.legacy_name: seq.name.new for seq in sequences}

    splits: dict[str, list[str]] = {}
    subsetsRoot = root / "cctv_all8_subsets"
    for split in SPLIT_ORDER:
        fromMot = set(_names_in(subsetsRoot / split / "mot_annotations_all8", MOT_PREFIX))
        fromAnn = set(_names_in(subsetsRoot / split / "annotations_all8", ANNOTATION_PREFIX))
        if fromMot != fromAnn:
            raise MigrationError(f"split {split}: annotation and mot_annotation members differ")
        unknown = fromMot - set(newByLegacy)
        if unknown:
            raise MigrationError(f"split {split} references sequences that do not exist: {sorted(unknown)}")
        splits[split] = sorted(newByLegacy[legacy] for legacy in fromMot)
    assigned = {name for names in splits.values() for name in names}
    overlap = set(splits["tune"]) & set(splits["holdout"])
    if overlap:
        raise MigrationError(f"tune and holdout overlap: {sorted(overlap)}")
    unassigned = sorted(seq.name.new for seq in sequences if seq.name.new not in assigned)
    return LegacyScan(root, sequences, splits, unassigned)


def seqmap_text(names: list[str]) -> str:
    return "name\n" + "".join(f"{name}\n" for name in names)


def seqinfo_text(name: str, frameRate: int, seqLength: int, width: int, height: int) -> str:
    return f"[Sequence]\nname={name}\nimDir=img1\nframeRate={frameRate}\nseqLength={seqLength}\nimWidth={width}\nimHeight={height}\nimExt=.jpg\n"


def class_mapping_text() -> str:
    classes = [{"name": name, "yolo_class_id": classId, "mot_class_id": MOT_CLASS_ID[name]} for classId, name in CLASS_NAMES.items()]
    return yaml.safe_dump(
        {
            "source": "safetrajai/classes.py (single source of the class ID contract)",
            "yolo_to_mot": "mot_class_id = yolo_class_id + 1",
            "gt_columns": ["frame", "track_id", "x", "y", "w", "h", "conf", "class_id", "visibility"],
            "classes": classes,
        },
        allow_unicode=True,
        sort_keys=False,
    )


def dataset_yaml_text(scan: LegacyScan, cameras: list[str]) -> str:
    base = f"./dataset/track/{DATASET_ID}"
    splitNames = ["all", *SPLIT_ORDER]
    config = {
        "dataset": DATASET_ID,
        "version": 1,
        "role": "eval",
        "format": "MOTChallenge-2D-box (multi-class, 9-column gt.txt, 1-based class ids)",
        "cameras": cameras,
        "sequences_dir": "sequences",
        "benchmark": BENCHMARK,
        "frame_index": {"gt_frame_base": 1, "image_name": "<seq>_f{frame-1:06d}.jpg"},
        "splits": {split: f"splits/{split}.txt" for split in splitNames},
        "seqmaps": {split: f"seqmaps/{BENCHMARK}-{split}.txt" for split in splitNames},
        "trackeval": {
            "GT_FOLDER": f"{base}/sequences",
            "SKIP_SPLIT_FOL": True,
            "BENCHMARK": BENCHMARK,
            "SPLIT_TO_EVAL": "<all|tune|holdout>",
            "SEQMAP_FILE": f"{base}/seqmaps/{BENCHMARK}-<split>.txt",
            "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt",
        },
        "sequence_count": len(scan.sequences),
        "unassigned": scan.unassigned,
    }
    return yaml.safe_dump(config, allow_unicode=True, sort_keys=False)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _link_dir_files(ops: list[Op], srcDir: Path, dstDir: Path, pattern: str) -> int:
    files = sorted(srcDir.glob(pattern))
    ops.extend(Op("link", dstDir / file.name, src=file) for file in files)
    return len(files)


def sequence_mapping_csv(scan: LegacyScan, rows: list[Mapping[str, object]]) -> str:
    buffer = io.StringIO()
    fields = list(rows[0]) if rows else []
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def readme_text(scan: LegacyScan) -> str:
    return (
        f"# {DATASET_ID}\n\n"
        "統一版本管理的 MOTChallenge 相容追蹤評估資料集（人工 GT，只用於評估，不得進入任何訓練資料）。\n\n"
        "## 結構\n\n"
        "- `sequences/<seq>/{img1,gt/gt.txt,seqinfo.ini}`：唯一正式的 MOT 序列來源（影像與 GT 為舊目錄的 hardlink，不複製位元組）。\n"
        "- `splits/{all,tune,holdout}.txt`：split 的唯一紀錄（取代不存在的 `subsets.yaml` 與舊的 symlink 子集），不複製影像與 GT。\n"
        f"- `seqmaps/{BENCHMARK}-{{all,tune,holdout}}.txt`：TrackEval seqmap（第一列 `name`）。\n"
        "- `sources/`：原始影片、YOLO 原始標註（含影像，自成完整 YOLO 資料集）、舊 seqinfo.ini（來源資訊）。\n"
        "- `metadata/`：class_mapping.yaml、sequence_mapping.csv、dataset_manifest.json。\n"
        "- `reports/`：Migration Report、Validation Report。\n\n"
        "## 慣例\n\n"
        "- 序列名稱：`{camera_id}_{timestamp}_{duration}_{segment_id}`；原中文路口名稱與舊完整名稱在 `metadata/sequence_mapping.csv`。\n"
        "- GT：9 欄 `frame,track_id,x,y,w,h,conf,class_id,visibility`，frame 從 1 起，class_id 為 1 起算（person=1 … truck=6）。\n"
        "- 影像檔名沿用原檔名，MOT frame k 對應 `<seq>_f{k-1:06d}.jpg`。\n\n"
        "## TrackEval 設定\n\n"
        f"`GT_FOLDER=./dataset/track/{DATASET_ID}/sequences`、`SKIP_SPLIT_FOL=True`、`BENCHMARK={BENCHMARK}`、"
        f"`SPLIT_TO_EVAL=<all|tune|holdout>`、`SEQMAP_FILE=./dataset/track/{DATASET_ID}/seqmaps/{BENCHMARK}-<split>.txt`。\n"
    )


def build_plan(
    scan: LegacyScan,
    destination: Path,
    probe: VideoProbe,
    toolFiles: Mapping[str, Path] | None = None,
    generatedOn: str | None = None,
) -> MigrationPlan:
    conflicts = find_name_conflicts([seq.name for seq in scan.sequences])
    if conflicts:
        raise MigrationError(f"naming conflict, nothing planned: {conflicts}")
    dest = Path(destination)
    ops: list[Op] = []
    for directory in ("sequences", "splits", "seqmaps", "sources/videos", "sources/annotations", "sources/original_seqinfo", "metadata", "reports", "scripts"):
        ops.append(Op("mkdir", dest / directory))

    mappingRows: list[dict[str, object]] = []
    splitOf = {name: split for split, names in scan.splits.items() for name in names}
    counts = {"link": 0}
    for seq in scan.sequences:
        new = seq.name.new
        seqDir = dest / "sequences" / new
        ops.extend([Op("mkdir", seqDir), Op("mkdir", seqDir / "img1"), Op("mkdir", seqDir / "gt")])
        imageLinks = _link_dir_files(ops, seq.mot_dir / "img1", seqDir / "img1", "*.jpg")
        for fileName in ("gt.txt", "labels.txt"):
            if (seq.mot_dir / "gt" / fileName).is_file():
                ops.append(Op("link", seqDir / "gt" / fileName, src=seq.mot_dir / "gt" / fileName))
        video = seq.annotation_dir / f"{seq.legacy_name}.mp4"
        meta = probe(video)
        ops.append(Op("write", seqDir / "seqinfo.ini", text=seqinfo_text(new, round(meta["fps"]), seq.image_count, int(meta["width"]), int(meta["height"]))))
        if seq.has_seqinfo:
            ops.append(Op("link", dest / "sources" / "original_seqinfo" / f"{new}.ini", src=seq.mot_dir / "seqinfo.ini"))

        ops.append(Op("link", dest / "sources" / "videos" / f"{new}.mp4", src=video))
        annDir = dest / "sources" / "annotations" / new
        ops.extend([Op("mkdir", annDir), Op("mkdir", annDir / "labels")])
        labelLinks = _link_dir_files(ops, seq.annotation_dir / "labels" / seq.legacy_name, annDir / "labels", "*.txt")
        for fileName, target in ((f"{seq.legacy_name}.txt", "image_list.txt"), ("data.yaml", "data.yaml")):
            if (seq.annotation_dir / fileName).is_file():
                ops.append(Op("link", annDir / target, src=seq.annotation_dir / fileName))
        sourceImages = seq.annotation_dir / "images" / seq.legacy_name
        ops.append(Op("mkdir", annDir / "images"))
        sourceImageLinks = _link_dir_files(ops, sourceImages, annDir / "images", "*.jpg")
        counts["link"] += imageLinks + labelLinks + sourceImageLinks
        gtRows = len([line for line in _read_text(seq.mot_dir / "gt" / "gt.txt").splitlines() if line.strip()])
        mappingRows.append(
            {
                "new_name": new,
                "legacy_name": seq.legacy_name,
                "camera_id": seq.name.camera_id,
                "place_name": seq.name.place,
                "timestamp": seq.name.timestamp,
                "duration": seq.name.duration,
                "segment": seq.name.segment,
                "split": splitOf.get(new, ""),
                "image_count": seq.image_count,
                "gt_rows": gtRows,
                "video_fps": f"{meta['fps']:.4f}",
                "video_frames": int(meta["frame_count"]),
                "width": int(meta["width"]),
                "height": int(meta["height"]),
                "legacy_annotation_dir": str(seq.annotation_dir.relative_to(scan.root)),
                "legacy_mot_dir": str(seq.mot_dir.relative_to(scan.root)),
            }
        )

    allNames = [seq.name.new for seq in scan.sequences]
    splitLists = {"all": allNames, **scan.splits}
    for split, names in splitLists.items():
        ops.append(Op("write", dest / "splits" / f"{split}.txt", text="".join(f"{name}\n" for name in names)))
        ops.append(Op("write", dest / "seqmaps" / f"{BENCHMARK}-{split}.txt", text=seqmap_text(names)))
    cameras = sorted({seq.name.camera_id for seq in scan.sequences})
    ops.append(Op("write", dest / "dataset.yaml", text=dataset_yaml_text(scan, cameras)))
    ops.append(Op("write", dest / "README.md", text=readme_text(scan)))
    ops.append(Op("write", dest / "metadata" / "class_mapping.yaml", text=class_mapping_text()))
    ops.append(Op("write", dest / "metadata" / "sequence_mapping.csv", text=sequence_mapping_csv(scan, mappingRows)))
    manifest = {
        "dataset": DATASET_ID,
        "generated_on": generatedOn or date.today().isoformat(),
        "sequences": len(scan.sequences),
        "splits": {split: len(names) for split, names in splitLists.items()},
        "unassigned": scan.unassigned,
        "storage": "hardlinks to legacy files; no bytes duplicated while the legacy tree exists",
    }
    ops.append(Op("write", dest / "metadata" / "dataset_manifest.json", text=json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"))
    for name, path in (toolFiles or {}).items():
        ops.append(Op("write", dest / "scripts" / name, text=_read_text(path)))

    linkCount = sum(1 for op in ops if op.kind == "link")
    summary = {
        "sequences": len(scan.sequences),
        "mkdir": sum(1 for op in ops if op.kind == "mkdir"),
        "link": linkCount,
        "write": sum(1 for op in ops if op.kind == "write"),
    }
    return MigrationPlan(dest, ops, summary)


def apply_plan(plan: MigrationPlan) -> dict[str, int]:
    if plan.destination.exists():
        raise MigrationError(f"destination exists, refusing to overwrite: {plan.destination}")
    done = {"mkdir": 0, "link": 0, "write": 0}
    plan.destination.mkdir(parents=True)
    for op in plan.ops:
        if op.kind == "mkdir":
            op.dst.mkdir(parents=True, exist_ok=True)
        elif op.kind == "link":
            assert op.src is not None
            if op.dst.exists():
                raise MigrationError(f"link target exists: {op.dst}")
            os.link(op.src, op.dst)
        elif op.kind == "write":
            if op.dst.exists():
                raise MigrationError(f"write target exists: {op.dst}")
            op.dst.write_text(op.text or "", encoding="utf-8")
        else:
            raise MigrationError(f"unknown op kind: {op.kind}")
        done[op.kind] += 1
    unlinked = [op.dst for op in plan.ops if op.kind == "link" and os.stat(op.src).st_ino != os.stat(op.dst).st_ino]
    if unlinked:
        raise MigrationError(f"{len(unlinked)} links do not share an inode with their source, e.g. {unlinked[0]}")
    return done
