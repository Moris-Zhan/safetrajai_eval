"""Run the per-sequence and cross-sequence checks over a legacy tree or a migrated dataset (read-only)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from safetrajai.classes import MOT_CLASS_ID
from safetrajai.track_dataset.gt_validation import (
    Finding,
    compare_with_yolo_labels,
    parse_gt_lines,
    parse_seqinfo,
    validate_sequence,
)
from safetrajai.track_dataset.integrity import compare_image_pairs, find_cross_sequence_duplicates, split_leakage, time_relations
from safetrajai.track_dataset.migration import LegacyScan, scan_legacy_tree
from safetrajai.track_dataset.naming import SequenceName, find_name_conflicts, parse_legacy_name
from safetrajai.track_dataset.overlap import check_segment_overlap

RAW_RECORDING_WINDOW_S = 210.0  # longest known raw recording of the evaluation camera

ImageSizeReader = Callable[[Path], tuple[int, int]]
VideoProbe = Callable[[Path], Mapping[str, float]]


@dataclass
class ValidationResult:
    findings: list[Finding] = field(default_factory=list)
    stats: dict[str, dict[str, object]] = field(default_factory=dict)
    duplicates: object | None = None
    time_relations: list[dict[str, object]] = field(default_factory=list)
    split_leakage: dict[str, object] = field(default_factory=dict)
    unassigned: list[str] = field(default_factory=list)
    pair_compare: dict[str, dict[str, object]] = field(default_factory=dict)
    segment_overlap: list[dict[str, object]] = field(default_factory=list)
    inputs_read: dict[str, int] = field(default_factory=dict)

    @property
    def error_count(self) -> int:
        return sum(1 for finding in self.findings if finding.severity == "error")


def _read_yolo_labels(labelDir: Path) -> dict[int, list[tuple[int, float, float, float, float]]]:
    labels: dict[int, list[tuple[int, float, float, float, float]]] = {}
    for path in sorted(labelDir.glob("*.txt")):
        index = int(path.stem.rsplit("_f", 1)[1])
        boxes = []
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5:
                boxes.append((int(parts[0]), *(float(value) for value in parts[1:])))
        labels[index] = boxes
    return labels


def _sequence_stats(gtText: str, imageCount: int, video: Mapping[str, float] | None, size: tuple[int, int]) -> dict[str, object]:
    rows, _ = parse_gt_lines(gtText, "")
    names = {value: key for key, value in MOT_CLASS_ID.items()}
    return {
        "images": imageCount,
        "gt_rows": len(rows),
        "tracks": len({row.track_id for row in rows}),
        "frame_min": min((row.frame for row in rows), default=0),
        "frame_max": max((row.frame for row in rows), default=0),
        "classes": {names.get(classId, str(classId)): count for classId, count in sorted(Counter(row.class_id for row in rows).items())},
        "video_fps": round(video["fps"], 4) if video else None,
        "video_frames": int(video["frame_count"]) if video else None,
        "size": f"{size[0]}x{size[1]}",
    }


@dataclass(frozen=True)
class _SequenceFiles:
    name: SequenceName
    seqDir: Path
    imageStem: str
    video: Path
    labelDir: Path | None
    seqinfo: Path


def _validate_files(
    files: list[_SequenceFiles],
    splits: Mapping[str, list[str]],
    probe: VideoProbe,
    imageSize: ImageSizeReader,
    unassigned: list[str],
    seqinfoRequired: bool,
) -> ValidationResult:
    result = ValidationResult(unassigned=unassigned)
    classIds = set(MOT_CLASS_ID.values())
    conflicts = find_name_conflicts([item.name for item in files])
    for new, legacies in conflicts.items():
        result.findings.append(Finding("error", "name_conflict", new, f"legacy names collide: {legacies}"))
    smallFiles = 0
    for item in files:
        new = item.name.new
        imageNames = sorted(path.name for path in (item.seqDir / "img1").glob("*.jpg"))
        gtPath = item.seqDir / "gt" / "gt.txt"
        gtText = gtPath.read_text(encoding="utf-8")
        info = parse_seqinfo(item.seqinfo.read_text(encoding="utf-8")) if item.seqinfo.is_file() else None
        size = imageSize(item.seqDir / "img1" / imageNames[0]) if imageNames else (0, 0)
        video = probe(item.video) if item.video.is_file() else None
        if video is None:
            result.findings.append(Finding("warning", "video_missing", new, f"no source video at {item.video}"))
        result.findings.extend(validate_sequence(new, gtText, info, imageNames, size, video, classIds, item.imageStem, seqinfoRequired))
        rows, _ = parse_gt_lines(gtText, new)
        if item.labelDir is not None and item.labelDir.is_dir():
            labels = _read_yolo_labels(item.labelDir)
            smallFiles += len(labels)
            result.findings.extend(compare_with_yolo_labels(new, rows, labels, *size))
        result.stats[new] = _sequence_stats(gtText, len(imageNames), video, size)
        smallFiles += 2 + int(info is not None)
    result.inputs_read = {"gt_and_ini_and_label_text_files": smallFiles, "image_headers": len(files), "video_headers": len(files)}

    imageDirs = {item.name.new: item.seqDir / "img1" for item in files}
    result.duplicates = find_cross_sequence_duplicates(imageDirs)
    names = [item.name for item in files]
    result.time_relations = time_relations(names, RAW_RECORDING_WINDOW_S)
    result.split_leakage = split_leakage(splits, names, RAW_RECORDING_WINDOW_S)
    for shared in result.split_leakage["shared_sequences"]:
        result.findings.append(Finding("error", "split_overlap", str(shared), "sequence is in both tune and holdout"))
    for relation in result.split_leakage["cross_split_time_relations"]:
        result.findings.append(Finding("warning", "split_time_leakage", str(relation["a"]), f"close in time to {relation['b']} across splits: {relation}"))
    return result


def validate_legacy(root: Path, probe: VideoProbe, imageSize: ImageSizeReader) -> tuple[LegacyScan, ValidationResult]:
    scan = scan_legacy_tree(root)
    files = [
        _SequenceFiles(
            seq.name,
            seq.mot_dir,
            seq.name.new,
            seq.annotation_dir / f"{seq.legacy_name}.mp4",
            seq.annotation_dir / "labels" / seq.legacy_name,
            seq.mot_dir / "seqinfo.ini",
        )
        for seq in scan.sequences
    ]
    return scan, _validate_files(files, scan.splits, probe, imageSize, scan.unassigned, False)


def validate_destination(
    destination: Path,
    probe: VideoProbe,
    imageSize: ImageSizeReader,
    comparePairs: bool = False,
    rawVideos: Mapping[str, Path] | None = None,
) -> ValidationResult:
    destination = Path(destination)
    splitDir = destination / "splits"
    allNames = [line for line in (splitDir / "all.txt").read_text(encoding="utf-8").splitlines() if line]
    splits = {split: [line for line in (splitDir / f"{split}.txt").read_text(encoding="utf-8").splitlines() if line] for split in ("tune", "holdout")}
    files = [
        _SequenceFiles(
            parse_legacy_name(name),
            destination / "sequences" / name,
            name,
            destination / "sources" / "videos" / f"{name}.mp4",
            destination / "sources" / "annotations" / name / "labels",
            destination / "sequences" / name / "seqinfo.ini",
        )
        for name in allNames
    ]
    unassigned = sorted(set(allNames) - {name for names in splits.values() for name in names})
    missing = sorted({name for names in splits.values() for name in names} - set(allNames))
    result = _validate_files(files, splits, probe, imageSize, unassigned, True)
    for item in files:
        sourceImages = destination / "sources" / "annotations" / item.name.new / "images"
        imageCount = len(list((item.seqDir / "img1").glob("*.jpg")))
        sourceCount = len(list(sourceImages.glob("*.jpg"))) if sourceImages.is_dir() else 0
        if sourceCount != imageCount:
            result.findings.append(Finding("error", "source_images", item.name.new, f"sources/annotations images {sourceCount} != sequences img1 {imageCount}"))
        if comparePairs:
            report = compare_image_pairs(item.seqDir / "img1", sourceImages)
            result.pair_compare[item.name.new] = {"pairs": report.pairs, "identical": report.identical, "different": report.different, "only_img1": report.only_left, "only_sources": report.only_right}
            if report.different or report.only_left or report.only_right:
                result.findings.append(Finding("error", "source_image_bytes", item.name.new, f"img1 vs sources images differ: {len(report.different)} different, {len(report.only_left)}/{len(report.only_right)} unpaired"))
    if rawVideos is not None:
        clipPaths = {item.name.new: item.video for item in files if item.video.is_file()}
        result.segment_overlap = check_segment_overlap(clipPaths, rawVideos)
        for row in result.segment_overlap:
            if row["status"] == "overlap":
                result.findings.append(Finding("warning", "segment_overlap", str(row["timestamp"]), f"segments of the same recording overlap: {row.get('overlapping_pairs')}"))
            elif row["status"] == "undetermined":
                result.findings.append(Finding("info", "segment_overlap", str(row["timestamp"]), "無法判定（沒有對應的 raw 影片或比對誤差過大）"))
    for name in missing:
        result.findings.append(Finding("error", "split_reference", name, "split references a sequence that is not in all.txt"))
    return result
