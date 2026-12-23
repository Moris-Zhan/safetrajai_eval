"""Read-only validation of MOT ground truth: format, ids, boxes, frame/image mapping, seqinfo and YOLO label consistency."""

from __future__ import annotations

import configparser
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

GT_COLUMNS = 9
BOX_TOLERANCE_PX = 0.6
FRAME_TO_IMAGE_OFFSET = 1  # MOT frame k is stored as image `<stem>_f{k - 1:06d}.jpg`


@dataclass(frozen=True)
class Finding:
    severity: str  # error | warning | info
    check: str
    sequence: str
    detail: str


@dataclass(frozen=True)
class GtRow:
    frame: int
    track_id: int
    x: float
    y: float
    w: float
    h: float
    conf: float
    class_id: int
    visibility: float


def image_name_for_frame(stem: str, frame: int) -> str:
    return f"{stem}_f{frame - FRAME_TO_IMAGE_OFFSET:06d}.jpg"


def parse_gt_lines(text: str, sequence: str) -> tuple[list[GtRow], list[Finding]]:
    rows: list[GtRow] = []
    findings: list[Finding] = []
    for lineNumber, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != GT_COLUMNS:
            findings.append(Finding("error", "gt_format", sequence, f"line {lineNumber}: expected {GT_COLUMNS} columns, got {len(parts)}"))
            continue
        try:
            values = [float(part) for part in parts]
        except ValueError:
            findings.append(Finding("error", "gt_format", sequence, f"line {lineNumber}: non-numeric field"))
            continue
        rows.append(GtRow(int(values[0]), int(values[1]), values[2], values[3], values[4], values[5], values[6], int(values[7]), values[8]))
    return rows, findings


def parse_seqinfo(text: str) -> dict[str, str]:
    parser = configparser.ConfigParser()
    parser.optionxform = str  # type: ignore[assignment]
    parser.read_string(text.lstrip("\ufeff"))
    return dict(parser["Sequence"]) if parser.has_section("Sequence") else {}


def _seqinfo_findings(
    sequence: str,
    info: Mapping[str, str] | None,
    imageCount: int,
    imageSize: tuple[int, int] | None,
    video: Mapping[str, float] | None,
    seqinfoRequired: bool,
) -> list[Finding]:
    if info is None:
        if seqinfoRequired:
            return [Finding("error", "seqinfo_missing", sequence, "seqinfo.ini does not exist")]
        return [Finding("warning", "seqinfo_missing", sequence, "no seqinfo.ini; the current adapter regenerates it from the video (frameRate=30)")]
    keyMap = {key.lower(): value for key, value in info.items()}
    findings: list[Finding] = []
    for key in ("framerate", "seqlength", "imwidth", "imheight", "imdir", "imext"):
        if key not in keyMap:
            findings.append(Finding("error", "seqinfo_field", sequence, f"missing field {key}"))
    if "seqlength" in keyMap and int(keyMap["seqlength"]) != imageCount:
        findings.append(Finding("error", "seqinfo_seqlength", sequence, f"seqLength={keyMap['seqlength']} but {imageCount} images"))
    if imageSize and "imwidth" in keyMap and "imheight" in keyMap:
        if (int(keyMap["imwidth"]), int(keyMap["imheight"])) != imageSize:
            findings.append(Finding("error", "seqinfo_size", sequence, f"ini {keyMap['imwidth']}x{keyMap['imheight']} vs image {imageSize}"))
    if video is not None:
        if "framerate" in keyMap and round(video["fps"]) != int(float(keyMap["framerate"])):
            findings.append(Finding("warning", "seqinfo_fps", sequence, f"ini frameRate={keyMap['framerate']} vs video fps={video['fps']:.3f}"))
        if "seqlength" in keyMap and int(video["frame_count"]) != int(keyMap["seqlength"]):
            findings.append(Finding("warning", "seqinfo_video_frames", sequence, f"seqLength={keyMap['seqlength']} vs video frames={int(video['frame_count'])}"))
        if "imwidth" in keyMap and (int(video["width"]), int(video["height"])) != (int(keyMap["imwidth"]), int(keyMap["imheight"])):
            findings.append(Finding("warning", "seqinfo_video_size", sequence, "ini image size differs from video size"))
    return findings


def validate_sequence(
    sequence: str,
    gtText: str,
    info: Mapping[str, str] | None,
    imageNames: Sequence[str],
    imageSize: tuple[int, int] | None,
    video: Mapping[str, float] | None,
    classIds: set[int],
    imageStem: str,
    seqinfoRequired: bool = True,
) -> list[Finding]:
    rows, findings = parse_gt_lines(gtText, sequence)
    width, height = imageSize if imageSize else (None, None)

    badFrames = sorted({row.frame for row in rows if row.frame < 1})
    if badFrames:
        findings.append(Finding("error", "frame_id", sequence, f"frame id < 1: {badFrames[:5]}"))
    unidentified = [row for row in rows if row.track_id < 0]
    if unidentified:
        findings.append(Finding("warning", "unidentified_track_id", sequence, f"{len(unidentified)} rows with track id {sorted({row.track_id for row in unidentified})} (no identity); excluded from id checks"))
    badTracks = sorted({row.track_id for row in rows if row.track_id == 0})
    if badTracks:
        findings.append(Finding("error", "track_id", sequence, "track id 0 is not allowed"))
    badClasses = sorted({row.class_id for row in rows if row.class_id not in classIds})
    if badClasses:
        findings.append(Finding("error", "class_id", sequence, f"class id outside {sorted(classIds)}: {badClasses}"))

    nonPositive = [row for row in rows if row.w <= 0 or row.h <= 0]
    if nonPositive:
        findings.append(Finding("error", "bbox_size", sequence, f"{len(nonPositive)} boxes with non-positive size"))
    if width is not None:
        outside = [row for row in rows if row.x < 0 or row.y < 0 or row.x + row.w > width + 0.01 or row.y + row.h > height + 0.01]
        if outside:
            findings.append(Finding("warning", "bbox_out_of_image", sequence, f"{len(outside)} boxes exceed the {width}x{height} image"))

    perFrameTrack: dict[tuple[int, int], int] = defaultdict(int)
    for row in (row for row in rows if row.track_id > 0):
        perFrameTrack[(row.frame, row.track_id)] += 1
    duplicates = sorted(key for key, count in perFrameTrack.items() if count > 1)
    if duplicates:
        findings.append(Finding("error", "duplicate_track_in_frame", sequence, f"{len(duplicates)} (frame, track) repeats, e.g. {duplicates[:3]}"))

    classesByTrack: dict[int, set[int]] = defaultdict(set)
    for row in (row for row in rows if row.track_id > 0):
        classesByTrack[row.track_id].add(row.class_id)
    mixed = sorted(track for track, classes in classesByTrack.items() if len(classes) > 1)
    if mixed:
        findings.append(Finding("error", "track_class_consistency", sequence, f"tracks with more than one class: {mixed[:5]}"))

    confValues = sorted({row.conf for row in rows})
    visValues = sorted({row.visibility for row in rows})
    if any(value not in (0.0, 1.0) for value in confValues) or any(not 0.0 <= value <= 1.0 for value in visValues):
        findings.append(Finding("warning", "conf_visibility", sequence, f"conf values {confValues[:5]}, visibility values {visValues[:5]}"))
    elif confValues == [1.0]:
        findings.append(Finding("info", "ignore_region", sequence, "all rows conf=1: GT carries no ignore regions (ROI is applied at stage2 by ignore_region)"))

    imageSet = set(imageNames)
    frames = sorted({row.frame for row in rows})
    missingImages = [frame for frame in frames if image_name_for_frame(imageStem, frame) not in imageSet]
    if missingImages:
        findings.append(Finding("error", "frame_image_mapping", sequence, f"{len(missingImages)} GT frames have no image, e.g. {missingImages[:5]}"))
    if frames:
        gaps = sorted(set(range(frames[0], frames[-1] + 1)) - set(frames))
        if gaps:
            findings.append(Finding("info", "frame_gaps", sequence, f"{len(gaps)} frames in range without GT rows, e.g. {gaps[:5]}"))
        if frames[0] != 1 or frames[-1] != len(imageNames):
            findings.append(Finding("warning", "frame_range", sequence, f"GT frames {frames[0]}..{frames[-1]} vs {len(imageNames)} images"))

    findings.extend(_seqinfo_findings(sequence, info, len(imageNames), imageSize, video, seqinfoRequired))
    return findings


def compare_with_yolo_labels(
    sequence: str,
    rows: Sequence[GtRow],
    labelsByImageIndex: Mapping[int, Sequence[tuple[int, float, float, float, float]]],
    width: int,
    height: int,
) -> list[Finding]:
    gtByIndex: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    for row in rows:
        gtByIndex[row.frame - FRAME_TO_IMAGE_OFFSET].append((row.class_id, row.x + row.w / 2, row.y + row.h / 2, row.w, row.h))
    unmatchedGt = unmatchedYolo = 0
    affectedImages: list[int] = []
    for index in sorted(set(gtByIndex) | set(labelsByImageIndex)):
        remaining = [(cls + 1, cx * width, cy * height, w * width, h * height) for cls, cx, cy, w, h in labelsByImageIndex.get(index, [])]
        missed = 0
        for box in gtByIndex.get(index, []):
            match = next((other for other in remaining if other[0] == box[0] and all(abs(p - q) <= BOX_TOLERANCE_PX for p, q in zip(box[1:], other[1:]))), None)
            if match is None:
                missed += 1
            else:
                remaining.remove(match)
        unmatchedGt += missed
        unmatchedYolo += len(remaining)
        if missed or remaining:
            affectedImages.append(index)
    if not affectedImages:
        return []
    detail = f"{unmatchedGt} GT boxes and {unmatchedYolo} YOLO label boxes unmatched in {len(affectedImages)} images (class + {BOX_TOLERANCE_PX}px); GT stays authoritative"
    return [Finding("warning", "yolo_gt_consistency", sequence, detail)]
