"""Tests for the track dataset migration toolkit (naming, GT validation, migration plan/apply).

Everything runs on small synthetic trees under tmp_path; nothing touches dataset/.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from safetrajai.track_dataset.gt_validation import (
    Finding,
    compare_with_yolo_labels,
    parse_gt_lines,
    parse_seqinfo,
    validate_sequence,
)
from safetrajai.track_dataset.migration import (
    MigrationError,
    apply_plan,
    build_plan,
    scan_legacy_tree,
    seqmap_text,
)
from safetrajai.track_dataset.naming import find_name_conflicts, parse_legacy_name

LEGACY_A = "C000025 中華三路 民生二路(東北角)_20251209145630_15s_1"
LEGACY_B = "C000025 中華三路 民生二路(東北角)_20251209150634_15s_1"
CLASS_IDS = {1, 2, 3, 4, 5, 6}


def gt_line(frame: int, track: int, cls: int = 2, x: float = 10.0, y: float = 20.0, w: float = 30.0, h: float = 40.0) -> str:
    return f"{frame},{track},{x},{y},{w},{h},1,{cls},1.0"


def severities(findings: list[Finding], check: str) -> list[str]:
    return [finding.severity for finding in findings if finding.check == check]


def test_parse_legacy_name_extracts_parts_and_new_name() -> None:
    parsed = parse_legacy_name(LEGACY_A)
    assert (parsed.camera_id, parsed.timestamp, parsed.duration, parsed.segment) == ("C000025", "20251209145630", "15s", 1)
    assert parsed.place == "中華三路 民生二路(東北角)"
    assert parsed.new == "C000025_20251209145630_15s_1"


def test_parse_legacy_name_accepts_already_new_name() -> None:
    assert parse_legacy_name("C000025_20251209145630_15s_2").new == "C000025_20251209145630_15s_2"


def test_parse_legacy_name_rejects_unknown_pattern() -> None:
    with pytest.raises(ValueError):
        parse_legacy_name("not a sequence")


def test_find_name_conflicts_reports_colliding_legacy_names() -> None:
    same_new = [parse_legacy_name(LEGACY_A), parse_legacy_name("C000025 另一個路口名稱_20251209145630_15s_1")]
    assert find_name_conflicts(same_new) == {"C000025_20251209145630_15s_1": [LEGACY_A, "C000025 另一個路口名稱_20251209145630_15s_1"]}
    assert find_name_conflicts([parse_legacy_name(LEGACY_A), parse_legacy_name(LEGACY_B)]) == {}


def test_parse_gt_lines_reports_malformed_rows() -> None:
    rows, findings = parse_gt_lines("\n".join([gt_line(1, 1), "1,2,3", "a,b,c,d,e,f,g,h,i", gt_line(2, 1)]), "seq")
    assert len(rows) == 2
    assert severities(findings, "gt_format") == ["error", "error"]


def test_parse_seqinfo_reads_sequence_section() -> None:
    info = parse_seqinfo("[Sequence]\nname=x\nframeRate=5\nseqLength=72\nimWidth=640\nimHeight=480\nimExt=.jpg")
    assert info["frameRate"] == "5" and info["seqLength"] == "72"


def test_validate_sequence_clean_gt_has_no_errors() -> None:
    gt = "\n".join(gt_line(frame, 1) for frame in (1, 2, 3))
    images = [f"s_f{index:06d}.jpg" for index in range(3)]
    findings = validate_sequence(
        "s",
        gt,
        {"frameRate": "5", "seqLength": "3", "imWidth": "640", "imHeight": "480", "imDir": "img1", "imExt": ".jpg"},
        images,
        (640, 480),
        None,
        CLASS_IDS,
        "s",
    )
    assert [f for f in findings if f.severity == "error"] == []


def test_validate_sequence_flags_every_gt_anomaly() -> None:
    gt = "\n".join(
        [
            gt_line(1, 1),
            gt_line(1, 1),  # duplicate (frame, track)
            gt_line(2, 1, cls=3),  # track 1 changes class
            gt_line(2, 2, cls=9),  # class id outside the mapping
            gt_line(3, 3, x=630, w=30),  # exceeds the 640 px width
            gt_line(4, 4, w=0),  # non-positive size
            gt_line(0, 5),  # frame id below 1
        ]
    )
    images = [f"s_f{index:06d}.jpg" for index in range(3)]
    findings = validate_sequence("s", gt, None, images, (640, 480), None, CLASS_IDS, "s")
    checks = {finding.check for finding in findings if finding.severity in ("error", "warning")}
    assert {"duplicate_track_in_frame", "track_class_consistency", "class_id", "bbox_out_of_image", "bbox_size", "frame_id", "seqinfo_missing", "frame_image_mapping"} <= checks


def test_validate_sequence_compares_seqinfo_with_video_metadata() -> None:
    gt = gt_line(1, 1)
    info = {"frameRate": "5", "seqLength": "1", "imWidth": "640", "imHeight": "480", "imDir": "img1", "imExt": ".jpg"}
    video = {"fps": 30.0, "frame_count": 1, "width": 640, "height": 480}
    findings = validate_sequence("s", gt, info, ["s_f000000.jpg"], (640, 480), video, CLASS_IDS, "s")
    assert "warning" in severities(findings, "seqinfo_fps")


def test_validate_sequence_reports_missing_image_for_gt_frame() -> None:
    findings = validate_sequence("s", gt_line(2, 1), None, ["s_f000000.jpg"], (640, 480), None, CLASS_IDS, "s")
    assert "error" in severities(findings, "frame_image_mapping")


def test_compare_with_yolo_labels_matches_class_shift_and_boxes() -> None:
    rows, _ = parse_gt_lines(gt_line(1, 7, cls=2, x=64, y=48, w=64, h=96), "s")
    labels = {0: [(1, 0.15, 0.2, 0.1, 0.2)]}  # cx=96 cy=96 w=64 h=96 on 640x480, yolo class 1 == mot class 2
    assert compare_with_yolo_labels("s", rows, labels, 640, 480) == []
    bad = compare_with_yolo_labels("s", rows, {0: [(2, 0.15, 0.2, 0.1, 0.2)]}, 640, 480)
    assert bad and bad[0].check == "yolo_gt_consistency"


def build_legacy_tree(root: Path, sequences: dict[str, list[int]], with_ini_for: tuple[str, ...] = ()) -> None:
    """Create cctv_all8 + cctv_all8_subsets with symlink subsets; sequences maps legacy name -> frames count."""
    all8 = root / "cctv_all8"
    for legacy, frames in sequences.items():
        new = parse_legacy_name(legacy).new
        ann = all8 / "annotations_all8" / f"annotation_{legacy}"
        (ann / "labels" / legacy).mkdir(parents=True)
        (ann / "images" / legacy).mkdir(parents=True)
        (ann / f"{legacy}.mp4").write_bytes(b"video-" + legacy.encode())
        (ann / f"{legacy}.txt").write_text("data/images/x.jpg\n", encoding="utf-8")
        (ann / "data.yaml").write_text("names: {0: person}\n", encoding="utf-8")
        mot = all8 / "mot_annotations_all8" / f"mot_annotation_{legacy}"
        (mot / "img1").mkdir(parents=True)
        (mot / "gt").mkdir()
        lines = []
        for index in range(frames[0]):
            (ann / "images" / legacy / f"{new}_f{index:06d}.jpg").write_bytes(b"img" + bytes([index]) + legacy.encode()[-3:])
            (mot / "img1" / f"{new}_f{index:06d}.jpg").write_bytes(b"img" + bytes([index]) + legacy.encode()[-3:])
            (ann / "labels" / legacy / f"{new}_f{index:06d}.txt").write_text("1 0.15 0.2 0.1 0.2\n", encoding="utf-8")
            lines.append(gt_line(index + 1, 1, cls=2, x=64, y=48, w=64, h=96))
        (mot / "gt" / "gt.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (mot / "gt" / "labels.txt").write_text("person\ncar\n", encoding="utf-8")
        if legacy in with_ini_for:
            (mot / "seqinfo.ini").write_text(
                f"[Sequence]\nname=C000025\nimDir=img1\nframeRate=5\nseqLength={frames[0]}\nimWidth=640\nimHeight=480\nimExt=.jpg",
                encoding="utf-8",
            )
    subsets = root / "cctv_all8_subsets"
    for split, legacy in (("tune", LEGACY_A), ("holdout", LEGACY_B)):
        for kind, prefix in (("annotations_all8", "annotation_"), ("mot_annotations_all8", "mot_annotation_")):
            (subsets / split / kind).mkdir(parents=True, exist_ok=True)
            os.symlink(all8 / kind / f"{prefix}{legacy}", subsets / split / kind / f"{prefix}{legacy}")
    (all8 / "temp").mkdir()


@pytest.fixture
def legacy_root(tmp_path: Path) -> Path:
    build_legacy_tree(tmp_path, {LEGACY_A: [3], LEGACY_B: [2]}, with_ini_for=(LEGACY_A,))
    return tmp_path


def fake_video_probe(path: Path) -> dict[str, float]:
    return {"fps": 4.9, "frame_count": 3 if "145630" in path.name else 2, "width": 640, "height": 480}


def test_scan_legacy_tree_resolves_sequences_and_splits(legacy_root: Path) -> None:
    scan = scan_legacy_tree(legacy_root)
    assert [seq.name.new for seq in scan.sequences] == ["C000025_20251209145630_15s_1", "C000025_20251209150634_15s_1"]
    assert scan.splits == {"tune": ["C000025_20251209145630_15s_1"], "holdout": ["C000025_20251209150634_15s_1"]}
    assert scan.unassigned == []
    assert scan.sequences[0].image_count == 3 and scan.sequences[0].has_seqinfo
    assert not scan.sequences[1].has_seqinfo


def test_scan_reports_unassigned_sequences_without_assigning(tmp_path: Path) -> None:
    build_legacy_tree(tmp_path, {LEGACY_A: [1], LEGACY_B: [1]})
    third = "C000025 中華三路 民生二路(東北角)_20251209152639_15s_1"
    build_legacy_tree(tmp_path / "x", {third: [1]})
    for kind in ("annotations_all8", "mot_annotations_all8"):
        (tmp_path / "cctv_all8" / kind / f"{'annotation_' if kind[0] == 'a' else 'mot_annotation_'}{third}").symlink_to(
            tmp_path / "x" / "cctv_all8" / kind / f"{'annotation_' if kind[0] == 'a' else 'mot_annotation_'}{third}"
        )
    scan = scan_legacy_tree(tmp_path)
    assert scan.unassigned == ["C000025_20251209152639_15s_1"]
    assert "C000025_20251209152639_15s_1" not in {name for names in scan.splits.values() for name in names}


def test_build_plan_never_copies_bytes_and_covers_layout(legacy_root: Path) -> None:
    scan = scan_legacy_tree(legacy_root)
    dest = legacy_root / "cctv_all8_v1"
    plan = build_plan(scan, dest, fake_video_probe)
    kinds = {op.kind for op in plan.ops}
    assert kinds <= {"mkdir", "link", "write"}
    link_dsts = {op.dst for op in plan.ops if op.kind == "link"}
    new = "C000025_20251209145630_15s_1"
    assert dest / "sequences" / new / "img1" / f"{new}_f000000.jpg" in link_dsts
    assert dest / "sequences" / new / "gt" / "gt.txt" in link_dsts
    assert dest / "sources" / "videos" / f"{new}.mp4" in link_dsts
    write_dsts = {op.dst.relative_to(dest).as_posix() for op in plan.ops if op.kind == "write"}
    assert {"splits/all.txt", "splits/tune.txt", "splits/holdout.txt", "seqmaps/CCTV-all.txt", "seqmaps/CCTV-tune.txt", "seqmaps/CCTV-holdout.txt", "dataset.yaml", "metadata/sequence_mapping.csv", "metadata/class_mapping.yaml"} <= write_dsts
    assert f"sequences/{new}/seqinfo.ini" in write_dsts
    assert all(op.dst.is_relative_to(dest) for op in plan.ops)
    assert not dest.exists()


def test_seqmap_text_has_header_and_one_name_per_line() -> None:
    assert seqmap_text(["a", "b"]) == "name\na\nb\n"


def test_build_plan_refuses_name_conflict(legacy_root: Path) -> None:
    scan = scan_legacy_tree(legacy_root)
    clash = scan.sequences[0]
    conflicting = scan.__class__(scan.root, [clash, clash.__class__(**{**clash.__dict__, "legacy_name": "C000025 other_20251209145630_15s_1", "name": parse_legacy_name("C000025 other_20251209145630_15s_1")})], scan.splits, scan.unassigned)
    with pytest.raises(MigrationError, match="conflict"):
        build_plan(conflicting, legacy_root / "cctv_all8_v1", fake_video_probe)


def test_apply_plan_hardlinks_without_copying_and_keeps_legacy(legacy_root: Path) -> None:
    scan = scan_legacy_tree(legacy_root)
    dest = legacy_root / "cctv_all8_v1"
    plan = build_plan(scan, dest, fake_video_probe)
    apply_plan(plan)
    new = "C000025_20251209145630_15s_1"
    legacy_img = legacy_root / "cctv_all8" / "mot_annotations_all8" / f"mot_annotation_{LEGACY_A}" / "img1" / f"{new}_f000000.jpg"
    new_img = dest / "sequences" / new / "img1" / f"{new}_f000000.jpg"
    assert os.stat(legacy_img).st_ino == os.stat(new_img).st_ino
    assert legacy_img.exists()
    assert (dest / "splits" / "tune.txt").read_text(encoding="utf-8") == f"{new}\n"
    assert "frameRate=5" in (dest / "sequences" / new / "seqinfo.ini").read_text(encoding="utf-8")
    assert (dest / "sequences" / new / "gt" / "gt.txt").read_text(encoding="utf-8") == (legacy_img.parents[1] / "gt" / "gt.txt").read_text(encoding="utf-8")


def test_apply_plan_refuses_existing_destination(legacy_root: Path) -> None:
    scan = scan_legacy_tree(legacy_root)
    dest = legacy_root / "cctv_all8_v1"
    dest.mkdir()
    with pytest.raises(MigrationError, match="exists"):
        apply_plan(build_plan(scan, dest, fake_video_probe))


def test_find_cross_sequence_duplicates_uses_inode_then_byte_compare(tmp_path: Path) -> None:
    from safetrajai.track_dataset.integrity import find_cross_sequence_duplicates

    for seq in ("a", "b", "c"):
        (tmp_path / seq).mkdir()
    (tmp_path / "a" / "1.jpg").write_bytes(b"same-size-1")
    os.link(tmp_path / "a" / "1.jpg", tmp_path / "b" / "1.jpg")  # shared inode
    (tmp_path / "c" / "1.jpg").write_bytes(b"same-size-2")  # same size, different bytes
    (tmp_path / "c" / "2.jpg").write_bytes(b"same-size-1")  # identical bytes, separate inode
    report = find_cross_sequence_duplicates({s: tmp_path / s for s in ("a", "b", "c")})
    assert report.files_listed == 4
    assert len(report.shared_inode_pairs) == 1
    assert len(report.identical_pairs) == 3  # a/1~b/1, a/1~c/2, b/1~c/2; c/1 differs in bytes
    assert report.compared_pairs == report.size_collision_pairs == 5


def test_split_leakage_flags_same_recording_across_splits() -> None:
    from safetrajai.track_dataset.integrity import split_leakage, time_relations

    names = [parse_legacy_name(n) for n in ("C000025_20251209145630_15s_1", "C000025_20251209145630_15s_2", "C000025_20251209152639_15s_1")]
    assert time_relations(names, 210)[0]["same_recording"] is True
    clean = split_leakage({"tune": ["C000025_20251209145630_15s_1", "C000025_20251209145630_15s_2"], "holdout": ["C000025_20251209152639_15s_1"]}, names, 210)
    assert clean == {"shared_sequences": [], "cross_split_time_relations": []}
    leaky = split_leakage({"tune": ["C000025_20251209145630_15s_1"], "holdout": ["C000025_20251209145630_15s_2"]}, names, 210)
    assert len(leaky["cross_split_time_relations"]) == 1


def test_unidentified_track_ids_are_warned_not_rejected() -> None:
    gt = "\n".join([gt_line(1, -1), gt_line(1, -1, x=100), gt_line(1, 2)])
    findings = validate_sequence("s", gt, None, ["s_f000000.jpg"], (640, 480), None, CLASS_IDS, "s")
    assert severities(findings, "unidentified_track_id") == ["warning"]
    assert "duplicate_track_in_frame" not in {f.check for f in findings}
    assert "track_id" not in {f.check for f in findings}


def test_build_plan_links_source_images_into_sources_annotations(legacy_root: Path) -> None:
    scan = scan_legacy_tree(legacy_root)
    dest = legacy_root / "cctv_all8_v1"
    plan = build_plan(scan, dest, fake_video_probe)
    new = "C000025_20251209145630_15s_1"
    links = {op.dst: op.src for op in plan.ops if op.kind == "link"}
    target = dest / "sources" / "annotations" / new / "images" / f"{new}_f000000.jpg"
    assert links[target] == legacy_root / "cctv_all8" / "annotations_all8" / f"annotation_{LEGACY_A}" / "images" / LEGACY_A / f"{new}_f000000.jpg"
    apply_plan(plan)
    assert os.stat(target).st_ino == os.stat(links[target]).st_ino


def test_compare_image_pairs_reports_identical_and_differing_files(tmp_path: Path) -> None:
    from safetrajai.track_dataset.integrity import compare_image_pairs

    left, right = tmp_path / "img1", tmp_path / "images"
    left.mkdir()
    right.mkdir()
    for name, a, b in (("a.jpg", b"same", b"same"), ("b.jpg", b"one", b"two"), ("c.jpg", b"len", b"longer")):
        (left / name).write_bytes(a)
        (right / name).write_bytes(b)
    (left / "only_left.jpg").write_bytes(b"x")
    report = compare_image_pairs(left, right)
    assert (report.pairs, report.identical) == (3, 1)
    assert report.different == ["b.jpg", "c.jpg"]
    assert report.only_left == ["only_left.jpg"] and report.only_right == []


def test_locate_clip_finds_offset_and_overlap_is_interval_based() -> None:
    import numpy as np

    from safetrajai.track_dataset.overlap import clip_ranges_overlap, locate_clip

    rng = np.random.default_rng(0)
    raw = rng.random((60, 8, 6))
    clipA = raw[5:20] + rng.normal(0, 0.001, (15, 8, 6))
    clipB = raw[30:45]
    clipC = raw[15:30]
    locA, locB, locC = locate_clip(raw, clipA), locate_clip(raw, clipB), locate_clip(raw, clipC)
    assert (locA.start, locA.length) == (5, 15)
    assert (locB.start, locB.length) == (30, 15)
    assert not clip_ranges_overlap(locA, locB)
    assert clip_ranges_overlap(locA, locC)
    assert locA.mean_error < 0.01


def test_check_segment_overlap_judges_groups_with_raw_video_and_marks_the_rest_undetermined() -> None:
    import numpy as np

    from safetrajai.track_dataset.overlap import check_segment_overlap

    rng = np.random.default_rng(1)
    raw = rng.random((60, 8, 6))
    clips = {"C1_20250101000000_15s_1": raw[0:10], "C1_20250101000000_15s_2": raw[10:20], "C1_20250101001000_15s_1": raw[0:5], "C1_20250101001000_15s_2": raw[0:5]}
    paths = {name: Path(f"{name}.mp4") for name in clips}
    rawPath = Path("raw.mp4")
    descriptors = {paths[name]: value for name, value in clips.items()} | {rawPath: raw}
    results = check_segment_overlap(paths, {"20250101000000": rawPath}, lambda path: descriptors[path])
    byTimestamp = {row["timestamp"]: row for row in results}
    assert byTimestamp["20250101000000"]["status"] == "no_overlap"
    assert byTimestamp["20250101001000"]["status"] == "undetermined"


def test_validate_destination_compares_source_pairs_and_flags_a_differing_image(legacy_root: Path) -> None:
    from safetrajai.track_dataset.validation_runner import validate_destination

    scan = scan_legacy_tree(legacy_root)
    dest = legacy_root / "cctv_all8_v1"
    apply_plan(build_plan(scan, dest, fake_video_probe))
    clean = validate_destination(dest, fake_video_probe, lambda path: (640, 480), comparePairs=True)
    assert all(row["pairs"] == row["identical"] for row in clean.pair_compare.values())
    assert not [f for f in clean.findings if f.check.startswith("source_image")]

    new = "C000025_20251209145630_15s_1"
    broken = dest / "sources" / "annotations" / new / "images" / f"{new}_f000000.jpg"
    broken.unlink()
    broken.write_bytes(b"tampered")
    flagged = validate_destination(dest, fake_video_probe, lambda path: (640, 480), comparePairs=True)
    assert [f.check for f in flagged.findings if f.severity == "error" and f.check == "source_image_bytes"] == ["source_image_bytes"]


def test_check_segment_overlap_marks_non_matching_clip_as_undetermined_not_no_overlap() -> None:
    import numpy as np

    from safetrajai.track_dataset.overlap import check_segment_overlap

    rng = np.random.default_rng(2)
    raw = rng.random((60, 8, 6))
    clips = {"C1_20250101000000_15s_1": raw[0:10], "C1_20250101000000_15s_2": rng.random((10, 8, 6))}
    paths = {name: Path(f"{name}.mp4") for name in clips}
    rawPath = Path("raw.mp4")
    descriptors = {paths[name]: value for name, value in clips.items()} | {rawPath: raw}
    [row] = check_segment_overlap(paths, {"20250101000000": rawPath}, lambda path: descriptors[path])
    assert row["status"] == "undetermined"
    assert row["unmatched"] == ["C1_20250101000000_15s_2"]
