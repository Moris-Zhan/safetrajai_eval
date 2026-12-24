import importlib.util
from pathlib import Path

import cv2
import numpy as np

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "export_human_override", PROJECT_ROOT / "document" / "detection" / "scripts" / "data" / "export_human_override.py")
override = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(override)


def test_base_stem_drops_the_review_frame_prefix() -> None:
    assert override.base_stem("C000043_20250514071352_f000028.jpg") == "C000043_20250514071352_000028"


def _base_export(root: Path) -> Path:
    base = root / "ft_base"
    for split, stems in (("train", ["a_000001", "a_000002"]), ("val", ["b_000001"])):
        (base / "images" / split).mkdir(parents=True)
        (base / "labels" / split).mkdir(parents=True)
        for stem in stems:
            cv2.imwrite(str(base / "images" / split / f"{stem}.jpg"), np.zeros((20, 40, 3), np.uint8))
            (base / "labels" / split / f"{stem}.txt").write_text("1 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    (base / "data.yaml").write_text("path: x\n", encoding="utf-8")
    return base


def test_export_replaces_listed_train_frames_and_links_the_rest(tmp_path: Path) -> None:
    base = _base_export(tmp_path)
    image = np.full((20, 40, 3), 200, np.uint8)
    boxes = [{"label": "car", "xyxy": [0, 0, 10, 10]},
             {"label": "ignore", "xyxy": [20, 0, 30, 10]}]
    out = tmp_path / "ft_new"
    counts = override.export_override(base, out, {"a_000002": (image, boxes)})

    assert counts == {"train": 2, "val": 1, "replaced": 1, "removed": 0}
    assert (out / "labels/train/a_000001.txt").read_text() == "1 0.5 0.5 0.1 0.1\n"
    assert (out / "labels/train/a_000002.txt").read_text().splitlines() == ["1 0.125000 0.250000 0.250000 0.500000"]
    painted = cv2.imread(str(out / "images/train/a_000002.jpg"))
    assert abs(int(painted[5, 25, 0]) - 114) <= 3 and abs(int(painted[5, 5, 0]) - 200) <= 3
    assert (out / "images/val/b_000001.jpg").samefile(base / "images/val/b_000001.jpg")
    assert f"path: {out}" in (out / "data.yaml").read_text()


def test_export_refuses_frames_missing_from_base_train(tmp_path: Path) -> None:
    base = _base_export(tmp_path)
    try:
        override.export_override(base, tmp_path / "ft_new", {"b_000001": (np.zeros((20, 40, 3), np.uint8), [])})
    except ValueError as error:
        assert "b_000001" in str(error)
    else:
        raise AssertionError("expected ValueError")
    assert not (tmp_path / "ft_new").exists()


def test_existing_output_is_refused_before_any_validation_error_can_trigger_cleanup(tmp_path: Path) -> None:
    base = _base_export(tmp_path)
    out = tmp_path / "ft_existing"
    out.mkdir()
    (out / "keep.txt").write_text("x", encoding="utf-8")
    try:
        override.export_override(base, out, {"b_000001": (np.zeros((20, 40, 3), np.uint8), [])})
    except SystemExit:
        pass
    else:
        raise AssertionError("expected SystemExit because the output exists")
    assert (out / "keep.txt").exists()


def test_export_removes_the_listed_train_frames(tmp_path: Path) -> None:
    base = _base_export(tmp_path)
    out = tmp_path / "ft_new"
    counts = override.export_override(base, out, {}, remove={"a_000001"})
    assert counts == {"train": 1, "val": 1, "replaced": 0, "removed": 1}
    assert not (out / "images/train/a_000001.jpg").exists() and not (out / "labels/train/a_000001.txt").exists()
    assert (out / "images/train/a_000002.jpg").exists()


def test_export_refuses_to_replace_a_removed_frame(tmp_path: Path) -> None:
    base = _base_export(tmp_path)
    try:
        override.export_override(base, tmp_path / "ft_new", {"a_000001": (np.zeros((20, 40, 3), np.uint8), [])},
                                 remove={"a_000001"})
    except ValueError as error:
        assert "a_000001" in str(error)
    else:
        raise AssertionError("expected ValueError")


def _hl(tmp_path: Path, roles: dict, frames: dict) -> Path:
    import json

    root = tmp_path / "hl"
    root.mkdir()
    (root / "labels.json").write_text(json.dumps({"frames": frames}), encoding="utf-8")
    (root / "split.json").write_text(json.dumps({"roles": roles}), encoding="utf-8")
    return root


def _human(seq: str, frame_idx: int, fps: float = 10.0) -> dict:
    tag = f"{seq.split(' ')[0]}_{seq.rsplit('_', 1)[-1]}"
    return {"round": "train_r2", "frame": frame_idx, "image": f"{tag}_f{frame_idx:06d}.jpg", "seq": seq,
            "frame_idx": frame_idx, "fps": fps, "boxes": [{"label": "car", "xyxy": [0, 0, 10, 10]}]}


SEQ = "C000011 road_20250512065725"


def test_refinement_removals_cover_validation_frames_and_thirty_seconds_around_them(tmp_path: Path) -> None:
    frames = {"v": _human(SEQ, 1000), "t": _human(SEQ, 100)}
    hl = _hl(tmp_path, {"v": "val", "t": "train"}, frames)
    stems = ["C000011_20250512065725_000100", "C000011_20250512065725_000701", "C000011_20250512065725_000700",
             "C000011_20250512065725_001000", "C000011_20250512065725_001299", "C000011_20250512065725_001300",
             "C000043_20250514071352_001000"]
    removed = override.refinement_removals(stems, hl)
    # 30 s at 10 fps = 300 frames: 701..1299 are closer than 300 to frame 1000; 700 and 1300 are exactly 300 away
    assert removed == {"C000011_20250512065725_000701", "C000011_20250512065725_001000",
                       "C000011_20250512065725_001299"}


def test_human_train_overrides_take_only_train_role_frames(tmp_path: Path) -> None:
    frames = {"v": _human(SEQ, 1000), "t": _human(SEQ, 100), "g": _human(SEQ, 800)}
    hl = _hl(tmp_path, {"v": "val", "t": "train", "g": "gap"}, frames)
    assert [frame["frame"] for frame in override.human_train_frames(hl)] == [100]


def test_refinement_removals_refuse_evaluation_cameras(tmp_path: Path) -> None:
    hl = _hl(tmp_path, {"v": "val"}, {"v": _human(SEQ, 1000)})
    for camera in ("C000025", "C000012", "C000056"):
        try:
            override.refinement_removals([f"{camera}_20250101000000_000010"], hl)
        except ValueError as error:
            assert camera in str(error)
        else:
            raise AssertionError("expected ValueError")


def test_refinement_removals_also_cover_mined_frames_with_the_m_prefix(tmp_path: Path) -> None:
    hl = _hl(tmp_path, {"v": "val"}, {"v": _human(SEQ, 1000)})
    stems = ["m_C000011_20250512065725_000900", "m_C000011_20250512065725_000100"]
    assert override.refinement_removals(stems, hl) == {"m_C000011_20250512065725_000900"}
    for camera in ("C000025", "C000012", "C000056"):
        try:
            override.refinement_removals([f"m_{camera}_20250101000000_000010"], hl)
        except ValueError as error:
            assert camera in str(error)
        else:
            raise AssertionError("expected ValueError")
