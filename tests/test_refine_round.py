import importlib.util
import json
import sys
from pathlib import Path
from typing import Mapping

import pytest

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "refine_round", PROJECT_ROOT / "document" / "detection" / "scripts" / "refine" / "refine_round.py")
refine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refine)

WHOLE = "C000054 民族一路 天祥二路_20250629082435"
SEQ_A = "C000011 中正路交流道南下入口_20250512065725"
SEQ_B = "C000043 民族一路 九如一路_20250514071352"


def _frame(seq: str, frame_idx: int, final: list | None = None, round_name: str = "train_r2") -> dict:
    final = [{"label": "car", "xyxy": [0.0, 0.0, 10.0, 10.0], "source": 1}] if final is None else final
    return {"key": f"{round_name}:f{seq[:7]}{frame_idx}", "round": round_name, "frame": frame_idx,
            "image": f"{seq[:7]}_{seq.rsplit('_', 1)[-1]}_f{frame_idx:06d}.jpg", "seq": seq, "frame_idx": frame_idx, "final": final}


def _frames() -> list[dict]:
    # SEQ_A: 20 frames at 10 fps, one every 5 s; SEQ_B: 10 frames, one per second; WHOLE: 6 frames
    return ([_frame(SEQ_A, 50 * i) for i in range(20)]
            + [_frame(SEQ_B, 10 * i) for i in range(10)]
            + [_frame(WHOLE, 7 * i) for i in range(6)])


FPS: Mapping[str, float] = {SEQ_A: 10.0, SEQ_B: 10.0, WHOLE: 10.0}


def test_split_puts_the_named_sequence_whole_into_validation() -> None:
    result = refine.split_frames(_frames(), FPS)
    roles = {result["roles"][f["key"]] for f in _frames() if f["seq"] == WHOLE}
    assert roles == {"val"}


def test_split_takes_the_last_fifth_and_gaps_thirty_seconds() -> None:
    result = refine.split_frames(_frames(), FPS)
    # 20 frames -> last 4 are validation (800..950); 30 s = 300 frames, so 550..750 (5 frames) are gap
    assert result["per_sequence"][SEQ_A] == {"train": 11, "val": 4, "gap": 5}
    roles = {f["frame_idx"]: result["roles"][f["key"]] for f in _frames() if f["seq"] == SEQ_A}
    assert roles[950] == roles[800] == "val"
    assert roles[750] == roles[550] == "gap"
    assert roles[500] == "train"


def test_split_keeps_training_frames_thirty_seconds_from_validation() -> None:
    result = refine.split_frames(_frames(), FPS)
    by_key = {f["key"]: f for f in _frames()}
    validation = [by_key[key] for key, role in result["roles"].items() if role == "val"]
    for key, role in result["roles"].items():
        if role == "train":
            frame = by_key[key]
            assert all(abs(v["frame_idx"] - frame["frame_idx"]) >= 30 * FPS[frame["seq"]]
                       for v in validation if v["seq"] == frame["seq"])


def test_create_writes_the_frozen_version(tmp_path: Path) -> None:
    out = tmp_path / "hl_v1"
    record = refine.create_human_labels(_frames(), FPS, out, {"tasks": [1, 2]})
    labels = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    split = json.loads((out / "split.json").read_text(encoding="utf-8"))
    saved = json.loads((out / "record.json").read_text(encoding="utf-8"))
    assert len(labels["frames"]) == 36 == len(split["roles"])
    first = labels["frames"][_frames()[0]["key"]]
    assert first["boxes"] == [{"label": "car", "xyxy": [0.0, 0.0, 10.0, 10.0]}]
    assert first["seq"] == SEQ_A and first["fps"] == 10.0
    assert saved["counts"]["val"] == record["counts"]["val"] == 4 + 2 + 6
    assert saved["per_sequence"][SEQ_A] == {"train": 11, "val": 4, "gap": 5}
    assert saved["created_at"].endswith("+00:00") and saved["sources"] == {"tasks": [1, 2]}


def test_create_keeps_ignore_boxes(tmp_path: Path) -> None:
    frames = [_frame(SEQ_A, 0, [{"label": "ignore", "xyxy": [1.0, 1.0, 5.0, 5.0], "source": None}])]
    refine.create_human_labels(frames, {SEQ_A: 10.0}, tmp_path / "hl", {})
    labels = json.loads((tmp_path / "hl" / "labels.json").read_text(encoding="utf-8"))
    assert labels["frames"][frames[0]["key"]]["boxes"][0]["label"] == "ignore"


def test_create_refuses_unfinished_frames(tmp_path: Path) -> None:
    frames = _frames()
    frames[3]["final"] = None
    with pytest.raises(ValueError, match=frames[3]["key"]):
        refine.create_human_labels(frames, FPS, tmp_path / "hl_v1", {})
    assert not (tmp_path / "hl_v1").exists()


def test_create_refuses_to_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "hl_v1"
    out.mkdir()
    (out / "labels.json").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="exists"):
        refine.create_human_labels(_frames(), FPS, out, {})
    assert (out / "labels.json").read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("camera", ["C000025", "C000012", "C000056"])
def test_create_refuses_evaluation_cameras(tmp_path: Path, camera: str) -> None:
    seq = f"{camera} some road_20250101000000"
    frames = _frames() + [_frame(seq, 0)]
    with pytest.raises(ValueError, match=camera):
        refine.create_human_labels(frames, {**FPS, seq: 10.0}, tmp_path / "hl_v1", {})
    assert not (tmp_path / "hl_v1").exists()


def _hl_version(tmp_path: Path) -> Path:
    frames = [_frame(SEQ_A, 0),
              _frame(SEQ_A, 10, [{"label": "scooter", "xyxy": [0.0, 0.0, 10.0, 10.0], "source": 1},
                                 {"label": "ignore", "xyxy": [20.0, 0.0, 40.0, 10.0], "source": None}]),
              _frame(WHOLE, 5)]
    out = tmp_path / "hl"
    refine.create_human_labels(frames, FPS, out, {})
    return out


def test_refine_val_holds_only_validation_frames_with_gray_ignore(tmp_path: Path) -> None:
    import cv2
    import numpy as np

    hl = _hl_version(tmp_path)
    seen: list[str] = []

    def read_image(frame: Mapping) -> np.ndarray:
        seen.append(frame["image"])
        return np.full((20, 40, 3), 200, np.uint8)

    out = tmp_path / "refine_val"
    counts = refine.build_refine_val(hl, out, read_image)
    roles = json.loads((hl / "split.json").read_text(encoding="utf-8"))["roles"]
    expected = sorted(key for key, role in roles.items() if role == "val")
    assert counts["frames"] == len(expected) == len(seen)
    stem = "C000011_20250512065725_000010"
    labels = (out / "labels" / "val" / f"{stem}.txt").read_text(encoding="utf-8").splitlines()
    assert labels == ["2 0.125000 0.250000 0.250000 0.500000"]
    assert not (out / "images" / "val" / "C000011_20250512065725_000000.jpg").exists()
    painted = cv2.imread(str(out / "images" / "val" / f"{stem}.jpg"))
    assert abs(int(painted[5, 30, 0]) - 114) <= 3 and abs(int(painted[15, 5, 0]) - 200) <= 3


def test_refine_val_writes_overall_and_per_sequence_yaml(tmp_path: Path) -> None:
    import numpy as np
    import yaml

    out = tmp_path / "refine_val"
    refine.build_refine_val(_hl_version(tmp_path), out, lambda frame: np.zeros((20, 40, 3), np.uint8))
    overall = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert overall["val"] == "images/val" and overall["names"][0] == "person" and overall["names"][5] == "truck"
    per = yaml.safe_load((out / "data_C000054_20250629082435.yaml").read_text(encoding="utf-8"))
    listing = Path(per["val"]).read_text(encoding="utf-8").splitlines()
    assert [Path(line).name for line in listing] == ["C000054_20250629082435_000005.jpg"]


def test_refine_val_refuses_existing_directory(tmp_path: Path) -> None:
    import numpy as np

    out = tmp_path / "refine_val"
    out.mkdir()
    with pytest.raises(ValueError, match="exists"):
        refine.build_refine_val(_hl_version(tmp_path), out, lambda frame: np.zeros((20, 40, 3), np.uint8))


CLASSES = ["person", "car", "scooter", "small_truck", "bus", "truck"]


def _scores(refine_val: float, fair_val: float, tune: float, per_class: float | None = None, tune_class: float | None = None) -> dict:
    """Gate-metric value per set (refine_val and tune are judged on mAP50, fair_val on mAP50-95); the other metric
    carries the same numbers unless a test overrides it."""
    def block(overall: float, classes: float) -> dict:
        return {"map50_95": overall, "per_class": {c: classes for c in CLASSES},
                "map50": overall, "per_class_map50": {c: classes for c in CLASSES}}

    return {"refine_val": block(refine_val, refine_val if per_class is None else per_class),
            "fair_val": block(fair_val, fair_val),
            "tune": block(tune, tune if tune_class is None else tune_class)}


REFERENCE = _scores(0.50, 0.509, 0.872)


def test_decide_accepts_when_all_three_conditions_hold() -> None:
    decision = refine.decide(_scores(0.52, 0.52, 0.85), REFERENCE)
    assert decision["accepted"] and decision["failed"] == []


def test_decide_rejects_a_collapse_on_the_evaluation_camera() -> None:
    decision = refine.decide(_scores(0.52, 0.52, 0.872 - 0.06), REFERENCE)
    assert not decision["accepted"] and decision["failed"] == ["tune_mean"]
    assert decision["checks"]["tune_mean"]["value"] == pytest.approx(-0.06)
    assert decision["checks"]["tune_mean"]["threshold"] == -0.05


def test_decide_uses_the_fixed_noise_floor() -> None:
    assert refine.NOISE_FLOOR == 0.005 and refine.REFINE_MARGIN == pytest.approx(0.010)
    below = refine.decide(_scores(0.509, 0.52, 0.87), REFERENCE)
    assert not below["accepted"] and below["failed"] == ["refine_val_mean"]
    exactly = refine.decide(_scores(0.510, 0.52, 0.87), REFERENCE)
    assert exactly["accepted"]


def test_decide_fails_when_one_class_drops_on_the_refinement_frames() -> None:
    candidate = _scores(0.53, 0.52, 0.87)
    candidate["refine_val"]["per_class_map50"]["bus"] = 0.499
    decision = refine.decide(candidate, REFERENCE)
    assert decision["failed"] == ["refine_val_classes"]
    assert decision["checks"]["refine_val_classes"]["classes"] == {"bus": pytest.approx(-0.001)}


def test_decide_fails_when_one_class_collapses_on_the_evaluation_camera() -> None:
    candidate = _scores(0.53, 0.52, 0.87)
    candidate["tune"]["per_class_map50"]["person"] = 0.872 - 0.081
    decision = refine.decide(candidate, REFERENCE)
    assert decision["failed"] == ["tune_classes"]
    assert refine.decide(_scores(0.53, 0.52, 0.87, tune_class=0.872 - 0.079), REFERENCE)["accepted"]


def test_decide_fails_when_fair_val_drops() -> None:
    decision = refine.decide(_scores(0.53, 0.508, 0.87), REFERENCE)
    assert decision["failed"] == ["fair_val_total"]


def test_decide_skips_classes_without_ground_truth() -> None:
    candidate = _scores(0.53, 0.52, 0.87)
    candidate["refine_val"]["per_class_map50"]["truck"] = None
    assert refine.decide(candidate, REFERENCE)["accepted"]


def test_decide_from_round_two_needs_to_beat_the_previous_best() -> None:
    previous = _scores(0.52, 0.52, 0.87)
    worse = refine.decide(_scores(0.525, 0.53, 0.87), REFERENCE, previous)
    assert worse["failed"] == ["previous_round"]
    assert refine.decide(_scores(0.531, 0.53, 0.87), REFERENCE, previous)["accepted"]


def test_decide_judges_refine_val_and_tune_on_map50() -> None:
    candidate = _scores(0.53, 0.52, 0.87)
    for name in ("refine_val", "tune"):
        candidate[name]["map50_95"] = 0.10
        candidate[name]["per_class"] = {c: 0.10 for c in CLASSES}
    assert refine.decide(candidate, REFERENCE)["accepted"]
    worse = _scores(0.53, 0.52, 0.87)
    worse["refine_val"]["map50"] = 0.50
    assert refine.decide(worse, REFERENCE)["failed"] == ["refine_val_mean"]


def test_decide_judges_fair_val_on_map50_95() -> None:
    candidate = _scores(0.53, 0.52, 0.87)
    candidate["fair_val"]["map50"] = 0.10
    assert refine.decide(candidate, REFERENCE)["accepted"]
    candidate["fair_val"]["map50_95"] = 0.508
    assert refine.decide(candidate, REFERENCE)["failed"] == ["fair_val_total"]


def test_scores_from_eval_carries_both_metrics() -> None:
    scores = refine.scores_from_eval(_entry(0.52))
    assert scores["refine_val"]["map50_95"] == pytest.approx(0.52) and scores["refine_val"]["map50"] == pytest.approx(0.57)
    assert scores["tune"]["per_class_map50"]["bus"] == pytest.approx(0.92)


def test_trial_limit_is_eight_per_round() -> None:
    state = refine.new_state()
    for _ in range(8):
        state = refine.begin_trial(state)
    assert state["attempts"] == 8
    with pytest.raises(ValueError, match="8"):
        refine.begin_trial(state)


def test_a_new_round_resets_the_attempt_count() -> None:
    state = refine.new_state()
    for _ in range(3):
        state = refine.begin_trial(state)
    state = refine.accept_trial(state, "r1_t3", "runs/x/best.pt", {"refine_val": 0.52})
    assert state["round"] == 2 and state["attempts"] == 0
    assert state["accepted"][-1]["trial"] == "r1_t3" and state["accepted"][-1]["round"] == 1


def test_holdout_is_limited_to_three_uses() -> None:
    state = {**refine.new_state(), "seed1_passed": ["m"]}
    for _ in range(3):
        state = refine.begin_holdout(state, "m")
    assert state["holdout_used"] == 3
    with pytest.raises(ValueError, match="3"):
        refine.begin_holdout(state, "m")


def test_holdout_needs_a_passing_second_seed() -> None:
    with pytest.raises(ValueError, match="seed 1"):
        refine.begin_holdout(refine.new_state(), "m")


def test_state_and_trials_round_trip(tmp_path: Path) -> None:
    state = refine.begin_trial(refine.new_state())
    refine.save_state(tmp_path / "state.json", state)
    assert refine.load_state(tmp_path / "state.json") == state
    refine.append_trial(tmp_path / "r1" / "trials.jsonl", {"trial": "r1_t1", "accepted": False})
    refine.append_trial(tmp_path / "r1" / "trials.jsonl", {"trial": "r1_t2", "accepted": True})
    assert [t["trial"] for t in refine.read_trials(tmp_path / "r1" / "trials.jsonl")] == ["r1_t1", "r1_t2"]


def test_scores_from_eval_picks_the_overall_subset() -> None:
    summary = {"map50_95": 0.5, "map50": 0.6, "per_class_ap50_95": {"car": 0.4}, "per_class_ap50": {"car": 0.5}}
    entry = {"sizes": {"640": {name: {"all": summary, "extra": {**summary, "map50_95": 0.1}}
                                for name in ("tune", "refine_val", "fair_val")}}}
    scores = refine.scores_from_eval(entry)
    assert set(scores) == {"tune", "refine_val", "fair_val"}
    assert scores["tune"] == {"map50_95": 0.5, "per_class": {"car": 0.4}, "map50": 0.6, "per_class_map50": {"car": 0.5}}


def _export(tmp_path: Path, human: int = 3, auto: int = 20) -> Path:
    root = tmp_path / "ft_x"
    (root / "images" / "train").mkdir(parents=True)
    (root / "images" / "val").mkdir(parents=True)
    stems = [f"h{i}" for i in range(human)] + [f"a{i:02d}" for i in range(auto)]
    for stem in stems:
        (root / "images" / "train" / f"{stem}.jpg").write_bytes(b"")
    (root / "images" / "val" / "v0.jpg").write_bytes(b"")
    (root / "export_record.json").write_text(json.dumps({"replaced_stems": [f"h{i}" for i in range(human)]}), encoding="utf-8")
    (root / "data.yaml").write_text("path: x\ntrain: images/train\nval: images/val\nnames:\n  0: person\n", encoding="utf-8")
    return root


def _names(lines: list[str]) -> list[str]:
    return [Path(line).stem for line in lines]


def test_train_list_repeats_human_frames_and_keeps_every_auto_frame(tmp_path: Path) -> None:
    lines = refine.build_train_list(_export(tmp_path), human_repeat=3, auto_ratio=1.0, seed=0)
    names = _names(lines)
    assert all(names.count(f"h{i}") == 3 for i in range(3))
    assert all(names.count(f"a{i:02d}") == 1 for i in range(20))
    assert all(Path(line).is_absolute() for line in lines)


def test_train_list_samples_auto_frames_by_ratio_and_reproduces(tmp_path: Path) -> None:
    export = _export(tmp_path)
    first = refine.build_train_list(export, human_repeat=1, auto_ratio=0.5, seed=7)
    again = refine.build_train_list(export, human_repeat=1, auto_ratio=0.5, seed=7)
    other = refine.build_train_list(export, human_repeat=1, auto_ratio=0.5, seed=8)
    assert first == again and first != other
    auto = [name for name in _names(first) if name.startswith("a")]
    assert len(auto) == 10 and len(set(auto)) == 10
    assert sorted(name for name in _names(first) if name.startswith("h")) == ["h0", "h1", "h2"]


def test_train_list_without_auto_labels_is_human_only(tmp_path: Path) -> None:
    names = _names(refine.build_train_list(_export(tmp_path), human_repeat=2, auto_ratio=0.0, seed=0))
    assert sorted(names) == ["h0", "h0", "h1", "h1", "h2", "h2"]


def test_train_list_rejects_bad_strategy(tmp_path: Path) -> None:
    export = _export(tmp_path)
    for kwargs in ({"human_repeat": 0}, {"auto_ratio": 1.5}, {"auto_ratio": -0.1}):
        with pytest.raises(ValueError):
            refine.build_train_list(export, **{"human_repeat": 1, "auto_ratio": 1.0, "seed": 0, **kwargs})


def test_list_data_yaml_points_train_at_the_list_and_val_at_the_export(tmp_path: Path) -> None:
    import yaml

    spec = importlib.util.spec_from_file_location(
        "train_finetune", PROJECT_ROOT / "document" / "detection" / "scripts" / "train" / "train_finetune.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    export = _export(tmp_path)
    listing = tmp_path / "train.txt"
    listing.write_text("a\n", encoding="utf-8")
    data = yaml.safe_load(train.write_list_data_yaml(export, listing).read_text(encoding="utf-8"))
    assert data["train"] == str(listing) and data["val"] == str(export / "images" / "val")
    assert data["names"] == {0: "person"}


def _run_dir(tmp_path: Path, epochs_done: int, record: bool = True, last: bool = True) -> Path:
    run = tmp_path / "run"
    (run / "weights").mkdir(parents=True)
    rows = "".join(f"{i},0.1\n" for i in range(1, epochs_done + 1))
    (run / "results.csv").write_text("epoch,loss\n" + rows, encoding="utf-8")
    if last:
        (run / "weights" / "last.pt").write_bytes(b"w")
    if record:
        (run / "train_record.json").write_text("{}", encoding="utf-8")
    return run


def test_completed_needs_every_epoch_and_the_train_record(tmp_path: Path) -> None:
    assert refine.training_completed(_run_dir(tmp_path, 5), 5)
    shutil_dir = tmp_path / "short"
    shutil_dir.mkdir()
    assert not refine.training_completed(_run_dir(shutil_dir, 4), 5)
    other = tmp_path / "norecord"
    other.mkdir()
    assert not refine.training_completed(_run_dir(other, 5, record=False), 5)
    assert not refine.training_completed(tmp_path / "missing", 5)


def test_train_loop_resumes_from_the_last_checkpoint_until_done(tmp_path: Path) -> None:
    run = _run_dir(tmp_path, 2, record=False)
    calls: list[bool] = []

    def run_train(resume: bool) -> int:
        calls.append(resume)
        if len(calls) == 1:
            return -11  # segfault
        (run / "results.csv").write_text("epoch,loss\n" + "".join(f"{i},0\n" for i in range(1, 6)), encoding="utf-8")
        (run / "train_record.json").write_text("{}", encoding="utf-8")
        return 0

    result = refine.train_until_done(run_train, run, 5, discard=lambda path: None)
    assert calls == [True, True] and result["launches"] == 2 and result["restarts_from_scratch"] == 0


def test_train_loop_restarts_from_scratch_without_a_checkpoint(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    discarded: list[Path] = []
    calls: list[bool] = []

    def run_train(resume: bool) -> int:
        calls.append(resume)
        if len(calls) == 1:
            return -11
        _run_dir(tmp_path, 3)
        return 0

    result = refine.train_until_done(run_train, run, 3, discard=discarded.append)
    assert calls == [False, False] and discarded == [run] and result["restarts_from_scratch"] == 1


def test_train_loop_recovers_a_run_that_crashed_after_the_last_epoch(tmp_path: Path) -> None:
    run = _run_dir(tmp_path, 5, record=False)  # every epoch done, the process died before writing its record
    calls: list[bool] = []

    def run_train(resume: bool) -> int:
        calls.append(resume)
        return -11

    result = refine.train_until_done(run_train, run, 5, discard=lambda path: None)
    assert calls == [] and result["launches"] == 0 and result["recovered"] is True
    assert json.loads((run / "train_record.json").read_text(encoding="utf-8"))["recovered_after_crash"] is True
    assert refine.training_completed(run, 5)


def test_train_loop_recovers_after_a_crash_in_the_final_epoch(tmp_path: Path) -> None:
    run = _run_dir(tmp_path, 2, record=False)
    calls: list[bool] = []

    def run_train(resume: bool) -> int:
        calls.append(resume)
        (run / "results.csv").write_text("epoch,loss\n" + "".join(f"{i},0\n" for i in range(1, 6)), encoding="utf-8")
        return -11  # segfault after the last epoch, before the record

    result = refine.train_until_done(run_train, run, 5, discard=lambda path: None)
    assert calls == [True] and result["launches"] == 1 and result["recovered"] is True


def test_train_loop_gives_up_after_too_many_launches(tmp_path: Path) -> None:
    run = _run_dir(tmp_path, 1, record=False)
    with pytest.raises(RuntimeError, match="not complete"):
        refine.train_until_done(lambda resume: -11, run, 5, discard=lambda path: None, max_launches=3)


def test_wait_for_gpu_only_waits(tmp_path: Path) -> None:
    readings = iter([20000, 9000, 500])
    slept: list[float] = []
    waited = refine.wait_for_gpu(lambda: next(readings), sleep=slept.append, poll_seconds=60, free_mib=2000)
    assert slept == [60, 60] and waited == 120


def _entry(refine_val: float, tune: float = 0.87, fair_val: float = 0.52, imgsz: str = "640") -> dict:
    def block(value: float) -> dict:
        return {"all": {"map50_95": value, "map50": value + 0.05, "per_class_ap50_95": {c: value for c in CLASSES},
                        "per_class_ap50": {c: value + 0.05 for c in CLASSES}}}

    return {"weights": "w.pt", "sizes": {imgsz: {"refine_val": block(refine_val), "fair_val": block(fair_val),
                                                  "tune": block(tune)}}}


def _ready_state() -> dict:
    return {**refine.new_state(), "attempts": 1, "reference": {"scores": REFERENCE}}


def test_decide_trial_accepts_and_starts_the_next_round() -> None:
    state, record = refine.decide_trial(_ready_state(), "r1_t1", {"imgsz": 640}, _entry(0.52))
    assert record["accepted"] and record["status"] == "done" and record["failed"] == []
    assert state["round"] == 2 and state["attempts"] == 0 and state["accepted"][0]["trial"] == "r1_t1"


def test_decide_trial_keeps_the_state_when_rejected() -> None:
    before = _ready_state()
    state, record = refine.decide_trial(before, "r1_t1", {"imgsz": 640}, _entry(0.455))
    assert not record["accepted"] and record["failed"] == ["refine_val_mean"]
    assert state == before and record["eval"]["640"]["refine_val"]["map50"] == pytest.approx(0.505)


def test_decide_trial_judges_a_960_model_at_960() -> None:
    entry = _entry(0.40, imgsz="640")
    entry["sizes"].update(_entry(0.53, imgsz="960")["sizes"])
    _, record = refine.decide_trial(_ready_state(), "r1_t2", {"imgsz": 960}, entry)
    assert record["accepted"] and record["decided_at_imgsz"] == 960 and set(record["eval"]) == {"640", "960"}


def _flatten(value, prefix: str = "") -> dict:
    if isinstance(value, dict):
        return {key: leaf for name, item in value.items() for key, leaf in _flatten(item, f"{prefix}{name}.").items()}
    return {prefix.rstrip("."): value}


def test_track_configs_differ_from_the_scenarios_only_in_three_fields(tmp_path: Path) -> None:
    import yaml

    files = refine.write_track_configs("models/detection/yolo11x_base.pt", "ref", "tune", out_root=tmp_path)
    assert list(files) == ["bytetrack", "botsort_noreid", "botsort_reid"]
    for scenario, path in files.items():
        base = yaml.safe_load((PROJECT_ROOT / "config" / "tracking" / f"{scenario}.yaml").read_text(encoding="utf-8"))
        new = yaml.safe_load(path.read_text(encoding="utf-8"))
        a, b = _flatten(base), _flatten(new)
        assert {key for key in a.keys() | b.keys() if a.get(key) != b.get(key)} == {
            "models.det_model_path", "paths.SPLIT", "paths.OUTPUT_ROOT"}
        assert b["models.det_model_path"] == "models/detection/yolo11x_base.pt"
        assert b["paths.SPLIT"] == "tune"
        assert b["paths.OUTPUT_ROOT"] == str(tmp_path / "ref" / scenario / "tune")


def test_track_outputs_stay_under_the_refine_track_folder() -> None:
    assert refine.TRACK_ROOT == PROJECT_ROOT / "runs" / "detection" / "finetune" / "refine" / "track"


def test_track_configs_reject_unknown_subsets(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="subset"):
        refine.write_track_configs("w.pt", "ref", "all", out_root=tmp_path)


SUMMARY_HEADER = "HOTA DetA AssA IDSW CLR_TP IDTP IDFP GT_Dets"


def _write_summary(track_dir: Path, seq: str, cls: str, values: dict) -> None:
    folder = track_dir / seq / "trackers" / "mot_challenge" / "CCTV-val" / f"YOLO11x__{cls}"
    folder.mkdir(parents=True)
    row = {"HOTA": 0.5, "DetA": 0.5, "AssA": 0.5, "IDSW": 0, "CLR_TP": 10, "IDTP": 8, "IDFP": 2, "GT_Dets": 10, **values}
    (folder / f"{cls}_summary.txt").write_text(
        SUMMARY_HEADER + "\n" + " ".join(str(row[name]) for name in SUMMARY_HEADER.split()) + "\n", encoding="utf-8")


def test_collect_track_metrics_weights_by_ground_truth_and_sums_id_switches(tmp_path: Path) -> None:
    empty = {"GT_Dets": 0, "HOTA": 0.0, "DetA": 0.0, "AssA": 0.0}
    cars = {"s1": {"HOTA": 80.0, "DetA": 80.0, "AssA": 80.0, "GT_Dets": 100, "IDSW": 2},
            "s2": {"HOTA": 40.0, "DetA": 40.0, "AssA": 40.0, "GT_Dets": 300, "IDSW": 5}}
    for seq in ("s1", "s2"):
        for cls in CLASSES:
            _write_summary(tmp_path, seq, cls, cars[seq] if cls == "car" else empty)
    result = refine.collect_track_metrics(tmp_path, "CCTV-val", "YOLO11x")
    assert result["per_class"]["car"]["IDSW"] == 7
    assert result["per_class"]["car"]["HOTA"] == pytest.approx((0.8 * 100 + 0.4 * 300) / 400)
    assert result["overall"]["HOTA"] == pytest.approx(0.5)
    assert result["overall"]["IDSW"] == 7 and set(result["overall"]) >= {"HOTA", "DetA", "AssA", "IDSW"}


def test_holdout_passes_within_two_points_of_the_reference() -> None:
    assert refine.decide_holdout(0.80 - 0.01, 0.80)["passed"]
    assert refine.decide_holdout(0.80 - 0.02, 0.80)["passed"]
    assert not refine.decide_holdout(0.80 - 0.03, 0.80)["passed"]


def test_check_plan_counts_frames_per_sequence_and_video_frames(tmp_path: Path) -> None:
    export = _export(tmp_path, human=2, auto=0)
    for stem in ("C000011_20250512065725_000010", "C000011_20250512065725_000020", "m_C000011_20250512065725_000030",
                 "C000048_20250512070138_000040"):
        (export / "images" / "train" / f"{stem}.jpg").write_bytes(b"")
    plan = refine.check_plan(export)
    assert plan["sequences"] == {"C000011_20250512065725": 3, "C000048_20250512070138": 1}
    assert plan["frames"] == 4 and plan["video_frames"] == 4 * 5 and plan["inferences"] == 4 * 8


def test_check_preview_does_not_run_anything(tmp_path: Path, monkeypatch, capsys) -> None:
    export = _export(tmp_path, human=1, auto=0)
    (export / "images" / "train" / "C000011_20250512065725_000010.jpg").write_bytes(b"")
    monkeypatch.setattr(refine, "EXPORTS", tmp_path)
    monkeypatch.setattr(refine.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    monkeypatch.setattr(sys, "argv", ["refine_round.py", "check", "--export", "ft_x"])
    refine.main()
    assert "preview only" in capsys.readouterr().out


def test_auto_frames_of_a_sequence_include_its_mined_frames(tmp_path: Path) -> None:
    consistency = refine._load("consistency_check", refine.DETECTION_SCRIPTS / "refine" / "consistency_check.py")
    export = _export(tmp_path, human=1, auto=0)
    for stem in ("C000011_20250512065725_000010", "m_C000011_20250512065725_000030", "C000048_20250512070138_000040"):
        (export / "images" / "train" / f"{stem}.jpg").write_bytes(b"")
    assert consistency.auto_frames(export, "C000011_20250512065725") == [
        "C000011_20250512065725_000010", "m_C000011_20250512065725_000030"]


def test_non_train_stems_lists_validation_and_gap_frames_only(tmp_path):
    labels = {"frames": {"a": {"image": "C000011_20250512065725_f000050.jpg"},
                         "b": {"image": "C000011_20250512065725_f000100.jpg"},
                         "c": {"image": "C000011_20250512065725_f000150.jpg"}}}
    (tmp_path / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    (tmp_path / "split.json").write_text(json.dumps({"roles": {"a": "train", "b": "val", "c": "gap"}}), encoding="utf-8")
    assert refine.non_train_stems(tmp_path) == {"C000011_20250512065725_000100", "C000011_20250512065725_000150"}


def test_label_model_is_the_last_accepted_model_else_the_reference() -> None:
    state = {**refine.new_state(), "reference": {"weights": "models/detection/yolo11x_base.pt"}}
    assert refine.label_model(state) == ("models/detection/yolo11x_base.pt", "reference")
    accepted = {**state, "accepted": [{"trial": "r1_t4", "weights": "a.pt"}, {"trial": "r2_t3", "weights": "b.pt"}]}
    assert refine.label_model(accepted) == ("b.pt", "accepted r2_t3")


def test_check_dir_is_named_after_the_label_weights(tmp_path: Path) -> None:
    first = refine.check_dir_for("ft_e2", Path("models/detection/yolo11x_base.pt"))
    second = refine.check_dir_for("ft_e2", Path("runs/x/r1_t4/weights/last.pt"))
    assert first != second and first.name == "ft_e2__yolo11x_base" and second.name == "ft_e2__r1_t4"


def test_treatment_report_counts_every_box_by_class_and_treatment(tmp_path: Path) -> None:
    def box(x: float, status: str, cls: int = 1) -> dict:
        return {"xyxy": [x, 0.0, x + 10.0, 10.0], "cls": cls, "conf": 0.5, "status": status, "reasons": []}

    records = [{"stem": "a", "boxes": [box(0.0, "stable"), box(20.0, "suspect"), box(40.0, "low", 2)]},
               {"stem": "b", "boxes": [box(0.0, "suspect")]}]
    check = tmp_path / "check"
    check.mkdir()
    (check / "seq.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    verdicts = refine._load("agent_verdicts", refine.DETECTION_SCRIPTS / "refine" / "agent_verdicts.py")
    cache = tmp_path / "cache.jsonl"
    cache.write_text(json.dumps({"key": verdicts.box_key("w", "b", [0.0, 0.0, 10.0, 10.0]), "verdict": "scooter"}) + "\n",
                     encoding="utf-8")
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"change": {"adopted": True}}), encoding="utf-8")
    report = refine.treatment_report(check, "w", cache, calibration, budget_boxes=1)
    assert report["frames"] == 2 and report["adopted_kinds"] == ["change"]
    assert report["per_class"]["car"] == {"stable": 1, "over_budget": 1, "adopted": 1}
    assert report["per_class"]["scooter"] == {"low": 1}


def _two_round_state() -> dict:
    first = {"round": 1, "trial": "r1_t1", "weights": "w1", "scores": _eval_scores(0.52)}
    second = {"round": 2, "trial": "r2_t1", "weights": "w2", "scores": _eval_scores(0.54)}
    return {**refine.new_state(), "round": 3, "reference": {"scores": REFERENCE}, "accepted": [first, second]}


def _eval_scores(refine_val: float) -> dict:
    return refine.scores_from_eval(_entry(refine_val), "640")


def test_seed1_pass_is_recorded_without_advancing_the_round() -> None:
    before = _two_round_state()
    state, record = refine.decide_seed1(before, "r2_t1", {"imgsz": 640}, _entry(0.55))
    assert record["accepted"] and record["seed"] == 1 and record["trial"] == "r2_t1_s1"
    assert state["seed1_passed"] == ["r2_t1"]
    assert state["round"] == before["round"] and state["attempts"] == before["attempts"]
    assert state["accepted"] == before["accepted"]


def test_seed1_is_judged_against_the_round_before_the_model() -> None:
    # r2_t1 must beat r1_t1 (0.52) by 0.010, not itself (0.54)
    state, record = refine.decide_seed1(_two_round_state(), "r2_t1", {"imgsz": 640}, _entry(0.525))
    assert not record["accepted"] and record["failed"]
    assert state["seed1_passed"] == []


def test_seed1_rejects_a_model_that_was_never_accepted() -> None:
    with pytest.raises(ValueError, match="accepted"):
        refine.decide_seed1(_two_round_state(), "r9_t9", {"imgsz": 640}, _entry(0.6))


def test_formal_acceptance_judges_only_bytetrack_overall_hota() -> None:
    def summary(bytetrack: float, botsort: float) -> dict:
        return {"holdout": {"bytetrack": {"overall": {"HOTA": bytetrack}}, "botsort_noreid": {"overall": {"HOTA": botsort}}}}
    result = refine.judge_holdout(summary(0.78, 0.10), summary(0.80, 0.90))
    assert result["passed"] and result["gap"] == pytest.approx(-0.02)
    assert not refine.judge_holdout(summary(0.77, 0.99), summary(0.80, 0.50))["passed"]


def test_the_scripts_launched_as_subprocesses_exist() -> None:
    for relative in ("train/train_finetune.py", "train/eval_finetune.py", "refine/consistency_check.py"):
        assert (refine.DETECTION_SCRIPTS / relative).is_file(), relative
