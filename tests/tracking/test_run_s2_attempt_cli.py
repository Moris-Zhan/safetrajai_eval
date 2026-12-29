"""run_s2_attempt CLI: one S2 attempt (grid search of one class, full evaluation, accept decision, trial record) and finalize."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from safetrajai.paths import PROJECT_ROOT

SCRIPT = PROJECT_ROOT / "document" / "tracking" / "scripts" / "matrix" / "run_s2_attempt.py"
COMBO = "det_a__botsort_dinov2"
RUN_ID = "run_x"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_s2_attempt_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scores(hota: float, idsw: int, **per_class: float) -> dict:
    return {"sequences": ["s1"], "overall": {"HOTA": hota, "IDSW": idsw}, "per_class": {name: {"HOTA": value} for name, value in per_class.items()}}


REFERENCE = scores(80.0, 10, car=82.0, bus=70.0, truck=75.0)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    run_dir = tmp_path / "out" / RUN_ID
    (run_dir / "configs").mkdir(parents=True)
    config = {
        "paths": {"OUTPUT_ROOT": "./out/original"},
        "tracking_params": {"imgsz": 640, "iou": 0.5, "frame_rate": 5},
        "class_tracking": {"class_tracking_params": {
            "car": {"match_thresh": 0.8, "track_buffer": 45}, "bus": {"match_thresh": 0.7}, "truck": {"match_thresh": 0.7},
        }},
    }
    (run_dir / "configs" / f"{COMBO}.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run_dir / "results.jsonl").write_text(json.dumps({"combo_id": COMBO, "status": "done", "scores": REFERENCE}) + "\n", encoding="utf-8")
    return tmp_path


def base_args(root: Path, *extra: str) -> list[str]:
    return ["--run-id", RUN_ID, "--combo", COMBO, "--output-root", str(root / "out"), "--accepted-dir", str(root / "accepted"), *extra]


class Fakes:
    """Stand-ins for the grid search subprocess, the full evaluation and the score reader."""

    def __init__(self, candidate: dict, grid_rows: list[tuple[float, dict]] | None = None) -> None:
        self.candidate = candidate
        self.grid_rows = [(0.9, {"match_thresh": 0.85}), (0.7, {"match_thresh": 0.6})] if grid_rows is None else grid_rows
        self.grid_calls: list[list[str]] = []
        self.evaluated: list[Path] = []

    def run_grid(self, command: list[str], log_path: Path) -> None:
        self.grid_calls.append(command)
        target = Path(command[command.index("--result-csv") + 1])
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["combo_id", "score", "elapsed_sec", "params"])
            writer.writeheader()
            for index, (score, params) in enumerate(self.grid_rows):
                writer.writerow({"combo_id": f"c{index}", "score": f"{score:.6f}", "elapsed_sec": "1.0", "params": json.dumps(params)})

    def run_combo(self, config_path: Path, log_path: Path) -> None:
        self.evaluated.append(config_path)

    def read_scores(self, config_path: Path) -> dict:
        return self.candidate


def attempt(root: Path, fakes: Fakes, *extra: str) -> None:
    load_script().main(base_args(root, "--approved", *extra), run_grid=fakes.run_grid, run_combo=fakes.run_combo, read_scores=fakes.read_scores)


def trials(root: Path) -> list[dict]:
    path = root / "out" / RUN_ID / "s2_trials.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


def test_without_the_approved_flag_nothing_runs(root: Path) -> None:
    fakes = Fakes(scores(81.0, 9, car=82.0, bus=70.0, truck=75.0))

    with pytest.raises(SystemExit, match="approv"):
        load_script().main(base_args(root), run_grid=fakes.run_grid, run_combo=fakes.run_combo, read_scores=fakes.read_scores)

    assert fakes.grid_calls == [] and trials(root) == []


def test_dry_run_prints_the_chosen_class_and_runs_nothing(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fakes = Fakes(REFERENCE)

    load_script().main(base_args(root, "--dry-run"), run_grid=fakes.run_grid, run_combo=fakes.run_combo, read_scores=fakes.read_scores)

    assert "bus" in capsys.readouterr().out
    assert fakes.grid_calls == [] and trials(root) == []


def test_a_bytetrack_or_plain_botsort_combo_is_not_supported(root: Path) -> None:
    fakes = Fakes(REFERENCE)

    with pytest.raises(SystemExit, match="not supported"):
        load_script().main(
            ["--run-id", RUN_ID, "--combo", "det_a__bytetrack", "--output-root", str(root / "out"), "--approved"],
            run_grid=fakes.run_grid, run_combo=fakes.run_combo, read_scores=fakes.read_scores,
        )


def test_the_class_with_the_lowest_hota_is_tried_first_and_the_next_one_after_it(root: Path) -> None:
    fakes = Fakes(scores(79.0, 12, car=82.0, bus=70.0, truck=75.0))

    attempt(root, fakes)
    attempt(root, fakes)

    assert [trial["target_class"] for trial in trials(root)] == ["bus", "truck"]


def test_the_grid_search_gets_the_evaluation_settings_of_the_combo_config(root: Path) -> None:
    fakes = Fakes(REFERENCE)

    attempt(root, fakes)

    command = fakes.grid_calls[0]
    for flag, value in (("--imgsz", "640"), ("--iou", "0.5"), ("--frame_rate", "5"), ("--target-class", "bus"), ("--tracker", "botsort")):
        assert command[command.index(flag) + 1] == value
    assert "match_thresh,second_match_thresh,unconfirmed_match_thresh" in command


def test_an_accepted_attempt_writes_the_best_params_into_a_new_candidate_config(root: Path) -> None:
    fakes = Fakes(scores(80.7, 9, car=82.0, bus=71.0, truck=75.0))

    attempt(root, fakes)

    trial = trials(root)[0]
    assert trial["accepted"] is True and trial["failed_conditions"] == []
    assert trial["params"] == {"match_thresh": 0.85}
    candidate = yaml.safe_load(fakes.evaluated[0].read_text(encoding="utf-8"))
    assert candidate["class_tracking"]["class_tracking_params"]["bus"]["match_thresh"] == 0.85
    assert candidate["class_tracking"]["class_tracking_params"]["car"] == {"match_thresh": 0.8, "track_buffer": 45}
    assert candidate["paths"]["OUTPUT_ROOT"] != "./out/original"
    best = yaml.safe_load((root / "out" / RUN_ID / "s2" / COMBO / "best_config.yaml").read_text(encoding="utf-8"))
    assert best["class_tracking"]["class_tracking_params"]["bus"]["match_thresh"] == 0.85
    assert best["paths"]["OUTPUT_ROOT"] == "./out/original"


def test_a_rejected_attempt_is_recorded_with_the_failed_conditions_and_keeps_no_best_config(root: Path) -> None:
    fakes = Fakes(scores(80.2, 12, car=82.0, bus=70.0, truck=75.0))

    attempt(root, fakes)

    trial = trials(root)[0]
    assert trial["accepted"] is False
    assert trial["failed_conditions"] == ["combined_gain", "idsw"]
    assert not (root / "out" / RUN_ID / "s2" / COMBO / "best_config.yaml").exists()


def test_the_next_attempt_starts_from_the_best_config_and_is_judged_against_the_original(root: Path) -> None:
    fakes = Fakes(scores(80.7, 9, car=82.0, bus=71.0, truck=75.0))
    attempt(root, fakes)

    fakes.candidate = scores(80.8, 9, car=82.0, bus=71.0, truck=75.5)
    attempt(root, fakes)

    second_start = Path(fakes.grid_calls[1][fakes.grid_calls[1].index("--config") + 1])
    assert yaml.safe_load(second_start.read_text(encoding="utf-8"))["class_tracking"]["class_tracking_params"]["bus"]["match_thresh"] == 0.85
    assert trials(root)[1]["combined_gain"] == pytest.approx(0.8)


def test_a_grid_search_without_a_usable_score_is_recorded_as_a_failed_attempt(root: Path) -> None:
    fakes = Fakes(REFERENCE, grid_rows=[])

    attempt(root, fakes)

    trial = trials(root)[0]
    assert trial["accepted"] is False and trial["failed_conditions"] == ["grid_search_failed"]
    assert fakes.evaluated == []


def test_a_combo_that_used_all_its_attempts_is_refused_before_any_grid_search(root: Path) -> None:
    fakes = Fakes(REFERENCE)
    state = {COMBO: {"attempts": 8}}
    (root / "out" / RUN_ID / "s2_state.json").write_text(json.dumps(state), encoding="utf-8")

    with pytest.raises(SystemExit, match="8"):
        attempt(root, fakes)

    assert fakes.grid_calls == []


def test_a_combo_without_a_recorded_result_is_refused(root: Path) -> None:
    (root / "out" / RUN_ID / "results.jsonl").write_text("", encoding="utf-8")
    fakes = Fakes(REFERENCE)

    with pytest.raises(SystemExit, match="result"):
        attempt(root, fakes)


def test_finalize_writes_the_best_config_as_a_new_accepted_file_and_never_overwrites_it(root: Path) -> None:
    fakes = Fakes(scores(80.7, 9, car=82.0, bus=71.0, truck=75.0))
    attempt(root, fakes)

    load_script().main(base_args(root, "--finalize"))

    accepted = root / "accepted" / f"{COMBO}.yaml"
    assert yaml.safe_load(accepted.read_text(encoding="utf-8"))["class_tracking"]["class_tracking_params"]["bus"]["match_thresh"] == 0.85
    with pytest.raises(SystemExit, match="exists"):
        load_script().main(base_args(root, "--finalize"))


def test_finalize_without_an_accepted_attempt_fails(root: Path) -> None:
    with pytest.raises(SystemExit, match="accepted"):
        load_script().main(base_args(root, "--finalize"))
