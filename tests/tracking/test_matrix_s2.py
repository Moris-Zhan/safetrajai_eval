"""S2 retuning: accept decision, attempt cap, trial records and accepted-parameter files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from safetrajai.matrix.s2 import (
    MAX_ATTEMPTS,
    S2Error,
    attempts_used,
    decide_s2,
    record_trial,
    write_accepted_config,
)


def scores(hota: float, idsw: int, **per_class: float | None) -> dict:
    return {"overall": {"HOTA": hota, "IDSW": idsw}, "per_class": {name: {"HOTA": value} for name, value in per_class.items()}}


REFERENCE = scores(80.0, 10, car=82.0, bus=70.0)


def test_a_candidate_meeting_all_three_conditions_is_accepted() -> None:
    decision = decide_s2(scores(80.6, 9, car=82.0, bus=70.0), REFERENCE)

    assert decision["accepted"] is True
    assert decision["failed_conditions"] == []
    assert decision["combined_gain"] == pytest.approx(0.6)
    assert decision["idsw_delta"] == -1


def test_a_combined_gain_of_exactly_half_a_point_is_accepted() -> None:
    assert decide_s2(scores(80.5, 10, car=82.0, bus=70.0), REFERENCE)["accepted"] is True


def test_a_combined_gain_just_below_half_a_point_fails_the_gain_condition() -> None:
    decision = decide_s2(scores(80.49, 10, car=82.0, bus=70.0), REFERENCE)

    assert decision["accepted"] is False
    assert decision["failed_conditions"] == ["combined_gain"]


def test_a_class_drop_of_exactly_half_a_point_is_accepted() -> None:
    assert decide_s2(scores(81.0, 10, car=82.0, bus=69.5), REFERENCE)["accepted"] is True


def test_a_class_drop_beyond_half_a_point_fails_and_names_the_class() -> None:
    decision = decide_s2(scores(81.0, 10, car=82.0, bus=69.4), REFERENCE)

    assert decision["accepted"] is False
    assert decision["failed_conditions"] == ["class_drop:bus"]
    assert decision["class_drops"]["bus"] == pytest.approx(0.6)


def test_equal_id_switches_pass_and_more_id_switches_fail() -> None:
    assert decide_s2(scores(81.0, 10, car=82.0, bus=70.0), REFERENCE)["accepted"] is True
    decision = decide_s2(scores(81.0, 11, car=82.0, bus=70.0), REFERENCE)

    assert decision["accepted"] is False
    assert decision["failed_conditions"] == ["idsw"]
    assert decision["idsw_delta"] == 1


def test_every_failed_condition_is_listed() -> None:
    decision = decide_s2(scores(79.0, 12, car=81.0, bus=70.0), REFERENCE)

    assert decision["failed_conditions"] == ["combined_gain", "class_drop:car", "idsw"]


def test_a_class_without_ground_truth_on_both_sides_is_ignored() -> None:
    reference = scores(80.0, 10, car=82.0, truck=None)

    assert decide_s2(scores(81.0, 10, car=82.0, truck=None), reference)["accepted"] is True


def test_a_class_with_a_value_on_only_one_side_fails() -> None:
    reference = scores(80.0, 10, car=82.0, truck=None)
    decision = decide_s2(scores(81.0, 10, car=82.0, truck=60.0), reference)

    assert decision["accepted"] is False
    assert decision["failed_conditions"] == ["class_drop:truck"]


def test_a_class_missing_from_the_candidate_fails() -> None:
    decision = decide_s2(scores(81.0, 10, car=82.0), REFERENCE)

    assert decision["failed_conditions"] == ["class_drop:bus"]


def trial(combo_id: str = "a__botsort_none", *, accepted: bool = False) -> dict:
    return {"combo_id": combo_id, "target_class": "car", "params": {"match_thresh": 0.8}, "scores": REFERENCE, "accepted": accepted, "failed_conditions": []}


def test_each_trial_is_one_line_with_a_running_attempt_number(tmp_path: Path) -> None:
    state, trials = tmp_path / "s2_state.json", tmp_path / "s2_trials.jsonl"

    record_trial(state, trials, trial())
    record_trial(state, trials, trial())

    lines = [json.loads(line) for line in trials.read_text(encoding="utf-8").splitlines()]
    assert [line["attempt"] for line in lines] == [1, 2]
    assert attempts_used(state, "a__botsort_none") == 2
    assert all("recorded_at" in line for line in lines)


def test_attempts_are_counted_per_combo(tmp_path: Path) -> None:
    state, trials = tmp_path / "s2_state.json", tmp_path / "s2_trials.jsonl"

    record_trial(state, trials, trial("a__botsort_none"))
    record_trial(state, trials, trial("b__bytetrack"))

    assert attempts_used(state, "a__botsort_none") == 1
    assert attempts_used(state, "b__bytetrack") == 1
    assert attempts_used(state, "never_run") == 0


def test_the_ninth_attempt_is_refused_and_leaves_no_record(tmp_path: Path) -> None:
    state, trials = tmp_path / "s2_state.json", tmp_path / "s2_trials.jsonl"
    for _ in range(MAX_ATTEMPTS):
        record_trial(state, trials, trial())

    with pytest.raises(S2Error, match="8"):
        record_trial(state, trials, trial())

    assert MAX_ATTEMPTS == 8
    assert len(trials.read_text(encoding="utf-8").splitlines()) == 8
    assert attempts_used(state, "a__botsort_none") == 8


def test_an_accepted_attempt_is_stored_in_the_state(tmp_path: Path) -> None:
    state, trials = tmp_path / "s2_state.json", tmp_path / "s2_trials.jsonl"

    record_trial(state, trials, trial(accepted=False))
    record_trial(state, trials, trial(accepted=True))

    saved = json.loads(state.read_text(encoding="utf-8"))["a__botsort_none"]
    assert saved["attempts"] == 2
    assert saved["accepted_attempt"] == 2


def test_accepted_parameters_are_written_as_a_new_config_file(tmp_path: Path) -> None:
    config = {"models": {"det_model_path": "x.pt"}, "class_tracking": {"car": {"match_thresh": 0.8}}}

    path = write_accepted_config(tmp_path / "accepted", "a__botsort_none", config)

    assert path == tmp_path / "accepted" / "a__botsort_none.yaml"
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == config


def test_an_existing_accepted_file_is_never_overwritten(tmp_path: Path) -> None:
    write_accepted_config(tmp_path, "a__botsort_none", {"v": 1})

    with pytest.raises(S2Error, match="exists"):
        write_accepted_config(tmp_path, "a__botsort_none", {"v": 2})

    assert yaml.safe_load((tmp_path / "a__botsort_none.yaml").read_text(encoding="utf-8")) == {"v": 1}
    assert not list(tmp_path.glob("*.tmp"))
