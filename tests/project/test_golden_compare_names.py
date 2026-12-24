"""tests/golden/compare.py maps legacy sequence names to the cctv_all8_v1 names so the old baseline stays usable."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from safetrajai.paths import PROJECT_ROOT

LEGACY = "C000025 中華三路 民生二路(東北角)_20251209145630_15s_1"
NEW = "C000025_20251209145630_15s_1"


@pytest.fixture
def compare(monkeypatch: pytest.MonkeyPatch):
    spec = importlib.util.spec_from_file_location("golden_compare_names", PROJECT_ROOT / "tests/golden/compare.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "golden_compare_names", module)
    spec.loader.exec_module(module)
    return module


def write_run(root: Path, sequence: str) -> None:
    folder = root / "bytetrack" / "collision_output" / sequence
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(f'{{"sequence": "{sequence}", "{sequence}": 3}}', encoding="utf-8")
    (folder / "events.csv").write_text(f"sequence,value\n{sequence},1.5\n", encoding="utf-8")
    (folder / "log.txt").write_text(f"processing {sequence} done\n", encoding="utf-8")


def test_legacy_run_and_renamed_run_are_identical_with_the_name_map(compare, tmp_path: Path) -> None:
    write_run(tmp_path / "old", LEGACY)
    write_run(tmp_path / "new", NEW)
    summaries = compare.compare_runs(tmp_path / "old", tmp_path / "new", name_map={LEGACY: NEW})
    assert all(summary.identical for summary in summaries.values())


def test_without_the_name_map_renamed_runs_differ(compare, tmp_path: Path) -> None:
    write_run(tmp_path / "old", LEGACY)
    write_run(tmp_path / "new", NEW)
    summaries = compare.compare_runs(tmp_path / "old", tmp_path / "new", name_map={})
    assert not all(summary.identical for summary in summaries.values())


def test_name_map_does_not_hide_real_value_differences(compare, tmp_path: Path) -> None:
    write_run(tmp_path / "old", LEGACY)
    write_run(tmp_path / "new", NEW)
    (tmp_path / "new" / "bytetrack" / "collision_output" / NEW / "events.csv").write_text(f"sequence,value\n{NEW},1.6\n", encoding="utf-8")
    summaries = compare.compare_runs(tmp_path / "old", tmp_path / "new", name_map={LEGACY: NEW})
    assert sum(len(summary.differing) for summary in summaries.values()) == 1


def test_load_name_map_reads_sequence_mapping_csv(compare, tmp_path: Path) -> None:
    csv_path = tmp_path / "sequence_mapping.csv"
    csv_path.write_text(f"new_name,legacy_name,camera_id\n{NEW},{LEGACY},C000025\n", encoding="utf-8")
    assert compare.load_name_map(csv_path) == {LEGACY: NEW}
    assert compare.load_name_map(tmp_path / "missing.csv") == {}
