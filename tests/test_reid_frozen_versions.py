import subprocess
import sys
from pathlib import Path

import pytest

from safetrajai.paths import PROJECT_ROOT
from safetrajai.reid import version_paths

SCRIPTS = PROJECT_ROOT / "document" / "reid" / "scripts" / "data"


def _run(script: str, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPTS / script), *arguments], capture_output=True, text=True,
                          cwd=PROJECT_ROOT, timeout=120)


@pytest.fixture()
def dataset_root(tmp_path: Path) -> Path:
    (tmp_path / "v9" / "splits").mkdir(parents=True)
    (tmp_path / "v9" / "splits" / "manifest.csv").write_text("crop_path\n", encoding="utf-8")
    (tmp_path / "crops").mkdir()
    return tmp_path


def test_a_version_with_a_manifest_is_frozen_and_a_new_one_is_not(dataset_root: Path) -> None:
    with pytest.raises(SystemExit) as raised:
        version_paths.ensure_version_unfrozen("v9", dataset_root)
    assert "已凍結" in str(raised.value)
    version_paths.ensure_version_unfrozen("v10", dataset_root)
    version_paths.ensure_version_unfrozen(None, dataset_root)


@pytest.mark.parametrize("script, extra", [
    ("apply_auto_exclusions.py", []),
    ("apply_review_exclusions.py", ["--confirm-csv", "unused.csv"]),
    ("build_fragment_merges.py", []),
])
def test_metadata_writers_refuse_apply_on_a_frozen_version(script: str, extra: list[str], dataset_root: Path) -> None:
    completed = _run(script, "--apply", "--dataset-version", "v9", "--dataset-root", str(dataset_root), *extra,
                     *(["--crop-root", str(dataset_root / "crops")] if script != "apply_review_exclusions.py" else []))
    assert completed.returncode != 0
    assert "已凍結" in (completed.stderr + completed.stdout)
    assert not (dataset_root / "v9" / "metadata").exists()


def test_build_split_stops_when_the_default_exclusion_lists_are_missing(dataset_root: Path) -> None:
    completed = _run("build_reid_split.py", "--dataset-version", "v10", "--dataset-root", str(dataset_root),
                     "--crop-root", str(dataset_root / "crops"))
    assert completed.returncode != 0
    assert "--no-exclusions" in (completed.stderr + completed.stdout)
    assert "--no-exclusions" in _run("build_reid_split.py", "--help").stdout
