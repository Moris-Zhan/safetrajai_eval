"""Command-line surface of the three grid search scripts (snapshot of --help, --dry-run and error exits)."""

import difflib
import importlib.util
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from safetrajai.grid_search.cli import build_parser
from safetrajai.paths import PROJECT_ROOT

REPO_ROOT = PROJECT_ROOT
SNAPSHOT_DIR = Path(__file__).parent / "fixtures" / "grid_search_cli"
SCRIPTS = ("grid_search_bytetrack", "grid_search_botsort", "grid_search_botsort_reid")
CASES = {
    "help": ["--help"],
    "dry_run_subset": ["--target-class", "car", "--params-subset", "fuse_score", "--dry-run"],
    "unknown_subset": ["--target-class", "car", "--params-subset", "no_such_param", "--dry-run"],
}


STDERR: dict[tuple[str, tuple[str, ...]], str] = {}   # only for the failure message, not part of the snapshot


def run_case(script: str, args: list[str]) -> dict:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "document" / "tracking" / "scripts" / "grid_search" / f"{script}.py"), *args],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=300,
    )
    lines = [line for line in result.stdout.replace(str(REPO_ROOT), "<root>").splitlines()
             if not line.startswith("Error importing BURST")]
    STDERR[(script, tuple(args))] = result.stderr
    return {"returncode": result.returncode, "stdout": "\n".join(lines)}


@pytest.fixture(scope="module")
def outputs() -> dict[tuple[str, str], dict]:
    jobs = [(script, case) for script in SCRIPTS for case in CASES]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        results = list(pool.map(lambda job: run_case(job[0], CASES[job[1]]), jobs))
    return dict(zip(jobs, results))


def load_reid_script():
    spec = importlib.util.spec_from_file_location(
        "grid_search_botsort_reid_cli", REPO_ROOT / "document" / "tracking" / "scripts" / "grid_search" / "grid_search_botsort_reid.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reid_options(*argv: str) -> dict:
    module = load_reid_script()
    parser = build_parser(default_config="x.yaml", default_tracker="botsort", add_tracker_options=module._add_tracker_options)
    return module._runner_options(parser.parse_args(list(argv)))


def test_reid_grid_search_keeps_its_old_fixed_options_when_no_flag_is_given() -> None:
    options = reid_options()

    assert (options["iou"], options["imgsz"], options["frame_rate"], options["gmc_method"]) == (0.5, 1280, 30, "sparseOptFlow")


def test_reid_grid_search_flags_override_the_fixed_options() -> None:
    options = reid_options("--imgsz", "640", "--iou", "0.6", "--frame_rate", "5")

    assert (options["iou"], options["imgsz"], options["frame_rate"]) == (0.6, 640, 5)


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("case", CASES)
def test_cli_output_matches_snapshot(outputs: dict, script: str, case: str) -> None:
    expected = json.loads((SNAPSHOT_DIR / f"{script}.json").read_text(encoding="utf-8"))[case]
    actual = outputs[(script, case)]
    diff = "\n".join(difflib.unified_diff(
        expected["stdout"].splitlines(), actual["stdout"].splitlines(), "snapshot", "actual", lineterm=""))
    assert actual == expected, (
        f"returncode {actual['returncode']} (snapshot {expected['returncode']})\n"
        f"stdout diff:\n{diff or '(identical)'}\nstderr:\n{STDERR[(script, tuple(CASES[case]))][-2000:]}")
