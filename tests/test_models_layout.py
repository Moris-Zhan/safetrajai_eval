import re
from pathlib import Path

import pytest

from safetrajai.paths import CONFIG_DIR, PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"
TASK_FOLDERS = {"detection", "reid", "homography"}
WEIGHT_PATH = re.compile(r"(?:\./)?(models/[\w./-]+\.(?:pt|pth|onnx))")

pytestmark = pytest.mark.skipif(not MODELS_DIR.is_dir(), reason="models/ is not in this checkout (gitignored)")


def configured_weight_paths() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for config in sorted(CONFIG_DIR.rglob("*.yaml")):
        for match in WEIGHT_PATH.findall(config.read_text(encoding="utf-8")):
            found.setdefault(match, []).append(config.relative_to(PROJECT_ROOT).as_posix())
    return found


def test_models_holds_only_task_folders_and_the_weight_list():
    entries = {path.name for path in MODELS_DIR.iterdir() if path.is_dir()}
    assert entries == TASK_FOLDERS, f"unexpected task folders under models/: {sorted(entries ^ TASK_FOLDERS)}"


def test_every_weight_path_in_the_configs_exists():
    missing = {path: users[:2] for path, users in configured_weight_paths().items() if not (PROJECT_ROOT / path).is_file()}
    assert not missing, f"configs point to weights that are not there: {missing}"


def test_weights_in_the_configs_sit_under_their_task_folder():
    for path in configured_weight_paths():
        task_folder = path.split("/")[1]
        assert task_folder in {"detection", "reid"}, f"{path} is not under a task folder"
        if task_folder == "reid":
            assert "class_reid_weights" in path, f"{path}: the tracker picks Custom_ReID by this substring"


def test_the_reid_model_folder_keeps_the_substring_the_tracker_looks_for():
    models = [path for path in (MODELS_DIR / "reid").iterdir() if path.is_dir() and path.name != "temp"]
    assert models, "no Re-ID model folder under models/reid/"
    for folder in models:
        assert "class_reid_weights" in folder.as_posix(), f"{folder} would not be routed to Custom_ReID"
