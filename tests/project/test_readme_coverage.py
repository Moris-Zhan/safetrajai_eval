"""README and the command index must mention every script and scenario config (spec readme-command-coverage).

Only reads README.md, every HOW-to-USE.md under document/ and cvat/, and the file names under document/, cvat/scripts/, cvat/serverless/ and config/;
never touches dataset/, models/, runs/.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

from safetrajai.paths import PROJECT_ROOT

REPO_ROOT = PROJECT_ROOT
DOCUMENTED_FILES = (REPO_ROOT / "README.md", *sorted((REPO_ROOT / "document").rglob("HOW-to-USE.md")), REPO_ROOT / "cvat" / "HOW-to-USE.md")
README_TEXT = "\n".join(path.read_text(encoding="utf-8") for path in DOCUMENTED_FILES if path.is_file())

# file name -> reason it is intentionally not documented in README or the command index.
EXEMPT: Mapping[str, str] = {
    "main.py": "Nuclio function entry point for CVAT auto-annotation, not a CLI",
    "model_handler.py": "Nuclio function helper for CVAT auto-annotation, not a CLI",
}


def entry_point_names() -> list[str]:
    roots = (REPO_ROOT / "document", REPO_ROOT / "cvat" / "scripts" / "review", REPO_ROOT / "cvat" / "scripts", REPO_ROOT / "cvat" / "serverless")  # not cvat/deploy (upstream)
    scripts = sorted(path.name for root in roots for path in root.rglob("*.py") if path.name != "__init__.py")
    config_dirs = ("", "tracking", "grid_search", "reid", "collision")
    configs = sorted(path.name for d in config_dirs for path in (REPO_ROOT / "config" / d).glob("*.yaml"))
    return scripts + configs


def find_undocumented(readmeText: str, names: list[str], exempt: Mapping[str, str]) -> list[str]:
    blankReasons = sorted(name for name, reason in exempt.items() if not reason.strip())
    if blankReasons:
        raise ValueError(f"EXEMPT entries need a reason: {blankReasons}")
    return [name for name in names if name not in exempt and name not in readmeText]


def test_readme_mentions_every_script_and_config() -> None:
    missing = find_undocumented(README_TEXT, entry_point_names(), EXEMPT)
    assert not missing, f"README.md does not mention {len(missing)} entry points: {missing}"


def test_exempt_entry_without_reason_is_rejected() -> None:
    with pytest.raises(ValueError, match="need a reason"):
        find_undocumented("", ["a.py"], {"a.py": "  "})


def test_exempt_entry_is_not_reported_and_documented_entry_is_not_flagged() -> None:
    missing = find_undocumented("see b.py", ["a.py", "b.py", "c.py"], {"a.py": "internal helper"})
    assert missing == ["c.py"]
