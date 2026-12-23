#!/usr/bin/env python
"""Read-only validation of the tracking evaluation dataset (legacy cctv_all8 tree or migrated cctv_all8_v1)."""

from __future__ import annotations

import sys

from safetrajai.track_dataset.cli import main

if __name__ == "__main__":
    sys.exit(main(["--validate", *sys.argv[1:]], prog="validate_track_dataset.py"))
