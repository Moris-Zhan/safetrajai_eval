#!/usr/bin/env python
"""Plan (dry run, default), apply or validate the cctv_all8 -> cctv_all8_v1 dataset restructuring."""

from __future__ import annotations

import sys

from safetrajai.track_dataset.cli import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], prog="migrate_track_dataset.py"))
