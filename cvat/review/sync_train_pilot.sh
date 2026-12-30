#!/usr/bin/env bash
# Train-pilot artifact review sync, after Claude dumped the artifact db to a JSON file:
#   plan (final_<UTC>.json) -> apply to CVAT (backup, conflict check, verify, synced.json) -> new snapshot -> data.json
# Claude then republishes artifact/data.json. Usage: cvat/review/sync_train_pilot.sh <db_dump.json>
# REVIEW_ROUND (default train_pilot) selects dataset/detection/sources/annotated/review/<round> and runs/detection/label_review/<round> in every step.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
py=/mnt/moris/miniconda3/envs/track_eval/bin/python
cvat_py="$repo/cvat/deploy/cvat_client_venv/bin/python"
cd "$repo"
"$py" cvat/review/sync_train_pilot_review.py plan --answers "$1"
status=0
"$cvat_py" cvat/review/apply_train_pilot_review.py 2>&1 | grep -v "SDK version" || status=$?
"$cvat_py" cvat/review/fetch_train_pilot.py 2>&1 | grep -v "SDK version"
"$py" cvat/review/sync_train_pilot_review.py build-data
exit "$status"
