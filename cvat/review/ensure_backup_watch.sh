#!/usr/bin/env bash
# Start the CVAT backup watcher (cvat/review/backup_cvat_task.py --watch) unless it already runs.
# Called by the SessionStart hook in .claude/settings.json; safe to run any number of times.
# Prints one line, plus a warning when the last backup round failed (BACKUP_FAILED marker).
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
backups="$repo/dataset/detection/sources/annotated/cvat_backups"
pidfile="$backups/watch.pid"
python="$repo/cvat/deploy/cvat_client_venv/bin/python"
mkdir -p "$backups"

if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null \
    && grep -q "backup_cvat_task.py" "/proc/$(cat "$pidfile")/cmdline" 2>/dev/null; then
  echo "CVAT backup watcher already running (pid $(cat "$pidfile"))"
else
  nohup "$python" "$repo/cvat/review/backup_cvat_task.py" --watch >> "$backups/watch.out" 2>&1 &
  echo $! > "$pidfile"
  echo "CVAT backup watcher started (pid $!), log: $backups/backup.log"
fi

if [[ -f "$backups/BACKUP_FAILED" ]]; then
  echo "WARNING: last CVAT backup failed: $(cat "$backups/BACKUP_FAILED") -- tell the user and check $backups/backup.log"
fi
