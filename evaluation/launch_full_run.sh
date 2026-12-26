#!/bin/bash
# Launch the full evaluation run in the background, protected against sleep and power loss (D38).
#
# Usage: evaluation/launch_full_run.sh LOG_FILE [ITEM ...]
#   LOG_FILE  receives the run output. Its last line is RUN_EXIT=<code>.
#   ITEM      run_all --only items. Default: every item except scalability.
#
# Refuses to start unless the Mac is on AC power. The job runs under caffeinate -disu
# and takes standard input from /dev/null.
set -u
if [ "$#" -lt 1 ]; then
  echo "usage: $0 LOG_FILE [ITEM ...]" >&2
  exit 2
fi
LOG="$1"
shift
if [ "$#" -eq 0 ]; then
  set -- E1 E2 E3 E4 E5 E6 E7 E3L E3K E3C TAU REALGEO REALGEO_E1 A B C D E F G H alpha gamma reduction
fi
if ! pmset -g batt | grep -q "AC Power"; then
  echo "Refusing to start: the Mac is not on AC power (D38)." >&2
  exit 11
fi
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
cd "$REPO" || exit 1
: > "$LOG"
export RUN_LOG="$LOG"
nohup bash -c 'caffeinate -disu "$0" -m evaluation.run_all --only "$@" >> "$RUN_LOG" 2>&1; echo "RUN_EXIT=$?" >> "$RUN_LOG"' "$REPO/.venv/bin/python3" "$@" < /dev/null > /dev/null 2>&1 &
echo "started pid $! ; log: $LOG"
