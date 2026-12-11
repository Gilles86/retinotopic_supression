#!/usr/bin/env bash
# Launch the full 30-subject voxel-traces pipeline locally.
# Detaches from the launching shell; logs to ~/logs/voxel_traces_all_<date>.log.
#
# Usage:
#   bash retsupp/visualize/vss2026/run_voxel_traces_full.sh                # all 30 subjects, default ROIs
#   bash retsupp/visualize/vss2026/run_voxel_traces_full.sh 1 2 3 4 5      # just these subjects
#
# At ~6-7 min per subject (with paradigm/BOLD cached across ROIs),
# the full 30-subject run is ~3-4 hours.

set -euo pipefail

REPO=/Users/gdehol/git/retsupp
PY=$HOME/mambaforge/envs/retsupp/bin/python
LOGDIR="$HOME/logs"
mkdir -p "$LOGDIR"
LOGFILE="$LOGDIR/voxel_traces_all_$(date +%Y%m%d_%H%M%S).log"
echo "Logging to $LOGFILE"

cd "$REPO"

ARGS=()
if [ "$#" -gt 0 ]; then
  ARGS+=(--subjects "$@")
fi

PYTHONUNBUFFERED=1 nohup "$PY" -u \
    "$REPO/retsupp/visualize/vss2026/plot_voxel_traces_all.py" \
    "${ARGS[@]}" \
    > "$LOGFILE" 2>&1 &

PID=$!
disown
echo "Launched PID $PID; tail -f $LOGFILE"
