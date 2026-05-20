#!/bin/bash
# Replay the scratch recording in the rerun viewer.
#
#   ./scripts/watch_scratch.sh                 # episode 0
#   EPISODE=2 ./scripts/watch_scratch.sh
#   MEMORY_LIMIT=32GB ./scripts/watch_scratch.sh
#   REFRESH=1 ./scripts/watch_scratch.sh       # force re-save the .rrd

set -e

source /Users/ox/AAworkspace/auto-chef/venv/bin/activate

REPO_ID=${REPO_ID:-auto_chef/scratch}
EPISODE=${EPISODE:-0}
MEMORY_LIMIT=${MEMORY_LIMIT:-16GB}

RRD_DIR=/tmp/auto_chef_rrd
mkdir -p "$RRD_DIR"
RRD_FILE="$RRD_DIR/$(echo "$REPO_ID" | tr '/' '_')_ep${EPISODE}.rrd"

if [ "${REFRESH:-0}" = "1" ] || [ ! -f "$RRD_FILE" ]; then
  echo "Saving episode $EPISODE to $RRD_FILE ..."
  LOG=$(mktemp -t watch_scratch)
  trap 'rm -f "$LOG"' EXIT
  if ! lerobot-dataset-viz \
    --repo-id="$REPO_ID" \
    --episode-index="$EPISODE" \
    --save=1 \
    --output-dir="$RRD_DIR" \
    2>"$LOG"; then
    echo "lerobot-dataset-viz failed. Stderr:" >&2
    cat "$LOG" >&2
    exit 1
  fi
  SAVED=$(ls -t "$RRD_DIR"/*.rrd 2>/dev/null | head -1)
  if [ -z "$SAVED" ]; then
    echo "No .rrd file produced. Stderr:" >&2
    cat "$LOG" >&2
    exit 1
  fi
  if [ "$SAVED" != "$RRD_FILE" ]; then
    mv "$SAVED" "$RRD_FILE"
  fi
fi

echo "Opening $RRD_FILE with memory limit $MEMORY_LIMIT"
exec rerun --memory-limit="$MEMORY_LIMIT" "$RRD_FILE"
