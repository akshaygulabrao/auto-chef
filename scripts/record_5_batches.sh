#!/bin/bash
# Record 5 batches of 5 episodes each (25 episodes total) into one dataset.
# Pauses between batches so you can rest / reset the workspace.
#
# Default: starts fresh (deletes existing dataset before batch 1).
# Override with FRESH=false ./scripts/record_5_batches.sh to keep existing data
# and have batch 1 also resume.

set -e

cd "$(dirname "$0")/.."

FRESH=${FRESH:-true}

echo "=== Batch 1/5 (FRESH=$FRESH) ==="
if [ "$FRESH" = "true" ]; then
  FRESH=true ./scripts/record.sh
else
  RESUME=true ./scripts/record.sh
fi

for i in 2 3 4 5; do
  echo ""
  read -p "=== Batch $i/5 — press Enter to continue (Ctrl-C to stop) ==="
  RESUME=true ./scripts/record.sh
done

echo ""
echo "Done — 25 episodes recorded."
