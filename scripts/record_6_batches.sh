#!/bin/bash
# Record 6 batches of 5 episodes each (30 episodes total) into one dataset.
# Pauses between batches so you can rest / reset the workspace.
#
# Default: continues an existing dataset (FRESH=false).
# Override with FRESH=true ./scripts/record_6_batches.sh to wipe and start over.

set -e

cd "$(dirname "$0")/.."

FRESH=${FRESH:-false}

echo "=== Batch 1/6 (FRESH=$FRESH) ==="
if [ "$FRESH" = "true" ]; then
  FRESH=true ./scripts/record.sh
else
  RESUME=true ./scripts/record.sh
fi

for i in 2 3 4 5 6; do
  echo ""
  read -p "=== Batch $i/6 — press Enter to continue (Ctrl-C to stop) ==="
  RESUME=true ./scripts/record.sh
done

echo ""
echo "Done — 30 episodes recorded."
