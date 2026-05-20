#!/bin/bash
# Train ACT on the scratch dataset. WIPES the previous training run.
#
#   ./scripts/train_scratch.sh                 # 20k steps on MPS
#   STEPS=5000 ./scripts/train_scratch.sh      # quick check
#   DEVICE=cpu ./scripts/train_scratch.sh

set -e

source /Users/ox/AAworkspace/auto-chef/venv/bin/activate

REPO_ID=${REPO_ID:-auto_chef/scratch}
STEPS=${STEPS:-20000}
BATCH_SIZE=${BATCH_SIZE:-8}
DEVICE=${DEVICE:-mps}
OUTPUT_DIR=${OUTPUT_DIR:-/Users/ox/AAworkspace/auto-chef/outputs/train/act_scratch}
DATASET_ROOT=${DATASET_ROOT:-}

if [ -d "$OUTPUT_DIR" ]; then
  echo "Wiping previous training run at $OUTPUT_DIR"
  rm -rf "$OUTPUT_DIR"
fi

EXTRA_ARGS=()
if [ -n "$DATASET_ROOT" ]; then
  EXTRA_ARGS+=(--dataset.root="$DATASET_ROOT")
fi

lerobot-train \
  --dataset.repo_id="$REPO_ID" \
  "${EXTRA_ARGS[@]}" \
  --policy.type=act \
  --policy.device="$DEVICE" \
  --policy.push_to_hub=false \
  --policy.temporal_ensemble_coeff=0.01 \
  --policy.n_action_steps=1 \
  --output_dir="$OUTPUT_DIR" \
  --steps="$STEPS" \
  --batch_size="$BATCH_SIZE" \
  --save_freq=5000 \
  --log_freq=200
