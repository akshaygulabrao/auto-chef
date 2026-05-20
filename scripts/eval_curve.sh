#!/bin/bash
# Run scripts/eval_openloop.py against every numbered checkpoint of a training
# run and print an RMSE-vs-step table. Used to detect convergence: if RMSE has
# plateaued over the last few checkpoints, longer training won't help, and any
# closed-loop failures are a data-diversity (not training-duration) issue.
#
# Usage:
#   ./scripts/eval_curve.sh <run_dir>
#   e.g. ./scripts/eval_curve.sh outputs/train/act_cloud_20260502_1234
#
# Env overrides: REPO_ID (default auto_chef/push_square_into_square),
#                DEVICE (default mps).

set -e

RUN_DIR=${1:?"usage: $0 <run_dir>"}
REPO_ID=${REPO_ID:-auto_chef/push_square_into_square}
DEVICE=${DEVICE:-mps}

cd "$(dirname "$0")/.."
source venv/bin/activate

CKPT_BASE="$RUN_DIR/checkpoints"
[ -d "$CKPT_BASE" ] || { echo "no checkpoints dir under $RUN_DIR" >&2; exit 1; }

ckpts=()
while IFS= read -r line; do
  ckpts+=("$line")
done < <(find "$CKPT_BASE" -mindepth 1 -maxdepth 1 -type d -name '[0-9]*' | sort)
if [ ${#ckpts[@]} -eq 0 ]; then
  echo "no numbered checkpoints under $CKPT_BASE; falling back to 'last'" >&2
  ckpts=("$CKPT_BASE/last")
fi

printf "%10s  %12s\n" "step" "overall_rmse"
printf "%10s  %12s\n" "----" "------------"
for ckpt in "${ckpts[@]}"; do
  step=$(basename "$ckpt")
  policy_path="$ckpt/pretrained_model"
  if [ ! -d "$policy_path" ]; then
    echo "  skipping $ckpt (no pretrained_model)" >&2
    continue
  fi
  rmse=$(POLICY_PATH="$policy_path" REPO_ID="$REPO_ID" DEVICE="$DEVICE" \
    python scripts/eval_openloop.py 2>/dev/null \
    | awk '/^overall RMSE:/ {print $3}')
  printf "%10s  %12s\n" "$step" "${rmse:-ERROR}"
done
