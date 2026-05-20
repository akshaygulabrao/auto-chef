#!/bin/bash
# Record imitation learning demonstrations.
# Task: push a small square into a larger square.
#
# Tweak these via env vars without editing the script:
#   NUM_EPISODES=10 ./scripts/record.sh        # do a quick 10-episode run
#   EPISODE_TIME=20 ./scripts/record.sh        # longer episodes
#   RESUME=true    ./scripts/record.sh         # add more episodes to existing dataset
#   FRESH=true     ./scripts/record.sh         # delete existing dataset, then record

set -e

source /Users/ox/AAworkspace/auto-chef/venv/bin/activate

NUM_EPISODES=${NUM_EPISODES:-5}
EPISODE_TIME=${EPISODE_TIME:-30}
RESET_TIME=${RESET_TIME:-10}
REPO_ID=${REPO_ID:-auto_chef/push_square_into_square}
TASK_DESC=${TASK_DESC:-"Push the small square into the larger square"}
RESUME=${RESUME:-false}
FRESH=${FRESH:-false}

if [ "$FRESH" = "true" ] && [ "$RESUME" = "true" ]; then
  echo "ERROR: FRESH=true and RESUME=true are mutually exclusive." >&2
  exit 1
fi

if [ "$FRESH" = "true" ]; then
  DATASET_DIR="$HOME/.cache/huggingface/lerobot/$REPO_ID"
  if [ -d "$DATASET_DIR" ]; then
    echo "FRESH=true → removing existing dataset at $DATASET_DIR"
    rm -rf "$DATASET_DIR"
  fi
fi

CAMERAS='{"top": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30}}'

# lerobot requires --dataset.root for resume() so it doesn't try to write into
# the shared HF Hub snapshot cache. Always point at the local cache path.
DATASET_ROOT="$HOME/.cache/huggingface/lerobot/$REPO_ID"

lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/cu.usbmodem58FA0963261 \
  --robot.id=auto_chef_follower \
  --robot.cameras="$CAMERAS" \
  --teleop.type=so101_leader \
  --teleop.port=/dev/cu.usbmodem5A680096771 \
  --teleop.id=auto_chef_leader \
  --display_data=true \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --dataset.single_task="$TASK_DESC" \
  --dataset.num_episodes="$NUM_EPISODES" \
  --dataset.episode_time_s="$EPISODE_TIME" \
  --dataset.reset_time_s="$RESET_TIME" \
  --dataset.fps=30 \
  --dataset.push_to_hub=false \
  --resume="$RESUME"
