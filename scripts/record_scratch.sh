#!/bin/bash
# Throwaway recording for quick iteration. WIPES the scratch dataset first.
# Do NOT point this at your real dataset — it will be deleted.
#
#   ./scripts/record_scratch.sh                  # 1 episode, 15s
#   EPISODE_TIME=30 ./scripts/record_scratch.sh
#   NUM_EPISODES=3  ./scripts/record_scratch.sh

set -e

source /Users/ox/AAworkspace/auto-chef/venv/bin/activate

NUM_EPISODES=${NUM_EPISODES:-1}
EPISODE_TIME=${EPISODE_TIME:-30}
RESET_TIME=${RESET_TIME:-10}
REPO_ID=${REPO_ID:-auto_chef/scratch}
TASK_DESC=${TASK_DESC:-"Push the block from the start square to the goal square"}

SCRATCH_DIR="$HOME/.cache/huggingface/lerobot/$REPO_ID"
if [ -d "$SCRATCH_DIR" ]; then
  echo "Wiping scratch dataset at $SCRATCH_DIR"
  rm -rf "$SCRATCH_DIR"
fi

DATASET_FPS=${DATASET_FPS:-15}
CAMERAS='{
  "top":   {"type": "opencv", "index_or_path": 0, "width": 1920, "height": 1080, "fps": 60}
}'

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
  --dataset.single_task="$TASK_DESC" \
  --dataset.num_episodes="$NUM_EPISODES" \
  --dataset.episode_time_s="$EPISODE_TIME" \
  --dataset.reset_time_s="$RESET_TIME" \
  --dataset.fps="$DATASET_FPS" \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --dataset.vcodec=auto \
  --dataset.push_to_hub=false \
  --resume=false
