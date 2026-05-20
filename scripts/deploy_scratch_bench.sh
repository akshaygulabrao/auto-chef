#!/bin/bash
# Same as deploy_scratch.sh but routed through bench_deploy.py to print
# per-stage timings on exit.

set -e

source /Users/ox/AAworkspace/auto-chef/venv/bin/activate

POLICY_PATH=${POLICY_PATH:-/Users/ox/AAworkspace/auto-chef/outputs/train/act_scratch/checkpoints/last/pretrained_model}
ROLLOUT_REPO=${ROLLOUT_REPO:-auto_chef/eval_scratch_bench}
NUM_EPISODES=${NUM_EPISODES:-1}
EPISODE_TIME=${EPISODE_TIME:-15}
RESET_TIME=${RESET_TIME:-3}
TASK_DESC=${TASK_DESC:-"Push the block from the start square to the goal square"}

ROLLOUT_DIR="$HOME/.cache/huggingface/lerobot/$ROLLOUT_REPO"
if [ -d "$ROLLOUT_DIR" ]; then
  echo "Wiping previous rollouts at $ROLLOUT_DIR"
  rm -rf "$ROLLOUT_DIR"
fi

CAMERAS='{"top": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30}}'

python /Users/ox/AAworkspace/auto-chef/scripts/bench_deploy.py \
  --robot.type=so101_follower \
  --robot.port=/dev/cu.usbmodem58FA0963261 \
  --robot.id=auto_chef_follower \
  --robot.cameras="$CAMERAS" \
  --policy.path="$POLICY_PATH" \
  --display_data=false \
  --dataset.repo_id="$ROLLOUT_REPO" \
  --dataset.single_task="$TASK_DESC" \
  --dataset.num_episodes="$NUM_EPISODES" \
  --dataset.episode_time_s="$EPISODE_TIME" \
  --dataset.reset_time_s="$RESET_TIME" \
  --dataset.fps=30 \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --dataset.vcodec=auto \
  --dataset.push_to_hub=false \
  --resume=false
