#!/bin/bash
# Run a trained ACT policy on the robot. WIPES the rollout dataset.
#
# !! Keep your hand near the power switch — an undertrained policy can move unpredictably. !!
#
#   ./scripts/deploy_scratch.sh                              # last cloud checkpoint, 3 episodes
#   NUM_EPISODES=5 ./scripts/deploy_scratch.sh
#   POLICY_PATH=/path/to/checkpoint ./scripts/deploy_scratch.sh
#   N_ACTION_STEPS=20 ./scripts/deploy_scratch.sh            # sweep chunk size at deploy
#                                                            # (1=replan every step, 100=full chunk)

set -e

source /Users/ox/AAworkspace/auto-chef/venv/bin/activate

POLICY_PATH=${POLICY_PATH:-/Users/ox/AAworkspace/auto-chef/outputs/train/act_cloud_20260430_1733/checkpoints/last/pretrained_model}
ROLLOUT_REPO=${ROLLOUT_REPO:-auto_chef/eval_push_square_rollouts}
NUM_EPISODES=${NUM_EPISODES:-3}
EPISODE_TIME=${EPISODE_TIME:-30}
RESET_TIME=${RESET_TIME:-10}
TASK_DESC=${TASK_DESC:-"Push the small square into the larger square"}
N_ACTION_STEPS=${N_ACTION_STEPS:-}

if [ ! -d "$POLICY_PATH" ]; then
  echo "Policy not found: $POLICY_PATH" >&2
  exit 1
fi

ROLLOUT_DIR="$HOME/.cache/huggingface/lerobot/$ROLLOUT_REPO"
if [ -d "$ROLLOUT_DIR" ]; then
  echo "Wiping previous rollouts at $ROLLOUT_DIR"
  rm -rf "$ROLLOUT_DIR"
fi

FPS=${FPS:-30}              # deploy/dataset loop rate
CAMERA_FPS=${CAMERA_FPS:-30} # camera hardware rate (must match what the device supports)
CAMERAS='{"top": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": '"$CAMERA_FPS"'}}'

EXTRA_POLICY_ARGS=()
if [ -n "$N_ACTION_STEPS" ]; then
  EXTRA_POLICY_ARGS+=(--policy.n_action_steps="$N_ACTION_STEPS")
  echo "Overriding n_action_steps=$N_ACTION_STEPS"
  if [ "$N_ACTION_STEPS" -gt 1 ]; then
    # Required by ACT: temporal_ensemble_coeff must be None when n_action_steps>1
    # (see configuration_act.py:139). Disabling TE so chunked emission is allowed.
    EXTRA_POLICY_ARGS+=(--policy.temporal_ensemble_coeff=null)
    echo "Disabling temporal ensembling (required when n_action_steps>1)"
  fi
fi

lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/cu.usbmodem58FA0963261 \
  --robot.id=auto_chef_follower \
  --robot.cameras="$CAMERAS" \
  --policy.path="$POLICY_PATH" \
  "${EXTRA_POLICY_ARGS[@]}" \
  --display_data=false \
  --dataset.repo_id="$ROLLOUT_REPO" \
  --dataset.single_task="$TASK_DESC" \
  --dataset.num_episodes="$NUM_EPISODES" \
  --dataset.episode_time_s="$EPISODE_TIME" \
  --dataset.reset_time_s="$RESET_TIME" \
  --dataset.fps="$FPS" \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --dataset.vcodec=auto \
  --dataset.push_to_hub=false \
  --resume=false
