#!/bin/bash
# Train an ACT policy on a vast.ai (or any remote) GPU box.
#
# Override the SSH target via env vars when the instance changes:
#   VAST_HOST=69.162.106.93 VAST_PORT=3694 VAST_USER=root
#
# Workflow runs as numbered steps, gated by STEP=N. Run them in order, or
# omit STEP to run them all in sequence:
#   STEP=1 ./scripts/train_cloud.sh   # connectivity + remote sanity
#   STEP=2 ./scripts/train_cloud.sh   # install lerobot on remote
#   STEP=3 ./scripts/train_cloud.sh   # rsync dataset up
#   STEP=4 ./scripts/train_cloud.sh   # kick off lerobot-train (detached, nohup)
#   STEP=4-status ./scripts/train_cloud.sh  # tail the remote train log
#   STEP=4-wait ./scripts/train_cloud.sh    # block until training finishes
#   STEP=5 ./scripts/train_cloud.sh   # rsync checkpoint back
#   STEP=6 ./scripts/train_cloud.sh   # destroy the vast.ai instance
#                                     # requires VAST_INSTANCE_ID + VAST_AI_API_KEY in env
#   STEP=all ./scripts/train_cloud.sh # 1→2→3→4→4-wait→5 in sequence
#
# To resume a preempted run (vast.ai interruptible) or any partial run,
# pass RESUME=true plus the SAME RUN_NAME as the prior run:
#   RUN_NAME=act_cloud_20260502_1014 RESUME=true STEP=4 ./scripts/train_cloud.sh
# Step 4 will keep $REMOTE_OUT, wipe only the meta dir, and pass
# --resume=true --config_path=... to lerobot-train so it picks up from the
# latest checkpoint with restored optimizer state, RNG, and step count.

set -e

VAST_HOST=${VAST_HOST:-69.162.106.93}
VAST_PORT=${VAST_PORT:-3694}
VAST_USER=${VAST_USER:-root}
STEP=${STEP:-all}

REPO_ID=${REPO_ID:-auto_chef/push_square_into_square}
RUN_NAME=${RUN_NAME:-act_cloud_$(date +%Y%m%d_%H%M)}
STEPS=${STEPS:-100000}
BATCH_SIZE=${BATCH_SIZE:-16}
NUM_WORKERS=${NUM_WORKERS:-16}
SAVE_FREQ=${SAVE_FREQ:-2000}
LOG_FREQ=${LOG_FREQ:-100}
LEROBOT_VERSION=${LEROBOT_VERSION:-0.5.1}
VISION_BACKBONE=${VISION_BACKBONE:-convnext_atto}
RESUME=${RESUME:-false}

LOCAL_DATASET="$HOME/.cache/huggingface/lerobot/$REPO_ID"
LOCAL_LEROBOT_DIR="/Users/ox/AAworkspace/auto-chef/venv/lib/python3.12/site-packages/lerobot"
REMOTE_DATASET="/root/.cache/huggingface/lerobot/$REPO_ID"
REMOTE_OUT="/root/outputs/train/$RUN_NAME"
REMOTE_META="/root/runs/$RUN_NAME"
LOCAL_OUT="/Users/ox/AAworkspace/auto-chef/outputs/train/$RUN_NAME"

SSH_OPTS="-o StrictHostKeyChecking=accept-new -o LogLevel=ERROR"
SSH="ssh $SSH_OPTS -p $VAST_PORT $VAST_USER@$VAST_HOST"
RSYNC_SSH="ssh $SSH_OPTS -p $VAST_PORT"

step_1() {
  echo "=== Step 1: connectivity + remote sanity check ==="
  $SSH 'echo "--- host: $(hostname)"; echo "--- gpu:"; nvidia-smi -L 2>&1 || echo "(no nvidia-smi)"; echo "--- python:"; python3 --version; echo "--- lerobot:"; python3 -c "import lerobot, torch; print(\"lerobot\", lerobot.__version__, \"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())" 2>&1 || echo "(lerobot not installed)"; echo "--- disk:"; df -h /root | tail -1'
}

step_2() {
  echo "=== Step 2: install lerobot==$LEROBOT_VERSION + timm on remote + rsync local patches ==="
  # Network-flake guard: quick PyPI reachability probe BEFORE the heavy install
  # so we fail in seconds instead of stalling for minutes on a bad host.
  if ! $SSH "timeout 10 curl -sf -o /dev/null https://pypi.org/simple/lerobot/"; then
    echo "ERROR: PyPI unreachable from this host (10s probe failed)." >&2
    echo "       Destroy this instance and try another — the host's outbound is too slow/flaky." >&2
    return 1
  fi
  # timm is needed by the auto-chef modeling_act.py patch when vision_backbone is
  # a non-resnet (convnext_*, fastvit_*, etc.); harmless when not used.
  # Pip flags: --timeout 30 fails individual reads fast (don't hang 5min on a stalled
  # connection); --retries 10 still gets us through transient flakes. The outer
  # `timeout 600` bounds total wall time so a fundamentally bad host can't burn 30 min.
  $SSH "timeout 600 pip install --quiet --timeout 30 --retries 10 'lerobot==$LEROBOT_VERSION' timm && python3 -c 'import lerobot, timm, torch; print(\"installed lerobot\", lerobot.__version__, \"timm\", timm.__version__, \"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())'"
  # Patch sync: the local venv has a modified modeling_act.py (batched backbone
  # pass). Discover the remote lerobot dir dynamically and rsync our patched
  # file into it. Verify after with a marker grep.
  REMOTE_LEROBOT_DIR=$($SSH 'python3 -c "import lerobot, os; print(os.path.dirname(lerobot.__file__))"')
  echo "Remote lerobot dir: $REMOTE_LEROBOT_DIR"
  # Rsync BOTH patched files: modeling_act.py (forward-pass changes) and
  # configuration_act.py (relaxed backbone validation). Out-of-sync = config parse crash.
  rsync -av -e "$RSYNC_SSH" \
    "$LOCAL_LEROBOT_DIR/policies/act/modeling_act.py" \
    "$LOCAL_LEROBOT_DIR/policies/act/configuration_act.py" \
    "$VAST_USER@$VAST_HOST:$REMOTE_LEROBOT_DIR/policies/act/"
  $SSH "grep -c 'auto-chef patch' $REMOTE_LEROBOT_DIR/policies/act/modeling_act.py $REMOTE_LEROBOT_DIR/policies/act/configuration_act.py | awk -F: '{ s+=\$2 } END { print s }'" \
    | awk '{ if ($1 > 0) print "Patch verified ("$1" marker line(s) across modeling_act.py + configuration_act.py)"; else { print "ERROR: patch markers not found on remote"; exit 1 } }'
  # Also rsync the health-check helper used by STEP=4-health.
  rsync -av -e "$RSYNC_SSH" \
    "/Users/ox/AAworkspace/auto-chef/scripts/check_training_health.py" \
    "$VAST_USER@$VAST_HOST:/root/check_training_health.py"
}

step_3() {
  echo "=== Step 3: rsync dataset up ==="
  echo "Local:  $LOCAL_DATASET"
  echo "Remote: $REMOTE_DATASET"
  $SSH "mkdir -p $(dirname $REMOTE_DATASET)"
  rsync -avz --delete -e "$RSYNC_SSH" "$LOCAL_DATASET/" "$VAST_USER@$VAST_HOST:$REMOTE_DATASET/"
}

step_4() {
  echo "=== Step 4: kick off lerobot-train (RUN_NAME=$RUN_NAME, STEPS=$STEPS, BATCH=$BATCH_SIZE, RESUME=$RESUME) ==="
  # Meta files live in $REMOTE_META; $REMOTE_OUT must NOT pre-exist (lerobot-train
  # refuses to overwrite) UNLESS RESUME=true, in which case lerobot reads back
  # the checkpoint dir and continues. For RESUME the user must pass the SAME
  # RUN_NAME as the prior run, otherwise $REMOTE_OUT won't exist on the box.
  # Launch with nohup so it survives SSH disconnects.
  local resume_args=""
  local wipe="$REMOTE_OUT $REMOTE_META"
  if [ "$RESUME" = "true" ]; then
    resume_args="--resume=true --config_path=$REMOTE_OUT/checkpoints/last/pretrained_model/train_config.json"
    wipe="$REMOTE_META"
    echo "    RESUME=true: keeping $REMOTE_OUT, wiping only $REMOTE_META."
  fi
  $SSH "rm -rf $wipe && mkdir -p $REMOTE_META && cat > $REMOTE_META/run.sh <<'EOF'
#!/bin/bash
cd /root
lerobot-train \\
  --dataset.repo_id='$REPO_ID' \\
  --dataset.root='$REMOTE_DATASET' \\
  --dataset.image_transforms.enable=true \\
  --policy.type=act \\
  --policy.device=cuda \\
  --policy.push_to_hub=false \\
  --policy.temporal_ensemble_coeff=0.01 \\
  --policy.n_action_steps=1 \\
  --policy.vision_backbone=$VISION_BACKBONE \\
  --output_dir='$REMOTE_OUT' \\
  --steps=$STEPS \\
  --batch_size=$BATCH_SIZE \\
  --num_workers=$NUM_WORKERS \\
  --save_freq=$SAVE_FREQ \\
  --log_freq=$LOG_FREQ $resume_args
echo \$? > $REMOTE_META/exit_code
EOF
chmod +x $REMOTE_META/run.sh
nohup $REMOTE_META/run.sh > $REMOTE_META/train.log 2>&1 &
echo \$! > $REMOTE_META/pid
disown
echo 'Started training, pid='\$(cat $REMOTE_META/pid)' log='$REMOTE_META/train.log"
}

step_4_status() {
  # Token-cheap status: latest 'step:' INFO line + run state. tqdm progress
  # bars use \r and end up concatenated on one file line — tr splits them so
  # grep can pick out only the short INFO step line.
  $SSH "tr '\r' '\n' < $REMOTE_META/train.log 2>/dev/null | grep -F 'step:' | tail -n 1; if [ -f $REMOTE_META/exit_code ]; then echo \"state=done exit_code=\$(cat $REMOTE_META/exit_code)\"; elif kill -0 \$(cat $REMOTE_META/pid 2>/dev/null) 2>/dev/null; then echo \"state=running pid=\$(cat $REMOTE_META/pid)\"; else echo \"state=crashed\"; tr '\r' '\n' < $REMOTE_META/train.log 2>/dev/null | grep -iE 'error|exception|traceback' | tail -n 3; fi"
}

step_4_wait() {
  # Block silently on the remote until exit_code appears, then print a single
  # summary line. No intermediate tails — keeps token cost flat regardless of
  # training duration.
  $SSH "until [ -f $REMOTE_META/exit_code ]; do sleep 30; done; echo \"state=done exit_code=\$(cat $REMOTE_META/exit_code)\"; tr '\r' '\n' < $REMOTE_META/train.log 2>/dev/null | grep -F 'step:' | tail -n 1"
}

step_4_health() {
  # Read the early step lines and verify data_s/updt_s ratio. Exit non-zero
  # (DATALOADER_BOUND) if the dataloader is starving the GPU. When invoked
  # via STEP=all, HEALTH_AUTO_KILL=true makes this a hard cancellation: the
  # training pid is killed so the box stops burning GPU time. Manual STEP=
  # 4-health invocations don't auto-kill; they just report.
  local max_ratio=${HEALTH_RATIO_MAX:-2.0}
  local min_lines=${HEALTH_MIN_LINES:-5}
  local timeout_s=${HEALTH_TIMEOUT_S:-300}
  local auto_kill=${HEALTH_AUTO_KILL:-false}
  echo "=== Step 4-health: monitor data_s/updt_s ratio (max=$max_ratio over $min_lines lines) ==="
  if $SSH "python3 /root/check_training_health.py $REMOTE_META/train.log --min-lines=$min_lines --max-ratio=$max_ratio --timeout-s=$timeout_s"; then
    return 0
  fi
  echo "Training is dataloader-bound."
  if [ "$auto_kill" = "true" ]; then
    echo "HEALTH_AUTO_KILL=true → killing training pid (run STEP=6 to destroy the instance)"
    $SSH "PID=\$(cat $REMOTE_META/pid 2>/dev/null); [ -n \"\$PID\" ] && kill \$PID 2>/dev/null || true"
  fi
  return 1
}

step_5() {
  echo "=== Step 5: rsync checkpoint back ==="
  echo "Remote: $REMOTE_OUT"
  echo "Local:  $LOCAL_OUT"
  mkdir -p "$(dirname $LOCAL_OUT)"
  rsync -avz -e "$RSYNC_SSH" "$VAST_USER@$VAST_HOST:$REMOTE_OUT/" "$LOCAL_OUT/"
  echo "Checkpoint at: $LOCAL_OUT/checkpoints/last/pretrained_model"
}

step_6() {
  echo "=== Step 6: destroy vast.ai instance ==="
  if [ -z "$VAST_AI_API_KEY" ]; then
    echo "ERROR: VAST_AI_API_KEY not set in env." >&2
    exit 1
  fi
  # Activate the local venv so vastai (and the venv's python) are on PATH.
  source /Users/ox/AAworkspace/auto-chef/venv/bin/activate
  # Auto-detect VAST_INSTANCE_ID by matching VAST_HOST against the public IP of
  # the user's running instances. Override with explicit VAST_INSTANCE_ID if
  # there are multiple running boxes that match.
  if [ -z "$VAST_INSTANCE_ID" ]; then
    VAST_INSTANCE_ID=$(VAST_API_KEY="$VAST_AI_API_KEY" vastai show instances --raw 2>/dev/null \
      | VAST_HOST="$VAST_HOST" python3 -c "import json,sys,os
host=os.environ.get('VAST_HOST','')
data=json.load(sys.stdin)
matches=[i for i in data if i.get('public_ipaddr')==host or i.get('ssh_host')==host]
if len(matches)==1: print(matches[0]['id'])
elif len(matches)==0:
  print('NO_MATCH', file=sys.stderr); sys.exit(1)
else:
  print('MULTIPLE_MATCHES', file=sys.stderr); sys.exit(1)
")
    if [ -z "$VAST_INSTANCE_ID" ]; then
      echo "ERROR: could not auto-detect instance ID for host $VAST_HOST. Set VAST_INSTANCE_ID explicitly." >&2
      exit 1
    fi
    echo "Auto-detected VAST_INSTANCE_ID=$VAST_INSTANCE_ID for host $VAST_HOST"
  fi
  echo "Destroying instance $VAST_INSTANCE_ID..."
  # -y skips the interactive "Are you sure?" prompt
  VAST_API_KEY="$VAST_AI_API_KEY" vastai destroy instance "$VAST_INSTANCE_ID" -y
}

case "$STEP" in
  1) step_1 ;;
  2) step_2 ;;
  3) step_3 ;;
  4) step_4 ;;
  4-status) step_4_status ;;
  4-wait) step_4_wait ;;
  4-health) step_4_health ;;
  5) step_5 ;;
  6) step_6 ;;
  all) step_1 && step_2 && step_3 && step_4 && HEALTH_AUTO_KILL=true step_4_health && step_4_wait && step_5 ;;
  *) echo "Unknown STEP=$STEP. Use 1|2|3|4|4-status|4-wait|4-health|5|6|all." >&2; exit 2 ;;
esac
