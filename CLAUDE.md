# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A LeRobot imitation-learning project for an SO-101 follower + leader pair. The current task is `auto_chef/push_square_into_square` (push-T-style: push a small square into a larger one). The repo itself is **not a Python package** — it's a thin layer of bash + Python scripts (`scripts/`) wrapping the upstream `lerobot` CLIs (`lerobot-record`, `lerobot-train`, `lerobot-teleoperate`, `lerobot-calibrate`) that the local venv provides. There is no `pyproject.toml`, no test suite, no linter. Don't invent one.

## Environment

- **Python venv**: `./venv` (Python 3.12 — Py3.14 is incompatible with draccus and is preserved only as `venv_py314_broken/` for reference; don't use it). Every script `source`s `venv/bin/activate` itself, so you don't need to activate it manually before running a script.
- **Hardware** (see `robot_ports.txt` for the canonical record): leader `/dev/cu.usbmodem5A680096771`, follower `/dev/cu.usbmodem58FA0963261`. Cameras: a single workspace USB cam at OpenCV index 0, exposed as `top` at 640×480 @ 30 fps. The previously-used arm-mounted `front` cam was removed because it wasn't providing useful environmental context. With only one USB cam plugged in, the Mac's built-in FaceTime cam now sits at index 1 — verify before recording (a fresh snapshot of every detected index lives under `outputs/captured_images/probe_idx*.png`).
- **The venv has hand-patched lerobot** (most importantly a batched-backbone forward pass in `policies/act/modeling_act.py`, marker comment `# auto-chef patch`, and several keyboard / record-loop fixes). `pip install --force-reinstall lerobot` wipes these. Don't reinstall lerobot without warning the user and re-applying — `scripts/train_cloud.sh` step 2 rsyncs the patched files onto the remote box, which is the source of truth for what's patched.

## Pipeline overview

The work loop is **record → train on cloud → rsync checkpoint back → deploy/eval on robot**. Each phase is one script with env-var overrides; understand the phase boundaries before editing.

### 1. Record (local, on the Mac)

- `scripts/record.sh` — single batch. Env vars: `NUM_EPISODES` (5), `EPISODE_TIME` (30s), `RESET_TIME` (10s), `REPO_ID`, `TASK_DESC`, plus mutually-exclusive `FRESH=true` (wipes dataset first) / `RESUME=true` (appends to existing).
- `scripts/record_5_batches.sh`, `scripts/record_6_batches.sh` — wrappers that pause between batches so the user can rest. Default `FRESH=true`; pass `FRESH=false` to continue an existing dataset.
- `scripts/teleoperate.sh` — teleop with both cameras + `--display_data=true` (rerun visualizer). Used before recording to sanity-check cameras.
- `scripts/calibrate_{leader,follower}.sh` — one-time motor calibration.

**Datasets are local-only** (`--dataset.push_to_hub=false`). They live at `~/.cache/huggingface/lerobot/<repo_id>/` (so `auto_chef/push_square_into_square` → `~/.cache/huggingface/lerobot/auto_chef/push_square_into_square/`). Every lerobot call must pass `--dataset.root=<that path>` or lerobot hits the HF Hub and 401s.

Note: the existing `auto_chef/push_square_into_square` dataset (63 episodes, 37,991 frames) was recorded with both cameras — its `info.json` declares `observation.images.top` AND `observation.images.front`. You cannot `RESUME` into it with single-cam observations (schema mismatch), and the trained ACT checkpoints under `outputs/train/` won't accept single-cam input either. Single-cam recording requires a new `REPO_ID` (or wiping the old dataset), and then a fresh training run.

### 2. Cloud training (vast.ai)

`scripts/train_cloud.sh` is the standard workflow — invoked for nearly every training run, not a one-off. Numbered steps: `STEP=1` connectivity → `2` install lerobot + rsync patches → `3` rsync dataset up → `4` launch detached `lerobot-train` (nohup, pid + exit_code in `/root/runs/$RUN_NAME/`) → `4-status` / `4-wait` / `4-health` → `5` rsync checkpoint back → `6` destroy instance. `STEP=all` runs 1→2→3→4→4-health→4-wait→5 in sequence; destroy (`STEP=6`) is **always separate** and must run even if eval fails afterwards.

Key env vars: `VAST_HOST`, `VAST_PORT`, `VAST_USER` (instances are ephemeral — always re-prompt the user for current host/port), `RUN_NAME` (date-stamped by default), `STEPS`, `BATCH_SIZE`, `VISION_BACKBONE` (default `convnext_atto`). For resuming a preempted run: pass the SAME `RUN_NAME` plus `RESUME=true`.

Known constraints baked into the script (don't try to "fix" them):
- `BATCH_SIZE=16` default — RTX 4090 OOMs at 64 for ACT.
- Skip `pip install --upgrade pip` — vast.ai's Debian-packaged pip 24.0 errors out.
- `--output_dir` must not pre-exist for fresh runs; the script splits run metadata (`/root/runs/$RUN_NAME`) from the lerobot output dir (`/root/outputs/train/$RUN_NAME`) so the latter can stay untouched until lerobot creates it.
- The vastai CLI wants `VAST_API_KEY`; the user stores their key as `VAST_AI_API_KEY` in `~/.zshrc`. Step 6 does the translation. Subshells you spawn don't inherit user zshrc env — source it or extract the key inline; never echo the literal key.

`scripts/check_training_health.py` is rsync'd to the remote in step 2 and run by `STEP=4-health` to detect dataloader-bound runs (averages `data_s / updt_s` from the train log; exits 1 if ratio ≥ 2.0 over last 5 step lines). In `STEP=all`, `HEALTH_AUTO_KILL=true` kills the training pid on bad ratios.

### 3. Deploy and evaluate

- `scripts/deploy_scratch.sh` — runs a trained policy on the robot via `lerobot-record` (with `--policy.path`). Wipes the rollout dataset each run. Env vars: `POLICY_PATH`, `NUM_EPISODES`, `N_ACTION_STEPS`, `FPS`, `CAMERA_FPS`. **If `N_ACTION_STEPS > 1` the script auto-sets `temporal_ensemble_coeff=null`** — ACT requires that pairing (config check in `configuration_act.py:139`).
- `scripts/eval_openloop.py` — feeds recorded observations through a policy and reports per-joint RMSE vs recorded actions. This is the diagnostic to use when "is closed-loop failing because the model didn't fit, or because of deploy-loop / rate issues?" comes up. Env vars: `POLICY_PATH`, `REPO_ID`, `DEVICE` (default `mps`).
- `scripts/eval_curve.sh <run_dir>` — runs `eval_openloop.py` against every numbered checkpoint and prints an RMSE-vs-step table to spot convergence plateaus.

### 4. Benchmarks (latency attribution)

`scripts/bench_{camera,robot,policy,loop,deploy,policy_breakdown,act_backbone,backbone_swap}.py` — standalone latency probes (`MODE=raw|deploy` for `bench_policy.py`; `BACKBONE=...` for `bench_act_backbone.py`). All read `POLICY_PATH` from env. Used when the deploy loop misses its frame budget.

## Camera / FPS gotcha

The OpenCV camera natively only supports 30 fps. To run the deploy loop slower than the camera, set `CAMERA_FPS=30` and `FPS=10` separately — lerobot supports different camera and dataset fps. Don't try to request a non-30 camera fps; the device errors out.

## Where things live

- `outputs/train/<run_name>/checkpoints/last/pretrained_model/` — trained policies (rsync'd back from cloud).
- `outputs/captured_images/` — snapshots from `bench_camera.py` / `view_cameras.py`.
- `~/.cache/huggingface/lerobot/<repo_id>/` — datasets (not in this repo).
- `scripts/` — everything you run; flat directory, no subpackages.

## Conventions when editing scripts

- Every script reads its tunable values from env vars with `${VAR:-default}` and documents them in a header comment block. Match that pattern.
- Bash scripts `set -e` and `source venv/bin/activate` as their first non-comment lines.
- Don't hardcode the absolute repo path in new scripts — most existing ones do `cd "$(dirname "$0")/.."` or accept a path from env. The lerobot path inside the venv (`venv/lib/python3.12/site-packages/lerobot`) is referenced absolutely in `train_cloud.sh` because the patched files there are the source of truth that gets rsync'd to the remote; don't refactor that path away without thinking about the patch-sync flow.
