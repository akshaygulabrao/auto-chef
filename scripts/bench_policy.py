#!/usr/bin/env python
"""Measure ACT inference latency through the deployment path.

Mirrors lerobot-record's per-step pipeline as closely as possible:
- uint8 numpy camera frames (shape HWC, like cv2)
- float numpy joint state
- predict_action(observation, policy, device, preprocessor, postprocessor, ...)
  which does CPU→device transfer, normalization, model forward, and action
  unnormalization — matching exactly what runs every control step in deploy.

Set MODE=raw to time policy.select_action() with already-on-device tensors
(the old "model only" benchmark) for comparison.
"""
import os
import statistics
import time

import numpy as np
import torch

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.control_utils import predict_action

POLICY_PATH = os.environ.get(
    "POLICY_PATH",
    "/Users/ox/AAworkspace/auto-chef/outputs/train/act_cloud_20260430_1154/checkpoints/last/pretrained_model",
)
DEVICE = os.environ.get("DEVICE", "mps")
CAMERA_KEYS = os.environ.get("CAMERA_KEYS", "top").split(",")
N_ACTION_STEPS = int(os.environ.get("N_ACTION_STEPS", "0"))  # 0 = leave as-loaded
MODE = os.environ.get("MODE", "deploy")  # deploy = full pipeline; raw = model only
WARMUP = 10
N = 300


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()
    elif DEVICE == "cuda":
        torch.cuda.synchronize()


policy = ACTPolicy.from_pretrained(POLICY_PATH).to(DEVICE)
policy.eval()
if N_ACTION_STEPS > 0:
    policy.config.n_action_steps = N_ACTION_STEPS
    if N_ACTION_STEPS > 1:
        policy.config.temporal_ensemble_coeff = None
print(f"loaded ACT policy, n_action_steps={policy.config.n_action_steps}, "
      f"temporal_ensemble_coeff={policy.config.temporal_ensemble_coeff}, mode={MODE}")

device = torch.device(DEVICE)


def make_obs_numpy():
    """Match what robot.get_observation + build_dataset_frame returns:
    images as uint8 HWC numpy, state as float32 numpy."""
    obs = {}
    for k in CAMERA_KEYS:
        obs[f"observation.images.{k}"] = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
    obs["observation.state"] = np.zeros(6, dtype=np.float32)
    return obs


def make_obs_tensor():
    obs = {f"observation.images.{k}": torch.zeros(1, 3, 480, 640, device=DEVICE) for k in CAMERA_KEYS}
    obs["observation.state"] = torch.zeros(1, 6, device=DEVICE)
    return obs


if MODE == "deploy":
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=POLICY_PATH,
        preprocessor_overrides={"device_processor": {"device": DEVICE}},
    )

    def call_once():
        return predict_action(
            observation=make_obs_numpy(),
            policy=policy,
            device=device,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            use_amp=policy.config.use_amp,
            task=None,
            robot_type=None,
        )
else:  # raw
    def call_once():
        return policy.select_action(make_obs_tensor())


# Warmup
for _ in range(WARMUP):
    policy.reset()
    call_once()
sync()

# Heavy: reset queue every call so each iteration runs the full forward.
heavy_ms = []
for _ in range(30):
    policy.reset()
    sync()
    t0 = time.perf_counter()
    call_once()
    sync()
    heavy_ms.append((time.perf_counter() - t0) * 1000)

# Amortized: don't reset; queue pops dominate, heavy call once per chunk.
policy.reset()
amort_ms = []
for _ in range(N):
    sync()
    t0 = time.perf_counter()
    call_once()
    sync()
    amort_ms.append((time.perf_counter() - t0) * 1000)


def report(label, samples):
    s = sorted(samples)
    n = len(s)
    mean = statistics.mean(samples)
    print(f"{label}: n={n}")
    print(f"  mean: {mean:6.2f} ms  ({1000/mean:6.1f} Hz)")
    print(f"  p50:  {s[n // 2]:6.2f} ms")
    print(f"  p95:  {s[int(n * 0.95)]:6.2f} ms")
    print(f"  max:  {max(s):6.2f} ms")


report("heavy forward (queue empty)", heavy_ms)
report("amortized select_action     ", amort_ms)
