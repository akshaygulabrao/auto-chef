#!/usr/bin/env python
"""Mimic the deploy loop and time each phase.

Sends goal == observed state so the arm holds still.
Skips dataset writing and rerun logging; we are isolating the
robot+camera+policy core loop.
"""
import statistics
import time

import torch

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so_follower import SOFollower

POLICY_PATH = "/Users/ox/AAworkspace/auto-chef/outputs/train/act_scratch/checkpoints/last/pretrained_model"
DEVICE = "mps"
WARMUP = 10
N = 200


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()


cfg = SO101FollowerConfig(
    port="/dev/cu.usbmodem58FA0963261",
    id="auto_chef_follower",
    cameras={"top": OpenCVCameraConfig(index_or_path=0, width=640, height=480, fps=30)},
)
robot = SOFollower(cfg)
robot.connect()

policy = ACTPolicy.from_pretrained(POLICY_PATH).to(DEVICE)
policy.eval()
policy.reset()
print(f"loaded policy on {DEVICE}, n_action_steps={policy.config.n_action_steps}")


def to_obs_tensor(obs_dict):
    img = torch.from_numpy(obs_dict["top"]).to(DEVICE)  # HWC uint8
    img = img.permute(2, 0, 1).float().unsqueeze(0) / 255.0  # 1xCxHxW
    state_keys = sorted(k for k in obs_dict if k.endswith(".pos"))
    state = torch.tensor([obs_dict[k] for k in state_keys], device=DEVICE).float().unsqueeze(0)
    return {"observation.images.top": img, "observation.state": state}


for _ in range(WARMUP):
    obs_dict = robot.get_observation()
    batch = to_obs_tensor(obs_dict)
    action_t = policy.select_action(batch)
    sync()

obs_ms, prep_ms, infer_ms, send_ms, total_ms = [], [], [], [], []

for _ in range(N):
    t_start = time.perf_counter()

    t0 = time.perf_counter()
    obs_dict = robot.get_observation()
    obs_ms.append((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    batch = to_obs_tensor(obs_dict)
    sync()
    prep_ms.append((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    action_t = policy.select_action(batch)
    sync()
    infer_ms.append((time.perf_counter() - t0) * 1000)

    # Build send_action payload from current pos so the arm does not move.
    hold = {k: v for k, v in obs_dict.items() if k.endswith(".pos")}

    t0 = time.perf_counter()
    robot.send_action(hold)
    send_ms.append((time.perf_counter() - t0) * 1000)

    total_ms.append((time.perf_counter() - t_start) * 1000)

robot.disconnect()


def report(label, samples):
    s = sorted(samples)
    n = len(s)
    mean = statistics.mean(samples)
    print(f"{label}: mean={mean:6.2f}ms p50={s[n // 2]:6.2f} p95={s[int(n * 0.95)]:6.2f} max={max(s):6.2f}")


report("get_observation       ", obs_ms)
report("preprocess to MPS     ", prep_ms)
report("policy.select_action  ", infer_ms)
report("send_action           ", send_ms)
report("TOTAL per step        ", total_ms)
print(f"\nLoop rate: {1000 / statistics.mean(total_ms):.1f} Hz")
