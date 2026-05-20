#!/usr/bin/env python
"""Open-loop policy evaluation: feed each recorded observation into the
policy, compare predicted vs recorded actions. Tells you whether the model
fit the data, isolated from any deploy-loop / rate-mismatch issues.

  REPO_ID=auto_chef/push_square_into_square \
  POLICY_PATH=outputs/train/act_cloud_.../checkpoints/last/pretrained_model \
    python scripts/eval_openloop.py
"""
import os
import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.control_utils import predict_action

POLICY_PATH = os.environ.get(
    "POLICY_PATH",
    "/Users/ox/AAworkspace/auto-chef/outputs/train/act_cloud_20260430_1154/checkpoints/last/pretrained_model",
)
REPO_ID = os.environ.get("REPO_ID", "auto_chef/push_square_into_square")
DEVICE = os.environ.get("DEVICE", "mps")

policy = ACTPolicy.from_pretrained(POLICY_PATH).to(DEVICE).eval()
# Force fresh action every step so we test "given THIS obs, what does the model predict?"
policy.config.n_action_steps = 1

ds = LeRobotDataset(REPO_ID)
preprocessor, postprocessor = make_pre_post_processors(
    policy_cfg=policy.config,
    pretrained_path=POLICY_PATH,
    dataset_stats=ds.meta.stats,
    preprocessor_overrides={"device_processor": {"device": DEVICE}},
)

device = torch.device(DEVICE)
prev_ep = -1
errors = []
gts = []

for idx in range(len(ds)):
    sample = ds[idx]
    ep = int(sample["episode_index"])
    if ep != prev_ep:
        policy.reset()
        prev_ep = ep

    # Convert dataset tensors back to predict_action's expected format:
    # images as uint8 HWC numpy, state as float numpy.
    obs = {}
    for k, v in sample.items():
        if k.startswith("observation.images"):
            img = v if not torch.is_tensor(v) else v
            if torch.is_tensor(img):
                img = (img.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            obs[k] = img
        elif k.startswith("observation."):
            obs[k] = v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)

    pred = predict_action(
        observation=obs,
        policy=policy,
        device=device,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        use_amp=policy.config.use_amp,
        task=sample.get("task"),
        robot_type=None,
    )

    pred_np = pred.cpu().squeeze().numpy()
    gt_np = sample["action"].cpu().numpy()
    errors.append(pred_np - gt_np)
    gts.append(gt_np)

errors = np.asarray(errors)
gts = np.asarray(gts)
print(f"frames evaluated: {len(errors)} (across {prev_ep + 1} episodes)")
print()
print(f"{'joint':>5}  {'rmse':>8}  {'mean|gt|':>10}  {'rel rmse':>10}")
for j in range(errors.shape[1]):
    rmse = float(np.sqrt(np.mean(errors[:, j] ** 2)))
    mean_abs = float(np.mean(np.abs(gts[:, j])))
    rel = rmse / max(mean_abs, 1e-6)
    print(f"{j:>5d}  {rmse:>8.3f}  {mean_abs:>10.3f}  {rel:>9.1%}")
print()
print(f"overall RMSE: {float(np.sqrt(np.mean(errors ** 2))):.3f}")
