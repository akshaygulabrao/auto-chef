#!/usr/bin/env python
"""Run open-loop eval across multiple checkpoints to see how each joint's RMSE
evolves with training. Uses the same random subset of frames for each
checkpoint so noise is consistent across runs.

  RUN_NAME=act_cloud_20260430_1733 python scripts/eval_sweep.py
"""
import os
import random
import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.control_utils import predict_action

RUN_NAME = os.environ.get("RUN_NAME", "act_cloud_20260430_1733")
CHECKPOINTS = os.environ.get("CHECKPOINTS", "006000,014000,022000,030000,038000,046000,054000").split(",")
N_FRAMES = int(os.environ.get("N_FRAMES", "2000"))
REPO_ID = os.environ.get("REPO_ID", "auto_chef/push_square_into_square")
DEVICE = os.environ.get("DEVICE", "mps")
SEED = 42

CKPT_ROOT = f"/Users/ox/AAworkspace/auto-chef/outputs/train/{RUN_NAME}/checkpoints"

ds = LeRobotDataset(REPO_ID)
random.seed(SEED)
all_indices = list(range(len(ds)))
random.shuffle(all_indices)
sample_indices = sorted(all_indices[:N_FRAMES])

print(f"Evaluating {len(CHECKPOINTS)} checkpoints on {N_FRAMES} frames (seed={SEED})")
print()

results = {}

for ckpt in CHECKPOINTS:
    ckpt_path = f"{CKPT_ROOT}/{ckpt}/pretrained_model"
    if not os.path.isdir(ckpt_path):
        print(f"SKIP {ckpt}: not found")
        continue
    policy = ACTPolicy.from_pretrained(ckpt_path).to(DEVICE).eval()
    policy.config.n_action_steps = 1
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=ckpt_path,
        dataset_stats=ds.meta.stats,
        preprocessor_overrides={"device_processor": {"device": DEVICE}},
    )
    device = torch.device(DEVICE)

    errors = []
    gts = []

    for idx in sample_indices:
        sample = ds[idx]
        # Reset before every call so the TE queue doesn't pollute across
        # non-consecutive sampled frames. Each frame becomes an independent
        # open-loop test: "given just this observation, what action?"
        policy.reset()

        obs = {}
        for k, v in sample.items():
            if k.startswith("observation.images"):
                if torch.is_tensor(v):
                    img = (v.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
                else:
                    img = v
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
    rmse_per_joint = np.sqrt(np.mean(errors ** 2, axis=0))
    mean_abs_gt = np.mean(np.abs(gts), axis=0)
    rel_per_joint = rmse_per_joint / np.maximum(mean_abs_gt, 1e-6)
    overall = float(np.sqrt(np.mean(errors ** 2)))
    results[ckpt] = {"rmse": rmse_per_joint, "rel": rel_per_joint, "overall": overall}
    print(f"step={int(ckpt):6d}  overall={overall:5.2f}  per-joint rel: " +
          " ".join(f"j{j}={rel_per_joint[j]:.1%}" for j in range(len(rel_per_joint))))

print()
print("Summary table (rel RMSE per joint):")
print(f"{'step':>8}  " + "  ".join(f"j{j:>5d}" for j in range(6)) + "  overall")
for ckpt, r in results.items():
    rels = "  ".join(f"{r['rel'][j]:>6.1%}" for j in range(6))
    print(f"{int(ckpt):>8d}  {rels}  {r['overall']:>6.2f}")
