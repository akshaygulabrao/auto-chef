"""Bench full-ACT inference latency with a configurable backbone.

Builds an *untrained* ACTPolicy directly from ACTConfig (no checkpoint load)
so we can swap `vision_backbone` freely. Random weights — fine for latency
attribution since the kernel paths are weight-independent.

  BACKBONE=resnet18 python scripts/bench_act_backbone.py
  BACKBONE=convnext_atto python scripts/bench_act_backbone.py
  BACKBONE=convnext_atto COMPILE_BACKBONE=true python scripts/bench_act_backbone.py
"""

import os
import statistics
import time
from collections import defaultdict

import torch

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

DEVICE = os.environ.get("DEVICE", "mps")
BACKBONE = os.environ.get("BACKBONE", "convnext_atto")
COMPILE_BACKBONE = os.environ.get("COMPILE_BACKBONE", "false").lower() == "true"
WARMUP = 10
N = 100


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()
    elif DEVICE == "cuda":
        torch.cuda.synchronize()


def time_module(name, module, store):
    orig = module.forward

    def timed(*a, **kw):
        sync()
        t0 = time.perf_counter()
        out = orig(*a, **kw)
        sync()
        store[name].append((time.perf_counter() - t0) * 1000)
        return out

    module.forward = timed


def main() -> int:
    cfg = ACTConfig(
        vision_backbone=BACKBONE,
        # No torchvision-style pretrained string for non-resnet; timm will load its own
        # default pretrained weights when this is non-None.
        pretrained_backbone_weights=None,
        n_action_steps=1,
        temporal_ensemble_coeff=0.01,
    )
    cfg.input_features = {
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
    }
    cfg.output_features = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(6,)),
    }
    cfg.normalization_mapping = {
        "VISUAL": NormalizationMode.IDENTITY,
        "STATE": NormalizationMode.IDENTITY,
        "ACTION": NormalizationMode.IDENTITY,
    }

    policy = ACTPolicy(config=cfg)
    policy.to(DEVICE).eval()

    if COMPILE_BACKBONE:
        policy.model.backbone = torch.compile(policy.model.backbone)
        print(f"torch.compile applied to backbone")

    print(f"backbone={BACKBONE}, compile_backbone={COMPILE_BACKBONE}, device={DEVICE}")

    m = policy.model
    times = defaultdict(list)
    time_module("backbone", m.backbone, times)
    time_module("img_feat_proj", m.encoder_img_feat_input_proj, times)
    time_module("cam_pos_embed", m.encoder_cam_feat_pos_embed, times)
    time_module("encoder", m.encoder, times)
    time_module("decoder", m.decoder, times)
    time_module("action_head", m.action_head, times)

    obs = {
        "observation.images.top": torch.rand(1, 3, 480, 640, device=DEVICE),
        "observation.state": torch.rand(1, 6, device=DEVICE),
    }

    for _ in range(WARMUP):
        with torch.no_grad():
            policy.reset()
            policy.select_action(obs)
    times.clear()

    totals = []
    for _ in range(N):
        with torch.no_grad():
            policy.reset()
            sync()
            t0 = time.perf_counter()
            policy.select_action(obs)
            sync()
            totals.append((time.perf_counter() - t0) * 1000)

    mean = statistics.mean(totals)
    p95 = sorted(totals)[int(0.95 * len(totals))]
    print(f"\nTotal select_action: mean={mean:.2f} ms  p95={p95:.2f} ms  ({1000/mean:.1f} Hz)")
    print(f"\nPer-section (mean ms over {N} forwards):")
    attributed = 0.0
    for name, samples in sorted(times.items(), key=lambda x: -statistics.mean(x[1])):
        s = statistics.mean(samples)
        attributed += s
        print(f"  {name:25s}  {s:6.2f} ms   ({s/mean*100:5.1f}%)")
    other = mean - attributed
    print(f"  {'(unattributed)':25s}  {other:6.2f} ms   ({other/mean*100:5.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
