"""Per-section breakdown of ACT inference latency on Mac MPS.

Wraps each interesting submodule of the loaded ACTPolicy with a
synchronized timer and runs N forwards of a fake on-device observation.
Reports mean per-section time plus an "(unattributed)" bucket for the
glue (einops rearranges, torch.cat, Python overhead).

Synchronizing around every module serializes the GPU queue, which is
exactly what we want for attribution — we're measuring *where* the work
goes, not the raw throughput.
"""

import os
import statistics
import time
from collections import defaultdict

import torch

from lerobot.policies.act.modeling_act import ACTPolicy

POLICY_PATH = os.environ.get(
    "POLICY_PATH",
    "/Users/ox/AAworkspace/auto-chef/outputs/train/act_cloud_20260430_1733/checkpoints/last/pretrained_model",
)
DEVICE = os.environ.get("DEVICE", "mps")
COMPILE = os.environ.get("COMPILE", "false").lower() == "true"
COMPILE_MODE = os.environ.get("COMPILE_MODE", "reduce-overhead")
WARMUP = 10
N = 100


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()
    elif DEVICE == "cuda":
        torch.cuda.synchronize()


def time_module(name: str, module: torch.nn.Module, store: dict):
    orig_forward = module.forward

    def timed_forward(*args, **kwargs):
        sync()
        t0 = time.perf_counter()
        out = orig_forward(*args, **kwargs)
        sync()
        store[name].append((time.perf_counter() - t0) * 1000)
        return out

    module.forward = timed_forward


def main() -> int:
    policy = ACTPolicy.from_pretrained(POLICY_PATH)
    policy.to(DEVICE).eval()
    if COMPILE:
        targets = os.environ.get("COMPILE_TARGETS", "backbone").split(",")
        for t in targets:
            mod = getattr(policy.model, t.strip())
            setattr(policy.model, t.strip(), torch.compile(mod, mode=COMPILE_MODE))
        print(f"torch.compile applied (mode={COMPILE_MODE}) to: {targets}")
    print(f"loaded policy on {DEVICE}, n_action_steps={policy.config.n_action_steps}, compile={COMPILE}")

    m = policy.model
    times: dict[str, list[float]] = defaultdict(list)

    time_module("backbone (ResNet18 layer4)", m.backbone, times)
    time_module("img_feat_proj (1x1 conv)", m.encoder_img_feat_input_proj, times)
    time_module("cam_pos_embed (sinusoidal 2D)", m.encoder_cam_feat_pos_embed, times)
    if hasattr(m, "encoder_robot_state_input_proj"):
        time_module("robot_state_proj", m.encoder_robot_state_input_proj, times)
    time_module("latent_proj", m.encoder_latent_input_proj, times)
    time_module("encoder (4-layer)", m.encoder, times)
    time_module("decoder (1-layer)", m.decoder, times)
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

    totals: list[float] = []
    for _ in range(N):
        with torch.no_grad():
            policy.reset()
            sync()
            t0 = time.perf_counter()
            policy.select_action(obs)
            sync()
            totals.append((time.perf_counter() - t0) * 1000)

    mean_total = statistics.mean(totals)
    p95 = sorted(totals)[int(0.95 * len(totals))]
    print(f"\nTotal select_action: mean={mean_total:.2f} ms  p95={p95:.2f} ms  ({1000/mean_total:.1f} Hz)")
    print(f"\nPer-section (mean ms over {N} forwards), sorted:")
    attributed = 0.0
    for name, samples in sorted(times.items(), key=lambda x: -statistics.mean(x[1])):
        mean = statistics.mean(samples)
        attributed += mean
        print(f"  {name:32s}  {mean:7.2f} ms   ({mean/mean_total*100:5.1f}%)")
    other = mean_total - attributed
    print(f"  {'(unattributed: einops/cat/etc.)':32s}  {other:7.2f} ms   ({other/mean_total*100:5.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
