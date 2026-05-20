"""Compare backbone forward latency on MPS at our deploy input shape.

Stacks 2 cameras (matching the ACT batch-stack patch) at 640x480 and times
the backbone forward only — no transformer, no projections. Lets us decide
which backbone is worth integrating into ACT before doing the surgery.
"""
import os
import statistics
import time

import timm
import torch
import torchvision
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops.misc import FrozenBatchNorm2d

DEVICE = os.environ.get("DEVICE", "mps")
WARMUP = 10
N = 100
COMPILE = os.environ.get("COMPILE", "false").lower() == "true"


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()


def time_forward(name: str, model, x):
    if COMPILE:
        model = torch.compile(model)
    model.eval()
    with torch.no_grad():
        for _ in range(WARMUP):
            _ = model(x)
        sync()
        samples = []
        for _ in range(N):
            sync()
            t0 = time.perf_counter()
            out = model(x)
            sync()
            samples.append((time.perf_counter() - t0) * 1000)
        if isinstance(out, dict):
            shape = next(iter(out.values())).shape
        elif isinstance(out, (list, tuple)):
            shape = out[-1].shape
        else:
            shape = out.shape
        n_params = sum(p.numel() for p in model.parameters())
        print(
            f"  {name:30s}  mean={statistics.mean(samples):6.2f} ms  "
            f"p95={sorted(samples)[int(0.95*N)]:6.2f} ms  "
            f"params={n_params/1e6:5.1f}M  out={tuple(shape)}"
        )


def main() -> int:
    x = torch.rand(2, 3, 480, 640, device=DEVICE)  # 2 cameras batched
    print(f"Input: {tuple(x.shape)}, device={DEVICE}, compile={COMPILE}")
    print("Backbone forward latency:")

    # Baseline: ResNet18 layer4 (matches ACT's setup)
    rn18 = torchvision.models.resnet18(weights=None, norm_layer=FrozenBatchNorm2d).to(DEVICE)
    rn18_l4 = IntermediateLayerGetter(rn18, return_layers={"layer4": "feature_map"}).to(DEVICE)
    time_forward("resnet18 (layer4)", rn18_l4, x)

    # FastViT variants from timm. features_only=True returns the per-stage feature maps;
    # out_indices=(3,) keeps only the deepest stage to match ACT's layer4-style usage.
    for name in ("fastvit_t8", "fastvit_t12", "fastvit_s12"):
        try:
            m = timm.create_model(name, pretrained=False, features_only=True, out_indices=(3,)).to(DEVICE)
            time_forward(name, m, x)
        except Exception as e:  # noqa
            print(f"  {name:30s}  ERROR: {e}")

    # ConvNeXt comparison points
    for name in ("convnext_atto", "convnext_femto", "convnext_pico"):
        try:
            m = timm.create_model(name, pretrained=False, features_only=True, out_indices=(3,)).to(DEVICE)
            time_forward(name, m, x)
        except Exception as e:  # noqa
            print(f"  {name:30s}  ERROR: {e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
