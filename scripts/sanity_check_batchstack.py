"""Sanity check: per-camera loop vs batched backbone pass produce identical tokens.

Reconstructs ACT's image-encoding pipeline (resnet18 + FrozenBatchNorm + pos_embed
+ 1x1 input proj) and runs the same fake 2-camera batch through both:
  (a) the upstream per-camera for-loop
  (b) the auto-chef batched torch.cat -> one backbone -> chunk path

Asserts the resulting token / pos_embed sequences match to ~fp32 precision.
"""

import einops
import torch
import torch.nn.functional as F
import torchvision
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops.misc import FrozenBatchNorm2d

from lerobot.policies.act.modeling_act import ACTSinusoidalPositionEmbedding2d

torch.manual_seed(0)

backbone_model = torchvision.models.resnet18(weights=None, norm_layer=FrozenBatchNorm2d)
backbone = IntermediateLayerGetter(backbone_model, return_layers={"layer4": "feature_map"})

DIM_MODEL = 512
img_proj = torch.nn.Conv2d(backbone_model.fc.in_features, DIM_MODEL, kernel_size=1)
pos_embed = ACTSinusoidalPositionEmbedding2d(DIM_MODEL // 2)

# 2 cameras at recording resolution, batch=4
B = 4
batch_imgs = [torch.randn(B, 3, 480, 640), torch.randn(B, 3, 480, 640)]


def downsample(img):
    return F.interpolate(img, scale_factor=0.25, mode="bilinear", align_corners=False)


@torch.no_grad()
def per_camera_path(imgs_list):
    tokens, pe = [], []
    for img in imgs_list:
        img = downsample(img)
        cam_features = backbone(img)["feature_map"]
        cam_pos_embed = pos_embed(cam_features).to(dtype=cam_features.dtype)
        cam_features = img_proj(cam_features)
        cam_features = einops.rearrange(cam_features, "b c h w -> (h w) b c")
        cam_pos_embed = einops.rearrange(cam_pos_embed, "b c h w -> (h w) b c")
        tokens.extend(list(cam_features))
        pe.extend(list(cam_pos_embed))
    return torch.stack(tokens), torch.stack(pe)


@torch.no_grad()
def batched_path(imgs_list):
    n = len(imgs_list)
    imgs = torch.cat([downsample(img) for img in imgs_list], dim=0)
    all_features = backbone(imgs)["feature_map"]
    # pos_embed returns (1, C, H, W) regardless of batch — compute once, reuse per camera.
    cam_pos_embed = pos_embed(all_features).to(dtype=all_features.dtype)
    cam_pos_embed = einops.rearrange(cam_pos_embed, "b c h w -> (h w) b c")
    all_features = img_proj(all_features)
    tokens, pe = [], []
    for cf in all_features.chunk(n, dim=0):
        cf = einops.rearrange(cf, "b c h w -> (h w) b c")
        tokens.extend(list(cf))
        pe.extend(list(cam_pos_embed))
    return torch.stack(tokens), torch.stack(pe)


t_old, p_old = per_camera_path(batch_imgs)
t_new, p_new = batched_path(batch_imgs)

print(f"tokens shape:    old {tuple(t_old.shape)}  new {tuple(t_new.shape)}")
print(f"pos_embed shape: old {tuple(p_old.shape)}  new {tuple(p_new.shape)}")
print(f"tokens max abs diff:    {(t_old - t_new).abs().max().item():.2e}")
print(f"pos_embed max abs diff: {(p_old - p_new).abs().max().item():.2e}")

ok_t = torch.allclose(t_old, t_new, atol=1e-5)
ok_p = torch.allclose(p_old, p_new, atol=1e-5)
print(f"tokens allclose (atol=1e-5):    {ok_t}")
print(f"pos_embed allclose (atol=1e-5): {ok_p}")

assert ok_t and ok_p, "Mismatch — batched path is not equivalent to per-camera loop."
print("OK — batched path matches per-camera loop.")
