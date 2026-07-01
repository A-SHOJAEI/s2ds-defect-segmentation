# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""DINOv3 ViT-L/16 (timm Eva, lvd1689m) + multi-scale fusion segmentation head.

DINOv3 in timm is an `Eva` module (5 prefix tokens = CLS + 4 registers, patch 16). It does
NOT expose get_intermediate_layers; we use the timm-universal `forward_intermediates(...,
output_fmt='NCHW', intermediates_only=True)` which strips prefix tokens and returns dense
(B, C, gh, gw) maps. MUST run bf16 (fp16 NaNs).

Head: concat 4 evenly-spaced intermediate feature maps -> 1x1 fuse -> 3x3 conv -> classifier,
bilinearly upsampled to the input resolution. (A real conv decoder over multi-scale ViT
features, not a single linear probe.)
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

DINOV3_L = "vit_large_patch16_dinov3.lvd1689m"


class DINOv3MultiScaleSeg(nn.Module):
    def __init__(self, num_classes: int, *, image_size: int = 768, n_layers: int = 4,
                 freeze_backbone: bool = False, hid: int = 512, drop_path: float = 0.0,
                 pretrained: bool = True, plain_head: bool = False):
        super().__init__()
        self.patch = 16
        self.plain_head = bool(plain_head)
        self.backbone = timm.create_model(
            DINOV3_L, pretrained=pretrained, num_classes=0,
            img_size=image_size, dynamic_img_size=True, drop_path_rate=drop_path)
        self.embed_dim = self.backbone.embed_dim                 # 1024
        depth = len(self.backbone.blocks)                        # 24
        if self.plain_head:
            # ABLATION: only the final block's features (single scale), 1x1 linear classifier.
            self.take = [depth - 1]
        else:
            self.take = sorted({int(round(i)) for i in
                                torch.linspace(depth // 2, depth - 1, n_layers).tolist()})
        self.n_layers = len(self.take)
        self.freeze_backbone = bool(freeze_backbone)
        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

        in_ch = self.embed_dim * self.n_layers
        if self.plain_head:
            # plain linear probe: single 1x1 conv from last-layer features -> classes
            self.head = nn.Conv2d(in_ch, num_classes, 1)
        else:
            self.head = nn.Sequential(
                nn.Conv2d(in_ch, hid, 1, bias=False), nn.BatchNorm2d(hid), nn.GELU(),
                nn.Conv2d(hid, hid, 3, padding=1, bias=False), nn.BatchNorm2d(hid), nn.GELU(),
                nn.Dropout2d(0.1),
                nn.Conv2d(hid, num_classes, 1),
            )

    def _encode(self, x):
        feats = self.backbone.forward_intermediates(
            x, indices=self.take, norm=True, output_fmt="NCHW", intermediates_only=True)
        return torch.cat(feats, dim=1)                           # (B, C*n, gh, gw)

    def forward(self, x):
        h, w = x.shape[-2:]
        ph = (self.patch - h % self.patch) % self.patch
        pw = (self.patch - w % self.patch) % self.patch
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        if self.freeze_backbone:
            with torch.no_grad():
                feat = self._encode(x)
        else:
            feat = self._encode(x)
        feat = feat.float()                                      # head + loss in fp32
        logits = self.head(feat)
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        if ph or pw:
            logits = logits[..., :h, :w]
        return logits


def param_groups(model, *, backbone_lr: float, head_lr: float):
    bb, head = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (bb if n.startswith("backbone.") else head).append(p)
    groups = []
    if bb:
        groups.append({"params": bb, "lr": backbone_lr})
    if head:
        groups.append({"params": head, "lr": head_lr})
    return groups
