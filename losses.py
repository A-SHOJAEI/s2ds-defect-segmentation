# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Class-balanced focal + dice loss for S2DS (ignore band id=7).

Focal CE with inverse-frequency^power class weights (rare/thin: crack, control_point) +
multiclass soft Dice (excludes background). Ignores pixels labeled IGNORE_ID.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def class_weights_from_counts(counts, *, power: float = 0.5, min_w: float = 0.5,
                              max_w: float = 8.0) -> torch.Tensor:
    counts = np.asarray(counts, np.float64)
    freq = counts / max(counts.sum(), 1.0)
    w = np.where(freq > 0, (1.0 / np.maximum(freq, 1e-8)) ** power, 1.0)
    w = w / w.mean()
    w = np.clip(w, min_w, max_w)
    return torch.tensor(w, dtype=torch.float32)


class FocalDiceLoss(nn.Module):
    def __init__(self, *, num_classes: int, class_weights: torch.Tensor, ignore_index: int,
                 focal_gamma: float = 2.0, dice_weight: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.gamma = focal_gamma
        self.dice_weight = dice_weight
        self.register_buffer("cw", class_weights)

    def forward(self, logits, target):
        # focal CE
        ce = F.cross_entropy(logits, target, weight=self.cw, ignore_index=self.ignore_index,
                             reduction="none")
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma * ce)
        valid = (target != self.ignore_index)
        focal = focal[valid].mean() if valid.any() else focal.sum() * 0.0

        # soft dice (exclude background class 0), over valid pixels
        probs = logits.softmax(1)
        tgt = target.clone()
        tgt[~valid] = 0
        oh = F.one_hot(tgt, self.num_classes).permute(0, 3, 1, 2).float()
        vmask = valid.unsqueeze(1).float()
        probs = probs * vmask
        oh = oh * vmask
        dims = (0, 2, 3)
        inter = (probs * oh).sum(dims)
        denom = probs.sum(dims) + oh.sum(dims)
        dice = 1 - (2 * inter + 1) / (denom + 1)
        dice = dice[1:].mean()                       # exclude background
        return focal + self.dice_weight * dice
