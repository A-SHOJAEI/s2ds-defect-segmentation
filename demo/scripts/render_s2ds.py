# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Render S2DS defect-segmentation contact sheets from the REAL fine-tuned DINOv3-L checkpoint —
image -> model prediction -> ground truth -> error map, mirroring the 3D fronts' demo. Every colour is a
direct lookup from the model's argmax on the held-out test image (no hand-editing). capture-ml env.

    python make_defect_contact_sheet.py [n_images] [out_dir]
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

import s2ds_data as D
from model import DINOv3MultiScaleSeg

CKPT = "/home/alireza/s2ds_sota/runs/dinov3l_full_best.pt"
# readable display palette (NOT the raw GT color code, which uses white for crack)
PALETTE = np.array([
    [235, 235, 235],   # 0 background
    [220, 30, 40],     # 1 crack
    [245, 150, 30],    # 2 spalling
    [140, 75, 25],     # 3 corrosion
    [40, 185, 205],    # 4 efflorescence
    [45, 170, 70],     # 5 vegetation
    [150, 60, 200],    # 6 control_point
], np.uint8)


def _load_model():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    args = ck["args"] if isinstance(ck["args"], dict) else vars(ck["args"])
    model = DINOv3MultiScaleSeg(num_classes=D.NUM_CLASSES, image_size=args.get("crop", 768),
                                plain_head=bool(args.get("plain_head")), pretrained=False)
    model.load_state_dict(ck["ema"], strict=True)
    return model.cuda().eval()


@torch.no_grad()
def _predict(model, img_rgb):
    x = D.S2DSDataset.__new__(D.S2DSDataset)._normalize(img_rgb)[None].cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x)
    return logits.float().argmax(1)[0].cpu().numpy().astype(np.uint8)


def _colorize(ids, base_gray):
    """Class colors over a desaturated image so context stays visible; background keeps the gray image."""
    out = base_gray.copy()
    for c in range(1, D.NUM_CLASSES):
        m = ids == c
        out[m] = (0.35 * base_gray[m] + 0.65 * PALETTE[c]).astype(np.uint8)
    return out


def _present_miou(pred, gt):
    ious = []
    for c in range(D.NUM_CLASSES):
        g, p = gt == c, pred == c
        if not g.any():
            continue
        inter = (g & p).sum()
        union = (g | p).sum()
        ious.append(inter / union if union else 0.0)
    return float(np.mean(ious)) if ious else 0.0


def _sheet(img, pred, gt, out_path, title):
    gray = np.repeat(np.mean(img, 2, keepdims=True), 3, 2).astype(np.uint8)
    valid = gt != D.IGNORE_ID
    err = np.full((*gt.shape, 3), 235, np.uint8)                 # gray = background/ignore
    defect = valid & ((gt > 0) | (pred > 0))
    err[defect & (pred == gt)] = [45, 170, 70]                  # correct = green
    err[defect & (pred != gt)] = [220, 30, 40]                  # wrong = red
    panels = [("1. Test image", img), ("2. Model prediction", _colorize(pred, gray)),
              ("3. Ground truth", _colorize(gt, gray)), ("4. Error (green=correct, red=wrong)", err)]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.6))
    for ax, (t, im) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(t, fontsize=12)
        ax.axis("off")
    handles = [mpatches.Patch(color=PALETTE[c] / 255, label=D.CLASS_NAMES[c]) for c in range(D.NUM_CLASSES)]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=10, frameon=False)
    fig.suptitle(title, fontsize=14, weight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(out_path, dpi=95, bbox_inches="tight")
    plt.close(fig)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "/home/alireza/publish/construction-perception/demo/contact_sheets"
    import os
    os.makedirs(out_dir, exist_ok=True)
    model = _load_model()
    pairs = D.list_split("test")
    # rank test images by defect abundance + variety, pick the most illustrative; ALWAYS include the
    # crack-richest image (crack is the signature, hardest class — it must be represented in the demo)
    scored, crack = [], []
    for img_p, lab_p in pairs:
        gt = D.lab2class(D._read_rgb(lab_p))
        defect_frac = float((gt > 0).mean())
        variety = len(set(np.unique(gt)) - {0})
        scored.append((variety + defect_frac, img_p, lab_p))
        crack.append((float((gt == 1).mean()), img_p, lab_p))
    scored.sort(reverse=True)
    crack.sort(reverse=True)
    chosen, seen = [], set()
    for _, img_p, lab_p in ([crack[0]] + scored):     # crack image first, then the abundant/varied ones
        if img_p in seen:
            continue
        seen.add(img_p)
        chosen.append((img_p, lab_p))
        if len(chosen) >= n:
            break
    made = []
    for img_p, lab_p in chosen:
        stem = os.path.splitext(os.path.basename(img_p))[0]
        img = D._read_rgb(img_p)
        gt = D.boundary_tolerance(D.lab2class(D._read_rgb(lab_p)))
        pred = _predict(model, img)
        miou = _present_miou(pred, gt)
        present = ", ".join(D.CLASS_NAMES[c] for c in sorted(set(np.unique(gt)) - {0, D.IGNORE_ID}))
        out_path = os.path.join(out_dir, f"s2ds_{stem}_contact_sheet.jpg")
        _sheet(img, pred, gt, out_path,
               f"S2DS {stem} | DINOv3-L defect seg | per-image present-class mIoU {miou:.3f} | "
               f"defects: {present}  (test-set headline 0.8436, +18 vs SOTA)")
        made.append(out_path)
        print(f"  {out_path}  (mIoU {miou:.3f}, {present})")
    print(f"done: {len(made)} S2DS contact sheets")


if __name__ == "__main__":
    main()
