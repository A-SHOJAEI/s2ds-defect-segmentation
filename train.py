# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Train DINOv3-L/16 + multi-scale fusion seg head on S2DS; eval on the OFFICIAL test split
with the author's exact metric (JaccardIndex num_classes=8, ignore_index=7).

bf16 autocast (fp16 NaNs on DINOv3). EMA weights for eval. Multi-scale+flip TTA at eval.
Reports test mIoU (all-7 and defect-only) + per-class IoU + crack ltIoU vs HMA SOTA ~0.66.
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

cv2.setNumThreads(0)        # avoid OpenCV fork-deadlock with DataLoader workers

import s2ds_data as D


def _worker_init(_):
    import cv2 as _c
    _c.setNumThreads(0)
from losses import FocalDiceLoss, class_weights_from_counts
from model import DINOv3MultiScaleSeg, param_groups

DEVICE = "cuda"
HMA_SOTA_MIOU = 0.66   # Benz & Rodehorst 2022 (HRNet-OCR + hierarchical multi-scale attn), S2DS test


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@torch.no_grad()
def tta_logits(model, x, scales, flip=True):
    b, _, h, w = x.shape
    accum, n = None, 0
    for s in scales:
        nh, nw = max(16, int(round(h * s))), max(16, int(round(w * s)))
        xs = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False) if (nh, nw) != (h, w) else x
        views = [False, True] if flip else [False]
        for fl in views:
            xi = torch.flip(xs, dims=[3]) if fl else xs
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(xi)
            lg = lg.float()
            if lg.shape[-2:] != (h, w):
                lg = F.interpolate(lg, size=(h, w), mode="bilinear", align_corners=False)
            p = lg.softmax(1)
            if fl:
                p = torch.flip(p, dims=[3])
            accum = p if accum is None else accum + p
            n += 1
    return (accum / n)


@torch.no_grad()
def evaluate(model, split, *, tta_scales, use_tta, collect_crack=False):
    """Fast mIoU eval (dataset-level confusion matrix). Optionally also returns the per-image
    binary crack pred/gt stacks so the (slow) line-tolerant IoU can be computed separately."""
    model.eval()
    ds = D.S2DSDataset(split, train=False)
    cm = np.zeros((D.NUM_CLASSES, D.NUM_CLASSES), np.float64)
    crack_preds, crack_trues = [], []
    for i in range(len(ds)):
        x, t = ds[i]
        x = x.unsqueeze(0).to(DEVICE)
        if use_tta:
            probs = tta_logits(model, x, tta_scales, flip=True)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                probs = model(x).float().softmax(1)
        pred = probs.argmax(1)[0].cpu().numpy().astype(np.uint8)
        tnp = t.numpy().astype(np.uint8)
        cm += D.confusion_from(pred.ravel(), tnp.ravel())
        if collect_crack:
            crack_preds.append((pred == 1).astype(np.uint8))
            crack_trues.append((tnp == 1).astype(np.uint8))
    iou = D.iou_from_confusion(cm)
    res = {
        "per_class_iou": {n: (None if np.isnan(v) else float(v)) for n, v in zip(D.CLASS_NAMES, iou)},
        "miou_all7": float(np.nanmean(iou)),
        "miou_defect_only": float(np.nanmean(iou[D.DEFECT_IDS])),
        "overall_acc": float(np.diag(cm).sum() / max(cm.sum(), 1)),
    }
    if collect_crack:
        res["_crack_P"] = np.stack(crack_preds)
        res["_crack_T"] = np.stack(crack_trues)
    return res


def crack_ltiou_from(res):
    """Compute the (slow) crack line-tolerant IoU from collected binary stacks."""
    P, T = res.pop("_crack_P"), res.pop("_crack_T")
    return {str(tol): D.ltiou_crack(P, T, tol) for tol in [0, 2, 4, 8, 16, 32]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--crop", type=int, default=768)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--backbone_lr", type=float, default=1e-5)
    ap.add_argument("--head_lr", type=float, default=3e-4)
    ap.add_argument("--freeze_backbone", action="store_true")
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cw_power", type=float, default=0.5)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--plain_head", action="store_true",
                    help="ablation: single last-layer feature + 1x1 linear head (no multiscale fusion)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="dinov3l_s2ds")
    ap.add_argument("--out", default="./runs")
    ap.add_argument("--class_counts", default="./train_class_counts.json",
                    help="JSON of per-class pixel counts on the train split (for inv-freq weights)")
    args = ap.parse_args()
    import os as _os
    _os.makedirs(args.out, exist_ok=True)
    import random as _random
    torch.manual_seed(args.seed); np.random.seed(args.seed); _random.seed(args.seed)
    tta_scales = [0.75, 1.0, 1.25, 1.5]

    log(f"=== {args.tag} | DINOv3-L/16 lvd1689m | crop={args.crop} bs={args.batch}x{args.accum} "
        f"ep={args.epochs} bb_lr={args.backbone_lr} head_lr={args.head_lr} "
        f"freeze={args.freeze_backbone} tta={args.tta} ===")

    counts = json.load(open(args.class_counts))
    cw = class_weights_from_counts(counts, power=args.cw_power).to(DEVICE)
    log("class weights: " + ", ".join(f"{n}={w:.2f}" for n, w in zip(D.CLASS_NAMES, cw.tolist())))

    tr = D.S2DSDataset("train", crop=args.crop, train=True)
    tl = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    drop_last=True, pin_memory=True, persistent_workers=False,
                    worker_init_fn=_worker_init)
    log(f"train images={len(tr)} steps/epoch={len(tl)}")

    model = DINOv3MultiScaleSeg(D.NUM_CLASSES, image_size=args.crop,
                                freeze_backbone=args.freeze_backbone, drop_path=0.1,
                                plain_head=args.plain_head).to(DEVICE)
    n_bb = sum(p.numel() for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad)
    n_hd = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad)
    log(f"trainable: backbone={n_bb/1e6:.1f}M head={n_hd/1e6:.1f}M")

    crit = FocalDiceLoss(num_classes=D.NUM_CLASSES, class_weights=cw, ignore_index=D.IGNORE_ID).to(DEVICE)
    opt = torch.optim.AdamW(param_groups(model, backbone_lr=args.backbone_lr, head_lr=args.head_lr),
                            weight_decay=0.05)
    total_steps = args.epochs * (len(tl) // args.accum)
    warmup = max(1, int(0.05 * total_steps))

    def lr_at(step):
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + np.cos(np.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    def ema_update():
        d = args.ema_decay
        with torch.no_grad():
            for e, m in zip(ema.parameters(), model.parameters()):
                e.mul_(d).add_(m.detach(), alpha=1 - d)
            for e, m in zip(ema.buffers(), model.buffers()):
                e.copy_(m)

    best = {"miou_all7": -1}
    gstep = 0
    for ep in range(args.epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        t0 = time.time()
        running = 0.0
        for it, (x, y) in enumerate(tl):
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            logits = model(x)
            loss = crit(logits, y) / args.accum
            loss.backward()
            running += loss.item() * args.accum
            if (it + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                ema_update(); gstep += 1
        log(f"epoch {ep+1}/{args.epochs} loss={running/max(1,len(tl)):.4f} "
            f"lr={sched.get_last_lr()[-1]:.2e} ({time.time()-t0:.0f}s) "
            f"mem={torch.cuda.max_memory_allocated()/1e9:.1f}GB")

        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            r = evaluate(ema, "val", tta_scales=tta_scales, use_tta=False)
            log(f"  [VAL ema] mIoU(all7)={r['miou_all7']:.4f} defect={r['miou_defect_only']:.4f} "
                f"per-class=" + " ".join(f"{k[:4]}:{(v or 0):.2f}" for k, v in r['per_class_iou'].items()))
            if r["miou_all7"] > best["miou_all7"]:
                best = r
                torch.save({"ema": ema.state_dict(), "args": vars(args), "val": r},
                           f"{args.out}/{args.tag}_best.pt")
                log(f"  -> saved best (val mIoU {r['miou_all7']:.4f})")

    # ---- FINAL: load best-val EMA, eval on official TEST. mIoU first (fast), then crack ltIoU. ----
    ckpt = torch.load(f"{args.out}/{args.tag}_best.pt", map_location=DEVICE, weights_only=False)
    ema.load_state_dict(ckpt["ema"])
    resfile = f"{args.out}/{args.tag}_result.json"

    def dump(out):
        json.dump(out, open(resfile, "w"), indent=2, default=str)

    log("=== FINAL TEST eval (best-val EMA) ===")
    test_notta = evaluate(ema, "test", tta_scales=tta_scales, use_tta=False, collect_crack=True)
    log(f"TEST (no TTA): mIoU(all7)={test_notta['miou_all7']:.4f} defect={test_notta['miou_defect_only']:.4f}")
    test_tta = evaluate(ema, "test", tta_scales=tta_scales, use_tta=True, collect_crack=True)
    log(f"TEST (TTA):    mIoU(all7)={test_tta['miou_all7']:.4f} defect={test_tta['miou_defect_only']:.4f}")

    out = {
        "tag": args.tag, "arch": "dinov3_vitl16_lvd1689m + multiscale-fusion head",
        "sota_target": {"method": "HMA (HRNet-OCR + hierarchical multi-scale attention), Benz&Rodehorst 2022",
                        "miou": HMA_SOTA_MIOU, "split": "S2DS official test (93 imgs)",
                        "metric": "JaccardIndex(num_classes=8, average=None, ignore_index=7), all-class mean"},
        "val_best": ckpt["val"],
        "test_no_tta": {k: v for k, v in test_notta.items() if not k.startswith("_")},
        "test_tta": {k: v for k, v in test_tta.items() if not k.startswith("_")},
        "beats_sota_all7": bool(test_tta["miou_all7"] > HMA_SOTA_MIOU),
        "args": vars(args),
    }
    dump(out)                                          # save mIoU result BEFORE the slow crack ltIoU
    log("=== per-class test IoU (TTA) ===")
    for k, v in test_tta["per_class_iou"].items():
        log(f"   {k:14s} {('%.4f'%v) if v is not None else 'n/a'}")
    log(f"=== RESULT: OUR test mIoU(all7,TTA)={test_tta['miou_all7']:.4f} vs HMA {HMA_SOTA_MIOU} "
        f"-> {'BEATS' if out['beats_sota_all7'] else 'below'} ===")
    print("RESULT_JSON " + json.dumps(out))

    # crack line-tolerant IoU (slow: skimage.thin at full res) — compute last, append to result.
    try:
        log("computing crack line-tolerant IoU (this is slow)...")
        out["test_no_tta"]["crack_ltiou"] = crack_ltiou_from(test_notta)
        out["test_tta"]["crack_ltiou"] = crack_ltiou_from(test_tta)
        dump(out)
        log("=== crack ltIoU (TTA): " + " ".join(f"tol{k}:{v:.3f}"
            for k, v in out["test_tta"]["crack_ltiou"].items()))
    except Exception as e:
        log(f"crack ltIoU skipped ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
