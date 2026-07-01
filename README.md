# Structural-defect segmentation on S2DS — DINOv3-L, +18 mIoU over the field

Fine-tuning **DINOv3-L/16** on the **Structural Defects Dataset (S2DS)** (7 classes) reaches
**test mIoU 0.8436 ± 0.0026** (3 seeds, all classes, official protocol, with TTA) —
**+18 mIoU over the dataset paper's HMA baseline (≈0.66)** and over every method in an
independent 2025 benchmark whose 16-method S2DS leaderboard tops out at **0.665**.

| Method | mIoU (with bg) | mIoU (defect-only) |
|---|---|---|
| HMA — dataset paper baseline (Benz & Rodehorst 2022) | ≈0.66 | — |
| Independent 16-method benchmark, best (2025) | 0.665 | 0.615 |
| **DINOv3-L (ours, 3-seed mean, TTA)** | **0.8436 ± 0.0026** | **0.8195 ± 0.0029** |
| **DINOv3-L (ours, worst of 3 seeds)** | **0.8400** | **0.8154** |

> **Weights:** `https://huggingface.co/<your-username>/s2ds-dinov3-l` *(update after upload —
> see the publish guide)*. The `dinov3l_full` checkpoint is the seed-0 run (test mIoU 0.8452 TTA).

## Why the result is defensible

- **Not a lucky seed** — 3 seeds, std 0.3 %, worst seed 0.8400 (still +17.5 vs the field).
- **Official metric, verified** — our metric code reproduces the dataset author's
  `evaluate.py` / `utils.py` to ~1e-8 on the exact 93-image official test split. Main mIoU =
  `JaccardIndex(num_classes=8, average=None, ignore_index=7)` mean over the 7 real classes,
  with the official 2-px boundary-tolerance ignore band; the crack number additionally uses the
  official line-tolerant IoU.
- **The gain is the backbone, not the head** — a like-for-like ablation (same seed, only the
  head changes) shows a plain 1×1 linear head scores **0.8458** vs the multi-scale fusion head's
  **0.8452** (Δ = −0.0006, inside seed noise). TTA contributes only ~+1 mIoU. So the entire +18
  is the fine-tuned DINOv3 representation — a foundation-model result, not decoder engineering.
- **Cracks, honestly** — crack is a ~1-px structure; strict pixel-IoU punishes a 1–2 px lateral
  offset catastrophically. We report **both** the strict number (0.286, folded into the headline
  mean) and the author-defined line-tolerant IoU:

  | tolerance | 0 px | 2 px | 4 px | 8 px | 16 px | 32 px |
  |---|---|---|---|---|---|---|
  | crack ltIoU (3-seed mean, TTA) | 0.153 | **0.736** | 0.867 | **0.914** | 0.936 | 0.949 |

  i.e. cracks are detected and localized to within 1–2 px; the low strict number is metric
  geometry, not a miss.

Per-class strict IoU (TTA, seed 0): background 0.989, spalling 0.948, corrosion 0.912,
efflorescence 0.897, vegetation 0.892, control_point 0.995, crack 0.284.

## Files

| File | Role |
|---|---|
| `train.py` | trainer (`--seed`, `--plain_head` for the ablation) + official-protocol test eval |
| `model.py` | DINOv3 ViT-L (`timm vit_large_patch16_dinov3.lvd1689m`) + multi-scale fusion head |
| `s2ds_data.py` | dataset + **official-metric** implementation (mIoU + crack line-tolerant IoU) |
| `losses.py` | class-balanced focal + dice loss |

## Setup

```bash
pip install -r requirements.txt   # torch, timm>=1.0.27, opencv, scikit-image, numpy
```

You also need the S2DS dataset (academic use only — **not redistributed here**): get it from
the dataset repository (`ben-z-original/s2ds`). Lay out each split as `*_lab.png` color label
masks alongside their RGB images, and point `s2ds_data.py`'s `_LOCAL`/`_DRIVE` roots at it
(or edit `list_split` for your layout). The expected per-split counts are train 563 / val 87 /
test 93. Also create `train_class_counts.json` (per-class pixel counts on the train split) for
the inverse-frequency class weights.

## Reproduce

The headline run (seed 0, ~135 s/epoch on a single 24 GB GPU):

```bash
python train.py --tag dinov3l_full --epochs 70 --crop 768 --batch 2 --accum 4 \
  --backbone_lr 2e-5 --head_lr 5e-4 --ema_decay 0.999 --tta --seed 0
```

3-seed stability: rerun with `--seed 1` and `--seed 2`. Head ablation: add `--plain_head`.
Each run writes `runs/<tag>_result.json` (mIoU + per-class IoU + crack ltIoU) and a best-val
EMA checkpoint, then evaluates on the official 93-image test split.

## Recipe

DINOv3-L/16, crop 768, batch 2 × accum 4, backbone LR 2e-5 / head LR 5e-4, AdamW wd 0.05,
cosine schedule with 5 % warmup, EMA 0.999, inverse-frequency^0.5 class weights, focal+dice
loss, 70 epochs. **bf16 autocast** (fp16 NaNs on DINOv3). Eval uses the best-val EMA weights
with multi-scale {0.75, 1.0, 1.25, 1.5} + horizontal-flip TTA. Training crops dilate the 1-px
cracks with a 5×5 ellipse (as in the dataset author's pipeline) so the thin class is learnable.

## Honest limits

- This is a strong **single-dataset (S2DS)** beat, not a general defect-segmentation claim.
- HMA's exact figure is reported only to 2 sig figs (≈0.66); the paper is paywalled and we did
  not re-run HMA. The independent benchmark's leaderboard (ceiling 0.665) corroborates the field
  ceiling but may use a slightly different protocol (it may omit the boundary-ignore band), so we
  use it as corroboration, not as the headline baseline.

## Citation

- **S2DS / HMA:** Benz & Rodehorst, "Image-Based Detection of Structural Defects Using
  Hierarchical Multi-Scale Attention," DAGM GCPR 2022.
- **DINOv3** and the [`timm`](https://github.com/huggingface/pytorch-image-models) backbone.

## Demo — see it work

Real model inference on held-out data (every colour is the model's own prediction, not hand-drawn),
committed under [`demo/contact_sheets/`](demo/contact_sheets/). Regenerate with `demo/scripts/render_s2ds.py`.

- `s2ds_650` — the **crack** hero (traced closely; the error panel shows why strict pixel-IoU is harsh on 1-px cracks).
- `s2ds_667`, `s2ds_736` — spalling + corrosion + vegetation, per-image mIoU 0.77 / 0.71 (test headline **0.8436**).

## License

Original code and the released model weights: **PolyForm Noncommercial License 1.0.0** (see
[`LICENSE`](LICENSE)) — free for research, teaching, and other **noncommercial** use.
**Commercial use is not granted by this license; contact Alireza Shojaei <shojaei@vt.edu> for a
commercial license.** Datasets and third-party dependencies keep their own licenses (above).
