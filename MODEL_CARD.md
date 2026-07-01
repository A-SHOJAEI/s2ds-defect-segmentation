---
license: other
license_name: polyform-noncommercial-1.0.0
license_link: https://polyformproject.org/licenses/noncommercial/1.0.0/
tags:
  - semantic-segmentation
  - defect-detection
  - dinov3
  - construction
  - s2ds
pipeline_tag: image-segmentation
---

# DINOv3-L fine-tuned for structural-defect segmentation (S2DS)

DINOv3 ViT-L/16 (`timm vit_large_patch16_dinov3.lvd1689m`, 303M) + a multi-scale fusion head, fine-tuned on
the Structural Defects Dataset (S2DS), 7 classes. Code + eval: the companion
[`s2ds-defect-segmentation`](https://github.com/<your-username>/s2ds-defect-segmentation) repo.

## Architecture
- **Backbone:** DINOv3 ViT-L/16 (1024-dim, patch-16), fine-tuned (not frozen). bf16 required (fp16 NaNs).
- **Head:** 4-layer multi-scale conv fusion over evenly-spaced intermediate ViT features.
- **Ablation (honest):** a plain 1×1 linear head scores **0.8458** — identical to the fusion head (0.8452)
  within noise. **The gain is the backbone, not the decoder** (TTA adds only ~+0.01).

## Training data
- **S2DS** (Benz & Rodehorst, *Image-Based Detection of Structural Defects Using Hierarchical Multi-Scale
  Attention*, DAGM GCPR 2022): concrete-surface images, 7 classes — `background, crack, spalling, corrosion,
  efflorescence, vegetation, control_point` (a survey marker; `ignore_index=7` boundary band).
- **License: academic / non-commercial** — obtain from the dataset authors; **not** included here.

## Verified metric
S2DS **official test** (93 imgs), `JaccardIndex(num_classes=8, average=None, ignore_index=7)` all-class mean
(the HMA protocol), verified byte-exact against the original S2DS metric source.

| | mIoU (all-7) | note |
|---|---|---|
| **This checkpoint (seed 0, TTA)** | **0.8452** | no-TTA 0.8366 |
| **Headline (3-seed mean, TTA)** | **0.8436 ± 0.0026** | worst seed 0.8400 |
| HMA (dataset paper) | ≈0.66 | cited SOTA |
| KARMA benchmark — top of 16 methods | 0.665 | independent field |

**→ +0.18 mIoU over the entire independently-benchmarked field; the worst of 3 seeds still beats it.**
Per-class test IoU (TTA): background .989, **crack .284**, spalling .948, corrosion .912, efflorescence .897,
vegetation .892, control_point .995.

## Intended use
Structural-defect semantic segmentation on imagery similar to S2DS (crack / spalling / corrosion /
efflorescence / vegetation / control-point / background) — decision-support, human-reviewed.

## Limitations (read these)
- **Single dataset** (concrete surfaces). Not a general defect model; other materials/lighting need revalidation.
- **Crack strict pixel-IoU is 0.284 by metric geometry** — cracks are ~1 px wide, so a 1–2 px offset tanks
  pixel-IoU. Under the official **line-tolerant** crack IoU the model scores **0.738 @2px / 0.914 @8px** — the
  cracks *are* found. Communicate crack performance with the line-tolerant figure; treat localization as ±1–2 px.
- **bf16 required** (fp16 produces NaNs).

## Checkpoint
- File: `dinov3l_s2ds_seed0.pt`. Format: `{"ema": <state_dict>, "args": {...}, "val": {...}}`.
- Load: build `DINOv3MultiScaleSeg(num_classes=7, image_size=768, pretrained=False)` (from the repo's
  `model.py`) and `model.load_state_dict(ckpt["ema"])`. The DINOv3 backbone weights are inside `ema` — no
  timm download needed.

## License
**PolyForm Noncommercial License 1.0.0** — free for research/teaching/noncommercial use; **commercial use by
separate license only — contact Alireza Shojaei <shojaei@vt.edu>**. The S2DS dataset keeps its own
academic/non-commercial license (obtain from the authors).

## Citation
Benz & Rodehorst, HMA / S2DS (DAGM GCPR 2022); DINOv3 (Meta AI). See the companion repo for the exact recipe
and eval that reproduces these numbers.
