# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""S2DS (Structural Defects Dataset) data + OFFICIAL-protocol evaluation.

Reproduces the dataset author's evaluation EXACTLY (s2ds/utils/utils.py + evaluate.py):
  - lab2class color->id mapping (background=0, crack=1, spalling=2, corrosion=3,
    efflorescence=4, vegetation=5, control_point=6)
  - boundary_tolerance(): a `tolerance`-px ignore band (default 2) around the boundary
    of AREAL defects (cracks excluded), written as ignore id = 7.  Eval ignores id 7.
  - per-class IoU via a dataset-level (pixel-accumulated) confusion matrix, ignoring 7
    -> identical to torchmetrics JaccardIndex(num_classes=8, average=None, ignore_index=7).
  - crack line-based tolerant IoU (ltIoU) at tolerances [0,2,4,8,16,32].

Training labels optionally dilate the (1px) cracks with a 5x5 ellipse, exactly as the
author's convert2coco.py does, so the thin crack class is learnable.
"""
from __future__ import annotations

import glob
import os

import cv2
import numpy as np
import torch
from skimage.morphology import disk, thin
from torch.utils.data import Dataset

# CRITICAL: OpenCV's internal thread pool deadlocks when cv2 ops run in the MAIN process
# while forked DataLoader workers exist (a known fork-safety hang). Disable cv2 threading.
cv2.setNumThreads(0)
try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

import os as _os
# S2DS dataset root. Lay out splits as <ROOT>/{train,val,test}/*_lab.png (+ matching *.png
# RGB images). Override via the S2DS_ROOT env var, or edit the default below.
# (S2DS is academic-use-only; obtain it from the dataset authors -- it is NOT redistributed.)
ROOT = _os.environ.get("S2DS_ROOT", "./data/s2ds")
_EXPECTED = {"train": 563, "val": 87, "test": 93}


def _split_root(split):
    return ROOT
CLASS_NAMES = ["background", "crack", "spalling", "corrosion",
               "efflorescence", "vegetation", "control_point"]
NUM_CLASSES = 7
IGNORE_ID = 7
DEFECT_IDS = [1, 2, 3, 4, 5, 6]            # everything except background

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


# --------------------------------------------------------------------------- official label decode
def lab2class(lab_rgb: np.ndarray) -> np.ndarray:
    """Color GT (RGB uint8) -> class ids. EXACT copy of s2ds/utils/utils.py:lab2class."""
    lab = lab_rgb.copy()
    lab[lab < 200] = 0
    out = np.zeros(lab.shape[:2], np.uint8)
    out[(lab == [255, 255, 255]).all(2)] = 1
    out[(lab == [255, 0, 0]).all(2)] = 2
    out[(lab == [255, 255, 0]).all(2)] = 3
    out[(lab == [0, 255, 255]).all(2)] = 4
    out[(lab == [0, 255, 0]).all(2)] = 5
    out[(lab == [0, 0, 255]).all(2)] = 6
    return out


def boundary_tolerance(lab: np.ndarray, tolerance: int = 2, ignore_index: int = IGNORE_ID) -> np.ndarray:
    """EXACT copy of s2ds/utils/utils.py:boundary_tolerance — ignore band around areal defects."""
    lab_orig = lab.copy()
    lab = np.where(lab == 1, 0, lab).astype(np.uint8)         # exclude crack from tolerance
    bound = cv2.Laplacian(lab, cv2.CV_64F)
    bound = cv2.dilate(np.where(bound != 0, 1, 0).astype(np.uint8), disk(tolerance), iterations=1)
    lab[bound == 1] = ignore_index
    lab[lab_orig == 1] = 1                                    # restore crack
    return lab


def _read_rgb(path: str) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def list_split(split: str):
    """Return sorted (image_path, label_path) pairs for a split (local SSD if complete, else drive)."""
    root = _split_root(split)
    labs = sorted(glob.glob(os.path.join(root, split, "*_lab.png")))
    pairs = []
    for L in labs:
        img = L.replace("_lab.png", ".png")
        if os.path.exists(img):
            pairs.append((img, L))
    return pairs


# --------------------------------------------------------------------------- torch Dataset
class S2DSDataset(Dataset):
    """S2DS split. Returns (image[3,H,W] float normalized, target[H,W] long).

    Training: random crop to `crop` + hflip + photometric jitter; cracks dilated (5x5) as
    in the author's pipeline. Eval: full 1024x1024 image, GT carries the boundary-ignore band.
    """

    def __init__(self, split: str, *, crop: int = 768, train: bool = False,
                 dilate_crack: bool = True, boundary_tol: int = 2):
        self.pairs = list_split(split)
        self.crop = crop
        self.train = train
        self.dilate_crack = dilate_crack
        self.boundary_tol = boundary_tol
        assert self.pairs, f"no data in split {split} under {ROOT}"

    def __len__(self):
        return len(self.pairs)

    def _normalize(self, img_rgb: np.ndarray) -> torch.Tensor:
        x = img_rgb.astype(np.float32) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(x.transpose(2, 0, 1)).contiguous()

    def __getitem__(self, i):
        img_path, lab_path = self.pairs[i]
        img = _read_rgb(img_path)
        lab = lab2class(_read_rgb(lab_path))

        if self.train:
            # dilate cracks (author's convert2coco.py): thin 1px -> 5x5 ellipse
            if self.dilate_crack:
                cd = cv2.dilate(np.uint8(lab == 1),
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                lab = lab.copy()
                lab[cd == 1] = 1
            img, lab = self._augment(img, lab)
            target = torch.from_numpy(lab.astype(np.int64))
        else:
            # apply the OFFICIAL boundary-tolerance ignore band to eval GT
            lab = boundary_tolerance(lab, tolerance=self.boundary_tol)
            target = torch.from_numpy(lab.astype(np.int64))

        return self._normalize(img), target

    def _augment(self, img, lab):
        h, w = lab.shape
        c = self.crop
        # random scale jitter then crop (scale in [0.75, 1.25])
        s = np.random.uniform(0.75, 1.25)
        nh, nw = int(round(h * s)), int(round(w * s))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        lab = cv2.resize(lab, (nw, nh), interpolation=cv2.INTER_NEAREST)
        # pad if smaller than crop
        ph, pw = max(0, c - nh), max(0, c - nw)
        if ph or pw:
            img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT)
            lab = cv2.copyMakeBorder(lab, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        H, W = lab.shape
        y = np.random.randint(0, H - c + 1)
        x = np.random.randint(0, W - c + 1)
        img = img[y:y + c, x:x + c]
        lab = lab[y:y + c, x:x + c]
        # hflip
        if np.random.rand() < 0.5:
            img = img[:, ::-1].copy()
            lab = lab[:, ::-1].copy()
        # photometric: brightness/contrast
        if np.random.rand() < 0.5:
            alpha = np.random.uniform(0.8, 1.2)   # contrast
            beta = np.random.uniform(-20, 20)     # brightness
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        return img, lab


# --------------------------------------------------------------------------- OFFICIAL metrics
def confusion_from(pred_ids: np.ndarray, true_ids: np.ndarray, num_classes=NUM_CLASSES,
                   ignore_index=IGNORE_ID) -> np.ndarray:
    """Accumulate a (num_classes x num_classes) confusion matrix over a flat pixel set,
    dropping pixels whose TRUE label is the ignore band. rows=true, cols=pred."""
    valid = (true_ids != ignore_index)
    t = true_ids[valid].astype(np.int64)
    p = pred_ids[valid].astype(np.int64)
    # clamp any stray pred ids into range (preds are argmax over num_classes, so safe)
    k = (t >= 0) & (t < num_classes)
    idx = t[k] * num_classes + p[k]
    cm = np.bincount(idx, minlength=num_classes * num_classes)
    return cm.reshape(num_classes, num_classes).astype(np.float64)


def iou_from_confusion(cm: np.ndarray):
    """Per-class IoU = TP / (TP+FP+FN). NaN for classes absent from both pred & true."""
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    return iou


def ltiou_crack(pred_bin: np.ndarray, true_bin: np.ndarray, tol: int) -> float:
    """Line-based tolerant IoU for cracks. EXACT logic of s2ds/utils/utils.py:ltIoU
    (per-image thinning + tolerance dilation, then a 2-class Jaccard over the stack).
    pred_bin/true_bin: (N,H,W) uint8 in {0,1}."""
    P = pred_bin.copy()
    T = true_bin.copy()
    tp_tot = fp_tot = fn_tot = 0
    for i in range(len(P)):
        ot = np.uint8(thin(P[i]))
        tt = np.uint8(thin(T[i]))
        od = cv2.dilate(ot, disk(tol), iterations=1) if tol > 0 else ot
        td = cv2.dilate(tt, disk(tol), iterations=1) if tol > 0 else tt
        tp = (tt * od).sum()
        fp = (ot - ot * td).sum()
        fn = (tt - tt * od).sum()
        tp_tot += tp; fp_tot += fp; fn_tot += fn
    denom = tp_tot + fp_tot + fn_tot
    return float(tp_tot / denom) if denom > 0 else float("nan")
