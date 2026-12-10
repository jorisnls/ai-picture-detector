"""Heatmap math, numpy only (M5, D28). Model code (torch) lives in ml.explain.heatmap.

Both app candidates end in "features -> one linear layer -> logit", so a one-pass map is that
same linear layer applied to every spatial cell's features instead of the pooled vector:
- ResNet-50: 7x7 layer4 cells, the model's own fc. ResNet averages the cells before fc, so
  mean(map) + 0 == the model's logit exactly (a true decomposition).
- CLIP + probe: 14x14 / 16x16 patch tokens through CLIP's projection, then the folded probe.
  An approximation: the real score comes from the CLS token, not from the patches.
Occlusion is the slow model-agnostic reference: grey out one patch at a time, measure the drop.
"""

from collections.abc import Callable

import numpy as np
from PIL import Image

CROP = 224
OCC_PATCH, OCC_STRIDE = 32, 16  # 13 x 13 = 169 occluded copies per image


def cell_logits(cells: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """(N, g, g, D) cell features x linear head -> (N, g, g) logit per cell."""
    return cells @ np.asarray(w, dtype=cells.dtype) + b


def upsample(m: np.ndarray, size: int = CROP) -> np.ndarray:
    """(g, g) map -> (size, size), bilinear, so maps of any grid compare pixel by pixel."""
    img = Image.fromarray(np.asarray(m, dtype=np.float32))  # float32 -> mode "F"
    return np.asarray(img.resize((size, size), Image.Resampling.BILINEAR))


def occlusion(
    predict: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    patch: int = OCC_PATCH,
    stride: int = OCC_STRIDE,
    batch_size: int = 64,
) -> np.ndarray:
    """(3, H, W) normalized model input -> (H, W) map of score drop when that region is hidden.

    `predict`: (B, 3, H, W) float32 -> (B,) score. We pass the logit: probabilities saturate near
    0 and 1 and would hide the change. Hidden = 0 after normalization, i.e. the dataset's mean
    colour. Positive = the region pushed the image towards "fake". Each pixel gets the mean drop
    over all patches covering it."""
    _, h, w = x.shape
    spots = [
        (i, j) for i in range(0, h - patch + 1, stride) for j in range(0, w - patch + 1, stride)
    ]
    base = float(predict(x[None])[0])
    drops = []
    for k in range(0, len(spots), batch_size):
        batch = np.repeat(x[None], len(spots[k : k + batch_size]), axis=0)
        for n, (i, j) in enumerate(spots[k : k + batch_size]):
            batch[n, :, i : i + patch, j : j + patch] = 0
        drops.extend(base - np.asarray(predict(batch), dtype=float))
    total, count = np.zeros((h, w)), np.zeros((h, w))
    for (i, j), d in zip(spots, drops, strict=True):
        total[i : i + patch, j : j + patch] += d
        count[i : i + patch, j : j + patch] += 1
    return (total / np.maximum(count, 1)).astype(np.float32)
