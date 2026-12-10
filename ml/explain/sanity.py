"""Checks that a heatmap means something (M5, D29). numpy/PIL only, so it is tested locally.

- Splice test: paste a region of a fake into a real photo -> the map should point at it.
- Agreement: one-pass map vs. the occlusion reference (Spearman rank correlation).
- Randomization (Adebayo et al. 2018): maps from randomized weights must look different.
"""

import io

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from ml.data.preprocess import SIZE, preprocess
from ml.explain.maps import CROP, upsample

BOX = 96  # splice size in pixels: 96^2 / 224^2 = 18 % of what the model sees
OFFSET = (SIZE - CROP) // 2  # the models see the 224 center crop of the 256 image


def random_box(rng: np.random.Generator, box: int = BOX) -> tuple[int, int]:
    """Top-left (y, x) of a box that lies fully inside the center crop, in 256-image pixels."""
    y, x = rng.integers(OFFSET, OFFSET + CROP - box + 1, size=2)
    return int(y), int(x)


def splice(
    host: Image.Image, donor: Image.Image, yx: tuple[int, int], box: int = BOX
) -> Image.Image:
    """Copy donor[box] into host at the same spot, then the canonical preprocessing (D8).
    Both inputs are 256x256, so preprocessing only re-encodes: the whole image gets one more
    identical JPEG pass and the pasted region carries no compression seam of its own."""
    y, x = yx
    out = host.convert("RGB").copy()
    out.paste(donor.convert("RGB").crop((x, y, x + box, y + box)), (x, y))
    with Image.open(io.BytesIO(preprocess(out))) as img:
        return img.convert("RGB")


def box_mask(yx: tuple[int, int], box: int = BOX) -> np.ndarray:
    """(224, 224) bool mask of the spliced region in center-crop coordinates."""
    y, x = yx[0] - OFFSET, yx[1] - OFFSET
    m = np.zeros((CROP, CROP), dtype=bool)
    m[y : y + box, x : x + box] = True
    return m


def _pixels(m: np.ndarray) -> np.ndarray:
    return m if m.shape == (CROP, CROP) else upsample(m)


def pointing_game(m: np.ndarray, mask: np.ndarray) -> bool:
    """Is the map's hottest pixel inside the spliced region? Random guess: mask area share."""
    m = _pixels(m)
    return bool(mask.flat[int(np.argmax(m))])


def contrast(m: np.ndarray, mask: np.ndarray) -> float:
    """(mean inside - mean outside) / std of the map. Unit-free, so maps on different scales
    (logits, probability drops) compare; 0 = region not singled out, > 0 = it is hotter."""
    m = _pixels(m)
    sd = float(m.std())
    return 0.0 if sd == 0 else float((m[mask].mean() - m[~mask].mean()) / sd)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation of two maps after bringing both to 224x224 (pixel grids differ)."""
    a, b = _pixels(a).ravel(), _pixels(b).ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(spearmanr(a, b).statistic)


def summary(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"n": int(len(v)), "mean": float(v.mean()), "std": float(v.std())}
