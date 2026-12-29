"""Evasion attacks on our own detector (M7, D39): how small a change flips the verdict?

Images are (N, 256, 256, 3) uint8 arrays, i.e. a PNG the app does not resize. `eps` is the
largest allowed change per pixel and channel, in 8-bit levels. Every result is again uint8, so
it survives being saved. The app's JPEG step has no gradient: the JPEG-aware attacks run the
real JPEG forwards and pass the gradient straight through it.
Needs torch -> Kaggle only (D6).
"""

import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from ml.data.preprocess import SIZE, preprocess
from ml.models.resnet import CROP, MEAN, STD

PGD_STEPS = 20
_threads = ThreadPoolExecutor(4)  # PIL releases the GIL while (de)coding


def app_view_pil(img: Image.Image) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(preprocess(img))).convert("RGB"))


def app_view(x: np.ndarray) -> np.ndarray:
    """What the app's preprocessing leaves of each image, before the final 224 crop."""
    return np.stack(list(_threads.map(app_view_pil, map(Image.fromarray, x))))


def _logits(model, seen: torch.Tensor) -> torch.Tensor:
    """seen: (N, 256, 256, 3) float, 0..255. Same crop and scaling as resnet.transforms."""
    o = (SIZE - CROP) // 2
    x = seen[:, o : o + CROP, o : o + CROP].permute(0, 3, 1, 2) / 255
    mean, std = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return model((x - mean) / std).squeeze(1)


def _batches(n: int, size: int):
    return (slice(i, i + size) for i in range(0, n, size))


@torch.no_grad()
def score_seen(model, seen: np.ndarray, device, batch_size: int = 128) -> np.ndarray:
    """Logits of images that already went through the app's preprocessing."""
    out = [
        _logits(model, torch.from_numpy(seen[b]).to(device).float()).cpu().numpy()
        for b in _batches(len(seen), batch_size)
    ]
    return np.concatenate(out).astype(np.float64)


def score(model, x: np.ndarray, device) -> np.ndarray:
    """Logits the app would compute for these images."""
    return score_seen(model, app_view(x), device)


def noise(x: np.ndarray, eps: int, seed: int = 0) -> np.ndarray:
    """Control: every pixel moves by +eps or -eps at random, as large as FGSM but blind."""
    sign = np.random.default_rng(seed).integers(0, 2, x.shape, dtype=np.int16) * 2 - 1
    return np.clip(x + eps * sign, 0, 255).astype(np.uint8)


def _step(model, x: np.ndarray, through_jpeg: bool, device):
    """-> (logits, sign of d logit / d pixel) for uint8 images."""
    seen = app_view(x) if through_jpeg else x
    t = torch.from_numpy(seen).to(device).float().requires_grad_()
    logits = _logits(model, t)
    (grad,) = torch.autograd.grad(logits.sum(), t)
    return logits.detach().cpu().numpy(), grad.sign().cpu().numpy()


def _direction(labels) -> np.ndarray:
    """Fakes want a lower logit, reals a higher one."""
    return np.where(np.asarray(labels) == 1, -1.0, 1.0).astype(np.float32)


def fgsm(model, x, labels, eps: int, device, batch_size: int = 64) -> np.ndarray:
    """One gradient step of full size."""
    out, want = [], _direction(labels)
    for b in _batches(len(x), batch_size):
        _, sign = _step(model, x[b], True, device)
        moved = x[b] + eps * want[b][:, None, None, None] * sign
        out.append(np.clip(moved, 0, 255).astype(np.uint8))
    return np.concatenate(out)


def pgd(model, x, labels, eps: int, device, through_jpeg: bool = True,
        steps: int = PGD_STEPS, batch_size: int = 64) -> np.ndarray:  # fmt: skip
    """Many small steps, kept within eps. Returns the best image seen on the way, as judged by
    what the attacker can see (`through_jpeg`: the app's real input, else the bare pixels)."""
    want_all, out = _direction(labels), []
    for b in _batches(len(x), batch_size):
        x0, want = x[b].astype(np.float32), want_all[b]
        lo, hi = np.maximum(x0 - eps, 0), np.minimum(x0 + eps, 255)
        adv, best = x0.copy(), x[b].copy()
        best_gain = np.full(len(x0), -np.inf)
        for k in range(steps + 1):
            candidate = np.rint(adv).astype(np.uint8)
            logits, sign = _step(model, candidate, through_jpeg, device)
            better = want * logits > best_gain
            best[better], best_gain[better] = candidate[better], (want * logits)[better]
            if k < steps:
                adv = np.clip(adv + 2.5 * eps / steps * want[:, None, None, None] * sign, lo, hi)
        out.append(best)
    return np.concatenate(out)
