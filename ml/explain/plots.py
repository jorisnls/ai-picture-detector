"""README figure: heatmaps over example images, one-pass map vs. occlusion reference (M5)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from ml.eval.plots import INK, INK_2, SURFACE  # noqa: E402
from ml.explain.maps import CROP, upsample  # noqa: E402

# Diverging pair of the reference palette: red = evidence for "fake", blue = for "real".
# The neutral midpoint is "no tint" (the grey image shows through).
FAKE_RGB = np.array([0xE3, 0x49, 0x48]) / 255
REAL_RGB = np.array([0x2A, 0x78, 0xD6]) / 255
ROWS = ("one-pass map", "occlusion")


def _overlay(ax, img: np.ndarray, m: np.ndarray, mask) -> None:
    grey = img.astype(float).mean(axis=2, keepdims=True).repeat(3, axis=2) / 255
    ax.imshow(grey)
    m = m if m.shape == (CROP, CROP) else upsample(m)
    v = float(np.abs(m).max()) or 1.0
    rgba = np.zeros((*m.shape, 4))
    rgba[..., :3] = np.where(m[..., None] > 0, FAKE_RGB, REAL_RGB)
    rgba[..., 3] = 0.7 * np.abs(m) / v  # each map scaled to its own maximum
    ax.imshow(rgba)
    if mask is not None:
        ys, xs = np.nonzero(mask)
        ax.add_patch(
            Rectangle(
                (xs.min() - 0.5, ys.min() - 0.5),
                np.ptp(xs) + 1,
                np.ptp(ys) + 1,
                fill=False,
                edgecolor=INK,
                linewidth=1.2,
                linestyle="--",
            )
        )
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def heatmap_grid(groups: list[tuple[str, list[dict]]], path: Path, title: str) -> None:
    """groups: (label, items); item = {img (224,224,3) uint8, one_pass, occlusion, p, caption,
    mask (224,224) bool or None}. Two rows per group (one-pass / occlusion), one column per item."""
    ncol = max(len(items) for _, items in groups)
    nrow = 2 * len(groups)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.1 * ncol + 0.8, 2.2 * nrow + 0.8), dpi=150,
                             squeeze=False)  # fmt: skip
    fig.patch.set_facecolor(SURFACE)
    for g, (label, items) in enumerate(groups):
        for c in range(ncol):
            for r, key in enumerate(("one_pass", "occlusion")):
                ax = axes[2 * g + r, c]
                if c >= len(items):
                    ax.axis("off")
                    continue
                it = items[c]
                _overlay(ax, it["img"], it[key], it.get("mask"))
                if r == 0:
                    ax.set_title(f"{label}: {it['caption']}\np(fake) {it['p']:.2f}",
                                 fontsize=7.5, color=INK_2, loc="left")  # fmt: skip
                if c == 0:
                    ax.set_ylabel(ROWS[r], fontsize=8, color=INK_2)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    fig.text(
        0.01,
        0.005,
        "red = pushes towards fake · blue = towards real · dashed box = pasted "
        "fake region · each map scaled to its own maximum",
        fontsize=7.5,
        color=INK_2,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
