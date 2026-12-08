"""README charts from metrics JSONs (static PNG, light theme).

python -m ml.eval.plots results/a.json [results/b.json ...] --out results/plots

- metrics JSONs (one per experiment) -> per_generator_accuracy.png, reliability.png
- metrics JSONs with train/test_pipeline -> shortcut.png (M3 2x2, D16)
- logo_summary.json files           -> logo_<name>.png (seen vs. held-out per generator)
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (Kaggle, CI, tests)
import matplotlib.pyplot as plt  # noqa: E402

# Fixed categorical order (dataviz reference palette): colour follows the experiment's position
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK_2, MUTED, GRID, AXIS = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
)  # fmt: skip


def _axes(figsize=(8, 4)):
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _finish(fig, ax, title, path, legend_above=False):
    n_items = len(ax.get_legend_handles_labels()[0])
    ncol = 4 if n_items <= 4 else 2  # long run names: 2 columns so the legend fits the width
    rows = -(-n_items // ncol)
    ax.set_title(
        title, loc="left", color=INK, fontsize=11, pad=12 + 16 * rows if legend_above else 12
    )
    if legend_above:  # bar charts: keep the legend out of the bars
        ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="lower left",
                  bbox_to_anchor=(0, 1.0), ncol=ncol, borderaxespad=0.3)  # fmt: skip
    else:
        ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def _grouped_bars(ax, groups, series):
    """series: [(label, [value per group])]. Value labels only if <= 2 series."""
    n = len(series)
    width = 0.8 / n
    for i, (label, values) in enumerate(series):
        xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        vals = [0 if v is None else v for v in values]
        bars = ax.bar(xs, vals, width * 0.92, color=SERIES[i % len(SERIES)], label=label)
        if n <= 2:
            for b, v in zip(bars, values, strict=True):
                if v is not None:
                    ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), ha="center",
                                va="bottom", fontsize=7, color=INK_2, xytext=(0, 2),
                                textcoords="offset points")  # fmt: skip
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, 1.08)
    ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), label="chance (0.5)")


def per_generator_accuracy(runs: list[dict], path: Path) -> None:
    gens = sorted({g for r in runs for g in r["per_generator"]})
    series = [
        (r["name"], [r["per_generator"].get(g, {}).get("accuracy") for g in gens]
         + [r["overall"]["accuracy"]])
        for r in runs
    ]  # fmt: skip
    fig, ax = _axes()
    _grouped_bars(ax, gens + ["all"], series)
    ax.set_ylabel("accuracy", color=INK_2, fontsize=9)
    _finish(fig, ax, "Accuracy per generator (test set)", path, legend_above=True)


def shortcut(runs: list[dict], path: Path) -> None:
    """2x2 shortcut experiment (D16): fakes caught vs. reals let through, per pipeline pair."""
    order = [("naive", "naive"), ("naive", "controlled"), ("controlled", "naive"),
             ("controlled", "controlled")]  # fmt: skip
    by_cell = {(r["train_pipeline"], r["test_pipeline"]): r["overall"] for r in runs}
    cells = [c for c in order if c in by_cell]
    groups = [f"trained {tr}\ntested {te}" for tr, te in cells]
    series = [
        ("fakes caught (fake recall)", [by_cell[c]["fake_recall"] for c in cells]),
        ("reals let through (real recall)", [by_cell[c]["real_recall"] for c in cells]),
    ]
    fig, ax = _axes()
    _grouped_bars(ax, groups, series)
    _finish(fig, ax, "Shortcut experiment: naive vs. controlled preprocessing", path, True)


def reliability(runs: list[dict], path: Path) -> None:
    fig, ax = _axes(figsize=(5, 5))
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (4, 3)),
            label="perfectly calibrated")  # fmt: skip
    for i, r in enumerate(runs):
        rel = r["reliability"]
        pts = [
            (p, f) for p, f in zip(rel["mean_prob"], rel["frac_fake"], strict=True) if p is not None
        ]
        ax.plot(*zip(*pts, strict=True), color=SERIES[i % len(SERIES)], linewidth=2, marker="o",
                markersize=5, label=f"{r['name']} (ECE {r['overall']['ece']:.3f})")  # fmt: skip
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("predicted p(fake)", color=INK_2, fontsize=9)
    ax.set_ylabel("fraction actually fake", color=INK_2, fontsize=9)
    _finish(fig, ax, "Calibration (reliability diagram)", path)


def logo(summary: dict, path: Path) -> None:
    gens = sorted(summary["folds"])
    series = [
        ("seen generators (mean)", [summary["folds"][g]["seen"]["accuracy"] for g in gens]),
        ("held-out generator", [summary["folds"][g]["held_out"]["accuracy"] for g in gens]),
    ]
    fig, ax = _axes()
    _grouped_bars(ax, gens, series)
    ax.set_xlabel("generator left out of training", color=INK_2, fontsize=9)
    ax.set_ylabel("accuracy", color=INK_2, fontsize=9)
    _finish(fig, ax, f"Leave-one-generator-out: {summary['name'].split('/')[0]}", path, True)


def main(argv=None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=Path("results/plots"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    docs = [json.loads(f.read_text()) for f in args.files]
    runs = [d for d in docs if "per_generator" in d]
    written = []
    if runs:
        for fn in (per_generator_accuracy, reliability):
            written.append(args.out / f"{fn.__name__}.png")
            fn(runs, written[-1])
    pipeline_runs = [r for r in runs if "train_pipeline" in r and "test_pipeline" in r]
    if pipeline_runs:
        written.append(args.out / "shortcut.png")
        shortcut(pipeline_runs, written[-1])
    for d in docs:
        if "folds" in d:
            written.append(args.out / f"logo_{d['name'].split('/')[0]}.png")
            logo(d, written[-1])
    for p in written:
        print(p)
    return written


if __name__ == "__main__":
    main()
