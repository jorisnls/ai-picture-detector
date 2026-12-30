"""README charts from metrics JSONs (static PNG, light theme).

python -m ml.eval.plots results/a.json [results/b.json ...] --out results/plots

- metrics JSONs (one per experiment) -> per_generator_accuracy.png, reliability.png
- metrics JSONs with train/test_pipeline -> shortcut.png (M3 2x2, D16)
- logo_summary.json files           -> logo_<name>.png (seen vs. held-out per generator)
- >= 2 logo_summary.json files      -> logo_compare.png (held-out accuracy, one series per model)
- cross_generator_summary.json      -> cross_<name>.png (train-on-A / test-on-B heatmap)
- protocol=unseen metrics JSONs     -> unseen.png (fakes caught per generator, reals let through)
- protocol=robustness JSON          -> robustness.png (everyday damage, per image source)
- protocol=attack JSON              -> attack.png (verdicts flipped vs. size of the change)
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (Kaggle, CI, tests)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Fixed categorical order (dataviz reference palette): colour follows the experiment's position
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK_2, MUTED, GRID, AXIS = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
)  # fmt: skip

# Sequential blue ramp (dataviz reference palette, steps 100 -> 700) for heatmaps
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)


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
        ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def _grouped_bars(ax, groups, series, chance=True):
    """series: [(label, [value per group])]. Value labels only if <= 2 series.
    chance: draw the 0.5 line (right for accuracy, meaningless for the share of fakes caught)."""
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
    if chance:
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


def logo_compare(summaries: list[dict], path: Path) -> None:
    """Held-out accuracy per generator, one series per model: which model generalizes better."""
    gens = sorted({g for s in summaries for g in s["folds"]})
    series = [
        (s["name"].split("/")[0],
         [s["folds"].get(g, {}).get("held_out", {}).get("accuracy") for g in gens]
         + [s["mean_held_out"]["accuracy"]])
        for s in summaries
    ]  # fmt: skip
    fig, ax = _axes()
    _grouped_bars(ax, gens + ["mean"], series)
    ax.set_xlabel("generator left out of training (accuracy on it)", color=INK_2, fontsize=9)
    ax.set_ylabel("accuracy", color=INK_2, fontsize=9)
    _finish(fig, ax, "Unseen generators: accuracy on the generator left out", path, True)


def cross_generator(summary: dict, path: Path) -> None:
    """Heatmap: row = the only generator trained on, column = generator tested on."""
    gens = sorted(summary["matrix"])
    acc = [[summary["matrix"][a][b]["accuracy"] for b in gens] for a in gens]
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    im = ax.imshow(acc, cmap=BLUES, vmin=0.5, vmax=1.0)
    for i in range(len(gens)):
        for j in range(len(gens)):
            v = acc[i][j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color=SURFACE if v >= 0.72 else INK)  # fmt: skip
    for k in range(len(gens) + 1):  # 2px surface gaps between cells
        ax.axhline(k - 0.5, color=SURFACE, linewidth=2)
        ax.axvline(k - 0.5, color=SURFACE, linewidth=2)
    ax.set_xticks(range(len(gens)), gens, rotation=30, ha="right")
    ax.set_yticks(range(len(gens)), gens)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("tested on", color=INK_2, fontsize=9)
    ax.set_ylabel("trained only on", color=INK_2, fontsize=9)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("accuracy (0.5 = chance)", color=INK_2, fontsize=9)
    cb.ax.tick_params(colors=INK_2, labelsize=8, length=0)
    cb.outline.set_visible(False)
    title = f"Cross-generator accuracy: {summary['name'].split('/')[0]}"
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=12)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


POOL_NAMES = {
    "genimage": "GenImage (2022–23)",
    "synthbuster": "Synthbuster (2022–23)",
    "openfake": "OpenFake (2025–26)",
}


def unseen_order(run: dict) -> dict[str, list[tuple[str, str]]]:
    """Per source: (group, metric), fakes from most to least caught, then its real photos."""
    per_gen, order = run["per_generator"], {}
    for pool, gens in run["pools"].items():
        fakes = [g for g in gens if g not in run["real_groups"]]
        fakes.sort(key=lambda g: -per_gen[g]["fake_recall"])
        reals = [g for g in gens if g in run["real_groups"]]
        order[pool] = [(g, "fake_recall") for g in fakes] + [(g, "real_recall") for g in reals]
    return order


def unseen(runs: list[dict], path: Path) -> None:
    """Per source (Synthbuster, OpenFake): fakes caught per generator, then its real photos let
    through. One series per model, sorted by the first one."""
    order = unseen_order(runs[0])
    keys = [k for pool in order.values() for k in pool]
    groups = [f"{g.upper()}\n(real)" if k == "real_recall" else g for g, k in keys]
    series = [(r["name"].split("/")[0], [r["per_generator"][g][k] for g, k in keys]) for r in runs]
    fig, ax = _axes(figsize=(max(8, 0.55 * len(groups)), 4.8))
    _grouped_bars(ax, groups, series, chance=False)
    ax.set_ylim(0, 1.2)  # room for the source names above the bars
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    edge = -0.5
    for i, (pool, members) in enumerate(order.items()):
        ax.text(edge + 0.1, 1.12, POOL_NAMES.get(pool, pool), color=INK_2, fontsize=10)
        if i:  # divider between sources
            ax.axvline(edge, color=AXIS, linewidth=1)
        edge += len(members)
    ax.tick_params(axis="x", labelrotation=60, labelsize=8)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    lines = ", ".join(f"{t:.0%}" for t in sorted({r.get("threshold", 0.5) for r in runs}))
    title = f"AI images caught per generator, and real photos kept (line at {lines})"
    _finish(fig, ax, title, path, True)


ATTACK_NAMES = {
    "pgd": "20 steps, knows the app",
    "pgd_ignoring_jpeg": "20 steps, ignores the JPEG step",
    "fgsm": "1 step, knows the app",
    "pgd_other_model": "20 steps, on another model",
    "noise": "random noise (control)",
}


def _panels(n: int, figsize):
    fig, axes = plt.subplots(1, n, figsize=figsize, dpi=150, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=INK_2, length=0, labelsize=9)
        ax.set_axisbelow(True)
    return fig, axes


def _finish_panels(fig, axes, title, path, ncol):
    handles, names = axes[0].get_legend_handles_labels()
    rows = -(-len(names) // ncol)
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.08 / h, title, ha="left", va="top", color=INK, fontsize=11)
    fig.legend(handles, names, frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left",
               bbox_to_anchor=(0.005, 1 - 0.3 / h), ncol=ncol)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.35 + 0.22 * rows) / h))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def robustness(run: dict, path: Path) -> None:
    """Dot plot: one row per condition, one dot per image source."""
    names = list(run["conditions"])
    pools = [p for p in POOL_NAMES if p in run["conditions"][names[0]]["per_generator"]]
    fig, axes = _panels(2, (9.5, 5.2))
    for ax, key, title in zip(axes, ("fake_recall", "real_recall"),
                              ("AI images caught", "real photos kept"), strict=True):  # fmt: skip
        for i, p in enumerate(pools):
            xs = [run["conditions"][c]["per_generator"][p][key] for c in names]
            ax.axvline(xs[0], color=SERIES[i], linewidth=1, alpha=0.35)  # untouched
            ys = [y + (i - (len(pools) - 1) / 2) * 0.2 for y in range(len(names))]
            ax.scatter(xs, ys, s=42, color=SERIES[i], edgecolor=SURFACE, linewidth=1,
                       label=POOL_NAMES[p], zorder=3)  # fmt: skip
        ax.set_yticks(range(len(names)), names)
        ax.set_xlim(0, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0 %", "25 %", "50 %", "75 %", "100 %"])
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_title(title, loc="left", color=INK_2, fontsize=10)
    axes[0].invert_yaxis()
    title = f"Everyday damage (line at {run['threshold']:.0%}; thin lines: untouched)"
    _finish_panels(fig, axes, title, path, 3)


def attack(run: dict, path: Path) -> None:
    eps = run["eps"]
    fig, axes = _panels(2, (9.5, 4.6))
    for ax, key, title in zip(axes, ("fake_missed", "real_accused"),
                              ("AI images that then pass", "real photos that then get accused"),
                              strict=True):  # fmt: skip
        for i, (name, label) in enumerate(ATTACK_NAMES.items()):
            ys = [run["attacks"][name][str(e)][key] for e in eps]
            ax.plot(range(len(eps)), ys, color=SERIES[i], linewidth=2, marker="o", markersize=6,
                    markeredgecolor=SURFACE, label=label, clip_on=False)  # fmt: skip
        ax.set_xticks(range(len(eps)), eps)
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0 %", "25 %", "50 %", "75 %", "100 %"])
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_xlabel("largest change per pixel (of 255 levels)", color=INK_2, fontsize=9)
        ax.set_title(title, loc="left", color=INK_2, fontsize=10)
    _finish_panels(fig, axes, "Attacks: share of correct verdicts flipped", path, 3)


def attack_examples(items: list[tuple], eps: int, path: Path) -> None:
    """items: (before, after, p before, p after, label), images (256, 256, 3) uint8."""
    fig, axes = plt.subplots(len(items), 3, figsize=(7, 2.5 * len(items)), dpi=150, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for row, (before, after, p0, p1, label) in zip(axes, items, strict=True):
        change = (after.astype(float) - before) / (2 * eps) + 0.5  # grey = unchanged
        kind = "AI image" if label else "real photo"
        titles = (f"{kind}: {p0:.0%}", "the change, magnified", f"attacked: {p1:.0%}")
        for ax, im, t in zip(row, (before, change.clip(0, 1), after), titles, strict=True):
            ax.imshow(im)
            ax.set_title(t, loc="left", color=INK_2, fontsize=9)
            ax.set_axis_off()
    fig.suptitle(f"p(AI-generated) before and after; no pixel moves by more than {eps} of 255",
                 x=0.02, ha="left", color=INK, fontsize=10)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=Path("results/plots"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    docs = [json.loads(f.read_text()) for f in args.files]
    unseen_runs = [d for d in docs if d.get("protocol") == "unseen"]
    runs = [d for d in docs if "per_generator" in d and d not in unseen_runs]
    written = []
    if runs:
        for fn in (per_generator_accuracy, reliability):
            written.append(args.out / f"{fn.__name__}.png")
            fn(runs, written[-1])
    pipeline_runs = [r for r in runs if "train_pipeline" in r and "test_pipeline" in r]
    if pipeline_runs:
        written.append(args.out / "shortcut.png")
        shortcut(pipeline_runs, written[-1])
    logos = [d for d in docs if "folds" in d]
    for d in logos:
        written.append(args.out / f"logo_{d['name'].split('/')[0]}.png")
        logo(d, written[-1])
    if len(logos) >= 2:
        written.append(args.out / "logo_compare.png")
        logo_compare(logos, written[-1])
    if unseen_runs:
        written.append(args.out / "unseen.png")
        unseen(unseen_runs, written[-1])
    for d in docs:
        if d.get("protocol") in ("robustness", "attack"):
            written.append(args.out / f"{d['protocol']}.png")
            {"robustness": robustness, "attack": attack}[d["protocol"]](d, written[-1])
        if "matrix" in d:
            written.append(args.out / f"cross_{d['name'].split('/')[0]}.png")
            cross_generator(d, written[-1])
    for p in written:
        print(p)
    return written


if __name__ == "__main__":
    main()
