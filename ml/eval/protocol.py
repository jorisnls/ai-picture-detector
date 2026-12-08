"""Leave-one-generator-out (LOGO): train without generator X, then test on X.

The honest test for a detector: new generators appear all the time, so performance on a
generator never seen in training matters more than performance on familiar ones.
See docs/decisions.md D13.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from ml.data.manifest import Record
from ml.eval.metrics import evaluate, write_metrics

# fit_predict(train, val, test) -> p(fake) for each test record, in order
FitPredict = Callable[[list[Record], list[Record], list[Record]], Sequence[float]]
SUMMARY_KEYS = ("accuracy", "roc_auc", "fake_recall")


def generators(records: list[Record]) -> list[str]:
    return sorted({r.generator for r in records})


def logo_split(
    records: list[Record], held_out: str
) -> tuple[list[Record], list[Record], list[Record]]:
    """train/val without any record of `held_out` (its fakes *and* its matched reals),
    test = the full test split, so seen and unseen generators are scored side by side."""
    if held_out not in generators(records):
        raise ValueError(f"unknown generator {held_out!r}")
    train = [r for r in records if r.split == "train" and r.generator != held_out]
    val = [r for r in records if r.split == "val" and r.generator != held_out]
    test = [r for r in records if r.split == "test"]
    return train, val, test


def evaluate_records(records: list[Record], probs: Sequence[float]) -> dict:
    return evaluate([r.label for r in records], probs, [r.generator for r in records])


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def run_logo(records: list[Record], fit_predict: FitPredict, out_dir: Path, name: str, **info):
    """One fold per generator -> out_dir/logo_<gen>.json, plus out_dir/logo_summary.json
    comparing the held-out generator with the mean over the generators seen in training."""
    out_dir = Path(out_dir)
    folds = {}
    for g in generators(records):
        train, val, test = logo_split(records, g)
        metrics = evaluate_records(test, fit_predict(train, val, test))
        seen = [s for gen, s in metrics["per_generator"].items() if gen != g]
        folds[g] = {
            "held_out": {k: metrics["per_generator"][g][k] for k in SUMMARY_KEYS},
            "seen": {k: _mean(s[k] for s in seen) for k in SUMMARY_KEYS},
        }
        write_metrics(
            metrics,
            out_dir / f"logo_{g}.json",
            f"{name}/logo_{g}",
            held_out=g,
            train_generators=generators(train),
            **info,
        )
    summary = {
        "protocol": "leave-one-generator-out",
        "folds": folds,
        "mean_held_out": {k: _mean(f["held_out"][k] for f in folds.values()) for k in SUMMARY_KEYS},
        "mean_seen": {k: _mean(f["seen"][k] for f in folds.values()) for k in SUMMARY_KEYS},
    }
    return write_metrics(summary, out_dir / "logo_summary.json", f"{name}/logo_summary", **info)
