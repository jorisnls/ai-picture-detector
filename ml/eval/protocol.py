"""Generalization protocols. Both take the same fit_predict, so every model runs identical folds.

- Leave-one-generator-out (LOGO): train without generator X, then test on X (D13).
  The honest test for a detector: new generators appear all the time, so performance on a
  generator never seen in training matters more than performance on familiar ones.
- Cross-generator matrix: train on generator A only, test on every generator B (D22).
  Shows which generators "teach" the model something that transfers to others.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from ml.data.manifest import Record
from ml.eval.metrics import THRESHOLD, evaluate, write_metrics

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


def evaluate_records(records: list[Record], probs: Sequence[float], threshold=THRESHOLD) -> dict:
    return evaluate([r.label for r in records], probs, [r.generator for r in records], threshold)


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


def single_generator_split(
    records: list[Record], train_on: str
) -> tuple[list[Record], list[Record], list[Record]]:
    """train/val = only `train_on` (its fakes and its matched reals), test = the full test split."""
    if train_on not in generators(records):
        raise ValueError(f"unknown generator {train_on!r}")
    train = [r for r in records if r.split == "train" and r.generator == train_on]
    val = [r for r in records if r.split == "val" and r.generator == train_on]
    test = [r for r in records if r.split == "test"]
    return train, val, test


def cross_generator(
    records: list[Record], fit_predict: FitPredict, out_dir: Path, name: str, **info
) -> dict:
    """One model per training generator -> out_dir/train_<gen>.json, plus
    out_dir/cross_generator_summary.json with matrix[train_gen][test_gen] = headline scores."""
    out_dir = Path(out_dir)
    matrix = {}
    for g in generators(records):
        train, val, test = single_generator_split(records, g)
        metrics = evaluate_records(test, fit_predict(train, val, test))
        matrix[g] = {
            tg: {k: s[k] for k in SUMMARY_KEYS} for tg, s in metrics["per_generator"].items()
        }
        write_metrics(
            metrics, out_dir / f"train_{g}.json", f"{name}/train_{g}", train_generators=[g], **info
        )
    summary = {"protocol": "cross-generator", "matrix": matrix}
    return write_metrics(
        summary, out_dir / "cross_generator_summary.json", f"{name}/cross_generator", **info
    )
