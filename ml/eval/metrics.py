"""Turn predictions into metrics. Models only output p(fake); everything else happens here.

See docs/decisions.md D11-D12.
"""

import csv
import json
import subprocess
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

THRESHOLD = 0.5
N_BINS = 10
PRED_FIELDS = ("path", "label", "generator", "prob_fake")


def _check(labels, probs) -> tuple[np.ndarray, np.ndarray]:
    labels, probs = np.asarray(labels, dtype=int), np.asarray(probs, dtype=float)
    if labels.shape != probs.shape or labels.ndim != 1 or len(labels) == 0:
        raise ValueError(f"need two equal-length 1-D arrays, got {labels.shape} and {probs.shape}")
    if not set(np.unique(labels)) <= {0, 1}:
        raise ValueError("labels must be 0 (real) or 1 (fake)")
    if np.isnan(probs).any() or probs.min() < 0 or probs.max() > 1:
        raise ValueError("probs must be probabilities in [0, 1] without NaN")
    return labels, probs


def reliability(labels, probs, n_bins: int = N_BINS) -> dict:
    """Equal-width bins on p(fake). Per bin: how many images, mean predicted p(fake),
    and the fraction that really is fake. Calibrated model: mean_prob == frac_fake in every bin."""
    labels, probs = _check(labels, probs)
    idx = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    count, mean_prob, frac_fake = [], [], []
    for b in range(n_bins):
        m = idx == b
        count.append(int(m.sum()))
        mean_prob.append(float(probs[m].mean()) if m.any() else None)
        frac_fake.append(float(labels[m].mean()) if m.any() else None)
    edges = np.linspace(0, 1, n_bins + 1).round(6).tolist()
    return {"edges": edges, "count": count, "mean_prob": mean_prob, "frac_fake": frac_fake}


def ece(labels, probs, n_bins: int = N_BINS) -> float:
    """Expected calibration error: bin-size-weighted mean of |mean p(fake) - fraction fake|."""
    r = reliability(labels, probs, n_bins)
    n = sum(r["count"])
    bins = zip(r["count"], r["mean_prob"], r["frac_fake"], strict=True)
    return float(sum(c / n * abs(p - f) for c, p, f in bins if c))


def scores(labels, probs, threshold: float = THRESHOLD) -> dict:
    """Headline numbers for one set of predictions."""
    labels, probs = _check(labels, probs)
    pred = (probs >= threshold).astype(int)
    fake, real = labels == 1, labels == 0
    return {
        "n": int(len(labels)),
        "n_fake": int(fake.sum()),
        "accuracy": float(accuracy_score(labels, pred)),
        # AUC needs both classes; None instead of a crash keeps one-class subsets reportable
        "roc_auc": float(roc_auc_score(labels, probs)) if fake.any() and real.any() else None,
        "fake_recall": float(pred[fake].mean()) if fake.any() else None,  # fakes caught
        "real_recall": float(1 - pred[real].mean()) if real.any() else None,  # reals let through
        "ece": ece(labels, probs),
    }


def evaluate(
    labels: Sequence[int],
    probs: Sequence[float],
    generators: Sequence[str],
    threshold: float = THRESHOLD,
    pools: Sequence[str] | None = None,
) -> dict:
    """Overall + per-generator scores + reliability bins.

    `pools` (one source id per prediction) is for test sets whose reals are not matched per
    generator but shared (D25): a fake generator is then scored on its fakes plus all reals of
    its pool, and each group of reals is scored on its own (real_recall = no false alarm)."""
    labels, probs = _check(labels, probs)
    generators = np.asarray(generators, dtype=str)
    if generators.shape != labels.shape:
        raise ValueError("generators must have one entry per prediction")
    if pools is not None:
        pools = np.asarray(pools, dtype=str)
        if pools.shape != labels.shape:
            raise ValueError("pools must have one entry per prediction")
    per_generator = {}
    for g in sorted(set(generators)):
        m = generators == g
        if pools is not None and labels[m].all():  # fake generator: add its pool's reals
            m = m | ((labels == 0) & np.isin(pools, pools[m]))
        per_generator[g] = scores(labels[m], probs[m], threshold)
    return {
        "threshold": threshold,
        "overall": scores(labels, probs, threshold),
        "per_generator": per_generator,
        "reliability": reliability(labels, probs),
    }


def attack_success(labels, clean, attacked, threshold: float = THRESHOLD) -> dict:
    """How often an attack flips the verdict, counted only on images that were right before it
    (D39). Fakes: pushed below the threshold (and below 0.5). Reals: pushed to it or above."""
    labels, clean = _check(labels, clean)
    _, attacked = _check(labels, attacked)
    fake = (labels == 1) & (clean >= threshold)
    real = (labels == 0) & (clean < threshold)
    return {
        "n_fake": int(fake.sum()),
        "fake_missed": float((attacked[fake] < threshold).mean()) if fake.any() else None,
        "fake_leans_real": float((attacked[fake] < 0.5).mean()) if fake.any() else None,
        "n_real": int(real.sum()),
        "real_accused": float((attacked[real] >= threshold).mean()) if real.any() else None,
    }


def threshold_for_false_alarms(real_probs: dict[str, Sequence[float]], max_rate: float) -> float:
    """Smallest whole-percent threshold >= 0.5 at which every group of real photos has at most
    `max_rate` of its images called fake (D36). Pass validation reals only, never test reals."""
    for t in range(50, 101):
        if all((np.asarray(p) >= t / 100).mean() <= max_rate for p in real_probs.values()):
            return t / 100
    raise ValueError("no threshold reaches the false-alarm limit")


def _git_info() -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True
            ).stdout.strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def write_metrics(metrics: dict, path: Path, name: str, **info) -> dict:
    """Write one metrics JSON with provenance (name, time, git commit) and caller info
    such as model, train_generators, held_out."""
    out = {
        "name": name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **_git_info(),
        **info,
        **metrics,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    return out


def write_predictions(paths, labels, generators, probs, path: Path) -> None:
    """Raw predictions as CSV, so any run can be re-scored without re-running the model."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(PRED_FIELDS)
        w.writerows(zip(paths, labels, generators, probs, strict=True))


def read_predictions(path: Path) -> dict:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {
        "paths": [r["path"] for r in rows],
        "labels": [int(r["label"]) for r in rows],
        "generators": [r["generator"] for r in rows],
        "probs": [float(r["prob_fake"]) for r in rows],
    }
