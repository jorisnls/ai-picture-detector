"""Linear probe on frozen image embeddings (M4, D21). numpy/sklearn only, so it runs anywhere.

Standardize each embedding dimension, then logistic regression -> p(fake).
Fixed hyperparameters; val is only logged, never used to pick anything (same rule as D15).
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.data.manifest import Record
from ml.eval.metrics import scores

C = 1.0
MAX_ITER = 5000


def fit(X: np.ndarray, y) -> Pipeline:
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=MAX_ITER))
    return probe.fit(X, np.asarray(y, dtype=int))


def predict(probe: Pipeline, X: np.ndarray) -> list[float]:
    """p(fake) per row."""
    return probe.predict_proba(X)[:, 1].astype(float).tolist()


def as_linear(probe: Pipeline) -> tuple[np.ndarray, float]:
    """Fold scaler + logistic regression into one linear layer: p(fake) = sigmoid(x @ w + b).
    Used to export the probe next to the CLIP encoder (M6)."""
    scaler, lr = probe[0], probe[-1]
    w = lr.coef_[0] / scaler.scale_
    b = float(lr.intercept_[0] - np.sum(w * scaler.mean_))
    return w, b


def stack(embeddings: dict[str, np.ndarray], records: list[Record]) -> np.ndarray:
    """Embedding matrix for `records`, in order (`embeddings` maps record.path -> vector)."""
    return np.stack([embeddings[r.path] for r in records])


def make_fit_predict(embeddings: dict[str, np.ndarray]):
    """Adapter for ml.eval.protocol (run_logo, cross_generator). `embeddings` maps record.path
    to its embedding vector."""

    def fit_predict(train, val, test):
        probe = fit(stack(embeddings, train), [r.label for r in train])
        if val:
            s = scores([r.label for r in val], predict(probe, stack(embeddings, val)))
            print(f"  probe on {len(train)} images: val acc {s['accuracy']:.3f}", flush=True)
        return predict(probe, stack(embeddings, test))

    return fit_predict
