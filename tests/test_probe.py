import json

import numpy as np

from ml.eval.metrics import scores
from ml.eval.protocol import cross_generator, run_logo
from ml.models import probe


def _blobs(n=200, d=16, seed=0):
    """Two Gaussian blobs: fakes shifted along every dimension."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    X = rng.normal(size=(n, d)) * 3 + 5 + y[:, None] * 4.0
    return X, y


def test_probe_separates_blobs():
    X, y = _blobs()
    p = probe.fit(X[:150], y[:150])
    assert scores(y[150:], probe.predict(p, X[150:]))["accuracy"] > 0.9


def test_as_linear_matches_predict_proba():
    X, y = _blobs()
    p = probe.fit(X, y)
    w, b = probe.as_linear(p)
    folded = 1 / (1 + np.exp(-(X @ w + b)))
    np.testing.assert_allclose(folded, probe.predict(p, X), atol=1e-9)


def _embeddings(records, d=8):
    """Fakes carry a generator-specific direction; reals are noise."""
    rng = np.random.default_rng(0)
    dirs = {g: rng.normal(size=d) for g in sorted({r.generator for r in records})}
    return {r.path: rng.normal(size=d) + (3 * dirs[r.generator] if r.label else 0) for r in records}


def test_adapter_runs_in_both_protocols(tmp_path, logo_records):
    fp = probe.make_fit_predict(_embeddings(logo_records))
    logo = run_logo(logo_records, fp, tmp_path / "logo", "probe")
    cross = cross_generator(logo_records, fp, tmp_path / "cross", "probe")
    assert logo["mean_seen"]["accuracy"] > 0.8
    assert set(cross["matrix"]) == {r.generator for r in logo_records}
    assert json.loads((tmp_path / "cross" / "cross_generator_summary.json").read_text())["matrix"]
