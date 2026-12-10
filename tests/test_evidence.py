import json
from pathlib import Path

from ml.export import evidence

ROOT = Path(__file__).resolve().parents[1]


def test_histogram_splits_bins_into_real_and_fake():
    h = evidence.histogram({"edges": [0, 0.5, 1], "count": [10, 4], "frac_fake": [0.1, None]})
    assert h == {"edges": [0, 0.5, 1], "real": [9, 4], "fake": [1, 0]}


def test_collect_reads_the_committed_results():
    e = evidence.collect(ROOT / "results")
    assert e["test"]["n"] == 7000 and e["test"]["accuracy"] == 0.929
    assert sum(e["histogram"]["real"]) + sum(e["histogram"]["fake"]) == 7000
    assert set(e["unseen"]["pools"]) == {"synthbuster", "openfake"}
    assert e["heatmap"]["pointing_game"] == 0.785
    assert all(Path(ROOT / p).exists() for p in e["sources"].values())


def test_web_evidence_file_is_up_to_date():
    """The page's numbers must match results/. Fix: `python -m ml.export.evidence`."""
    committed = json.loads((ROOT / "web" / "src" / "evidence.json").read_text())
    assert committed == evidence.collect(ROOT / "results")
