import json

import pytest

from ml.data.manifest import Record
from ml.eval.protocol import generators, logo_split, run_logo

GENS = ["adm", "biggan", "sdv5"]


def _records():
    out = []
    for g in GENS:
        for split, n in (("train", 6), ("val", 2), ("test", 4)):
            for label in (0, 1):
                for i in range(n):
                    out.append(
                        Record(
                            f"{split}/{g}/{label}/{i}.jpg", label, g, split, "", "JPEG", 1, 1, ""
                        )
                    )
    return out


@pytest.mark.parametrize("held_out", GENS)
def test_held_out_generator_never_in_training(held_out):
    train, val, test = logo_split(_records(), held_out)
    assert held_out not in generators(train) + generators(val)
    assert generators(train) == generators(val) == sorted(set(GENS) - {held_out})
    # held-out generator is in test with both classes, so its AUC is defined
    assert {r.label for r in test if r.generator == held_out} == {0, 1}
    assert {r.split for r in train} == {"train"} and {r.split for r in val} == {"val"}
    assert test == [r for r in _records() if r.split == "test"]


def test_unknown_generator_raises():
    with pytest.raises(ValueError):
        logo_split(_records(), "dalle")


def test_run_logo_writes_folds_and_summary(tmp_path):
    def fit_predict(train, val, test):
        # "model" that only recognises fakes from generators it was trained on
        seen = set(generators(train))
        return [0.9 if r.label and r.generator in seen else 0.1 for r in test]

    summary = run_logo(_records(), fit_predict, tmp_path, "dummy", model="dummy")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [f"logo_{g}.json" for g in GENS] + ["logo_summary.json"]
    )
    fold = json.loads((tmp_path / "logo_biggan.json").read_text())
    assert fold["held_out"] == "biggan" and fold["train_generators"] == ["adm", "sdv5"]
    assert summary["mean_seen"]["accuracy"] == 1.0
    assert summary["mean_held_out"]["accuracy"] == 0.5
    assert summary["mean_held_out"]["fake_recall"] == 0.0
    assert set(summary["folds"]) == set(GENS)
