import json

import pytest

from ml.eval.protocol import generators, logo_split, run_logo

GENS = ["adm", "biggan", "sdv5"]


@pytest.mark.parametrize("held_out", GENS)
def test_held_out_generator_never_in_training(held_out, logo_records):
    train, val, test = logo_split(logo_records, held_out)
    assert held_out not in generators(train) + generators(val)
    assert generators(train) == generators(val) == sorted(set(GENS) - {held_out})
    # held-out generator is in test with both classes, so its AUC is defined
    assert {r.label for r in test if r.generator == held_out} == {0, 1}
    assert {r.split for r in train} == {"train"} and {r.split for r in val} == {"val"}
    assert test == [r for r in logo_records if r.split == "test"]


def test_unknown_generator_raises(logo_records):
    with pytest.raises(ValueError):
        logo_split(logo_records, "dalle")


def test_run_logo_writes_folds_and_summary(tmp_path, logo_records):
    def fit_predict(train, val, test):
        # "model" that only recognises fakes from generators it was trained on
        seen = set(generators(train))
        return [0.9 if r.label and r.generator in seen else 0.1 for r in test]

    summary = run_logo(logo_records, fit_predict, tmp_path, "dummy", model="dummy")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [f"logo_{g}.json" for g in GENS] + ["logo_summary.json"]
    )
    fold = json.loads((tmp_path / "logo_biggan.json").read_text())
    assert fold["held_out"] == "biggan" and fold["train_generators"] == ["adm", "sdv5"]
    assert summary["mean_seen"]["accuracy"] == 1.0
    assert summary["mean_held_out"]["accuracy"] == 0.5
    assert summary["mean_held_out"]["fake_recall"] == 0.0
    assert set(summary["folds"]) == set(GENS)
