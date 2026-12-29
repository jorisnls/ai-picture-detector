import json

import numpy as np
import pytest

from ml.eval import evaluate as evaluate_cli
from ml.eval.metrics import (
    ece,
    evaluate,
    read_predictions,
    reliability,
    scores,
    write_metrics,
    write_predictions,
)

LABELS = [0, 0, 0, 0, 1, 1, 1, 1]


def test_perfect_predictor():
    s = scores(LABELS, [0.1, 0.2, 0.0, 0.3, 0.9, 0.8, 1.0, 0.7])
    assert s["accuracy"] == s["roc_auc"] == s["fake_recall"] == s["real_recall"] == 1.0
    assert s["n"] == 8 and s["n_fake"] == 4


def test_inverted_predictor_has_auc_zero():
    s = scores(LABELS, [0.9, 0.8, 1.0, 0.7, 0.1, 0.2, 0.0, 0.3])
    assert s["accuracy"] == 0.0 and s["roc_auc"] == 0.0


def test_constant_predictor_is_chance():
    s = scores(LABELS, [0.5] * 8)
    assert s["roc_auc"] == 0.5
    assert s["accuracy"] == 0.5  # 0.5 >= threshold: everything called fake
    assert s["fake_recall"] == 1.0 and s["real_recall"] == 0.0


def test_threshold_changes_accuracy_but_not_auc():
    probs = [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.95]
    a, b = scores(LABELS, probs, 0.5), scores(LABELS, probs, 0.9)
    assert a["roc_auc"] == b["roc_auc"] == 1.0
    assert a["accuracy"] == 1.0 and b["accuracy"] == 5 / 8


def test_ece_hand_computed():
    # bin [0.2,0.3): p=0.2,0.2, 1 of 2 fake -> |0.2-0.5|=0.3, weight 2/4
    # bin [0.9,1.0]: p=0.9,1.0, 2 of 2 fake -> |0.95-1|=0.05, weight 2/4
    assert ece([0, 1, 1, 1], [0.2, 0.2, 0.9, 1.0]) == pytest.approx(0.5 * 0.3 + 0.5 * 0.05)


def test_ece_calibrated_vs_overconfident():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 50_000)
    y = (rng.uniform(0, 1, p.size) < p).astype(int)  # P(fake | p) = p: calibrated by construction
    assert ece(y, p) < 0.01
    overconfident = np.where(p >= 0.5, 1.0, 0.0)
    assert ece(y, overconfident) > 0.2


def test_reliability_bins():
    r = reliability([0, 1, 1], [0.05, 0.55, 1.0])
    assert len(r["edges"]) == 11 and sum(r["count"]) == 3
    assert r["count"][0] == r["count"][5] == r["count"][9] == 1  # p=1.0 lands in the last bin
    assert r["mean_prob"][1] is None


def test_per_generator_matches_manual():
    labels = [0, 1, 0, 1, 0, 1, 0, 1]
    probs = [0.1, 0.9, 0.2, 0.8, 0.6, 0.4, 0.3, 0.7]
    gens = ["a"] * 4 + ["b"] * 4
    m = evaluate(labels, probs, gens)
    assert set(m["per_generator"]) == {"a", "b"}
    assert m["per_generator"]["a"]["accuracy"] == 1.0
    assert m["per_generator"]["b"]["accuracy"] == 0.5
    assert m["per_generator"]["b"]["fake_recall"] == 0.5
    assert m["overall"]["accuracy"] == 0.75


def test_one_class_subset_has_no_auc():
    s = scores([1, 1], [0.9, 0.2])
    assert s["roc_auc"] is None and s["real_recall"] is None and s["fake_recall"] == 0.5


@pytest.mark.parametrize(
    "labels,probs,gens",
    [
        ([0, 1], [0.5], ["a", "a"]),  # length mismatch
        ([0, 1], [0.5, 0.5], ["a"]),  # generators mismatch
        ([0, 2], [0.5, 0.5], ["a", "a"]),  # bad label
        ([0, 1], [0.5, 1.5], ["a", "a"]),  # not a probability
        ([0, 1], [0.5, float("nan")], ["a", "a"]),
        ([], [], []),
    ],
)
def test_bad_input_raises(labels, probs, gens):
    with pytest.raises(ValueError):
        evaluate(labels, probs, gens)


def test_write_metrics_json(tmp_path):
    m = evaluate(LABELS, [0.1] * 4 + [0.9] * 4, ["a"] * 8)
    write_metrics(m, tmp_path / "x.json", "exp1", model="dummy", held_out=None)
    d = json.loads((tmp_path / "x.json").read_text())
    for key in (
        "name",
        "created",
        "git_commit",
        "git_dirty",
        "model",
        "threshold",
        "overall",
        "per_generator",
        "reliability",
    ):
        assert key in d
    assert d["name"] == "exp1" and d["overall"]["accuracy"] == 1.0


def test_cli_roundtrip(tmp_path):
    gens = ["a"] * 4 + ["b"] * 4
    probs = [0.1, 0.2, 0.9, 0.8, 0.4, 0.6, 0.3, 0.7]
    labels = [0, 0, 1, 1, 0, 1, 0, 1]
    write_predictions([f"{i}.jpg" for i in range(8)], labels, gens, probs, tmp_path / "p.csv")
    assert read_predictions(tmp_path / "p.csv")["probs"] == probs
    evaluate_cli.main(
        ["--predictions", str(tmp_path / "p.csv"), "--name", "e", "--out", str(tmp_path)]
    )
    d = json.loads((tmp_path / "e.json").read_text())
    assert d["overall"] == evaluate(labels, probs, gens)["overall"]


def test_pooled_reals_score_each_fake_generator_against_its_own_pool():
    from ml.eval.metrics import evaluate

    # pool a: reals r1 + fakes of gen x; pool b: reals r2 + fakes of gen y
    labels = [0, 0, 1, 1, 0, 0, 1, 1]
    probs = [0.1, 0.2, 0.9, 0.8, 0.6, 0.7, 0.3, 0.95]
    gens = ["r1", "r1", "x", "x", "r2", "r2", "y", "y"]
    pools = ["a"] * 4 + ["b"] * 4
    m = evaluate(labels, probs, gens, pools=pools)["per_generator"]
    assert m["x"]["n"] == 4 and m["x"]["roc_auc"] == 1.0  # x's fakes vs. pool a's reals only
    assert m["y"]["n"] == 4 and m["y"]["fake_recall"] == 0.5 and m["y"]["real_recall"] == 0.0
    assert m["r1"]["n"] == 2 and m["r1"]["real_recall"] == 1.0 and m["r1"]["roc_auc"] is None
    # without pools: behaviour unchanged (one-class groups)
    assert evaluate(labels, probs, gens)["per_generator"]["x"]["roc_auc"] is None


def test_attack_success_counts_only_images_that_were_right_before():
    from ml.eval.metrics import attack_success

    labels = [1, 1, 1, 0, 0]
    clean = [0.9, 0.95, 0.3, 0.1, 0.9]  # third fake and second real were wrong already
    s = attack_success(labels, clean, [0.6, 0.2, 0.1, 0.85, 0.1], threshold=0.8)
    assert s == {"n_fake": 2, "fake_missed": 1.0, "fake_leans_real": 0.5,
                 "n_real": 1, "real_accused": 1.0}  # fmt: skip
