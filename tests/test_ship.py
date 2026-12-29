import json

import pytest

from ml.eval import ship
from ml.eval.metrics import threshold_for_false_alarms


def test_threshold_meets_the_limit_in_every_group():
    easy = [0.1] * 100
    hard = [0.1] * 90 + [0.72] * 10
    assert threshold_for_false_alarms({"a": easy}, 0.05) == 0.5  # never below 0.5
    assert threshold_for_false_alarms({"a": easy, "b": hard}, 0.05) == 0.73
    assert threshold_for_false_alarms({"b": hard}, 0.10) == 0.5
    with pytest.raises(ValueError):
        threshold_for_false_alarms({"a": [1.0] * 10}, 0.05)


def _docs(new_auc=0.75, docci=0.9, pointing=0.7):
    real = {"roc_auc": None}
    return (
        {"overall": {"roc_auc": 0.97}},
        {
            "pools": {"synthbuster": ["dalle3", "raise"], "openfake": ["docci", "x", "y"]},
            "real_groups": ["docci", "raise"],
            "per_generator": {
                "x": {"roc_auc": new_auc - 0.1}, "y": {"roc_auc": new_auc + 0.1},
                "dalle3": {"roc_auc": 0.1},  # Synthbuster is not part of the rule
                "docci": {**real, "real_recall": docci}, "raise": {**real, "real_recall": 0.9},
            },
        },
        {"splice": {"pointing_game": {"one_pass": pointing, "random_backbone": 0.5}}},
    )  # fmt: skip


def test_every_check_can_block_shipping():
    assert all(c["ok"] for c in ship.checks(*_docs()).values())
    for bad in ({"new_auc": 0.69}, {"docci": 0.84}, {"pointing": 0.45}):
        assert not all(c["ok"] for c in ship.checks(*_docs(**bad)).values())


def test_main_writes_the_decision(tmp_path):
    names = ("test_resnet50_v2", "unseen_resnet50_v2", "explain/explain_resnet50_v2")
    (tmp_path / "explain").mkdir()
    for n, d in zip(names, _docs(docci=0.5), strict=True):
        (tmp_path / f"{n}.json").write_text(json.dumps(d))
    assert ship.main(["--results", str(tmp_path)]) is False
    assert json.loads((tmp_path / "ship_rule.json").read_text())["ship"] is False
