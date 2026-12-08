"""Torch tests: skipped locally (no torch on Intel Mac, D6), run by the Kaggle notebook."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from ml.data.loading import MODES  # noqa: E402
from ml.eval.protocol import run_logo  # noqa: E402
from ml.models import resnet  # noqa: E402

TINY = {"epochs": 1, "batch_size": 8, "pretrained": False, "num_workers": 0, "device": "cpu"}


def _split(records, s):
    return [r for r in records if r.split == s]


@pytest.mark.parametrize("mode", MODES)
def test_train_and_predict(prepared, mode):
    raw, data, records = prepared
    train = _split(records, "train")[:16]
    model = resnet.train(train, _split(records, "val")[:4], mode, data, raw, **TINY)
    test = _split(records, "test")
    probs = resnet.predict(model, test, mode, data, raw, num_workers=0, device="cpu")
    assert len(probs) == len(test) and all(0 <= p <= 1 for p in probs)


def test_transform_output_shape(prepared):
    raw, data, records = prepared
    for mode in MODES:
        for is_train in (True, False):
            x, y = resnet.Images(records[:1], mode, is_train, data, raw)[0]
            assert tuple(x.shape) == (3, resnet.CROP, resnet.CROP) and y == records[0].label


def test_fit_predict_runs_in_logo(prepared, tmp_path):
    raw, data, records = prepared
    fp = resnet.make_fit_predict("controlled", data, raw, **TINY)
    run_logo(records, fp, tmp_path / "logo", "tiny")
    summary = json.loads((tmp_path / "logo" / "logo_summary.json").read_text())
    assert set(summary["folds"]) == {r.generator for r in records}


def test_entrypoint_writes_2x2_metrics(prepared, tmp_path, monkeypatch):
    raw, data, records = prepared
    build = resnet.build_model
    monkeypatch.setattr(resnet, "build_model", lambda pretrained=True: build(False))
    from ml.models import train_resnet

    out = tmp_path / "out"
    args = ["--data", str(data), "--raw", str(raw), "--out", str(out)]
    train_resnet.main(args + ["--epochs", "1", "--batch-size", "8", "--num-workers", "0"])
    n_test = sum(r.split == "test" for r in records)
    for train_mode in MODES:
        assert (out / f"resnet50_{train_mode}.pt").exists()
        for test_mode in MODES:
            m = json.loads((out / f"resnet50_{train_mode}__test_{test_mode}.json").read_text())
            assert m["train_pipeline"] == train_mode and m["test_pipeline"] == test_mode
            assert m["overall"]["n"] == n_test and m["epochs"] == 1
