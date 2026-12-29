"""Retraining entrypoint: skipped locally (no torch, D6), run by the Kaggle notebook."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from PIL import Image  # noqa: E402

from ml.data import unseen  # noqa: E402
from ml.data.manifest import Record, write_csv  # noqa: E402
from ml.models import resnet, train_v2  # noqa: E402

GENS = {
    "gpt-image-1": 1,
    "flux.2-dev": 1,
    "flux.2-klein-4b": 1,
    "sd-3.5": 1,
    "laion": 0,
    "pexels": 0,
}


@pytest.fixture
def openfake(tmp_path):
    root = tmp_path / "openfake"
    for split, n in (("train", 4), ("val", 2)):
        records = []
        for g, label in GENS.items():
            for i in range(n):
                path = f"images/openfake_train/openfake/{g}/{split}{i}.jpg"
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (256, 256), (40 * i, 90, 200 * label)).save(root / path)
                records.append(Record(path, label, g, split, "", "PNG", 1, 1, path))
        write_csv(records, root / f"{split}.csv")
    return root


def test_dev_split_removes_dev_generators_and_stays_balanced(openfake):
    m = train_v2._absolute(openfake)
    tr, va, dev = train_v2.dev_split(m["train"], m["val"])
    assert not [r for r in tr + va if train_v2.dev_group(r.generator)]
    assert {r.generator for r in dev} == {"gpt-image-1", "flux.2", "laion", "pexels"}
    assert not {r.path for r in tr} & {r.path for r in dev}


def test_pick_variant_prefers_degraded_on_a_tie():
    assert train_v2.pick_variant(0.805, 0.80) == "degraded"
    assert train_v2.pick_variant(0.82, 0.80) == "plain"


def test_entrypoint(prepared, openfake, synthbuster_tree, tmp_path, monkeypatch):
    _, genimage, _ = prepared
    un, out = tmp_path / "unseen", tmp_path / "out"
    unseen.build(*synthbuster_tree, un, openfake=False, workers=1)
    build = resnet.build_model
    monkeypatch.setattr(resnet, "build_model", lambda pretrained=True: build(False))
    # one epoch from random weights can't meet the real limit
    monkeypatch.setattr(train_v2, "MAX_FALSE_ALARMS", 1.0)
    train_v2.main(["--genimage", str(genimage), "--openfake", str(openfake), "--unseen", str(un),
                   "--out", str(out), "--epochs", "1", "--batch-size", "16",
                   "--num-workers", "0"])  # fmt: skip
    assert (out / "resnet50_v2.pt").exists()
    names = ("dev_plain", "val_resnet50_v2", "test_resnet50_v2", "unseen_resnet50_v2",
             "unseen_t050_resnet50_v2", "unseen_formats_resnet50_v2")  # fmt: skip
    docs = {n: json.loads((out / f"{n}.json").read_text()) for n in names}
    assert set(docs["dev_plain"]["per_generator"]) == {"gpt-image-1", "flux.2", "laion", "pexels"}
    assert docs["test_resnet50_v2"]["variant"] in ("plain", "degraded")
    assert docs["unseen_t050_resnet50_v2"]["threshold"] == 0.5
    assert "raise:TIFF" in docs["unseen_formats_resnet50_v2"]["per_generator"]
