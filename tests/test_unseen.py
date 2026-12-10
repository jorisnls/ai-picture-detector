import hashlib
import io
import json
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from ml.data import unseen
from ml.data.manifest import read_csv


def _img(w, h, seed):
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


ROWS = [  # (label, model, type) -- what the OpenFake selection must keep or skip
    *[("fake", "flux.2-klein", "image")] * 4,
    *[("fake", "veo-3", "video")] * 2,  # video frames: skip
    *[("real", "docci", "real")] * 3,
    *[("real", "imagenet", "real")] * 2,  # ImageNet reals: skip (training overlap)
    *[("fake", "gpt-image-2", "Base")] * 1,  # below MIN_IMAGES after quota: dropped
]


@pytest.fixture
def openfake_shard(tmp_path):
    rows = []
    for i, (label, model, typ) in enumerate(ROWS):
        data = _img(64, 48, 1000 + i)
        rows.append({"image": {"bytes": data, "path": None}, "label": label, "model": model,
                     "type": typ, "image_sha256": hashlib.sha256(data).hexdigest()})  # fmt: skip
    rows.append(dict(rows[0]))  # exact duplicate: skip
    path = tmp_path / "test-00000-of-00001.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=4)
    return path


def test_wanted_rule():
    counts, seen = Counter({"flux": 2}), {"dup"}
    row = {"label": "fake", "model": "flux", "type": "image", "image_sha256": "a"}
    assert unseen.wanted(row, counts, seen, 3, 5)
    assert not unseen.wanted(row, counts, seen, 2, 5)  # quota full
    assert not unseen.wanted({**row, "image_sha256": "dup"}, counts, seen, 3, 5)
    assert not unseen.wanted({**row, "type": "video"}, counts, seen, 3, 5)
    real = {"label": "real", "model": "imagenet", "type": "real", "image_sha256": "b"}
    assert not unseen.wanted(real, counts, seen, 3, 5)
    assert unseen.wanted({**real, "model": "docci"}, counts, seen, 3, 5)


def test_build_end_to_end(synthbuster_tree, openfake_shard, tmp_path, monkeypatch):
    monkeypatch.setattr(unseen, "MIN_IMAGES", 2)
    out = tmp_path / "out"
    s = unseen.build(*synthbuster_tree, out, per_generator=3, n_real=2, workers=1,
                     shards=[openfake_shard])  # fmt: skip
    records = read_csv(out / "unseen.csv")
    by = Counter((unseen.pool(r), r.generator, r.label) for r in records)
    assert by == {
        ("synthbuster", "dalle3", 1): 3, ("synthbuster", "firefly", 1): 3,
        ("synthbuster", "raise", 0): 3,
        ("openfake", "flux.2-klein", 1): 3, ("openfake", "docci", 0): 2,
    }  # fmt: skip
    assert s["openfake_dropped_small"] == {"gpt-image-2": 1}
    assert s["unreadable"] == [f"{unseen.RAISE_SLUG}/synthbuster_real_raise/broken.TIF"]
    assert s["pools"]["openfake"] == ["docci", "flux.2-klein"]
    for r in records:  # every image went through the canonical preprocessing
        with Image.open(out / r.path) as img:
            assert img.format == "JPEG" and img.size == (256, 256)
    assert not list((out / "images/unseen/openfake/gpt-image-2").rglob("*.jpg"))
    assert json.loads((out / "unseen_summary.json").read_text())["n_final"] == len(records)
