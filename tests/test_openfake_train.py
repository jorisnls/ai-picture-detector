import hashlib
import io
import json
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from ml.data import openfake_train as oft
from ml.data.manifest import Record, read_csv, write_csv
from ml.data.unseen import evenly_spaced

ROWS = [
    *[("fake", "sd-3.5", "base")] * 14,  # over the quota of 12
    *[("fake", "flux.2-dev", "Base")] * 8,
    *[("fake", "veo", "video")] * 2,  # skip
    *[("fake", "imagen-4.0", "base-watermarked")] * 2,  # skip
    *[("fake", "tiny-random-sana", "Base")] * 2,  # skip
    *[("real", "laion", "real")] * 13,
    *[("real", "pexels", "real")] * 11,
    *[("real", "docci", "real")] * 2,  # skip: test source
]


def _png(seed):
    a = np.random.default_rng(seed).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return buf.getvalue()


def _shard(path, rows):
    out = []
    for i, (label, model, typ) in enumerate(rows):
        data = _png(i)
        out.append({"image": {"bytes": data, "path": None}, "label": label, "model": model,
                    "type": typ, "image_sha256": hashlib.sha256(data).hexdigest()})  # fmt: skip
    pq.write_table(pa.Table.from_pylist(out), path, row_group_size=10)
    return path


def _known(tmp_path):
    """GenImage and unseen manifests; the unseen set holds the very first LAION image."""
    laion0 = hashlib.sha256(_png(28)).hexdigest()

    def rec(gen, path, sha):
        return Record(path, 1, gen, "x", "", "PNG", 1, 1, sha)

    un, gi = tmp_path / "unseen", tmp_path / "genimage"
    un.mkdir()
    gi.mkdir()
    write_csv([rec("gpt-image-2", "images/unseen/openfake/gpt-image-2/a.jpg", laion0),
               rec("dalle3", "images/unseen/synthbuster/dalle3/a.jpg", "s")],
              un / "unseen.csv")  # fmt: skip
    for s in ("train", "val", "test"):
        write_csv([rec("adm", f"{s}.jpg", s)], gi / f"{s}.csv")
    return gi, un


def test_build_selects_balances_and_splits(tmp_path):
    out = tmp_path / "out"
    shard = _shard(tmp_path / "train-0.parquet", ROWS)
    s = oft.build(*_known(tmp_path), out, per_generator=12, per_real_source=100, shards=[shard])
    records = {k: read_csv(out / f"{k}.csv") for k in ("train", "val")}
    every = records["train"] + records["val"]
    n = Counter(r.generator for r in every)
    assert set(n) == {"sd-3.5", "flux.2-dev", "laion", "pexels"}
    assert n["sd-3.5"] + n["flux.2-dev"] == 20 and n["laion"] == n["pexels"] == 10
    assert {r.split for r in records["val"]} == {"val"} and len(records["val"]) >= 3
    assert not {r.path for r in records["train"]} & {r.path for r in records["val"]}
    assert s["leakage"] == {"shared_generators": [], "shared_hashes": 0}
    assert sum(s["skipped"].values()) == 1  # the LAION image that is in the unseen set
    on_disk = {p.relative_to(out).as_posix() for p in (out / "images").rglob("*.jpg")}
    assert on_disk == {r.path for r in every}  # surplus images are deleted
    for r in every[:3]:
        with Image.open(out / r.path) as img:
            assert img.format == "JPEG" and img.size == (256, 256)
    assert json.loads((out / "openfake_train_summary.json").read_text())["n_final"] == 40


def test_test_generator_in_training_data_stops_the_run(tmp_path):
    shard = _shard(tmp_path / "train-0.parquet", [("fake", "gpt-image-2", "base")])
    with pytest.raises(ValueError, match="leakage"):
        oft.build(*_known(tmp_path), tmp_path / "out", shards=[shard])


def test_evenly_spaced():
    assert evenly_spaced(list(range(10)), 5) == [0, 2, 4, 6, 8]
    assert evenly_spaced([1, 2], None) == evenly_spaced([1, 2], 9) == [1, 2]
