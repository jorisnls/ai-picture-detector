import hashlib
from collections import Counter
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ml.data import originals
from ml.data.manifest import Record
from ml.data.unseen import OPENFAKE_REPO, RAISE_SLUG, SYNTHBUSTER_SLUG


def _unseen(pool, gen, label, i, source):
    return Record(f"images/unseen/{pool}/{gen}/{label}/{i}.jpg", label, gen, "unseen", source,
                  "PNG", 1, 1, str(i))  # fmt: skip


@pytest.fixture
def records():
    out = [Record(f"images/test/adm/{y}/{i}.jpg", y, "adm", "test",
                  f"yangsangtai/tiny-genimage/a/{y}/{i}", "PNG", 1, 1, "")
           for y in (0, 1) for i in range(20)]  # fmt: skip
    for i in range(20):
        out.append(_unseen("synthbuster", "dalle3", 1, i, f"{SYNTHBUSTER_SLUG}/dalle3/{i}.png"))
        out.append(_unseen("synthbuster", "raise", 0, i, f"{RAISE_SLUG}/{i}.TIF"))
        for gen, y in (("flux", 1), ("docci", 0)):
            src = f"{OPENFAKE_REPO}/test-{i % 8:05d}.parquet#0:{i}"
            out.append(_unseen("openfake", gen, y, i, src))
    return out


def test_sample_respects_quota_and_shards(records):
    quota = dict.fromkeys(originals.QUOTA, 3)
    s = originals.sample(records, quota)
    assert s == originals.sample(records, quota)  # deterministic
    counts = Counter((originals.pool_name(r), r.label) for r in s)
    assert counts == dict.fromkeys(originals.QUOTA, 3)
    shards = {originals.openfake_row(r)[0] for r in s if originals.pool_name(r) == "openfake"}
    assert len(shards) <= 2  # a quarter of 8


def test_balanced(records):
    s = originals.balanced(records, 10)
    counts = Counter((originals.pool_name(r), r.label) for r in s)
    assert sorted(counts.values()) == [3, 3, 3, 3, 4, 4] and len(set(s)) == 20


def test_fetch_and_locate(tmp_path):
    rows = [{"image": {"bytes": f"img{i}".encode(), "path": None}} for i in range(5)]
    shard = tmp_path / "test-00000.parquet"
    pq.write_table(pa.Table.from_pylist(rows), shard, row_group_size=2)
    sha = hashlib.sha256(b"img3").hexdigest()
    of = _unseen("openfake", "flux", 1, 0, f"{OPENFAKE_REPO}/test-00000.parquet#1:1")
    of = replace(of, orig_sha256=sha)
    sb = _unseen("synthbuster", "dalle3", 1, 0, f"{SYNTHBUSTER_SLUG}/dalle3/0.png")
    args = (tmp_path / "gen", tmp_path / "sb", tmp_path / "raise", tmp_path / "work", [shard])
    files = originals.locate([sb, of], *args)
    assert files[0] == tmp_path / "sb/dalle3/0.png" and files[1].read_bytes() == b"img3"
    with pytest.raises(ValueError, match="not the image"):
        originals.locate([replace(of, orig_sha256="x")], *args)
