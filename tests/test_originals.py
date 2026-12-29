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


def test_balanced_fills_up_from_larger_pools(records):
    few = [r for r in records if r.generator != "raise"] + [
        r for r in records if r.generator == "raise"
    ][:2]
    counts = Counter((originals.pool_name(r), r.label) for r in originals.balanced(few, 12))
    assert counts["synthbuster", 0] == 2 and counts["genimage", 0] + counts["openfake", 0] == 10


def test_with_raise_files_keeps_only_exact_matches(tmp_path):
    (tmp_path / "train").mkdir()
    for name in ("a.TIF", "b.TIF"):
        (tmp_path / "train" / name).write_bytes(b"x")
    recs = [_unseen("synthbuster", "raise", 0, i, f"{RAISE_SLUG}/real/{n}.TIF")
            for i, n in enumerate("abc")]  # fmt: skip
    recs[0] = replace(recs[0], orig_sha256=hashlib.sha256(b"x").hexdigest())
    fake = _unseen("synthbuster", "dalle3", 1, 9, f"{SYNTHBUSTER_SLUG}/dalle3/a.png")
    kept, files = originals.with_raise_files([*recs, fake], tmp_path)
    assert kept == [recs[0], fake]  # b: other content, c: not in the mirror
    assert files == {recs[0].source: tmp_path / "train" / "a.TIF"}


def test_fetch_and_locate(tmp_path):
    rows = [{"image": {"bytes": f"img{i}".encode(), "path": None}} for i in range(5)]
    shard = tmp_path / "test-00000.parquet"
    pq.write_table(pa.Table.from_pylist(rows), shard, row_group_size=2)
    sha = hashlib.sha256(b"img3").hexdigest()
    of = _unseen("openfake", "flux", 1, 0, f"{OPENFAKE_REPO}/test-00000.parquet#1:1")
    of = replace(of, orig_sha256=sha)
    sb = _unseen("synthbuster", "dalle3", 1, 0, f"{SYNTHBUSTER_SLUG}/dalle3/0.png")
    args = (tmp_path / "gen", tmp_path / "sb", {}, tmp_path / "work", [shard])
    files = originals.locate([sb, of], *args)
    assert files[0] == tmp_path / "sb/dalle3/0.png" and files[1].read_bytes() == b"img3"
    with pytest.raises(ValueError, match="not the image"):
        originals.locate([replace(of, orig_sha256="x")], *args)
