"""The original files behind a fixed sample of the test sets (M7, D38).

The prepared images are already 256 px JPEGs; damage has to hit the file a person would have.
GenImage, Synthbuster and RAISE originals are attached Kaggle datasets. OpenFake originals were
not kept, so they are fetched again by shard and row, and must match the manifest's SHA-256.
"""

import hashlib
import random
from collections import defaultdict
from pathlib import Path

from ml.data.manifest import FAKE, Record
from ml.data.prepare import DEFAULT_SLUG
from ml.data.unseen import (
    OPENFAKE_REPO,
    RAISE_SLUG,
    SYNTHBUSTER_SLUG,
    download_shards,
    evenly_spaced,
    pool,
)

# at most this many per generator (fakes) or per group of real photos
QUOTA = {("genimage", 0): 100, ("genimage", 1): 100, ("synthbuster", 0): 300,
         ("synthbuster", 1): 40, ("openfake", 0): 500, ("openfake", 1): 40}  # fmt: skip
SHARD_FRACTION = 4  # OpenFake: sample from every 4th shard, to limit the download


def pool_name(r: Record) -> str:
    return pool(r) if r.path.startswith("images/unseen/") else "genimage"


def openfake_row(r: Record) -> tuple[str, int, int]:
    """'<repo>/<shard>#<row group>:<row>' -> (shard, row group, row)."""
    shard, at = r.source.removeprefix(OPENFAKE_REPO + "/").split("#")
    g, i = at.split(":")
    return shard, int(g), int(i)


def sample(records: list[Record], quota=QUOTA, seed: int = 0) -> list[Record]:
    """Up to `quota[pool, label]` random records per generator."""
    of = [r for r in records if pool_name(r) == "openfake"]
    shards = sorted({openfake_row(r)[0] for r in of})
    keep = set(evenly_spaced(shards, -(-len(shards) // SHARD_FRACTION)))
    groups = defaultdict(list)
    for r in records:
        if pool_name(r) != "openfake" or openfake_row(r)[0] in keep:
            groups[pool_name(r), r.label, r.generator].append(r)
    rng, out = random.Random(seed), []
    for (p, label, _), group in sorted(groups.items()):
        out += rng.sample(group, min(quota[p, label], len(group)))
    return out


def balanced(records: list[Record], n_per_label: int, seed: int = 0) -> list[Record]:
    """n fakes and n reals, spread evenly over the pools (attack subset, D39)."""
    rng, out = random.Random(seed), []
    pools = sorted({pool_name(r) for r in records})
    for label in (0, FAKE):
        for k, p in enumerate(pools):
            group = [r for r in records if r.label == label and pool_name(r) == p]
            n = n_per_label // len(pools) + (k < n_per_label % len(pools))
            out += rng.sample(group, min(n, len(group)))
    return out


def fetch_openfake(records: list[Record], out: Path, shards=None) -> dict[str, Path]:
    """Write the original bytes of OpenFake records to `out`. -> source -> file."""
    import pyarrow.parquet as pq

    wanted = defaultdict(lambda: defaultdict(list))
    for r in records:
        shard, g, i = openfake_row(r)
        wanted[shard][g].append((i, r))
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for path in shards or download_shards([f"core/{s}" for s in sorted(wanted)]):
        pf = pq.ParquetFile(path)
        for g, rows in wanted[path.name].items():
            images = pf.read_row_group(g, columns=["image"]).column("image")
            for i, r in rows:
                data = images[i].as_py()["bytes"]
                if hashlib.sha256(data).hexdigest() != r.orig_sha256:
                    raise ValueError(f"{r.source}: not the image in the manifest")
                files[r.source] = out / r.orig_sha256
                files[r.source].write_bytes(data)
    return files


def locate(records: list[Record], genimage: Path, synthbuster: Path, raise_dir: Path,
           work: Path, shards=None) -> list[Path]:  # fmt: skip
    """Original file of every record, in order. Downloads the OpenFake ones to `work`."""
    fetched = fetch_openfake([r for r in records if pool_name(r) == "openfake"], work, shards)
    roots = {DEFAULT_SLUG: genimage, SYNTHBUSTER_SLUG: synthbuster, RAISE_SLUG: raise_dir}
    out = []
    for r in records:
        if r.source in fetched:
            out.append(fetched[r.source])
            continue
        slug = next(s for s in roots if r.source.startswith(s + "/"))
        out.append(Path(roots[slug]) / r.source.removeprefix(slug + "/"))
    return out
