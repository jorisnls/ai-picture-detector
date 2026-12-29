"""Entrypoint: test set of generators never seen in training (M4 phase B, D24).

python -m ml.data.unseen --synthbuster <dir> --raise-dir <dir> --out <dir> [--no-openfake]

- Synthbuster (2022-23 generators, 1,000 fakes each) + the RAISE camera photos behind its prompts.
- OpenFake test split (2025-26 generators) + its DOCCI camera photos. ImageNet reals are skipped
  (our training reals are ImageNet -> possible overlap), video-frame generators too.
Every image goes through the same preprocess() as training (D8). Reals are shared per source,
not matched per generator: scoring uses pooled reals (D25), the pool is part of the image path.
"""

import argparse
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from ml.data.manifest import FAKE, REAL, Record, dedupe, write_csv
from ml.data.prepare import LABEL_NAMES, _process, summarize
from ml.data.preprocess import preprocess

SYNTHBUSTER_SLUG = "erengencturk/synthbuster"
RAISE_SLUG = "ngovanphuong2604/synthbuster-real-raise-part"
OPENFAKE_REPO = "ComplexDataLab/OpenFake"
OPENFAKE_REAL = "docci"  # the only OpenFake real source we use
MIN_IMAGES = 100  # generators with fewer kept images are dropped (too noisy to report)
SPLIT = "unseen"
BROKEN = (OSError, UnidentifiedImageError)  # truncated/corrupt files: skipped and listed


def pool(record: Record) -> str:
    """Which real pool a record is scored against: images/unseen/<pool>/..."""
    return record.path.split("/")[2]


def _record(data: bytes, label: int, generator: str, source: str) -> Record:
    with Image.open(io.BytesIO(data)) as img:
        fmt, (w, h) = img.format, img.size
    sha = hashlib.sha256(data).hexdigest()
    return Record("", label, generator, SPLIT, source, fmt, w, h, sha)


def _with_path(r: Record, pool_name: str, folder: str = SPLIT) -> Record:
    name = f"{LABEL_NAMES[r.label]}/{r.orig_sha256[:16]}.jpg"
    return replace(r, path=f"images/{folder}/{pool_name}/{r.generator}/{name}")


def _try_process(job: tuple[Path, Path]) -> bool:
    """prepare._process, but a file that can't be decoded returns False instead of crashing."""
    try:
        _process(job)
        return True
    except BROKEN:
        return False


def scan_synthbuster(fakes_root: Path, raise_root: Path) -> tuple[list[Record], list[str]]:
    """Fakes: <gen>/*.png anywhere below fakes_root. Reals: *.tif anywhere below raise_root.
    Returns (records, sources of files that can't even be opened)."""
    found = [(f, FAKE, f.parent.name, SYNTHBUSTER_SLUG, fakes_root)
             for f in sorted(Path(fakes_root).rglob("*.png"))]  # fmt: skip
    found += [(f, REAL, "raise", RAISE_SLUG, raise_root)
              for f in sorted(Path(raise_root).rglob("*"))
              if f.suffix.lower() in (".tif", ".tiff")]  # fmt: skip
    records, broken = [], []
    for f, label, gen, slug, root in found:
        source = f"{slug}/{f.relative_to(root).as_posix()}"
        try:
            records.append(_with_path(_record(f.read_bytes(), label, gen, source), "synthbuster"))
        except BROKEN:
            broken.append(source)
    return dedupe(records), broken


def wanted(row: dict, counts: Counter, seen: set, per_generator: int, n_real: int) -> bool:
    """OpenFake selection rule for one row (metadata only, the image is not decoded)."""
    if row["image_sha256"] in seen:
        return False
    if row["label"] == "real":
        return row["model"] == OPENFAKE_REAL and counts[OPENFAKE_REAL] < n_real
    return str(row["type"]).lower() != "video" and counts[row["model"]] < per_generator


def evenly_spaced(items: list, n: int | None) -> list:
    """n items spread over the whole list (all of them if n is None or too large)."""
    if n is None or n >= len(items):
        return items
    return [items[i * len(items) // n] for i in range(n)]


def _openfake_shards(split: str = "test", n: int | None = None, revision: str | None = None):
    """Yield local paths of OpenFake core/<split> parquet shards, one at a time (deleted after)."""
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(OPENFAKE_REPO, repo_type="dataset", revision=revision)
    names = [f for f in files if f.startswith(f"core/{split}-") and f.endswith(".parquet")]
    yield from download_shards(evenly_spaced(sorted(names), n), revision)


def download_shards(names: list[str], revision: str | None = None):
    """Yield the local path of each named shard; the file is deleted when the next is asked for."""
    from huggingface_hub import hf_hub_download

    for name in names:
        print(f"  {name}", flush=True)
        path = Path(hf_hub_download(OPENFAKE_REPO, name, repo_type="dataset", revision=revision))
        yield path
        path.resolve().unlink(missing_ok=True)  # the cached blob; `path` is only a link to it
        path.unlink(missing_ok=True)


def collect_openfake(
    out: Path, rule, shards, folder: str = SPLIT
) -> tuple[list[Record], list[str]]:
    """Read shards row group by row group: metadata first, image bytes only where needed.
    `rule(row, counts, seen)` decides from the metadata whether to take a row.
    Writes the preprocessed images; returns (records, sources of undecodable images)."""
    import pyarrow.parquet as pq

    meta_cols = ["label", "model", "type", "image_sha256"]
    counts, seen, records, broken = Counter(), set(), [], []
    for shard in shards:
        pf = pq.ParquetFile(shard)
        for g in range(pf.num_row_groups):
            rows = pf.read_row_group(g, columns=meta_cols).to_pylist()
            take = []
            for i, row in enumerate(rows):
                if rule(row, counts, seen):
                    take.append(i)
                    seen.add(row["image_sha256"])
                    counts[row["model"]] += 1
            if not take:
                continue
            images = pf.read_row_group(g, columns=["image"]).column("image").to_pylist()
            for i in take:
                row = rows[i]
                label = REAL if row["label"] == "real" else FAKE
                data, source = images[i]["bytes"], f"{OPENFAKE_REPO}/{shard.name}#{g}:{i}"
                try:
                    r = _with_path(_record(data, label, row["model"], source), "openfake", folder)
                    with Image.open(io.BytesIO(data)) as img:
                        jpg = preprocess(img)
                except BROKEN:
                    counts[row["model"]] -= 1  # free the quota slot for another image
                    broken.append(source)
                    continue
                (out / r.path).parent.mkdir(parents=True, exist_ok=True)
                (out / r.path).write_bytes(jpg)
                records.append(r)
        print(f"  {len(records)} images kept so far", flush=True)
    return records, broken


def drop_small(records: list[Record], out: Path) -> tuple[list[Record], dict]:
    """Drop generators with fewer than MIN_IMAGES images (and delete their files)."""
    n = Counter(r.generator for r in records)
    small = {g: c for g, c in n.items() if c < MIN_IMAGES}
    for r in records:
        if r.generator in small:
            (out / r.path).unlink(missing_ok=True)
    return [r for r in records if r.generator not in small], dict(sorted(small.items()))


def build(synthbuster, raise_dir, out, openfake=True, per_generator=500, n_real=1500,
          workers=None, shards=None) -> dict:  # fmt: skip
    out = Path(out)
    records, broken = scan_synthbuster(synthbuster, raise_dir)
    roots = {SYNTHBUSTER_SLUG: Path(synthbuster), RAISE_SLUG: Path(raise_dir)}
    jobs = []
    for r in records:
        slug = SYNTHBUSTER_SLUG if r.source.startswith(SYNTHBUSTER_SLUG + "/") else RAISE_SLUG
        jobs.append((roots[slug] / r.source.removeprefix(slug + "/"), out / r.path))
    with ProcessPoolExecutor(workers) as pool_:
        ok = list(pool_.map(_try_process, jobs, chunksize=16))
    broken += [r.source for r, good in zip(records, ok, strict=True) if not good]
    records = [r for r, good in zip(records, ok, strict=True) if good]
    print(f"synthbuster + raise: {len(records)} images, {len(broken)} unreadable", flush=True)
    dropped = {}
    if openfake:

        def rule(row, counts, seen):
            return wanted(row, counts, seen, per_generator, n_real)

        of, of_broken = collect_openfake(
            out, rule, shards if shards is not None else _openfake_shards()
        )
        broken += of_broken
        of, dropped = drop_small(of, out)
        print(f"openfake: {len(of)} images", flush=True)
        records += of
    write_csv(records, out / f"{SPLIT}.csv")
    summary = summarize(records, records, records)
    summary.pop("cross_split_duplicates")
    summary.update(
        sources={"synthbuster": SYNTHBUSTER_SLUG, "raise": RAISE_SLUG, "openfake": OPENFAKE_REPO},
        pools={
            p: sorted({r.generator for r in records if pool(r) == p})
            for p in sorted({pool(r) for r in records})
        },  # fmt: skip
        openfake_quota={"per_generator": per_generator, "n_real": n_real, "min_images": MIN_IMAGES},
        openfake_dropped_small=dropped,
        unreadable=broken,
    )
    (out / f"{SPLIT}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--synthbuster", type=Path, required=True, help="Synthbuster fakes root")
    p.add_argument("--raise-dir", type=Path, required=True, help="RAISE real photos root")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-openfake", action="store_true")
    p.add_argument("--per-generator", type=int, default=500)
    p.add_argument("--n-real", type=int, default=1500)
    args = p.parse_args(argv)
    s = build(args.synthbuster, args.raise_dir, args.out, not args.no_openfake,
              args.per_generator, args.n_real)  # fmt: skip
    keys = ("n_final", "counts", "openfake_dropped_small", "unreadable")
    print(json.dumps({k: s[k] for k in keys}, indent=2))


if __name__ == "__main__":
    main()
