"""Entrypoint: newer generators and more varied real photos for training (M9, D34).

python -m ml.data.openfake_train --genimage <prep output> --unseen <unseen output> --out <dir>

Streams evenly spaced shards of OpenFake core/train (pinned to v2.0), keeps up to a quota per
generator plus as many LAION/Pexels photos, and writes them through the same preprocess() as
everything else (D8). Stops if a generator of the OpenFake test set shows up; images whose
SHA-256 is already in GenImage or the unseen set are never taken.
-> images/openfake_train/..., train.csv, val.csv, openfake_train_summary.json
"""

import argparse
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

from ml.data.manifest import FAKE, REAL, SPLITS, Record, dedupe, read_csv, split, write_csv
from ml.data.prepare import summarize
from ml.data.unseen import OPENFAKE_REPO, _openfake_shards, collect_openfake, pool

REVISION = "v2.0"
REAL_SOURCES = ("laion", "pexels")
FOLDER = "openfake_train"
N_SHARDS, PER_GENERATOR, PER_REAL_SOURCE = 12, 1000, 10_000
# not real generators: a randomly initialized toy model that outputs noise
SKIP_MODELS = {"tiny-random-sana"}
SKIP_TYPES = ("video", "watermark")  # video frames; a visible watermark would be a shortcut


def make_rule(test_generators: set[str], known_hashes: set[str], per_generator: int,
              per_real_source: int, skipped: Counter):  # fmt: skip
    """Selection rule for one OpenFake row, from its metadata only."""

    def rule(row: dict, counts: Counter, seen: set) -> bool:
        model, sha = row["model"], row["image_sha256"]
        if row["label"] == "real":
            if model not in REAL_SOURCES or counts[model] >= per_real_source:
                return False
        else:
            if model in test_generators:
                raise ValueError(f"leakage: {model!r} is a generator of the unseen test set")
            kind = str(row["type"]).lower()
            if model in SKIP_MODELS or any(t in kind for t in SKIP_TYPES):
                return False
            if counts[model] >= per_generator:
                return False
        if sha in known_hashes:
            skipped["already in GenImage or unseen set"] += 1
            return False
        return sha not in seen

    return rule


def balance_sources(records: list[Record], seed: int = 0) -> list[Record]:
    """As many reals as fakes in total, the reals split equally over the real sources."""
    rng = random.Random(seed)
    fakes = [r for r in records if r.label == FAKE]
    reals = {s: [r for r in records if r.label == REAL and r.generator == s] for s in REAL_SOURCES}
    n = min(len(fakes) // len(reals), *(len(v) for v in reals.values()))
    out = rng.sample(fakes, n * len(reals))
    for s in REAL_SOURCES:
        out += rng.sample(reals[s], n)
    return sorted(out, key=lambda r: r.source)


def build(genimage: Path, unseen: Path, out: Path, n_shards=N_SHARDS, per_generator=PER_GENERATOR,
          per_real_source=PER_REAL_SOURCE, shards=None) -> dict:  # fmt: skip
    out = Path(out)
    test_records = read_csv(Path(unseen) / "unseen.csv")
    known = test_records + [r for s in SPLITS for r in read_csv(Path(genimage) / f"{s}.csv")]
    known_hashes = {r.orig_sha256 for r in known}
    test_generators = {r.generator for r in test_records if pool(r) == "openfake"}
    skipped = Counter()
    rule = make_rule(test_generators, known_hashes, per_generator, per_real_source, skipped)
    if shards is None:
        shards = _openfake_shards("train", n_shards, REVISION)
    scanned, broken = collect_openfake(out, rule, shards, FOLDER)

    unique = dedupe(scanned)
    kept = balance_sources(unique)
    keep_paths = {r.path for r in kept}
    for r in scanned:
        if r.path not in keep_paths:
            (out / r.path).unlink(missing_ok=True)
    final = split([replace(r, split="train") for r in kept])

    # the rule already guarantees this; checked again on what is really written
    shared_generators = sorted({r.generator for r in final} & test_generators)
    shared_hashes = len({r.orig_sha256 for r in final} & known_hashes)
    if shared_generators or shared_hashes:
        raise ValueError(f"leakage: generators {shared_generators}, {shared_hashes} hashes")

    for s in ("train", "val"):
        write_csv([r for r in final if r.split == s], out / f"{s}.csv")
    summary = summarize(scanned, unique, final)
    summary.update(
        source=f"{OPENFAKE_REPO}@{REVISION} core/train",
        n_shards=n_shards,
        quota={"per_generator": per_generator, "per_real_source": per_real_source},
        leakage={"shared_generators": shared_generators, "shared_hashes": shared_hashes},
        skipped=dict(skipped),
        unreadable=broken,
    )
    (out / f"{FOLDER}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--genimage", type=Path, required=True, help="ml.data.prepare output")
    p.add_argument("--unseen", type=Path, required=True, help="ml.data.unseen output")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-shards", type=int, default=N_SHARDS)
    args = p.parse_args(argv)
    s = build(args.genimage, args.unseen, args.out, args.n_shards)
    keys = ("n_scanned", "n_final", "counts", "leakage", "skipped", "unreadable")
    print(json.dumps({k: s[k] for k in keys}, indent=2))


if __name__ == "__main__":
    main()
