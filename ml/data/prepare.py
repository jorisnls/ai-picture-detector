"""Entrypoint: raw GenImage tree -> preprocessed images + train/val/test manifests + summary.

    python -m ml.data.prepare --src /kaggle/input/tiny-genimage --out /kaggle/working/data
"""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from PIL import Image

from ml.data.manifest import SPLITS, balance, dedupe, scan_genimage, split, write_csv
from ml.data.preprocess import JPEG_QUALITY, SIZE, preprocess

DEFAULT_SLUG = "yangsangtai/tiny-genimage"
LABEL_NAMES = {0: "real", 1: "fake"}


def _process(job: tuple[Path, Path]) -> None:
    src, dst = job
    with Image.open(src) as img:
        data = preprocess(img)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)


def summarize(scanned, deduped, final) -> dict:
    counts = defaultdict(lambda: defaultdict(dict))
    for (s, g, lbl), n in sorted(Counter((r.split, r.generator, r.label) for r in final).items()):
        counts[s][g][LABEL_NAMES[lbl]] = n
    originals = defaultdict(dict)
    for (g, lbl), recs in sorted(_group(final, lambda r: (r.generator, r.label)).items()):
        sizes = Counter(f"{r.orig_width}x{r.orig_height}" for r in recs)
        originals[g][LABEL_NAMES[lbl]] = {
            "formats": dict(Counter(r.orig_format for r in recs)),
            "top_sizes": dict(sizes.most_common(5)),
            "n_distinct_sizes": len(sizes),
        }
    hash_splits = _group(final, lambda r: r.orig_sha256)
    return {
        "preprocessing": {"size": SIZE, "format": "JPEG", "jpeg_quality": JPEG_QUALITY},
        "n_scanned": len(scanned),
        "n_dropped_duplicates": len(scanned) - len(deduped),
        "n_dropped_balancing": len(deduped) - len(final),
        "n_final": len(final),
        "cross_split_duplicates": sum(len({r.split for r in v}) > 1 for v in hash_splits.values()),
        "counts": counts,
        "originals": originals,
    }


def _group(records, key):
    out = defaultdict(list)
    for r in records:
        out[key(r)].append(r)
    return out


def prepare(src: Path, out: Path, slug: str = DEFAULT_SLUG, seed: int = 0, workers=None) -> dict:
    src, out = Path(src), Path(out)
    scanned = scan_genimage(src, slug)
    deduped = dedupe(scanned)
    final = balance(split(deduped, seed=seed), seed=seed)
    final = [
        replace(
            r,
            path=f"images/{r.split}/{r.generator}/{LABEL_NAMES[r.label]}/{r.orig_sha256[:16]}.jpg",
        )
        for r in final
    ]
    jobs = [(src / r.source.removeprefix(slug + "/"), out / r.path) for r in final]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(_process, jobs, chunksize=64))
    for s in SPLITS:
        write_csv([r for r in final if r.split == s], out / f"{s}.csv")
    summary = summarize(scanned, deduped, final)
    (out / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--slug", default=DEFAULT_SLUG)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    summary = prepare(args.src, args.out, args.slug, args.seed)
    print(json.dumps({k: summary[k] for k in summary if k not in ("originals",)}, indent=2))


if __name__ == "__main__":
    main()
