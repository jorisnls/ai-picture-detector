"""Build the dataset manifest: which image goes into which split, with which label.

Steps: scan the GenImage folder tree -> drop exact duplicates -> split -> balance real/fake.
See docs/decisions.md D9.
"""

import csv
import hashlib
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from PIL import Image

REAL, FAKE = 0, 1
LABEL_DIRS = {"nature": REAL, "ai": FAKE}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Record:
    path: str  # processed image, relative to the output dir ("" until written)
    label: int  # 0 = real, 1 = fake
    generator: str  # for reals: the generator subset they belong to
    split: str  # GenImage split ("train"/"val") after scanning, ours after split()
    source: str  # "<kaggle dataset slug>/<path inside it>"
    orig_format: str
    orig_width: int
    orig_height: int
    orig_sha256: str


def generator_name(subset_dir: str) -> str:
    """'imagenet_ai_0419_biggan' -> 'biggan', 'imagenet_midjourney' -> 'midjourney'."""
    return subset_dir.lower().split("_")[-1]


def scan_genimage(root: Path, slug: str) -> list[Record]:
    """Find every image under <subset>/<train|val>/<ai|nature>/ anywhere below root."""
    root = Path(root)
    records = []
    for label_dir in sorted(root.rglob("*")):
        if not (label_dir.is_dir() and label_dir.name in LABEL_DIRS):
            continue
        split_dir = label_dir.parent
        if split_dir.name not in ("train", "val"):
            continue
        generator = generator_name(split_dir.parent.name)
        for f in sorted(label_dir.iterdir()):
            if f.suffix.lower() not in IMAGE_EXTS:
                continue
            data = f.read_bytes()
            with Image.open(f) as img:
                fmt, (w, h) = img.format, img.size
            records.append(
                Record(
                    path="",
                    label=LABEL_DIRS[label_dir.name],
                    generator=generator,
                    split=split_dir.name,
                    source=f"{slug}/{f.relative_to(root).as_posix()}",
                    orig_format=fmt,
                    orig_width=w,
                    orig_height=h,
                    orig_sha256=hashlib.sha256(data).hexdigest(),
                )
            )
    return records


def dedupe(records: list[Record]) -> list[Record]:
    """Keep one copy per identical file. GenImage 'val' (our test set) wins, so test stays intact.
    Files that appear with both labels are ambiguous and dropped entirely."""
    by_hash = defaultdict(list)
    for r in records:
        by_hash[r.orig_sha256].append(r)
    kept = []
    for group in by_hash.values():
        if len({r.label for r in group}) > 1:
            continue
        kept.append(min(group, key=lambda r: (r.split != "val", r.source)))
    return sorted(kept, key=lambda r: r.source)


def split(records: list[Record], val_frac: float = 0.1, seed: int = 0) -> list[Record]:
    """GenImage val -> test. GenImage train -> train/val, stratified by (generator, label)."""
    out = [replace(r, split="test") for r in records if r.split == "val"]
    groups = defaultdict(list)
    for r in records:
        if r.split == "train":
            groups[(r.generator, r.label)].append(r)
    rng = random.Random(seed)
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda r: r.orig_sha256)
        rng.shuffle(group)
        n_val = round(len(group) * val_frac)
        out += [replace(r, split="val") for r in group[:n_val]]
        out += [replace(r, split="train") for r in group[n_val:]]
    return sorted(out, key=lambda r: r.source)


def balance(records: list[Record], seed: int = 0) -> list[Record]:
    """Per (split, generator): downsample the larger class so real == fake."""
    groups = defaultdict(list)
    for r in records:
        groups[(r.split, r.generator, r.label)].append(r)
    rng = random.Random(seed)
    out = []
    for split_name, gen in sorted({(s, g) for s, g, _ in groups}):
        real, fake = groups[(split_name, gen, REAL)], groups[(split_name, gen, FAKE)]
        n = min(len(real), len(fake))
        for group in (real, fake):
            group = sorted(group, key=lambda r: r.orig_sha256)
            out += rng.sample(group, n)
    return sorted(out, key=lambda r: r.source)


def write_csv(records: list[Record], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[fl.name for fl in fields(Record)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in records)


def read_csv(path: Path) -> list[Record]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    ints = {"label", "orig_width", "orig_height"}
    return [Record(**{k: int(v) if k in ints else v for k, v in row.items()}) for row in rows]
