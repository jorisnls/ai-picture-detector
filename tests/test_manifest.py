from collections import Counter

from ml.data.manifest import (
    FAKE,
    REAL,
    balance,
    dedupe,
    read_csv,
    scan_genimage,
    split,
    write_csv,
)

SLUG = "yangsangtai/tiny-genimage"


def _build(root, seed=0):
    return balance(split(dedupe(scan_genimage(root, SLUG)), seed=seed), seed=seed)


def test_scan_parses_labels_and_generators(genimage_tree):
    recs = scan_genimage(genimage_tree, SLUG)
    assert {r.generator for r in recs} == {"biggan", "sdv5"}
    for r in recs:
        if "/nature/" in r.source:
            assert r.label == REAL and r.orig_format == "JPEG"
        elif r.source.endswith(".png"):
            assert r.label == FAKE and r.orig_format == "PNG"
        assert r.source.startswith(SLUG + "/")
    assert any(r.orig_width == 64 for r in recs) and any(r.orig_width == 120 for r in recs)


def test_no_leakage_between_splits(genimage_tree):
    recs = _build(genimage_tree)
    for key in ("orig_sha256", "source"):
        seen = {}
        for r in recs:
            assert seen.setdefault(getattr(r, key), r.split) == r.split, f"{key} in two splits"


def test_cross_subset_duplicate_kept_only_in_test(genimage_tree):
    raw = scan_genimage(genimage_tree, SLUG)
    dup_hash = next(r.orig_sha256 for r in raw if r.source.endswith("sdv5/val/nature/dup.JPEG"))
    kept = [r for r in split(dedupe(raw)) if r.orig_sha256 == dup_hash]
    assert len(kept) == 1 and kept[0].split == "test"


def test_ambiguous_label_file_dropped(genimage_tree):
    raw = scan_genimage(genimage_tree, SLUG)
    amb = next(r.orig_sha256 for r in raw if r.source.endswith("ambiguous.JPEG"))
    assert not [r for r in dedupe(raw) if r.orig_sha256 == amb]


def test_balanced_per_generator_and_split(genimage_tree):
    counts = Counter((r.split, r.generator, r.label) for r in _build(genimage_tree))
    for split_name in ("train", "val", "test"):
        for gen in ("biggan", "sdv5"):
            n_real, n_fake = counts[(split_name, gen, REAL)], counts[(split_name, gen, FAKE)]
            assert n_real == n_fake > 0, (split_name, gen)


def test_split_is_deterministic(genimage_tree):
    assert _build(genimage_tree, seed=1) == _build(genimage_tree, seed=1)
    assert _build(genimage_tree, seed=1) != _build(genimage_tree, seed=2)


def test_csv_roundtrip(genimage_tree, tmp_path):
    recs = _build(genimage_tree)
    write_csv(recs, tmp_path / "m.csv")
    assert read_csv(tmp_path / "m.csv") == recs
