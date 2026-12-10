"""CLIP tests: skipped locally (no torch on Intel Mac, D6), run by the Kaggle notebook.
A tiny randomly initialized CLIP stands in for the real weights (no download)."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
transformers = pytest.importorskip("transformers")

from ml.models import clip  # noqa: E402

TINY = transformers.CLIPVisionConfig(
    hidden_size=32, intermediate_size=37, num_hidden_layers=2, num_attention_heads=4,
    image_size=clip.CROP, patch_size=32, projection_dim=16,
)  # fmt: skip


def test_transform_is_crop_without_resize(prepared):
    _, data, records = prepared
    x = clip.Images(records[:1], data)[0]
    assert tuple(x.shape) == (3, clip.CROP, clip.CROP)


def test_extract_shape_and_cache_roundtrip(prepared, tmp_path):
    _, data, records = prepared
    enc = clip.load_encoder("vit-b16", TINY)
    X = clip.extract(records[:10], enc, data, batch_size=4, num_workers=0, device="cpu")
    assert X.shape == (10, 16) and X.dtype.name == "float32"
    clip.save(tmp_path / "e.npz", records[:10], X)
    loaded = clip.load(tmp_path / "e.npz")
    assert list(loaded) == [r.path for r in records[:10]]


def test_entrypoint_writes_all_results(prepared, tmp_path):
    from ml.models import train_clip

    _, data, records = prepared
    out = tmp_path / "out"
    args = ["--data", str(data), "--out", str(out), "--backbone", "vit-b16", "--num-workers", "0"]
    train_clip.main(args, config=TINY)
    m = json.loads((out / "clip_vit-b16.json").read_text())
    assert m["overall"]["n"] == sum(r.split == "test" for r in records)
    assert (out / "logo_clip_vit-b16" / "logo_summary.json").exists()
    assert (out / "cross_clip_vit-b16" / "cross_generator_summary.json").exists()
    assert (out / "embeddings" / "vit-b16.npz").exists()
    train_clip.main(args, config=TINY)  # second run reuses the cached embeddings
