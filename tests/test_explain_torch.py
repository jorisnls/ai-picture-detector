"""Heatmaps on real model code: skipped locally (no torch, D6), run by the Kaggle notebook."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
transformers = pytest.importorskip("transformers")

from ml.explain import heatmap, maps, run  # noqa: E402
from ml.models import clip, resnet  # noqa: E402

TINY = transformers.CLIPVisionConfig(
    hidden_size=32, intermediate_size=37, num_hidden_layers=2, num_attention_heads=4,
    image_size=clip.CROP, patch_size=32, projection_dim=16,
)  # fmt: skip


def _x(n=3, seed=0):
    return np.random.default_rng(seed).normal(size=(n, 3, 224, 224)).astype(np.float32)


def test_resnet_cam_mean_is_exactly_the_logit():
    torch.manual_seed(0)
    m = heatmap.resnet_model(resnet.build_model(pretrained=False), device="cpu")
    x = _x()
    cam = maps.cell_logits(m.cells(x), m.w, m.b)
    assert cam.shape == (3, 7, 7)
    np.testing.assert_allclose(cam.mean(axis=(1, 2)), m.logits(x), rtol=1e-4, atol=1e-4)


def test_clip_patch_map_shape_and_logits():
    torch.manual_seed(0)
    enc = clip.load_encoder("vit-b16", TINY)
    w, b = np.random.default_rng(0).normal(size=16), 0.1
    m = heatmap.clip_model(enc, w, b, "clip_tiny", device="cpu")
    x = _x(2)
    assert maps.cell_logits(m.cells(x), m.w, m.b).shape == (2, 7, 7)  # 224 / 32 patches
    with torch.no_grad():
        ref = enc(pixel_values=torch.from_numpy(x)).image_embeds.numpy() @ w + b
    np.testing.assert_allclose(m.logits(x), ref, rtol=1e-4, atol=1e-4)


def test_randomized_keeps_head_changes_backbone():
    torch.manual_seed(0)
    net = resnet.build_model(pretrained=False)
    m = heatmap.resnet_model(net, device="cpu")
    r = heatmap.randomized(m, net, seed=1)
    np.testing.assert_array_equal(r.w, m.w)
    assert not np.allclose(r.cells(_x(1)), m.cells(_x(1)))


def test_entrypoint_writes_metrics_and_figures(prepared, tmp_path):
    _, data, records = prepared
    cache = tmp_path / "clip_cache"
    enc = clip.load_encoder("vit-b16", TINY)
    X = clip.extract(records, enc, data, batch_size=8, num_workers=0, device="cpu")
    clip.save(cache / "embeddings" / "vit-b16.npz", records, X)
    ckpt = tmp_path / "resnet.pt"
    torch.save(resnet.build_model(pretrained=False).state_dict(), ckpt)
    out = tmp_path / "out"
    run.main(["--data", str(data), "--clip-cache", str(cache), "--resnet", str(ckpt),
              "--out", str(out), "--backbones", "vit-b16", "--n-splice", "3", "--n-plain", "4",
              "--batch-size", "32"], config=TINY)  # fmt: skip
    for name in ("resnet50_controlled", "clip_vit-b16"):
        m = json.loads((out / "explain" / f"explain_{name}.json").read_text())
        assert m["protocol"] == "explain" and m["splice"]["n"] == 3
        assert 0 <= m["splice"]["pointing_game"]["one_pass"] <= 1
        assert (out / "plots" / "explain" / f"heatmaps_{name}.png").exists()
    r = json.loads((out / "explain" / "explain_resnet50_controlled.json").read_text())
    # exact in fp32 (test above); on GPU both sides run in fp16 autocast -> ~1e-3 rounding
    assert r["map_mean_vs_logit_abs_diff"] < 0.05
