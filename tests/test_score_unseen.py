"""Scoring on the unseen set: skipped locally (no torch, D6), run by the Kaggle notebook."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
transformers = pytest.importorskip("transformers")

from ml.data import unseen  # noqa: E402
from ml.models import clip, resnet, score_unseen  # noqa: E402

TINY = transformers.CLIPVisionConfig(
    hidden_size=32, intermediate_size=37, num_hidden_layers=2, num_attention_heads=4,
    image_size=clip.CROP, patch_size=32, projection_dim=16,
)  # fmt: skip


def test_scores_all_models(prepared, synthbuster_tree, tmp_path):
    _, data, records = prepared
    un = tmp_path / "unseen"
    unseen.build(*synthbuster_tree, un, openfake=False, workers=1)
    cache = tmp_path / "clip_cache"
    enc = clip.load_encoder("vit-b16", TINY)
    X = clip.extract(records, enc, data, batch_size=8, num_workers=0, device="cpu")
    clip.save(cache / "embeddings" / "vit-b16.npz", records, X)
    ckpt = tmp_path / "resnet.pt"
    torch.save(resnet.build_model(pretrained=False).state_dict(), ckpt)
    out = tmp_path / "out"
    score_unseen.main(["--data", str(data), "--unseen", str(un), "--clip-cache", str(cache),
                       "--resnet", str(ckpt), "--out", str(out), "--backbones", "vit-b16",
                       "--num-workers", "0"], config=TINY)  # fmt: skip
    for name in ("resnet50_controlled", "clip_vit-b16"):
        m = json.loads((out / f"unseen_{name}.json").read_text())
        assert m["protocol"] == "unseen" and m["overall"]["n"] == 9
        assert m["per_generator"]["dalle3"]["n"] == 6  # 3 fakes + the 3 pooled RAISE reals
        assert m["per_generator"]["raise"]["roc_auc"] is None
