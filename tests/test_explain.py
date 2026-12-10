"""Heatmap math and sanity checks (numpy only, runs locally)."""

import numpy as np
from PIL import Image

from ml.explain import maps, sanity


def _img(value):
    return Image.fromarray(np.full((256, 256, 3), value, dtype=np.uint8))


def test_cell_logits_mean_is_pooled_logit():
    # GAP + linear == linear per cell, then mean: the property that makes ResNet CAM exact
    rng = np.random.default_rng(0)
    cells, w, b = rng.normal(size=(2, 7, 7, 5)), rng.normal(size=5), 0.3
    m = maps.cell_logits(cells, w, b)
    assert m.shape == (2, 7, 7)
    np.testing.assert_allclose(m.mean(axis=(1, 2)), cells.mean(axis=(1, 2)) @ w + b)


def test_upsample_keeps_constant_and_size():
    up = maps.upsample(np.full((7, 7), 2.5))
    assert up.shape == (224, 224) and np.allclose(up, 2.5)


def test_occlusion_finds_the_region_the_model_uses():
    # toy "model": p(fake) = mean of channel 0 in rows/cols 64..96 (clipped to [0, 1])
    def predict(batch):
        return np.clip(batch[:, 0, 64:96, 64:96].mean(axis=(1, 2)), 0, 1)

    x = np.full((3, 224, 224), 0.8, dtype=np.float32)
    m = maps.occlusion(predict, x, batch_size=50)
    assert m.shape == (224, 224)
    mask = np.zeros((224, 224), dtype=bool)
    mask[64:96, 64:96] = True
    assert sanity.pointing_game(m, mask) and sanity.contrast(m, mask) > 1
    assert m[200, 200] == 0  # far away: hiding it changes nothing


def test_random_box_stays_inside_center_crop():
    rng = np.random.default_rng(0)
    for _ in range(200):
        y, x = sanity.random_box(rng)
        assert sanity.OFFSET <= y <= sanity.OFFSET + 224 - sanity.BOX
        assert sanity.OFFSET <= x <= sanity.OFFSET + 224 - sanity.BOX


def test_splice_pastes_donor_region_and_mask_matches():
    out = sanity.splice(_img(20), _img(230), (40, 100))
    a = np.asarray(out).astype(int)
    assert out.size == (256, 256)
    assert abs(a[40 + 48, 100 + 48].mean() - 230) < 5  # inside: donor (after one JPEG pass)
    assert abs(a[10, 10].mean() - 20) < 5  # outside: host
    mask = sanity.box_mask((40, 100))
    assert mask.sum() == sanity.BOX**2 and mask[40 - 16, 100 - 16] and not mask[0, 0]


def test_pointing_game_and_contrast():
    mask = sanity.box_mask((16, 16))  # top-left 96x96 of the crop
    hot = np.zeros((7, 7))
    hot[0, 0] = 5.0
    cold = np.zeros((7, 7))
    cold[6, 6] = 5.0
    assert sanity.pointing_game(hot, mask) and not sanity.pointing_game(cold, mask)
    assert sanity.contrast(hot, mask) > 0 > sanity.contrast(cold, mask)
    assert sanity.contrast(np.zeros((7, 7)), mask) == 0.0


def test_spearman_across_grids():
    g = np.add.outer(np.arange(7), np.arange(7)).astype(float)
    g16 = np.add.outer(np.arange(16), np.arange(16)).astype(float)
    assert sanity.spearman(g, g16) > 0.99
    assert sanity.spearman(g, -g16) < -0.99
    assert sanity.spearman(g, np.zeros((7, 7))) == 0.0


def test_heatmap_grid_renders(tmp_path):
    from ml.explain.plots import heatmap_grid

    rng = np.random.default_rng(0)

    def item(grid, mask=None):
        img = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
        return {
            "img": img,
            "one_pass": rng.normal(size=(grid, grid)),
            "occlusion": rng.normal(size=(224, 224)),
            "p": 0.7,
            "caption": "x",
            "mask": mask,
        }

    groups = [("real", [item(7), item(16)]), ("spliced", [item(7, sanity.box_mask((40, 40)))])]
    path = tmp_path / "h.png"
    heatmap_grid(groups, path, "test")
    assert path.stat().st_size > 10_000
