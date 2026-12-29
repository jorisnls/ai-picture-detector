import numpy as np
from PIL import Image

from ml.data.perturb import CONDITIONS


def _img(w, h):
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def test_sizes():
    big, small = _img(2160, 1080), _img(200, 100)
    want = {"untouched": (2160, 1080), "JPEG 30": (2160, 1080), "shrunk to 25 %": (540, 270),
            "screenshot": (1440, 720), "upload": (1080, 540),
            "screenshot + upload": (1080, 540)}  # fmt: skip
    for name, size in want.items():
        assert CONDITIONS[name](big).size == size
    for name in ("screenshot", "upload"):  # never enlarged
        assert CONDITIONS[name](small).size == small.size


def test_every_condition_but_the_reference_changes_pixels():
    img = _img(1600, 1000)
    for name, fn in CONDITIONS.items():
        out = fn(img)
        assert out.mode == "RGB"
        assert (out.size == img.size and out.tobytes() == img.tobytes()) == (name == "untouched")


def test_lower_jpeg_quality_does_more_damage():
    img = _img(256, 256)
    err = [np.abs(np.asarray(CONDITIONS[f"JPEG {q}"](img), float) - np.asarray(img)).mean()
           for q in (95, 85, 75, 50, 30)]  # fmt: skip
    assert err == sorted(err)
