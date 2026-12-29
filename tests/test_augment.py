import inspect
import random

import numpy as np
from PIL import Image

from ml.data.augment import degrade


def _img(seed=0):
    a = np.random.default_rng(seed).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    return Image.fromarray(a)


def test_degrade_keeps_size_and_is_reproducible():
    img = _img()
    for seed in range(20):
        a, b = degrade(img, random.Random(seed)), degrade(img, random.Random(seed))
        assert a.size == (256, 256) and a.mode == "RGB"
        assert a.tobytes() == b.tobytes()


def test_some_images_stay_untouched_and_most_change():
    img, rng = _img(), random.Random(0)
    same = sum(degrade(img, rng).tobytes() == img.tobytes() for _ in range(200))
    assert 25 <= same <= 75  # expected a quarter


def test_degrade_never_sees_the_label():
    assert list(inspect.signature(degrade).parameters) == ["img", "rng"]
