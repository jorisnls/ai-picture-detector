"""Random degradation for training images (M9, D35). Never used at evaluation time.

LAION photos were JPEG-compressed on the web before we got them, many fakes are clean PNGs, and
the final JPEG q95 of D8 does not erase that history. Degrading real and fake images alike, at
random, makes old compression and resize traces useless as a clue. The label is not an input.
"""

import io

from PIL import Image

P_RESCALE = P_JPEG = 0.5  # independent, so a quarter of the images stays untouched
MIN_SCALE = 0.5
JPEG_QUALITY = (50, 95)
FILTERS = (Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS)


def degrade(img: Image.Image, rng) -> Image.Image:
    """`rng`: a random.Random, or the `random` module. Output has the input's size."""
    if rng.random() < P_RESCALE:
        w, h = img.size
        s = rng.uniform(MIN_SCALE, 1.0)
        small = img.resize((round(w * s), round(h * s)), rng.choice(FILTERS))
        img = small.resize((w, h), rng.choice(FILTERS))
    if rng.random() < P_JPEG:
        buf = io.BytesIO()
        quality, subsampling = rng.randint(*JPEG_QUALITY), rng.choice((0, 2))
        img.save(buf, format="JPEG", quality=quality, subsampling=subsampling)
        img = Image.open(buf).convert("RGB")
    return img
