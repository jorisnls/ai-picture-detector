"""Canonical preprocessing: every image, real or fake, goes through exactly this function.

Identical output format, size, JPEG quality, subsampling and (absent) metadata for both classes,
so a model cannot tell real from fake by file properties. See docs/decisions.md D8.
"""

import io

from PIL import Image

SIZE = 256
JPEG_QUALITY = 95
SUBSAMPLING = 2  # 4:2:0


def crop(img: Image.Image) -> Image.Image:
    """Short side to SIZE, center crop SIZE x SIZE: the pixels before the JPEG step."""
    img = img.convert("RGB")
    w, h = img.size
    scale = SIZE / min(w, h)
    new_w, new_h = max(SIZE, round(w * scale)), max(SIZE, round(h * scale))
    if (new_w, new_h) != (w, h):
        img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    left, top = (new_w - SIZE) // 2, (new_h - SIZE) // 2
    img = img.crop((left, top, left + SIZE, top + SIZE))
    # A fresh image drops EXIF, ICC profile and any other info carried over from the source.
    clean = Image.new("RGB", img.size)
    clean.paste(img)
    return clean


def preprocess(img: Image.Image) -> bytes:
    """Resize short side to SIZE, center-crop SIZE x SIZE, encode as JPEG without metadata."""
    buf = io.BytesIO()
    crop(img).save(buf, format="JPEG", quality=JPEG_QUALITY, subsampling=SUBSAMPLING)
    return buf.getvalue()
