"""Everyday damage to an image file before it reaches the app (M7, D38).

Applied to the original image; the app's own preprocessing (D8) runs afterwards. Screenshots
and uploads are simulations, not recordings of real apps.
"""

import io

from PIL import Image

WINDOW = (1440, 900)  # screenshot: the image is shown fitted into this window
UPLOAD_LONG_SIDE, UPLOAD_QUALITY = 1080, 75


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return Image.open(buf).convert("RGB")


def shrink(img: Image.Image, factor: float) -> Image.Image:
    size = tuple(max(1, round(s * factor)) for s in img.size)
    return img.resize(size, Image.Resampling.LANCZOS)


def screenshot(img: Image.Image) -> Image.Image:
    """Shown on screen (bilinear, never enlarged). PNG is lossless, so there is no save step."""
    f = min(1.0, WINDOW[0] / img.width, WINDOW[1] / img.height)
    size = tuple(max(1, round(s * f)) for s in img.size)
    return img if f == 1.0 else img.resize(size, Image.Resampling.BILINEAR)


def upload(img: Image.Image) -> Image.Image:
    f = min(1.0, UPLOAD_LONG_SIDE / max(img.size))
    return jpeg(img if f == 1.0 else shrink(img, f), UPLOAD_QUALITY)


CONDITIONS = {
    "untouched": lambda im: im,
    "JPEG 95": lambda im: jpeg(im, 95),
    "JPEG 85": lambda im: jpeg(im, 85),
    "JPEG 75": lambda im: jpeg(im, 75),
    "JPEG 50": lambda im: jpeg(im, 50),
    "JPEG 30": lambda im: jpeg(im, 30),
    "shrunk to 75 %": lambda im: shrink(im, 0.75),
    "shrunk to 50 %": lambda im: shrink(im, 0.5),
    "shrunk to 25 %": lambda im: shrink(im, 0.25),
    "screenshot": screenshot,
    "upload": upload,
    "screenshot + upload": lambda im: upload(screenshot(im)),
}
