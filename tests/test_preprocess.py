import io

import numpy as np
from PIL import Image

from ml.data.preprocess import JPEG_QUALITY, SIZE, preprocess


def _noise(w, h, seed):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def _roundtrip(img, fmt, **kw):
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    buf.seek(0)
    return Image.open(buf)


def _real_like():
    exif = Image.Exif()
    exif[0x010F] = "CameraMaker"
    return _roundtrip(_noise(500, 375, 0), "JPEG", quality=75, exif=exif)


def _fake_like(size):
    return _roundtrip(_noise(size, size, size), "PNG")


def _out(img):
    return Image.open(io.BytesIO(preprocess(img)))


def test_real_and_fake_get_identical_file_properties():
    outs = [_out(im) for im in (_real_like(), _fake_like(128), _fake_like(512))]
    for out in outs:
        assert out.format == "JPEG"
        assert out.size == (SIZE, SIZE)
        assert out.mode == "RGB"
        assert "exif" not in out.info and "icc_profile" not in out.info
    ref = outs[0]
    for out in outs[1:]:
        assert out.quantization == ref.quantization
        assert out.layer == ref.layer  # chroma subsampling factors


def test_quality_matches_constant():
    direct = _roundtrip(Image.new("RGB", (8, 8)), "JPEG", quality=JPEG_QUALITY)
    assert _out(_fake_like(256)).quantization == direct.quantization


def test_deterministic():
    img = _real_like()
    assert preprocess(img) == preprocess(img)


def test_non_rgb_inputs():
    for mode in ("L", "RGBA", "P"):
        out = _out(_noise(300, 200, 1).convert(mode))
        assert out.size == (SIZE, SIZE) and out.mode == "RGB"
