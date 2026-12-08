import pytest
from PIL import Image

from ml.data.loading import image_path, load_image
from ml.data.preprocess import SIZE


def test_controlled_loads_processed_naive_loads_raw(prepared):
    raw, data, records = prepared
    for r in records:
        controlled = image_path(r, "controlled", data, raw)
        naive = image_path(r, "naive", data, raw)
        assert controlled.is_relative_to(data) and naive.is_relative_to(raw)
        with Image.open(controlled) as c, Image.open(naive) as n:
            assert c.format == "JPEG" and c.size == (SIZE, SIZE)
            # the naive pipeline keeps the dataset's bias: fakes PNG, reals JPEG
            assert n.format == ("PNG" if r.label else "JPEG")
        assert load_image(r, "naive", data, raw).mode == "RGB"


def test_unknown_mode_raises(prepared):
    raw, data, records = prepared
    with pytest.raises(ValueError):
        image_path(records[0], "fancy", data, raw)
