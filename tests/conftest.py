import io
import shutil

import numpy as np
import pytest
from PIL import Image

from ml.data.manifest import Record

# (generator dir, fake size) -- tiny sizes keep tests fast
GENERATORS = [("imagenet_ai_0419_biggan", 64), ("imagenet_ai_0424_sdv5", 96)]
# images per (split, label): deliberately unbalanced
COUNTS = {("train", "nature"): 20, ("train", "ai"): 24, ("val", "nature"): 6, ("val", "ai"): 5}


def _image_bytes(w, h, seed, fmt):
    rng = np.random.default_rng(seed)
    img = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format=fmt, **({"quality": 80} if fmt == "JPEG" else {}))
    return buf.getvalue()


@pytest.fixture
def genimage_tree(tmp_path):
    """Fake GenImage layout: <subset>/<train|val>/<ai|nature>/<file>, reals JPEG, fakes PNG.

    Planted problems:
    - the same real photo in biggan/train and sdv5/val  -> must end up only in test
    - one file present as both real and fake            -> must be dropped
    """
    root = tmp_path / "tiny-genimage"
    seed = 0
    for gen_dir, fake_size in GENERATORS:
        for (split, label), n in COUNTS.items():
            d = root / gen_dir / split / label
            d.mkdir(parents=True)
            for i in range(n):
                seed += 1
                if label == "ai":
                    (d / f"{i}.png").write_bytes(_image_bytes(fake_size, fake_size, seed, "PNG"))
                else:
                    (d / f"{i}.JPEG").write_bytes(_image_bytes(120, 90, seed, "JPEG"))
    shutil.copy(
        root / "imagenet_ai_0419_biggan/train/nature/0.JPEG",
        root / "imagenet_ai_0424_sdv5/val/nature/dup.JPEG",
    )
    shutil.copy(
        root / "imagenet_ai_0419_biggan/train/nature/1.JPEG",
        root / "imagenet_ai_0419_biggan/train/ai/ambiguous.JPEG",
    )
    return root


@pytest.fixture
def logo_records():
    """Manifest records for 3 generators x train/val/test x real/fake (no image files)."""
    out = []
    for g in ("adm", "biggan", "sdv5"):
        for split, n in (("train", 6), ("val", 2), ("test", 4)):
            for label in (0, 1):
                for i in range(n):
                    path = f"{split}/{g}/{label}/{i}.jpg"
                    out.append(Record(path, label, g, split, "", "JPEG", 1, 1, ""))
    return out


@pytest.fixture
def prepared(genimage_tree, tmp_path):
    """genimage_tree run through ml.data.prepare -> (raw root, prepared dir, all records)."""
    from ml.data.manifest import SPLITS, read_csv
    from ml.data.prepare import prepare

    out = tmp_path / "prepared"
    prepare(genimage_tree, out, workers=1)
    records = [r for s in SPLITS for r in read_csv(out / f"{s}.csv")]
    return genimage_tree, out, records


@pytest.fixture
def synthbuster_tree(tmp_path):
    """synthbuster/<gen>/*.png fakes (plus a non-image file) and RAISE *.TIF reals."""
    fakes, reals = tmp_path / "sb", tmp_path / "raise"
    for k, gen in enumerate(["dalle3", "firefly"]):
        d = fakes / "synthbuster" / gen
        d.mkdir(parents=True)
        for i in range(3):
            (d / f"r{i}.png").write_bytes(_image_bytes(300, 300, 10 * k + i, "PNG"))
        (d / "prompts.txt").write_text("x")
    (reals / "synthbuster_real_raise").mkdir(parents=True)
    for i in range(3):
        (reals / "synthbuster_real_raise" / f"r{i}.TIF").write_bytes(
            _image_bytes(600, 400, 100 + i, "TIFF")
        )
    # damaged file like the one in the Kaggle RAISE mirror: opens, but fails to decode
    good = _image_bytes(600, 400, 200, "TIFF")
    (reals / "synthbuster_real_raise" / "broken.TIF").write_bytes(good[: len(good) // 2])
    return fakes, reals
