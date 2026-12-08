"""Open the image a model sees, for one of two input pipelines (M3 shortcut experiment, D16).

- "controlled": the preprocessed 256x256 JPEG q95 written by ml.data.prepare (D8).
  Real and fake look identical at file level.
- "naive": the raw GenImage file the record came from (reals = ImageNet JPEGs, fakes = PNGs,
  mixed sizes), i.e. what you get when you train straight on the downloaded dataset.

Same records, same labels, same splits; only the pixel source differs.
"""

from pathlib import Path

from PIL import Image

from ml.data.manifest import Record
from ml.data.prepare import DEFAULT_SLUG

MODES = ("naive", "controlled")


def image_path(
    record: Record, mode: str, data_root: Path, raw_root: Path, slug: str = DEFAULT_SLUG
) -> Path:
    if mode == "controlled":
        return Path(data_root) / record.path
    if mode == "naive":
        return Path(raw_root) / record.source.removeprefix(slug + "/")
    raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def load_image(
    record: Record, mode: str, data_root: Path, raw_root: Path, slug: str = DEFAULT_SLUG
) -> Image.Image:
    with Image.open(image_path(record, mode, data_root, raw_root, slug)) as img:
        return img.convert("RGB")
