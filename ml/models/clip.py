"""Frozen CLIP image encoder -> one embedding per image (M4, D19-D20).

Needs torch + transformers, so it only runs on Kaggle (D6). Embeddings are extracted once;
the linear probe on top (ml.models.probe) is plain sklearn.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

from ml.data.loading import load_image
from ml.data.manifest import Record

BACKBONES = {
    "vit-b16": "openai/clip-vit-base-patch16",
    "vit-l14": "openai/clip-vit-large-patch14",
}
CROP = 224
MEAN = (0.48145466, 0.4578275, 0.40821073)  # CLIP's own normalization statistics
STD = (0.26862954, 0.26130258, 0.27577711)

# Center crop only, no resize: resizing 256 -> 224 would blur the pixel-level traces that
# separate generated from real images (D20). Our controlled images are already 256x256 (D8).
TRANSFORM = T.Compose([T.CenterCrop(CROP), T.ToTensor(), T.Normalize(MEAN, STD)])


class Images(Dataset):
    def __init__(self, records: list[Record], data_root):
        self.records, self.data_root = records, Path(data_root)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        return TRANSFORM(load_image(self.records[i], "controlled", self.data_root, Path()))


def load_encoder(backbone: str, config: CLIPVisionConfig | None = None):
    """Pretrained weights for `backbone`, or a randomly initialized model from `config` (tests)."""
    if config is not None:
        return CLIPVisionModelWithProjection(config)
    return CLIPVisionModelWithProjection.from_pretrained(BACKBONES[backbone])


@torch.no_grad()
def extract(
    records: list[Record],
    encoder,
    data_root,
    batch_size: int = 128,
    num_workers: int = 4,
    device=None,
) -> np.ndarray:
    """(N, D) float32 image embeddings (CLIP's projected image_embeds), in record order."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    encoder.to(device).eval()
    loader = DataLoader(Images(records, data_root), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == "cuda")  # fmt: skip
    out = []
    for i, x in enumerate(loader):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            emb = encoder(pixel_values=x.to(device, non_blocking=True)).image_embeds
        out.append(emb.float().cpu().numpy())
        if i % 50 == 0:
            print(f"  batch {i + 1}/{len(loader)}", flush=True)
    return np.concatenate(out).astype(np.float32)


def save(path: Path, records: list[Record], X: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, paths=np.array([r.path for r in records]), X=X)


def load(path: Path) -> dict[str, np.ndarray]:
    """record.path -> embedding."""
    d = np.load(path)
    return dict(zip(d["paths"].tolist(), d["X"], strict=True))
