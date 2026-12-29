"""ResNet-50 baseline (M3): ImageNet weights, full fine-tune, one logit = p(fake). See D15.

Needs torch/torchvision, so it only runs on Kaggle (D6).
Pure image loading lives in ml.data.loading.
"""

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision import transforms as T

from ml.data.augment import degrade
from ml.data.loading import load_image
from ml.data.manifest import Record
from ml.eval.metrics import scores

CROP = 224
RESIZE = 256  # naive pipeline only; controlled images are already 256x256
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet statistics
DEFAULTS = {"epochs": 3, "batch_size": 64, "lr": 1e-4, "weight_decay": 1e-4, "seed": 0}


def _degrade(img):
    return degrade(img, random)  # torch seeds `random` in every DataLoader worker


def transforms(mode: str, train: bool, degraded: bool = False) -> T.Compose:
    steps = [T.Resize(RESIZE)] if mode == "naive" else []
    if train:
        steps += [T.Lambda(_degrade)] if degraded else []  # M9, D35
        steps += [T.RandomCrop(CROP), T.RandomHorizontalFlip()]
    else:
        steps += [T.CenterCrop(CROP)]
    return T.Compose(steps + [T.ToTensor(), T.Normalize(MEAN, STD)])


class Images(Dataset):
    def __init__(
        self, records: list[Record], mode: str, train: bool, data_root, raw_root, degraded=False
    ):
        self.records, self.mode = records, mode
        self.roots = (Path(data_root), Path(raw_root))
        self.tf = transforms(mode, train, degraded)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        return self.tf(load_image(r, self.mode, *self.roots)), r.label


def build_model(pretrained: bool = True) -> nn.Module:
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def _device(device=None) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def _loader(ds, batch_size, shuffle, num_workers, seed=0):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(seed),
    )


@torch.no_grad()
def predict(
    model: nn.Module,
    records: list[Record],
    mode: str,
    data_root,
    raw_root,
    batch_size: int = 128,
    num_workers: int = 4,
    device=None,
) -> list[float]:
    """p(fake) per record, in order."""
    device = _device(device)
    model.to(device).eval()
    ds = Images(records, mode, False, data_root, raw_root)
    loader = _loader(ds, batch_size, False, num_workers)
    out = []
    for x, _ in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True)).squeeze(1)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out).astype(float).tolist()


def train(
    train_records: list[Record],
    val_records: list[Record],
    mode: str,
    data_root,
    raw_root,
    epochs: int = DEFAULTS["epochs"],
    batch_size: int = DEFAULTS["batch_size"],
    lr: float = DEFAULTS["lr"],
    weight_decay: float = DEFAULTS["weight_decay"],
    seed: int = DEFAULTS["seed"],
    pretrained: bool = True,
    num_workers: int = 4,
    device=None,
    degraded: bool = False,
) -> nn.Module:
    """Fixed epochs, cosine LR, keep the last epoch. Val is only logged, never used to pick."""
    device = _device(device)
    torch.manual_seed(seed)
    random.seed(seed)
    model = build_model(pretrained).to(device)
    ds = Images(train_records, mode, True, data_root, raw_root, degraded)
    loader = _loader(ds, batch_size, True, num_workers, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader))
    # torch.amp.GradScaler is torch>=2.3; the fallback lets tests run on torch 2.2 (Intel Mac)
    GradScaler = getattr(torch.amp, "GradScaler", None) or torch.cuda.amp.GradScaler
    scaler = GradScaler(enabled=device.type == "cuda")
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(epochs):
        model.train()
        total, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device).float()
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x).squeeze(1), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(y)
            n += len(y)
        msg = f"[{mode}] epoch {epoch + 1}/{epochs}  train loss {total / n:.4f}"
        if val_records:
            probs = predict(model, val_records, mode, data_root, raw_root,
                            num_workers=num_workers, device=device)  # fmt: skip
            s = scores([r.label for r in val_records], probs)
            auc = "n/a" if s["roc_auc"] is None else f"{s['roc_auc']:.3f}"
            msg += f"  val acc {s['accuracy']:.3f}  auc {auc}"
        print(msg, flush=True)
    return model


def make_fit_predict(mode: str, data_root, raw_root, **kwargs):
    """Adapter for ml.eval.protocol.run_logo: train on train/val, return p(fake) for test."""
    predict_kw = {k: kwargs[k] for k in ("num_workers", "device") if k in kwargs}

    def fit_predict(train_records, val_records, test_records):
        model = train(train_records, val_records, mode, data_root, raw_root, **kwargs)
        return predict(model, test_records, mode, data_root, raw_root, **predict_kw)

    return fit_predict
