# Decisions

Format: what we chose, what we rejected, why. Keep each entry short.

## D1 — Train in Kaggle notebooks, not locally
Local machine is an Intel MacBook with 8 GB RAM and no GPU. Kaggle gives free GPUs and hosts the datasets
directly (no multi-GB downloads). Code lives in this repo; notebooks only clone and call it, so logic stays versioned and testable.
Rejected: Colab (datasets must be re-downloaded each session, session limits less predictable).

## D2 — Client-side inference (ONNX Runtime Web)
Images never leave the user's device: privacy by design, zero hosting cost, static deploy.
Rejected: Python backend (cost, privacy concerns, more to maintain).

## D3 — CLIP features + linear probe as main model, ResNet-50 as baseline
Frozen CLIP features generalize to unseen generators far better than CNNs trained end-to-end
(Ojha et al., "Towards Universal Fake Image Detectors", CVPR 2023). Cheap: embeddings are extracted once,
the probe trains in seconds. The ResNet baseline exists to show the contrast.

## D4 — Eval harness before models
Every number in the README comes from one shared harness, so results are comparable and reproducible.

## D5 — CIFAKE only as a negative example
32×32 images and format differences make it trivially "solvable" via shortcuts. Useful to demonstrate shortcut learning, not to claim performance.

## D6 — One `pyproject.toml`, no heavy deps declared locally
`ml/` is an installable package (`pip install -e .`) so Kaggle notebooks and local tests import the same code.
Core dependencies are added only when code needs them. torch/torchvision are *not* declared: Kaggle images
already ship them, and recent torch has no Intel-Mac wheels — local tests must run without it.
Tooling: pytest (tests), ruff (lint + format), uv (fast local venv). `six` is listed explicitly because the
kaggle CLI 2.x imports it without declaring it.
Rejected: poetry/conda (extra tooling for no gain), requirements.txt split files (one file is simpler).
