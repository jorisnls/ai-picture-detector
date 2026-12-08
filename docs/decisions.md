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

## D7 — Data source: raw tiny-genimage + our own preprocessing
`yangsangtai/tiny-genimage` on Kaggle: GenImage cut down to ~5k images per generator, original layout.
In raw GenImage, fakes are PNG and reals are ImageNet JPEGs of varying size. Grommelt et al. 2024,
"Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets" (arXiv 2403.17608), show that detectors
trained on it learn "JPEG artifacts = real" and resize artifacts instead of generation traces.
Rejected: `cartografia/unbiased-tiny-genimage` (already debiased). M3's shortcut experiment needs the naive and the
controlled version from the *same* source, and we want every preprocessing step in our own tested code.
CIFAKE stays reserved for M3 as a negative example (D5).

## D8 — One canonical preprocessing for real and fake (`ml/data/preprocess.py`)
Decode → RGB → resize short side to 256 (bicubic) → center crop 256×256 → JPEG quality 95, 4:2:0, no metadata.
Format, size, quality, subsampling and metadata become identical for both classes; tests check this.
256 leaves room for a 224 crop (CLIP, ResNet). The same function is reused at inference time.
Known remaining bias, documented rather than hidden: generators have different native sizes (BigGAN 128 is upscaled,
ADM/GLIDE 256 unchanged, SD/Wukong 512 and Midjourney 1024 downscaled; reals are mostly downscaled).
Original size and format are kept in the manifest so per-generator results (M2) can expose it.

## D9 — Splits, deduplication, balance (`ml/data/manifest.py`)
GenImage `val` → our **test**. GenImage `train` → our **train/val** (90/10, seed 0, stratified by generator × label).
Real images keep the name of the generator subset they came from, so leave-one-generator-out removes that
generator's matched reals too. Exact duplicates (SHA-256 of the original file) are kept once, preferring the test
set; a file appearing as both real and fake is dropped. Per split and generator, the larger class is downsampled
so real = fake. Rejected: perceptual near-duplicate search (more complexity; revisit if results look too good).

## D10 — Processed data lives in the prep notebook's output, not a separate dataset
Later notebooks attach `jorisnls/aipd-01-prepare-data` as an input (`kernel_sources`). One less copy to keep in sync;
rerunning the notebook regenerates everything from code. Rejected: publishing a separate Kaggle dataset
(another manual step, and it can drift from the code that made it).
