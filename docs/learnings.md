# Learnings

Plain-English explanations of each part, written so the owner can defend it in an interview.

## M0 — Setup
- **Why a Python package?** Notebooks are hard to test and version. All logic lives in `ml/`; a Kaggle notebook
  just clones the repo, runs `pip install -e .`, and calls a function. The same code is tested locally on tiny inputs.
- **pytest** runs the tests (`.venv/bin/pytest`). **ruff** checks style and common bugs (`.venv/bin/ruff check .`).
- **Kaggle CLI** lets us list/push datasets and notebooks from the terminal. The API token lives in `~/.kaggle/`
  and is git-ignored — it's a secret.

## M1 — Data
- **The trap in GenImage.** Every real photo is a JPEG (from ImageNet, many different sizes); every AI image is a PNG
  with one fixed size per generator. Our run confirmed it: 100% of reals JPEG, 100% of fakes PNG. A model can then get
  near-perfect scores by detecting "was this JPEG-compressed?" — that says nothing about AI generation and fails as
  soon as someone saves an AI image as JPEG. This is called *shortcut learning*.
- **The fix.** Every image, real or fake, goes through the same function: crop to 256×256, save as JPEG quality 95,
  strip metadata. After that, file type, size and compression are identical for both classes, so they can't be used
  as a clue. Tests check exactly this.
- **What's left.** Generators make images at different sizes (BigGAN 128 px is enlarged, Midjourney 1024 px is shrunk),
  and resizing leaves faint traces. We don't hide this: per-generator results (M2) will show if it matters.
- **Splits.** Train 25,198 / val 2,800 / test 7,000 images (`results/data_summary.json`).
  Test comes from GenImage's own validation folder, so it was never mixed with training images. Identical files are
  found by fingerprint (SHA-256) and kept in only one split — otherwise the model is tested on images it has memorized
  (*leakage*). Each generator has exactly as many real as fake images, so "always guess fake" scores only 50%.
- **Bug worth remembering.** `.gitignore` had `data/`, which also matched `ml/data/` — the code worked locally but
  never reached GitHub. Fixed (`/data/` = root only) and a test now fails if any source file is ignored.
