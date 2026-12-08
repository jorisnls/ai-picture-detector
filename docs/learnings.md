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

## M2 — Eval harness
- **Why before any model?** If each experiment computed its own numbers, small differences (threshold, which images,
  rounding) would make comparisons meaningless. Now every model hands over one probability per image and the same code
  scores it. Each results file also stores the exact code version (git commit) it came from.
- **Accuracy** = share of images classified correctly at the 0.5 cut-off. Our test set is 50/50, so guessing = 0.5.
- **ROC-AUC** = the chance that a random fake gets a higher "fake" score than a random real. It ignores the cut-off:
  1.0 = perfect ranking, 0.5 = coin flip. If AUC is high but accuracy low, the model *can* tell them apart but its
  0.5 cut-off is in the wrong place — typical on generators it has never seen.
- **Fake recall / real recall** = share of fakes caught / share of real photos correctly let through. A detector that
  shouts "fake" at everything has fake recall 1.0 and is useless; showing both exposes that.
- **Calibration (ECE)** asks: when the model says "80% fake", is it right 80% of the time? Group predictions into
  10 buckets by score and compare the average score with how many really were fake. ECE is the average gap
  (0 = perfectly honest probabilities). Important for the app: we show users a percentage, so it should mean something.
- **Leave-one-generator-out** is the honest test. Train on 6 generators, test on the 7th that the model has never seen;
  repeat 7 times. New image generators appear every few months, so "works on unseen generators" is the claim that matters.
  We also remove the held-out generator's matched real photos from training, so nothing about that subset leaks in.
- **Plots** (`python -m ml.eval.plots`) turn result files into README charts: accuracy per generator, a calibration
  chart, and seen-vs-unseen bars for the leave-one-out runs.

## M3 — Baseline + shortcut experiment
- **Fine-tuning.** ResNet-50 is a well-known image network already trained on ImageNet (1.2 M photos, 1,000 object
  classes), so it already "knows" edges, textures, shapes. We replace its last layer with a single output
  (how fake is this?) and keep training the whole network on our images for 3 passes (*epochs*). That's much faster
  and better than starting from zero.
- **The experiment.** Same images, same model, same settings — trained twice:
  - *naive*: straight from the downloaded dataset (real photos are JPEG, AI images are PNG),
  - *controlled*: after our preprocessing (everything is the same kind of JPEG).
  Then each model is tested on both versions of the test set.
- **Result** (7,000 test images, half fake):

  | trained on → tested on | accuracy | fakes caught | reals let through |
  |---|---|---|---|
  | naive → naive | 0.961 | 0.959 | 0.963 |
  | naive → controlled | **0.761** | **0.538** | 0.985 |
  | controlled → controlled | 0.929 | 0.924 | 0.933 |
  | controlled → naive | 0.862 | 0.964 | 0.759 |

- **What it means.** The naive model looks like the best model (96%). But as soon as the AI images are saved as JPEG —
  which happens to nearly every image shared online — it misses almost half of them (54% caught), and wrongly
  calls them "real". It partly learned "JPEG = real photo" instead of "what AI images look like". That's the
  shortcut, now measured on this dataset. The controlled model scores lower on paper (93%) but that number is honest.
- **Why 'only' 54% and not 0%?** The naive model also learned real AI traces (its AUC on the controlled test is
  still 0.91 — it ranks images reasonably, but its 0.5 cut-off is pushed towards "real"). The shortcut is a strong
  bias, not the whole story.
- **Controlled → naive (0.76 reals let through)** is a side note: raw photos are resized differently from our
  pipeline and never re-saved as JPEG, so to the controlled model they look unfamiliar. Lesson: the app must feed
  the model exactly the same preprocessing (D8 already plans this).
- **Unseen generators (leave-one-out).** On generators it trained on, the controlled ResNet gets 0.93 accuracy; on
  the one it never saw, 0.80 on average — and only 0.58 for VQDM and 0.67 for ADM (it catches 22% and 41% of their
  fakes). GLIDE is the exception (0.94): it's apparently similar enough to the others. This is the gap M4's CLIP
  model has to close (D3).
- **Calibration** of the controlled model is good (ECE 0.012): when it says 80% fake, that's about right — on
  familiar generators. The naive model on JPEG fakes is badly calibrated (ECE 0.215).
- **Practical note.** The Kaggle job waited in the GPU queue for about an hour before starting; the actual work took
  ~70 minutes on one T4.
