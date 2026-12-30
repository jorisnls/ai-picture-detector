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

## D11 — Metrics via scikit-learn, calibration error computed ourselves (`ml/eval/metrics.py`)
Models only output p(fake) per image; one harness turns that into every reported number.
Accuracy and ROC-AUC come from scikit-learn: standard, widely trusted implementations, nothing hand-rolled to defend.
ECE is ~10 lines of our own (sklearn has none). Every metrics JSON records the git commit and whether the
working tree was dirty, so any number can be traced back to the exact code. Raw predictions can be saved as CSV
and re-scored later (`python -m ml.eval.evaluate`). Rejected: torchmetrics (needs torch, which can't install locally — D6).

## D12 — Metric definitions
- Threshold 0.5 on p(fake) for accuracy and recalls. AUC is reported alongside because it ignores the threshold:
  a model can rank images well (high AUC) but have a badly placed threshold (low accuracy), which matters on unseen generators.
- `fake_recall` (fakes caught) and `real_recall` (reals let through) are reported separately; accuracy alone hides
  a model that calls everything "fake".
- ECE: 10 equal-width bins on p(fake); ECE = Σ (bin size / N) · |mean p(fake) − fraction actually fake|.
  Binning p(fake) rather than max-confidence lets the same bins draw the reliability diagram directly.
- Every metric is reported overall and per generator (each generator's test set has matched reals, so per-generator AUC is defined).

## D13 — Leave-one-generator-out: held-out reals leave too, test set stays complete (`ml/eval/protocol.py`)
For each of the 7 generators: train/val without that generator's fakes *and* its matched reals, then score on the full
test split. The held-out generator's numbers measure generalization to an unseen generator; the others, side by side
in the same file, measure seen-generator performance. Dropping the matched reals keeps train balanced and avoids
"these real photos were seen in training" helping the held-out score. The protocol takes a `fit_predict` function,
so the ResNet baseline (M3) and the CLIP probe (M4) run through identical folds.
Rejected: testing only on the held-out generator (loses the seen-vs-unseen comparison in one run).

## D14 — CIFAKE dropped (supersedes the CIFAKE part of D5/D7)
The shortcut lesson is shown on GenImage itself: same images, only the preprocessing differs (D16). That isolates
the cause cleanly; CIFAKE would add a second dataset with several differences at once (size, source, generator) and
another training run, for a weaker argument. Rejected: keeping CIFAKE as an extra negative example.

## D15 — Baseline recipe: ResNet-50, full fine-tune, fixed 3 epochs (`ml/models/resnet.py`)
torchvision ResNet-50 with ImageNet weights, all layers trained, one output logit (p(fake) = sigmoid) with
binary cross-entropy. AdamW lr 1e-4, weight decay 1e-4, cosine schedule, batch 64, mixed precision, seed 0.
Train: random 224 crop + horizontal flip. Eval: center 224 crop. ImageNet normalization.
- Full fine-tune: this is the common "train a CNN on the dataset" baseline that D3 contrasts with frozen CLIP features.
- Fixed epochs, keep the last one: validation is only logged, never used to pick a checkpoint or tune anything, so no
  choice is fitted to the data we report on. 3 epochs is enough for a pretrained ResNet to converge on ~25k images,
  and keeps 9 trainings (2 + 7 LOGO folds) to ~70 GPU minutes on one T4 (measured).
- One logit instead of two-class softmax: the harness wants exactly one number, p(fake).
Rejected: hyperparameter search (not the point of a baseline), early stopping on val (another knob).

## D16 — Shortcut experiment: naive vs. controlled pipeline, 2×2 cross-evaluation (`ml/data/loading.py`)
Both pipelines use the same records, labels, splits, model and hyperparameters; only the pixel source differs.
- **controlled**: the preprocessed 256×256 JPEG q95 files (D8).
- **naive**: the raw GenImage file (reals ImageNet JPEG, fakes PNG, mixed sizes), resized to 256 on the fly, never
  re-encoded — what you get by training straight on the downloaded dataset.
Each trained model is scored on *both* test pipelines. The key cell is naive-trained → controlled test: if the naive
model learned "JPEG = real", it calls the (now JPEG) fakes real and fake recall collapses.
Rejected: a synthetic shortcut test (e.g. re-encoding only fakes) — the 2×2 uses the real dataset, nothing staged.

## D17 — ResNet runs leave-one-generator-out already in M3
The controlled ResNet goes through the same 7 folds (`run_logo`) the CLIP probe will use in M4, so the
"CLIP generalizes better to unseen generators" claim (D3) gets a measured comparison, not a citation.
Cost: 7 more trainings, ~45 GPU minutes on Kaggle.

## D18 — Kaggle accelerator: T4, chosen explicitly at push time
`kaggle kernels push --accelerator NvidiaTeslaT4`. Kaggle has retired the P100 (and recent PyTorch builds no longer
support it), so the GPU type is named rather than left to the default. Only one of the two T4s is used: a single
ResNet-50 at batch 64 fits easily, and multi-GPU code would add complexity for a ~70-minute run.

## D19 — Two CLIP backbones: ViT-B/16 and ViT-L/14; the app model is picked from the numbers
Both run through every M4 experiment. L/14 is the backbone from Ojha et al. (D3) and likely generalizes best, but it
is a ~300 MB download in the browser after int8 quantization; B/16 is ~90 MB. Extracting embeddings costs ~10–20 T4
minutes per backbone, and the probe on top takes seconds, so measuring both is cheaper than arguing about it.
Rejected: picking one up front (the M6 size/accuracy trade-off would rest on a guess).
**Outcome (M4 phase A):** L/14 beats B/16 everywhere — unseen generators 0.852 vs. 0.813 accuracy, test set 0.901 vs.
0.866. B/16 is barely better than ResNet on unseen generators (0.813 vs. 0.796), so the generalization argument for CLIP
rests on L/14. Leaning L/14 for the app; final call in M6 once the int8 size and browser speed are measured.

## D20 — Embeddings: HF `transformers` CLIP, center crop 224 without resize (`ml/models/clip.py`)
`CLIPVisionModelWithProjection` from the official OpenAI checkpoints; the embedding is CLIP's projected `image_embeds`
(512-d for B/16, 768-d for L/14). Input: the controlled 256×256 JPEG (D8), center-cropped to 224, CLIP normalization.
The stock CLIP processor would *resize* 256 → 224 first; resampling blurs the faint pixel-level traces a detector relies
on, so we crop instead (as Ojha et al. do). Embeddings are extracted once per backbone and cached as `.npz` in the
Kaggle output (never committed). `transformers`, like torch, is not declared in `pyproject.toml` (D6).
Rejected: `open_clip` (an extra install; HF also has a ready ONNX export path for M6).

## D21 — Probe: standardize + logistic regression, fixed C = 1 (`ml/models/probe.py`)
scikit-learn `StandardScaler` + `LogisticRegression(C=1.0)`; p(fake) = `predict_proba`. Fixed hyperparameters, val only
logged — the same "no knob fitted to reported data" rule as D15. Standardizing puts every embedding dimension on the
same scale, so the default regularization strength is sensible without tuning. For the app, scaler and regression fold
into one linear layer (`as_linear`: w' = w/σ, b' = b − Σ w'·μ), tested to give identical probabilities.
Rejected: an MLP head (more capacity to memorize generator quirks, which is exactly what hurts unseen generators).

## D22 — Cross-generator matrix: train on one generator, test on all (`ml/eval/protocol.py`)
For each generator A: train/val = A's fakes and A's matched reals only; test = the full test split. One metrics JSON
per row plus a summary matrix (accuracy, AUC, fake recall per test generator). Same `fit_predict` interface as LOGO, so
any model can run it. Complements LOGO: LOGO asks "does 6 generators' worth of training cover the 7th?", the matrix
asks "which single generator teaches something that transfers, and to which others?". Run for CLIP only: the probe
makes 7 extra fits nearly free, while for ResNet it would be 7 more trainings for a question LOGO already answers.

## D23 — M4 split in two phases
Phase A (probe, LOGO, matrix) needs only GenImage and the cached embeddings. Phase B (test set of newer generators) first
needs a data-sourcing decision: the documented academic option on Kaggle (Synthbuster: DALL-E 2/3, Firefly, Midjourney
v5, SDXL; RAISE photos as reals) lacks Flux/GPT-image, and the Kaggle sets that have them are scraped with unclear
provenance. Phase B gets its own decision once candidate sources are checked.

## D24 — Unseen-generator test set: Synthbuster + RAISE, OpenFake + DOCCI (`ml/data/unseen.py`)
Test only — no model ever trains on it. Two generations of generators, each with its own kind of real photo:
- **Synthbuster** (Bammey 2023; Kaggle mirror `erengencturk/synthbuster`, complete: 9 × 1,000): DALL-E 2, DALL-E 3,
  Firefly, Midjourney v5, SD 1.3/1.4/2/XL, GLIDE. Reals: the 1,000 **RAISE** camera photos whose descriptions were
  used as prompts (`ngovanphuong2604/synthbuster-real-raise-part`). GLIDE and Midjourney v5 are also in GenImage, and
  SD 1.x is close to GenImage's SD 1.5 — reported, but they are "related", not truly unseen.
- **OpenFake** test split (arXiv 2509.09495, Hugging Face `ComplexDataLab/OpenFake`, CC-BY-NC-4.0, one generator name
  per image): 2025–26 generators (Flux.2, GPT-image, Midjourney 7, Nano Banana, Seedream, …). Up to 500 per generator;
  generators with < 100 images dropped. Reals: up to 1,500 **DOCCI** photos.
  Excluded: OpenFake's ImageNet reals (our training reals are ImageNet → possible overlap, and they wouldn't test
  unfamiliar photos) and video-frame generators (the app takes photos).
The 68 GB OpenFake test split is read once, shard by shard, in a CPU-only notebook; images are never redistributed
(non-commercial licence; evaluation only). Everything goes through the training preprocessing (D8).
Rejected: scraped Kaggle sets with Flux/GPT-image images (unknown provenance, generator labels not trustworthy).

## D25 — Pooled reals for scoring (`ml/eval/metrics.evaluate(..., pools=...)`)
In GenImage each generator has its own matched real photos; here one real set serves every generator of a source.
So a fake generator is scored on its fakes **plus all reals of its source**, keeping per-generator AUC defined, and
the reals are also scored on their own: `real_recall` on RAISE/DOCCI is the false-alarm check on real photos unlike
the ImageNet reals seen in training. Without it, a model that calls everything unfamiliar "fake" would look great.

## D26 — Known bias in the unseen set: very different original sizes
RAISE photos are ~4,300 × 2,800 px and get shrunk ~11× to 256 px; Synthbuster fakes are 512–1,024 px (shrunk 2–4×);
OpenFake images vary. Strong downscaling smooths away fine detail, which could make real photos look "cleaner" than
fakes. Same residual bias as D8, reported rather than hidden; the app does the same resize, so it reflects real use.

**Outcome D24–D26 (notebook 05, threshold 0.5).** 18,255 images: 9 Synthbuster generators (~1,000 each), 999 RAISE
(1 truncated TIFF in the Kaggle mirror skipped and listed in `unseen_summary.json`), 17 OpenFake generators
(190–500 each; nano-banana-pro dropped, only 60 images), 1,500 DOCCI. Mean per-generator AUC — Synthbuster: ResNet
0.835, B/16 0.832, L/14 0.835; OpenFake: ResNet 0.601, B/16 0.505, L/14 0.588. Real photos correctly kept — RAISE:
0.745 / 0.530 / 0.428, DOCCI: 0.694 / 0.193 / 0.276. Consequence: the GenImage-trained models are not yet a usable
detector for 2025–26 images; the CLIP probes call most unfamiliar real photos "fake". Training data diversity (newer
generators + varied real photos) is the lever, not the backbone — to be decided before M5/M6.

## D27 — Build the app first, improve the model afterwards
Owner's call after M4 phase B showed no model generalises to 2025–26 generators. M5–M6 continue with the current
models (the pipeline, export and app don't depend on which weights go in); a new milestone M9 retrains on more
varied data and swaps the weights in. The app must state honestly that it is unreliable on the newest generators.
Which model ships in M6 (ResNet: fewer false alarms on real photos; CLIP L/14: better within known generators but
flags most unfamiliar real photos) is decided in M6.

## D28 — Heatmaps: one forward pass in the app, occlusion only as the reference (`ml/explain/`)
The app runs in the browser (D2), so its heatmap must come out of the same single forward pass as the probability.
Both candidates end in "spatial features → one linear layer", so the map is that layer applied to every cell:
- **ResNet-50: CAM** — the model's own `fc` on each of the 7×7 `layer4` cells. ResNet averages the cells before `fc`,
  so the mean of the map *is* the logit: an exact decomposition (for this architecture it equals Grad-CAM).
- **CLIP + probe: patch-token map** — each patch token through CLIP's final norm and projection, then the folded probe
  (`probe.as_linear`) → 14×14 (B/16) or 16×16 (L/14). An approximation: the probe was trained on the CLS token.
- **Occlusion** (model-agnostic): hide a 32 px patch (stride 16, 169 copies per image), map = drop in the *logit*
  (probabilities saturate near 0/1 and hide changes). Kaggle only — minutes per image for L/14 in a browser.
Rejected: attention rollout (doesn't use the probe, so it shows "looked at", not "looks fake"); Grad-CAM for ResNet
(identical to CAM here); occlusion in the app (too slow).
For M6: the ONNX export has to output the cell map next to p(fake).

## D29 — Heatmap sanity protocol: splice test, occlusion agreement, model randomization (`ml/explain/run.py`)
A heatmap can look convincing and mean nothing, so it is tested on cases where the answer is known. GenImage test
split, seed 0, the same images for every model:
- **Splice test:** 200 real photos, each with a 96×96 region copied from a random test fake, then the canonical
  preprocessing (D8) again — the whole image gets the same extra JPEG pass, so the pasted region carries no
  compression seam. Metrics: *pointing game* (hottest pixel inside the region; random guess = 18 %, the region's
  share of the 224 crop) and *contrast* ((mean inside − mean outside) / std, unit-free so logit and occlusion maps
  compare). Also p(fake) before vs. after splicing.
- **Agreement:** mean Spearman rank correlation between each one-pass map and the occlusion map (spliced + 100 plain
  test images). Says how much the CLIP patch-token approximation can be trusted.
- **Model randomization** (Adebayo et al. 2018, "Sanity Checks for Saliency Maps"): same head, randomly initialized
  backbone. If the map barely changes (ρ near 1), it shows image structure (edges, texture), not what was learned.
Maps are compared at 224×224 after bilinear upsampling, since the grids differ (7, 13, 14, 16).
Rejected: real inpainting/local-editing datasets (another data-sourcing round for a sanity check; the splice test
needs nothing new). Known limit: a pasted square is easier than a real local edit, and the models were trained on whole
images, so a 96 px region may not be enough to tip p(fake) — reported, not tuned.

**Outcome D28–D29 (notebook 06, ~20 min on one T4; `results/explain/`, `results/plots/explain/`).**

| | ResNet-50 CAM | CLIP B/16 patch map | CLIP L/14 patch map |
|---|---|---|---|
| splice pointing game (random 0.18) | **0.79** | 0.39 | 0.17 |
| same, randomly initialized backbone | 0.50 | 0.22 | 0.26 |
| contrast inside vs. outside | **+1.02** | +0.32 | −0.46 |
| agreement with occlusion (ρ, plain images) | 0.24 | −0.05 | 0.03 |
| randomization (ρ trained vs. random, plain) | 0.38 | 0.01 | 0.00 |
| \|mean(map) − logit\| | 0.001 (fp16 rounding) | 3.8 | 4.0 |
| p(fake) real → spliced | 0.10 → 0.20 | 0.20 → 0.53 | 0.15 → 0.39 |

- **ResNet CAM is usable.** Exact, and it finds the pasted fake region 4× as often as chance. Partial Adebayo fail:
  a random backbone still points at the box half the time (ρ 0.38) — part of the signal is "this square looks different
  from its surroundings", not learned fake traces. Trained still clearly beats random (0.79 vs. 0.50).
- **The CLIP patch map is not an explanation.** Its mean is ~4 logits away from the real score, it doesn't agree with
  occlusion, and L/14 points at the box less often than chance. The probe reads the CLS token; patch tokens don't carry
  the same meaning.
- **Occlusion is not a valid reference for CLIP.** Hiding almost any patch with grey makes CLIP *more* sure of "fake"
  (maps nearly all blue): the grey square itself looks unnatural to it. For ResNet occlusion behaves (0.53).
- **CLIP notices splices, ResNet locates them.** Splicing raises CLIP's p(fake) far more (B/16 0.20 → 0.53) than
  ResNet's (0.10 → 0.20), yet only ResNet can say where. ResNet's map can show red regions while the verdict stays
  "real" — M6's UI must present the map as "where the model looks", not as proof.
- Input to the M6 model choice (D27): only ResNet currently has a heatmap that passes the checks. If CLIP ships, it
  needs a different map method first.

## D30 — The app ships ResNet-50 (controlled), not CLIP
Answers the open question from D27. ResNet's heatmap is the only one that passed the M5 checks (D29: splice pointing
game 0.79 vs. CLIP L/14 0.17), and it raises fewer false alarms on real photos unlike its training photos
(RAISE 0.745 / DOCCI 0.694 kept as real, vs. L/14 0.428 / 0.276). On 2025–26 generators every model is near chance
(~0.60 AUC), so CLIP's edge inside known generators doesn't buy anything that matters to a visitor.
The page shows no hard-coded metric: `python -m ml.export.evidence` collects every number from `results/` into
`web/src/evidence.json`, and a test fails if that file is out of date. When M9 swaps the model, the page follows.
Rejected: CLIP L/14 (flags most unfamiliar real photos, and has no valid heatmap).

## D31 — Export: one ONNX graph with logit + CAM, int8 if it keeps the metrics (`ml/export/onnx.py`)
A wrapper (`CamHead`) applies `fc` to every `layer4` cell as a 1×1 convolution and averages the cells, so one forward
pass returns `logit` and the 7×7 `cam` (D28), with mean(cam) == logit by construction. Exported as fp32 ONNX (opset 17,
classic exporter), then int8 static quantization (QDQ, per-channel weights, activation ranges from 256 *train* images,
never test). Pass criteria were fixed before the first run:
- fp32 ONNX vs. PyTorch: max |Δlogit| and max |Δcam| < 1e-3 (pure numerics).
- quantized vs. PyTorch on the full GenImage test split (7,000 images) through the shared harness: ROC-AUC and accuracy
  may each drop by at most 0.005.
Ship int8 if it passes, else fp32. Not fp16: ONNX Runtime's CPU/WASM backend lacks fp16 kernels for many ops, so an
fp16 model could fail or run slower in the browser (changed from the first plan, which named fp16 as the fallback).
Runs in a CPU-only Kaggle notebook (07): no torch locally (D6), and no GPU needed.

**Amendment after run 1 (2026-12-16, owner-approved, changed after seeing results).** Run 1 shipped nothing:
- fp32 matched PyTorch exactly on every metric (AUC 0.9802, accuracy 0.9291, max |Δlogit| 5.7e-5) but failed the cam
  limit with max |Δcam| = 0.0012. The criterion was wrong, not the model: cam cells are per-cell logits with a much
  wider range than the averaged logit, so ordinary float32 rounding exceeds a fixed 1e-3. New cam criterion: max |Δcam|
  per image ≤ 1e-3 × that image's max |cam|. This matches how the app draws the map (each map is scaled by its own
  max |cam| and rendered in 8-bit colour, so a 1e-3 relative error moves a pixel by less than one colour level). The logit limit is unchanged.
- int8 (MinMax calibration, everything quantized) genuinely failed: AUC 0.7964 (−0.184), accuracy 0.7244 (−0.205),
  most fakes called real. One more attempt, same 0.005 bar: percentile calibration (99.999th, so rare extreme
  activations don't stretch the int8 range), 512 calibration images (train only), and the first conv (sees the
  pixel-level traces the detector relies on) and the CAM head (last conv + ReduceMean) kept in fp32. If it fails
  again, ship fp32 (89.6 MB, under GitHub's 100 MB file limit). No further quantization rounds.

## D32 — Browser preprocessing copies D8; the gap is measured, not assumed (`web/src/preprocess.ts`)
Same steps as training: short side → 256 (Python's rounding, halves to even), centre crop 256, JPEG q95 round-trip,
centre crop 224, ImageNet normalization. The canvas resampler and the browser's JPEG encoder are not PIL's, so
scores can differ slightly. The export notebook writes 20 raw test images (10 real, 10 fake, seed 0) with the
p(fake) Python gets for them through the same ONNX model; `web/parity.html` (dev only) scores them in the browser and
reports mean/max |Δp| and verdict flips. Pass bar, fixed before the first browser run: mean |Δp| ≤ 0.03, and no
verdict flip on an image whose Python p(fake) is further than 0.05 from 0.5. If it fails, fix the preprocessing
before deploying; never loosen the bar after seeing the numbers. The heatmap is drawn over the 224 px crop the model saw, not over the whole
image, so it never claims to cover parts the model didn't look at.
Fixtures are GenImage test images: gitignored and served only by the dev server, never deployed.

**Change after the first browser run (2026-12-16): the resize is PIL's, reimplemented (`web/src/resize.ts`).** The
first run failed the bar: mean |Δp| 0.135, max 0.52, one verdict flip (Chrome 159). A stage-by-stage test found the
cause: the browser decoding PIL's own JPEG gave the same logits (|Δ| < 0.005); the browser's JPEG q95 encode +
decode of PIL's resized pixels matched on 18 of 20 images (two moved by 0.09 and 1.19 logits); the canvas resize
moved downscaled real photos by about +2.5 logits towards "fake". The detector reacts to resampling traces, so "close
enough" scaling is not close enough. Fix: PIL's bicubic resample (Resample.c: a = −0.5 kernel, support scaled by the
downscale factor, 22-bit fixed-point weights, horizontal then vertical pass, each rounded to 8 bits) ported to
TypeScript, computing only the 256 × 256 crop; unit-tested byte-for-byte against Pillow output. Images are decoded
without colour-profile conversion, as PIL does. Still the browser's: JPEG encoder/decoder (Chrome uses
libjpeg-turbo, like Pillow; other browsers may not) and EXIF orientation (applied in the browser, not in training,
so a phone photo isn't analysed sideways). The bar was not changed.

## D33 — Hosting: GitHub Pages via Actions, model committed, no third-party requests
`.github/workflows/pages.yml` tests and builds `web/` on every push to main that touches it and deploys `web/dist`.
The shipped model is committed to `web/public/models/detector.onnx` (planned: int8 ≈ 25 MB; shipped: fp32, 94 MB /
89.6 MiB, see outcome below; under GitHub's 100 MB file limit, above its 50 MB warning). ONNX Runtime's WASM file is bundled by Vite, not loaded from a CDN, so the page talks to no one but GitHub
Pages. Single-threaded WASM: Pages can't send the COOP/COEP headers that WASM threads need, and one image takes about
half a second anyway (measured: 0.54–0.6 s in Chrome 159 on an Intel MacBook, preprocessing included). Dependencies are pinned to exact versions at least two weeks old.
Rejected: a release asset fetched in CI (more moving parts for one file), WebGPU (unnecessary for one image).
Design: built with the impeccable skill (project scope, telemetry off). Product facts in `PRODUCT.md`; chosen look
"journal figure" (panels a/b/c + caption) recorded in `.impeccable/surfaces/web-index-html.md`.

### Outcome D30–D33 (2026-12-16)
- **Export (D31)**, 7,000 GenImage test images, Kaggle CPU, three runs. Run 1: nothing shipped (fp32 failed only the
  absolute cam tolerance, int8 broken: AUC 0.796). Criterion amended with the owner (see D31). Run 2: OOM-killed in
  percentile calibration. Run 3: **fp32 shipped**: AUC 0.9802 and accuracy 0.9291, identical to PyTorch; max |Δlogit|
  5.7e-5, max cam error 4.2e-5 of each image's max |cam|. int8 (percentile, 512 calibration images, stem + head in
  fp32): AUC 0.9738 (−0.006), accuracy 0.895 (−0.034), fails the 0.005 bar. As decided beforehand, no further rounds.
  `results/export/export_resnet50.json`.
- **Browser parity (D32)**, 20 fixtures, Chrome 159 (headless, Intel Mac): first run failed (mean |Δp| 0.135, one
  flip), cause the canvas resize; after porting PIL's bicubic resize: mean |Δp| < 0.0001, max |Δp| < 0.0001,
  0 verdict flips, 0.54 s per image. Not measured in Firefox or Safari (their JPEG encoders may differ).
- **Deploy (D33)**: https://jorisnls.github.io/ai-picture-detector/. The live page requests only its own files (page, JS,
  CSS, ONNX Runtime WASM, model). First visit: model ready after ~17 s on a cold load (94 MB download), then ~0.6 s per
  image. Console clean.

## D34 — M9 training data: GenImage + a slice of OpenFake `core/train` (`ml/data/openfake_train.py`)
M9 comes before M7/M8 (owner's call): a new model would invalidate the robustness numbers and README charts.
OpenFake's train split has ~70 newer generators and two kinds of real photo (LAION web images, Pexels stock photos), and by
design shares no generator, image or real-photo source with its test split, which is our headline unseen test (D24).
- 12 of 608 shards, evenly spaced, revision pinned to `v2.0`: ~48k rows. The shards are well mixed (checked on their
  metadata before the run), so more shards would mostly add more of the same generators.
- At most 1,000 fakes per generator, so SD 3.5 / SD 2.1 / Flux.1 don't dominate. As many reals as fakes, half LAION and
  half Pexels. 90/10 train/val.
- Skipped: video frames (the app takes photos), watermarked images (the watermark would be a shortcut) and
  `tiny-random-sana` (a randomly initialized toy model that outputs noise).
- Leakage: a test-set generator in the training rows stops the run; images whose SHA-256 is in GenImage or the unseen
  set are never taken; both are checked again on the written files.
- **Consequence for Synthbuster:** OpenFake train contains DALL·E 3, SDXL and SD 1.x/2.1, so Synthbuster no longer tests
  unseen generators. It now tests mostly known generators from another source.
Licence: CC-BY-NC 4.0. Non-commercial project, no images redistributed, dataset credited on the page.
Rejected: the newer `supplement_*` configs (partly the same generators as our test set).

## D35 — Same ResNet-50, plus random degradation in training (`ml/data/augment.py`)
The architecture stays: it is the only one with a heatmap that passed D29, and the export and browser code fit it. The
lever is data (D26 outcome). Training settings are D15's, unchanged.
New risk: LAION photos were JPEG-compressed on the web, many fakes are clean PNGs, and D8's final q95 pass does not erase
that. "Old JPEG traces = real" would be the M3 shortcut again. So training images are randomly shrunk and enlarged
(p 0.5, factor 0.5–1) and randomly re-saved as JPEG (p 0.5, quality 50–95), blind to the label. Evaluation and browser
preprocessing don't change. Whether it helps is measured, not assumed (D36), and results are also reported per
original file format. Rejected: a new architecture or a hyperparameter search in the same round (then we couldn't say
what caused the change).

## D36 — How the M9 model is chosen, and when it may ship (fixed before training)
The unseen set must stay a final exam, so every choice is made on other data:
1. **Dev generators** `gpt-image-1`, `midjourney-6`, `imagen-4.0`, `hidream-i1-full`, `flux.2-*` are left out of a first pair of
   trainings (with and without degradation) and scored against the OpenFake validation reals. Higher mean AUC wins;
   a difference under 0.01 goes to the degraded variant.
2. The winner is retrained on everything, dev generators included.
3. **Threshold:** the owner's preference is that a false alarm on a real photo is the worse mistake. The verdict line is
   the smallest whole percent ≥ 50 at which at most 5 % of validation reals are flagged in each of ImageNet, LAION and
   Pexels. The percentage shown is not altered; scores between 50 % and the line are called "Unclear".
4. The final model is scored once on the GenImage test and the unseen set, at the threshold (and at 0.5, to compare with M4).

**Ship rule** (`python -m ml.eval.ship`), all must hold, else the current model stays live. One round only (owner's call).

| check | M4 model (at 0.5) | needed |
|---|---|---|
| mean AUC, 2025–26 generators (OpenFake test) | 0.601 | ≥ 0.70 |
| DOCCI real photos kept | 0.694 | ≥ 0.85 |
| RAISE real photos kept | 0.745 | ≥ 0.80 |
| GenImage test AUC | 0.980 | ≥ 0.95 |
| heatmap pointing game | 0.785 | ≥ 0.60 and above its random backbone |
| export and browser parity | pass | D31 and D32 limits, unchanged |

Known limit: we had seen the unseen set's M4 results, and they motivated M9. No M9 choice uses that set.

**Outcome D34–D36 (notebook 09, 67 min on one T4; `results/v2/`): the ship rule fails, the M4 model stays live.**

| check | M4 model (at 0.5) | new model (at 0.82) | needed | |
|---|---|---|---|---|
| mean AUC, 2025–26 generators | 0.601 | **0.818** | 0.70 | pass |
| DOCCI real photos kept | 0.694 | **0.893** | 0.85 | pass |
| RAISE real photos kept | 0.745 | **0.967** | 0.80 | pass |
| GenImage test AUC | 0.980 | 0.980 | 0.95 | pass |
| heatmap pointing game | 0.785 | **0.580** | 0.60 | **fail** |
| heatmap above its random backbone | 0.495 | 0.490 | below the model's | pass |

- **Choices made on the way:** the variant *without* degradation won on the dev generators (0.896 vs. 0.884, just outside
  the 0.01 tie rule), so D35's degradation is not in the final model. Threshold from validation reals: 82 %.
- **Detection improved a lot.** Share of 2025–26 fakes caught (mean per generator): M4 model 48 %, new model 57 % at 0.82 and
  71 % at 0.5. At 0.5 it keeps 78 % of DOCCI and 92 % of RAISE. Still weak: recraft-v3 (AUC 0.53), flux.2-klein (0.63),
  and dalle2 got worse (0.71 → 0.60).
- **The heatmap got worse.** 0.58 on 200 images has a 95 % margin of about ±0.07, so the miss against 0.60 alone could be
  chance. The drop from 0.785 is not. Its inside/outside contrast (0.71) is also below that of a random backbone (0.88);
  the M4 model's was above (1.02 vs. 0.87). Cause not tested.
- **File format:** at 0.82 the new model catches 46 % of JPEG fakes and 64 % of PNG fakes in the unseen set (81 % vs. 84 % on
  validation). Generators differ between formats, so this doesn't prove a compression shortcut, but doesn't rule it out.
- The limit was not changed after seeing the result.

## D37 — Ship the new model without the heatmap (owner's call, after seeing the results)
This overrides D36's ship rule, and does so openly: the rule said "keep the current model" because one check failed, the
heatmap. The owner chose to remove the heatmap and ship the detector.
- **Why it is defensible:** the failed check guards the map, not the verdict, and the map no longer reaches a visitor. Every
  check on the verdict passed. Of unfamiliar real photos the M4 model flags 25–31 %, the new one 3–11 %, and false alarms are
  the mistake the owner wants least.
- **What it costs:** the page no longer shows *where* an image looks fake. It says why, with the measured numbers.
- **Unchanged:** the 0.60 limit, the recorded failure, and the D31/D32 limits, which the model still has to pass. For D32 the
  "no verdict flip" check now covers both lines, 50 % and the threshold.
- The ONNX file still contains the map output (same export code as M6); the page doesn't read it.
Rejected: old model for the map plus new model for the verdict (a map that explains a different model's answer, and twice the
download); showing the weak map with a warning.

**Outcome D37.** Export (notebook 10, D31 limits): fp32 passes, AUC and accuracy identical to PyTorch on 7,000 test images,
max |Δlogit| 6.8e-5; int8 fails again (AUC −0.0075, accuracy −0.023), so the 94 MB file ships. Browser parity (D32), 20
fixtures, headless Chrome 159: max |Δp| < 0.0001, 0 verdict flips. `results/v2/export/export_resnet50.json`.

## D38 — M7 everyday damage: applied to the originals, simulated, measured only (`ml/data/perturb.py`, `ml/data/originals.py`)
Fixed before the run. The question: does the live model's verdict survive what normally happens to a picture online?
- **Damage hits the original file,** then the app's preprocessing runs, because that is the order in real life. Our prepared
  256 px files are the wrong starting point.
- **Sample (seed 0):** 100 fakes and 100 reals per GenImage test subset; 40 fakes per Synthbuster generator + 300 RAISE; up
  to 40 fakes per OpenFake test generator + up to 500 DOCCI. OpenFake originals were not kept, so they are fetched again
  from every 4th shard and must match the manifest's SHA-256.
- **Changed before any result (2026-12-30): fewer RAISE photos.** The Kaggle mirror we built the unseen set from is no longer
  public. RAISE's own site hands the photos out after a form (name, email, terms), so we don't pull them from there by
  script. Another Kaggle mirror (`mrutyunjaybiswal/raisetiff-uncompressed-images-dataset-x300`) shares part of our photos; only
  those that match the manifest's SHA-256 are used. The attack set stays at 500 reals, filled up from ImageNet and DOCCI.
- **Conditions:** JPEG 95/85/75/50/30; shrunk to 75/50/25 %; simulated screenshot (fitted into 1440 × 900, bilinear, PNG);
  simulated upload (long side ≤ 1080 px, JPEG 75); screenshot, then upload.
- **Check:** untouched originals must reproduce the predictions of notebook 09 (max |Δp| ≤ 0.01), else the run stops.
  The first attempt stopped here (max 0.022, mean 0.001): it compared full-precision scores, which the app uses, with
  notebook 09's half-precision ones. The limit stayed. The check now compares at the same precision, and also requires
  every untouched original to give exactly the stored prepared pixels. Damage and attacks are scored in full precision.
- Reported per image source at the 82 % line. No retraining and no new threshold: these are test images.
Rejected: recording real screenshots and uploads (not repeatable, platforms change their settings).

## D39 — M7 attacks: small invisible changes, in both directions (`ml/models/attack.py`)
Fixed before the run. The model file is public (it runs in the visitor's browser), so the honest assumption is an attacker who
knows everything. Two goals: a fake that passes, and a real photo that gets accused (the mistake the owner wants least).
- **Setting:** 500 fakes + 500 reals from D38's sample, as 256 × 256 PNGs, which the app doesn't resize. Largest change per
  pixel 1, 2, 4 or 8 of 255 levels. Results are rounded to real pixels and scored through the real preprocessing.
- **Attacks:** random ± noise (control), FGSM (1 step), PGD (20 steps) ignoring the JPEG step, PGD that runs the real JPEG
  step and passes the gradient straight through it, and that same PGD computed on the old M3 model.
- **Success** counts only images that were right before: fakes pushed below 82 % (also: below 50 %), reals pushed to 82 % or more.
- **Does it last:** PGD images at 4/255 are saved again as JPEG 75, or shrunk to 50 %, next to unattacked images treated the same.
- **Limits:** changes are made at 256 px, not hidden in a full-size photo. The M3 model shares the architecture and part of the
  training data with the live one, so "without our model" is a pessimistic estimate.
Rejected: adversarial training as a defence (a new model, new export, new ship rule: a milestone of its own).

**Outcome D38 (notebook 11, one T4; `results/v2/robustness/`).** 2,974 originals. Reference check passed: every untouched original
gives exactly the stored pixels, max |Δp| 0.0002 at equal precision. At the 82 % line (caught = AI images, kept = real photos):

| condition | GenImage caught / kept | Synthbuster caught | OpenFake 2025–26 caught / kept |
|---|---|---|---|
| untouched | 0.860 / 0.977 | 0.589 | 0.572 / 0.896 |
| JPEG 85 | 0.629 / 0.977 | 0.586 | 0.563 / 0.898 |
| JPEG 75 | 0.460 / 0.986 | 0.525 | 0.537 / 0.892 |
| JPEG 30 | 0.171 / 0.999 | 0.328 | 0.326 / 0.946 |
| shrunk to 50 % | 0.867 / 0.954 | 0.597 | 0.557 / 0.882 |
| shrunk to 25 % | 0.873 / **0.364** | 0.644 | 0.538 / 0.902 |
| screenshot | 0.863 / 0.977 | 0.586 | 0.569 / 0.888 |
| upload | 0.460 / 0.986 | 0.519 | 0.538 / 0.898 |

- **Compression hides fakes, it doesn't create false alarms.** Every step down in JPEG quality pushes scores towards "real".
- **GenImage suffers most.** Probable reason, not tested: its files are small, so the damage survives the shrink to 256 px, which
  averages it away in larger files.
- **Tiny real photos look fake.** Of GenImage's (ImageNet) photos at quarter size, 64 % are called AI-generated. DOCCI photos
  are not affected. Probable reason, not tested: below 256 px the app has to *enlarge* the picture, and several GenImage
  generators make images that small, so "was enlarged" may have been learned as "fake".
- Simulated screenshots change nothing measurable.
- Only 34 RAISE photos could be matched, so Synthbuster's "kept" column is too noisy to report here (it is in the JSON).

**Outcome D39.** 358 fakes and 468 reals were right before the attack. Share flipped (fakes passing / reals accused):

| attack | 1/255 | 2/255 | 4/255 | 8/255 |
|---|---|---|---|---|
| random noise | 0.09 / 0.00 | 0.26 / 0.00 | 0.47 / 0.01 | 0.66 / 0.03 |
| FGSM, 1 step | 0.84 / 0.65 | 0.93 / 0.73 | 0.97 / 0.69 | 0.99 / 0.47 |
| PGD, ignoring the JPEG step | 0.75 / 0.61 | 0.95 / 0.89 | 1.00 / 0.99 | 1.00 / 1.00 |
| PGD, JPEG-aware | **1.00 / 0.99** | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| PGD on the old M3 model | 0.68 / 0.43 | 0.83 / 0.63 | 0.91 / 0.79 | 0.97 / 0.90 |

- **The detector has no defence against someone who tries.** The smallest change an 8-bit image can hold is enough. The JPEG
  step slows an attacker who overlooks it, and does nothing against one who doesn't.
- **Keeping the model secret would help only partly:** changes made on our older model carry over.
- **After re-saving (4/255):** JPEG 75 undoes most false accusations (1.00 → 0.07; same step without attack: 0.00), but fakes keep
  passing (0.99; without attack already 0.78). Shrinking to 50 % leaves 0.61 of fakes passing (without attack 0.12) and 0.75 of
  reals accused (without attack 0.33, the tiny-picture effect above).
- **In the real app:** 10 attacked PNGs, drawn at random, in headless Chrome 159: same scores as Python, 0 verdict differences, all 10
  end up wrong (8 flipped by the attack; 2 fakes were already missed before it).
- The committed example figure leaves out one of the script's four rows, because it showed a recognisable person.

## D40 — Demo images for the README GIF (picked before scoring)
Our test images may not be republished, so the GIF uses two from Wikimedia Commons, both CC0:
- **Real:** "Castlepoint Lighthouse.jpg" by Karora, 2012, Nikon D700, before image generators existed.
- **AI:** "Room with an urealistic view on a forest landscape by AI; 'The Television's in Another Room'.jpg" by Dennis Sylvester Hurd,
  2023, made with Midjourney.

**Rule:** chosen by licence and looks only, before the detector saw either one. Each is scored once and stays, whatever the
verdict. If it is wrong, the GIF shows that and the README says so. Two images are a demo, not evidence.
Only the GIF is committed; the web page still ships no sample images.
Rejected: trying several images and showing the ones that work (that is what a demo usually does, and it misleads).

**Outcome D40.** Lighthouse: 95 %, "Leans AI-generated", **wrong**. Room: 99 %, right. Both stay, and the README says so under the GIF.
The photo was edited in GIMP (its metadata says so) and has a dramatic sky; whether that caused the false alarm was not tested.

## D41 — Licence: MIT for the code, non-commercial for the model
- **Code:** MIT (owner's call), so others can reuse it with credit.
- **Model file** (`web/public/models/detector.onnx`): offered for non-commercial use only. It was trained on OpenFake (CC BY-NC 4.0),
  GenImage (CC BY-NC-SA 4.0 plus its own terms) and ImageNet photos (non-commercial research and education). Whether such terms carry over
  to a trained model is legally unsettled; we take the careful reading and say so.
- **Not ours:** `.claude/skills/impeccable` is a third-party design skill and keeps its own licence.
