# Plan

Goal: a detector that is honest about what it can do — measured per generator, on unseen generators, under compression and attack.

## M0 — Setup
- [x] Repo skeleton, CLAUDE.md, PLAN.md, decisions log
- [x] GitHub repo: github.com/jorisnls/ai-picture-detector
- [x] Kaggle account + API token in ~/.kaggle/access_token (verified: `kaggle datasets list` works from the venv)
- [x] Python package skeleton (`ml/`), pytest, ruff

## M1 — Data
- [x] Pick datasets on Kaggle (GenImage subset as main; CIFAKE only as negative example)
- [x] Manifest format: one CSV per split (path, label, generator, source)
- [x] Uniform preprocessing: same format/JPEG quality/resize for real and fake
- [x] Tests: no leakage between splits, label balance per generator
- [x] Kaggle run → 34,998 images, 7 generators, balanced, 0 cross-split duplicates (`results/data_summary.json`; data = output of notebook `jorisnls/aipd-01-prepare-data`)

## M2 — Eval harness (before any model)
- [x] One entrypoint → metrics JSON: accuracy, ROC-AUC, per-generator accuracy, calibration (ECE) (`ml/eval/metrics.py`, `python -m ml.eval.evaluate`)
- [x] Leave-one-generator-out protocol (`ml/eval/protocol.py`)
- [x] Plot script for results (README-ready) (`python -m ml.eval.plots`)

## M3 — Baseline
- [x] ResNet-50 fine-tune on Kaggle → controlled: acc 0.929, AUC 0.980, ECE 0.012 (`results/resnet50/`; notebook `jorisnls/aipd-02-resnet-baseline`)
- [x] Shortcut experiment: naive preprocessing vs. bias-controlled — show the difference → naive model catches 96% of fakes on its own test set but only 54% once fakes are JPEG too (`results/plots/resnet50/shortcut.png`)
- [x] Leave-one-generator-out for ResNet (comparison point for M4) → seen 0.929 vs. unseen 0.796 accuracy; VQDM 0.58, ADM 0.67 (`results/logo_resnet50/`)

## M4 — Main model
- [x] CLIP ViT image embeddings (extracted once on Kaggle) + linear probe → B/16 and L/14 (D19). Unseen generators: L/14 0.852 vs. ResNet 0.796 accuracy (AUC 0.934 vs. 0.889); seen: L/14 0.902 vs. ResNet 0.929. VQDM 0.58 → 0.86 (`results/clip/`, `results/logo_clip_*`, `results/plots/clip/logo_compare.png`; notebook `jorisnls/aipd-03-clip-probe`)
- [x] Cross-generator matrix (train on A, test on B) → two families that barely transfer to each other: ADM/BigGAN/GLIDE/VQDM vs. Midjourney/SD/Wukong (`results/cross_clip_*`, `results/plots/clip/cross_clip_vit-l14.png`)
- [x] Unseen-generator test set (newer generators: Flux, SDXL, Midjourney v6+, GPT-image, …) — Synthbuster + RAISE, OpenFake + DOCCI, 18,255 images (D24–D26). Mean AUC 2022–23 generators: ~0.83 all models; 2025–26 generators: ResNet 0.60, CLIP L/14 0.59, B/16 0.51. CLIP flags 72–81 % of unfamiliar real photos as fake → no model generalises yet (see learnings)

## M5 — Explainability
- [x] Heatmaps: one-pass maps for the app (ResNet CAM, exact; CLIP patch-token map) + occlusion as model-agnostic reference (D28; `ml/explain/`, notebook `jorisnls/aipd-06-explain`)
- [x] Sanity checks (D29): splice test, occlusion agreement, model randomization → ResNet CAM finds pasted fake regions 79 % (chance 18 %, random backbone 50 %); CLIP patch maps fail (L/14 17 %) → only ResNet has an honest heatmap today (`results/explain/`, `results/plots/explain/`)

## M6 — Browser app
> Reminder: before UI work, install the **impeccable** design skill (pbakaus/impeccable, official repo only), project scope only.
- [x] Export to ONNX (+ quantize), verify parity with PyTorch outputs; export outputs the heatmap cells next to p(fake) (D28) → fp32 ships (94 MB): identical to PyTorch on 7,000 test images (AUC 0.9802, acc 0.929, max |Δlogit| 6e-5); int8 (23 MB) failed D31 twice (best: AUC −0.006, acc −0.034) (D31; `ml/export/onnx.py`, notebook `jorisnls/aipd-07-export`, `results/export/`)
- [x] Vite + TS app: drag & drop, probability, heatmap overlay, honest disclaimer → journal-figure page (panels a/b/c + caption, limits with source files); browser parity on 20 fixtures: mean |Δp| < 0.0001, 0 verdict flips, ~0.55 s/image (Chrome 159), after porting PIL's bicubic resize (D32; `web/`, `DESIGN.md`)
- [x] Deploy to GitHub Pages → https://jorisnls.github.io/ai-picture-detector/ (no third-party requests; first visit downloads the 94 MB model once, ~17 s on a cold load; D33)

## M9 — Better model (D27, D34–D36) — before M7 and M8
- [x] Training data: OpenFake `core/train` slice (newer generators, LAION + Pexels photos) → 35,932 images, 65 generators, half real, 0 generators or images shared with the test sets (`results/v2/openfake_train_summary.json`; notebook `jorisnls/aipd-08-prepare-openfake`)
- [x] Retrain with choices made on dev generators only, score once on the unseen set, apply the ship rule (notebook `jorisnls/aipd-09-train-v2`) → AUC on 2025–26 generators 0.60 → 0.82 and fewer false alarms, but the heatmap check failed (0.58, needed 0.60)
- [x] Owner's call after the result: ship the new model without the heatmap (D37)
- [x] Export, browser parity, three verdicts, new page text, deploy (notebook `jorisnls/aipd-10-export-v2`) → fp32 ships (94 MB), identical to PyTorch on 7,000 test images; browser matches Python on 20 fixtures, 0 verdict flips

## M7 — Robustness & attacks (security part)
- [x] Accuracy vs. JPEG quality, resize, screenshot/re-encode → a simulated upload cuts fakes caught from 86 % to 46 % on GenImage and from 57 % to 54 % on 2025–26 generators; screenshots change nothing; real photos shrunk to a quarter are called AI 64 % of the time on GenImage (D38; `results/v2/robustness/`, notebook `jorisnls/aipd-11-robustness`)
- [x] Adversarial evasion (FGSM/PGD) — how cheap is it to fool the detector? → very: moving each pixel by 1 of 255 levels gets 100 % of caught fakes past it and 99 % of real photos accused; random noise that size: 9 % and 0 %; confirmed in the browser app (D39)

## M8 — Polish
- [x] README: results charts, demo GIF, limitations → the GIF shows a false alarm on a real photo, kept by the rule set beforehand (D40); a test ties the README's numbers to `results/`
- [x] Model card (`MODEL_CARD.md`), MIT licence for the code, non-commercial for the model (D41)
- Skipped: blog post / write-up (owner's call)
