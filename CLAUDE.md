# AI Image Detector

Browser app: drop an image → probability it is AI-generated + heatmap of suspicious regions.
Portfolio project (ML × security). Owner does not write code; Claude implements, owner decides and reviews.
Owner must be able to explain every decision → record them in `docs/decisions.md`.

## Hard constraints
- Local machine: Intel MacBook, 8 GB RAM, no GPU. **Never train or extract features locally.**
  All GPU work runs in Kaggle notebooks (free T4/P100, ~30 h/week). Local = code, tests on tiny fixtures, web app.
- Inference is 100% client-side in the browser (ONNX Runtime Web). No backend, no image upload.
- UI and docs in English.

## Layout
- `ml/` Python package: data, preprocessing, models, eval, export. Pure functions, testable on CPU with tiny fixtures.
- `notebooks/` thin Kaggle runners: clone repo, `pip install -e .`, call `ml/` entrypoints. No logic in notebooks.
- `web/` static frontend (Vite + TypeScript). Deployed to GitHub Pages.
- `results/` small committed outputs only (metrics JSON, plots). Never datasets or checkpoints.
- `PLAN.md` milestones (source of truth for progress). `docs/decisions.md` ADR-style log. `docs/learnings.md` explanations for the owner.

## Rules
- Simplest thing that works. No speculative abstractions, configs, or layers.
- Bias control is the core of this project: real and fake images get identical preprocessing (format, JPEG quality, resize). Watch for shortcut learning and train/test leakage.
- Every experiment writes a metrics JSON to `results/` via the shared eval harness — no ad-hoc metric code.
- Owner pastes back metrics summaries, not raw logs.
- When a milestone finishes: tick it in `PLAN.md`, add decisions, add a short plain-English explanation to `docs/learnings.md`.
- Commit after each working step.
