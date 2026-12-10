# Handoff: finish M6 (browser app)

Written 2026-12-10 at the end of a session. The owner stopped the work after the Kaggle export run on purpose.
Start here, work the steps in order, then delete this file in the final M6 commit.

Read first: `CLAUDE.md` (rules), `PLAN.md` (M6), `docs/decisions.md` D30–D33 (drafted this session),
`PRODUCT.md`, `.impeccable/surfaces/web-index-html.md` (the design direction contract).
Owner preferences: decide technical things yourself and ask only simple preference questions; record every
decision in `docs/decisions.md`; write plain English in `docs/learnings.md`; commit after each working step.

## State at handoff

| Step (approved plan) | State |
|---|---|
| 0. impeccable design skill, project scope | done (`.claude/skills/impeccable/`, copied from the official repo at bd7958f; no hooks, no subagents; telemetry off in `~/.impeccable/config.json`) |
| 1. Export code `ml/export/onnx.py` + tests | done, pushed |
| 2. Kaggle notebook `notebooks/07_export` (`jorisnls/aipd-07-export`, CPU) | version 1 ran and **failed the D31 criteria, nothing shipped**. Needs an owner decision and a re-run: see "Kaggle run" / A0 |
| 3. Web app `web/` | built, unit-tested, build passes. Never run with a real model yet |
| 4. Deploy workflow `.github/workflows/pages.yml` | written and committed locally. GitHub Pages is **not enabled** on the repo |
| 5. Close-out (PLAN, decisions outcome, learnings) | D30–D33 drafted. Outcome numbers, PLAN tick and learnings still missing |

Git: local `main` is **ahead of origin** (web app, workflow, decisions, this file). Pushing a change under `web/**`
starts the deploy workflow. Push only once the model is in `web/public/models/` (step C) and Pages is enabled (step G).

Nothing is left running (dev server stopped).

## Kaggle run

**Version 1 result: ERROR, on purpose. Neither candidate passed D31, so nothing was shipped.** The run itself worked:
it exported, quantized and compared all 7,000 test images, then stopped with
`no candidate passed the D31 criteria; nothing shipped`. That means no `detector.onnx` and **no fixtures** were
written. The output is already downloaded to `checkpoints/export/` (gitignored): `results/export/export_resnet50.json`,
`results/models/resnet50_cam_{fp32,int8}.onnx`, the log, and a leftover `repo/` folder you can ignore.

| | size | AUC | accuracy | max \|Δlogit\| | max \|Δcam\| | D31 |
|---|---|---|---|---|---|---|
| PyTorch (reference) | – | 0.9802 | 0.9291 | – | – | – |
| fp32 ONNX | 89.6 MB | 0.9802 | 0.9291 | 5.7e-5 | **0.0012** | FAIL (cam limit 1e-3) |
| int8 ONNX | 22.9 MB | 0.7964 | 0.7244 | 16.8 | 135.6 | FAIL (AUC −0.184, acc −0.205) |

int8 per generator: ADM 0.67, BigGAN 0.57, VQDM 0.55 … It calls most fakes real (fake recall 0.60, real recall 0.85).

### A0. Owner decision first (it changes a pre-fixed criterion, so don't decide it yourself)
1. **fp32 failed only on a badly specified criterion.** Its numbers equal PyTorch's, but the 1e-3 limit was
   *absolute*, and the cam cells are per-cell logits with a much larger range than the overall logit, so float32
   rounding reaches 0.0012. Proposed fix: judge the cam by a *relative* tolerance (e.g. max |Δcam| ≤ 1e-4 × max |cam|),
   or accept fp32 by its logit/AUC/accuracy agreement. Present this honestly to the owner as "the criterion was
   wrong, not the model", and record it in D31 as a post-hoc change with its reason. Don't hide it.
2. **int8 is genuinely broken**, not a near miss. Choose with the owner (one simple question):
   - **(a) ship fp32**: 89.6 MB, under GitHub's 100 MB file limit, but a slow first load. Simplest.
   - **(b) one more quantization attempt** in `ml/export/onnx.py`: exclude the head (the CAM 1×1 conv + ReduceMean)
     via `nodes_to_exclude`, use `CalibrationMethod.Percentile` or `Entropy` instead of MinMax, and maybe more
     calibration images. Same D31 bar; if it fails again, ship fp32.
   My recommendation: (b) once, with (a) as the fallback. It is a single extra CPU run and saves ~67 MB per visitor.
3. Then update `passes()` (and its test) as decided, commit, push, `.venv/bin/kaggle kernels push -p notebooks/07_export`,
   and wait (v1 took ~45 min on CPU). The run must succeed to produce `detector.onnx` **and the fixtures**.
   If no quantization is needed (option a), consider skipping it to save time.
4. Add `run("rm -rf repo")` handling: on failure the repo clone ended up in the output. Cosmetic only.

Check: `.venv/bin/kaggle kernels status jorisnls/aipd-07-export`
- `COMPLETE`: continue with step A.
- `ERROR`: download the log (step A command, then read `checkpoints/export/aipd-07-export.log`), fix the cause in
  `ml/export/onnx.py` or the notebook, run local checks (`.venv/bin/pytest && .venv/bin/ruff check .`), commit, push,
  then `.venv/bin/kaggle kernels push -p notebooks/07_export` (a new version) and wait. The torch/ONNX tests only run
  on Kaggle (no torch on this Intel Mac, D6).
- If the notebook ends with `no candidate passed the D31 criteria`, nothing was shipped. That is a real finding:
  report the numbers to the owner and do not loosen the D31 criteria.

## Remaining steps

### A. Fetch the export output of the successful re-run (local, gitignored; delete the old `checkpoints/export/` first)
```sh
.venv/bin/kaggle kernels output jorisnls/aipd-07-export -p checkpoints/export
```
Expected: `checkpoints/export/results/{export/export_resnet50.json, models/{detector,resnet50_cam_fp32,resnet50_cam_int8}.onnx, fixtures/*}`
plus the log. If Kaggle nests the paths differently, find the files with `find checkpoints/export -name ...`.
Read the log's final lines first: one line per candidate (`fp32: … PASS/FAIL`, `int8: …`) and `shipped …`.

### B. Results into the repo
- `cp checkpoints/export/results/export/export_resnet50.json results/export/`
- `.venv/bin/python -m ml.export.evidence`. This regenerates `web/src/evidence.json`: the histogram in panel c now
  comes from the shipped model, and `export.size_mb` fills the method text. `tests/test_evidence.py` fails if this
  is skipped.
- `.venv/bin/pytest && .venv/bin/ruff check . && .venv/bin/ruff format --check .`

### C. Model into the app
- `mkdir -p web/public/models && cp checkpoints/export/results/models/detector.onnx web/public/models/`
- In `.gitignore`, delete the lines `# keep exported web model out until we decide on hosting` and
  `web/public/models/` (D33: the shipped model is committed). Check the size: int8 should be ~25 MB, fp32 ~94 MB.
  Over 100 MB, GitHub rejects the file; stop and ask the owner.
- Commit (export results + evidence + model), e.g. "M6: export results (int8 …), shipped model, evidence refresh".

### D. Browser parity (D32): pass bar already fixed, see D32
- `mkdir -p web/fixtures && cp checkpoints/export/results/fixtures/* web/fixtures/` (gitignored; never commit).
- `cd web && npm run dev` (port 5173, run it in the background), then open
  `http://localhost:5173/ai-picture-detector/parity.html` with Chrome automation (claude-in-chrome; load its tools
  first). The page logs `[parity] {...}` to the console and sets `window.__parity`.
- Pass bar (D32): mean |Δp| ≤ 0.03, and no verdict flip on an image whose Python p is further than 0.05 from 0.5.
  If it fails, investigate `web/src/preprocess.ts` (likely suspects: canvas downscale quality vs. PIL bicubic,
  browser JPEG chroma subsampling). Do not change the bar.
- Record the numbers (n, mean/max |Δp|, flips, ms/image, browser) as the D32 outcome.

### E. Look at the real result state
On `http://localhost:5173/ai-picture-detector/`, drop one real and one fake fixture (file input `#file`). Check that
the percentage, verdict, panel a crop, panel b map, panel c marker and caption render, with no console errors.
Check the network tab: only localhost requests, no third-party ones. Capture:
`.claude/skills/impeccable/scripts/impeccable shot http://localhost:5173/ai-picture-detector/ --viewport 1440x900,390x844 --out .impeccable/review`
(the result state needs a dropped image, so capture through Chrome automation if `shot` can't drop files).

### F. impeccable finish (the skill requires it: "unreviewed and undocumented is unfinished")
The design direction is chosen and recorded: **journal figure** (panels a/b/c + caption), the owner's pick. Its
contract is in `.impeccable/surfaces/web-index-html.md`. Do not re-run the direction round.
Remaining, per `.claude/skills/impeccable/reference/new-work.md` section 7:
1. `.claude/skills/impeccable/scripts/impeccable first-viewport http://localhost:5173/ai-picture-detector/ --thesis .figure --action "#again" --capture .impeccable/review`
2. `.claude/skills/impeccable/scripts/impeccable detect --json web/index.html web/src/style.css web/src/main.ts`, then fix the mechanical findings.
3. Finish review: the subagents were not installed (manual copy), so run
   `.claude/skills/impeccable/reference/degraded/finish-reviewer.md` inline and act on its disposition
   (ship / fix / rebuild / recapture).
4. Documenter: `.claude/skills/impeccable/reference/degraded/documenter.md` + `reference/document.md` write
   `DESIGN.md` and `.impeccable/design.json`. Commit both (`.impeccable/mocks/` and `.impeccable/review/` are gitignored).
If the impeccable launcher refuses or fails, follow the skill's "Launcher unavailable" note and continue by hand.

### G. Deploy (outward-facing: ask the owner first)
- Ask the owner to confirm enabling GitHub Pages for the public repo with source "GitHub Actions". Then:
  `gh api -X POST repos/jorisnls/ai-picture-detector/pages -f build_type=workflow`
- `git push origin main`, then watch with `gh run watch` (workflow "Deploy web app": npm ci, test, build, deploy).
- Open `https://jorisnls.github.io/ai-picture-detector/`, drop one image, and confirm the model loads from Pages and
  the console is clean. Note the first-load time and the per-image time.
- With the owner's OK: `gh repo edit --homepage https://jorisnls.github.io/ai-picture-detector/`. Add the live link to `README.md`.

### H. Close out M6 (CLAUDE.md rule)
- `PLAN.md`: tick the three M6 items with numbers (int8 AUC/accuracy drop vs. PyTorch, model size, browser parity
  mean |Δp|, ms/image, live URL), the same style as M3–M5.
- `docs/decisions.md`: an "Outcome D30–D33" block after D33 (export numbers from `results/export/export_resnet50.json`,
  the parity numbers, deploy URL). Check the drafted claims against reality: "int8 ≈ 25 MB" (D33), "about a second"
  per image (D33); fix them if wrong.
- `docs/learnings.md`: a `## M6 — …` section in the existing style (**What/How/Results/So what/Practical note**):
  what ONNX and int8 quantization are, why parity was checked twice (PyTorch vs. ONNX on Kaggle, Python vs. browser
  locally), why browser numbers differ slightly, why everything runs on-device.
- Final commit, push, and delete this `HANDOFF.md` in that commit.

## Known gotchas from this session
- Vite's dev server answers a missing file with `index.html` and status 200. ORT then fails with "protobuf parsing
  failed". `loadModel` now rejects `text/html` responses. A missing `web/public/models/detector.onnx` shows the
  page's "model couldn't be loaded" state; that is expected until step C.
- `canvas { display: block }` used to override the `hidden` attribute; there is now a global `[hidden] { display: none !important }`.
- TypeScript 7 types typed arrays strictly (`Uint8ClampedArray<ArrayBuffer>` for `ImageData`).
- npm 11 skipped protobufjs's postinstall script (not needed in the browser). Leave it blocked.
- Web deps are pinned to exact versions ≥ 2 weeks old: vite 8.3.8, typescript 7.0.2, vitest 5.1.2, onnxruntime-web 1.31.1.
- Web checks: `cd web && npx tsc --noEmit && npm test && npm run build`. Python: `.venv/bin/pytest && .venv/bin/ruff check .`.
- `results/resnet50/` holds 4 runs; the app's numbers come from `resnet50_controlled__test_controlled.json`
  (the naive-model files are the shortcut experiment).
