# AI Image Detector

Drop an image and get the probability that it is AI-generated, plus an honest account of how far to trust that number.
It runs entirely in your browser; nothing is uploaded.

**[Try it live](https://jorisnls.github.io/ai-picture-detector/)** (downloads a 94 MB model once) · [Model card](MODEL_CARD.md) · [Decision log](docs/decisions.md)

![The app scoring a real lighthouse photo at 95 % and an AI-generated room at 99 %, both "Leans AI-generated"](docs/demo.gif)

**The first verdict in this demo is wrong.** The lighthouse is a real photo from 2012, and the detector calls it AI-generated.
Both images were picked before the detector had seen them, and kept whatever came out
([D40](docs/decisions.md)). False alarms like this one are measured below.

## Results at a glance

| Test | Result |
|---|---|
| Images like its training data (GenImage, 7 generators of 2022–23) | **91 %** correct, AUC 0.980 |
| Generators of 2025–26 it never saw (17, e.g. Flux.2, GPT-image-2, Midjourney 7) | **57 %** caught, AUC 0.82 |
| Real photos from collections it never saw, wrongly called AI-generated | **11 %** (DOCCI), **3 %** (RAISE) |
| AI images caught after a simulated social-media upload | GenImage 86 % → **46 %**, 2025–26 generators 57 % → **54 %** |
| AI images that pass after an invisible attack (each pixel changed by at most 1 of 255 levels) | **100 %** of those caught before |

AUC: 1.0 means every AI image scores above every real photo, 0.5 is guessing. The app says "AI-generated" only from 82 %,
because accusing a real photo is the worse mistake.

## What I found

### 1. A detector can score 96 % by learning the file format
In the raw dataset, real photos are JPEGs and AI images are PNGs. A model trained on that caught 96 % of AI images on its own test
set. Once the AI images were saved as JPEG too, it caught 54 %: it had mostly learned the format. So every image here,
real or fake, goes through the same resize and JPEG step, in training and in the browser.

![Naive and controlled preprocessing compared](results/plots/resnet50/shortcut.png)

### 2. New generators are the hard part, and varied training data helps
The first model was close to guessing on 2025–26 generators (mean AUC 0.60). Retraining the same network on more varied
data (65 newer generators, web and stock photos) raised that to 0.82 without having seen any of the test generators. It is still
uneven: 92 % of Illustrious images are caught, but only 20 % of Flux.2 Klein's.

![AI images caught per generator](results/v2/plots/unseen.png)

### 3. The heatmap failed its own test, so it is gone
The app used to show *where* an image looked fake. I tested that by pasting pieces of AI images into real photos. The retrained
model's map hit the pasted piece 58 % of the time; a network with scrambled weights managed 49 %. The mark set before training was
60 %. By the rule written down beforehand, the old model should have stayed. I overrode that openly: the better detector shipped and the
heatmap was removed ([D37](docs/decisions.md)).

### 4. It is easy to fool on purpose
With the model file, which is public, changing each pixel by 1 of 255 levels got 100 % of the caught AI images through and got 99 % of the
correctly judged real photos accused. Random noise of the same size flipped 9 % and 0 %.

![Share of correct verdicts flipped by each attack](results/v2/robustness/plots/attack.png)

## Limitations
- **It is not proof, in either direction.** Don't use it to accuse anyone.
- It misses many images from the newest generators, and more after compression ([chart](results/v2/robustness/plots/robustness.png)).
- Very small pictures are unreliable: shrunk to a quarter of their width, 64 % of GenImage's real photos were called AI-generated.
- The percentage is only a trustworthy probability for images like the training data ([model card](MODEL_CARD.md#calibration)).
- No defence against attacks. The damage in these tests is simulated, not collected from real platforms.
- The browser version was checked against Python in Chrome only, not in Firefox or Safari.

## How it works
1. **Prepare:** short side to 256 px, centre crop, JPEG quality 95, then the centre 224 × 224 px. The browser reproduces Python's resize
   exactly, because the browser's own one shifted scores and flipped a verdict.
2. **Score:** a ResNet-50, fine-tuned on 57,536 images (half real), runs locally with ONNX Runtime Web.
3. **Judge:** "Leans real" below 50 %, "Unclear" up to 82 %, "Leans AI-generated" from there.

Every number above comes from one evaluation harness that writes to [`results/`](results), and a test fails if this page and those files
disagree.

| Folder | What is in it |
|---|---|
| [`ml/`](ml) | Python package: data, models, evaluation, attacks, export |
| [`notebooks/`](notebooks) | Thin Kaggle runners that call `ml/` on free GPUs |
| [`web/`](web) | The app (Vite + TypeScript), deployed to GitHub Pages |
| [`docs/`](docs) | [Decisions](docs/decisions.md) with rejected options, and plain-English [learnings](docs/learnings.md) |

## Run it yourself

```sh
# Python tests (no GPU, no datasets)
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest && .venv/bin/ruff check .

# web app
cd web && npm ci && npm test && npm run dev
```

The experiments run on Kaggle in the order of the notebook numbers, each reading earlier ones' output. Notebook 04 no longer runs as it is,
because the public copy of the RAISE photos it used has been taken down.

## Credits and licence
- **Data:** [GenImage](https://genimage-dataset.github.io) (CC BY-NC-SA 4.0 plus its own terms),
  [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) (CC BY-NC 4.0), Synthbuster, RAISE and DOCCI. No dataset is
  redistributed here; a few result figures show single example images.
- **Demo images**, both CC0: [Castlepoint Lighthouse](https://commons.wikimedia.org/wiki/File:Castlepoint_Lighthouse.jpg) by Karora
  (Nikon D700, edited in GIMP), and
  [a room made with Midjourney](https://commons.wikimedia.org/wiki/File:Room_with_an_urealistic_view_on_a_forest_landscape_by_AI;_%27The_Television%27s_in_Another_Room%27.jpg)
  by Dennis Sylvester Hurd.
- **Code:** [MIT](LICENSE). **Model file** (`web/public/models/detector.onnx`): non-commercial use only, because of its training data
  ([D41](docs/decisions.md)). The design skill in `.claude/skills/impeccable` is third-party (Apache 2.0).

This is a portfolio project. The code was written with Claude; the decisions are mine and logged in [`docs/decisions.md`](docs/decisions.md).
