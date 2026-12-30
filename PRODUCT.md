# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
Primary: recruiters and technical reviewers judging an ML × security portfolio project. They arrive from a CV, GitHub or a post, try one or two images of their own, and then want to see quickly how the detector works and how honest its limits are. Secondary: a curious visitor with an image they doubt.

## Product Purpose
Drop an image and get the probability that it is AI-generated. Success is a reviewer leaving convinced that the author measures before claiming: the number and the measured limits are all on the page.

## Positioning
Runs entirely in the browser (ONNX Runtime Web): the image never leaves the device. It states its own measured failure modes (per-generator results, unseen-generator test, why there is no heatmap) instead of a confident verdict.

## Operating Context
Opened on a laptop or phone from a link. One image at a time, a short session. The README, `docs/decisions.md` and `results/` plots in the GitHub repo are the deep-dive behind the page.

## Capabilities and Constraints
- Model: ResNet-50 fine-tuned on GenImage and a slice of OpenFake (D34), bias-controlled preprocessing (D8). One forward pass gives p(fake). No heatmap: this model's map failed its check (D37).
- Measured limits that the page must state: GenImage test accuracy 0.910 / AUC 0.980; unseen 2025–26 generators AUC 0.82 with 57 % of fakes caught; about 1 in 10 unfamiliar real photos flagged as fake (DOCCI real recall 0.893).
- Static site on GitHub Pages, no backend, no upload, no analytics. Model ~90 MB, downloaded once.
- Verdicts: "Leans real" below 50 %, "Unclear" up to the measured threshold (82 %, D36), "Leans AI-generated" above; never certainty.

## Brand Commitments
Name: AI Image Detector. Voice: plain, precise, honest English. Every number on the page comes from the shared eval harness (`results/`); no invented statistics.

## Evidence on Hand
Metrics JSONs and plots in `results/` (per-generator, leave-one-generator-out, unseen generators, heatmap sanity checks). There are no sample images that may be redistributed: do not ship demo photos on the page. (The README's GIF uses two CC0 images, D40.)

## Product Principles
- Measure, then claim: every number shown is traceable to `results/`.
- Honesty over confidence: limits are part of the product, not a footnote.
- Private by construction: nothing leaves the device, and the page says so.
- One task, done clearly: drop, read the verdict, understand the limits.

## Accessibility & Inclusion
WCAG 2.2 AA. The chart's red/blue must not be the only carrier of meaning: give a table view and a legend.
