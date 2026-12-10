# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
Primary: recruiters and technical reviewers judging an ML × security portfolio project. They arrive from a CV, GitHub or a post, try one or two images of their own, and then want to see quickly how the detector works and how honest its limits are. Secondary: a curious visitor with an image they doubt.

## Product Purpose
Drop an image and get the probability that it is AI-generated, plus a heatmap of the regions that pushed the model towards "fake" or "real". Success is a reviewer leaving convinced that the author measures before claiming: the number, the map and the measured limits are all on the page.

## Positioning
Runs entirely in the browser (ONNX Runtime Web): the image never leaves the device. It states its own measured failure modes (per-generator results, unseen-generator test, heatmap sanity checks) instead of a confident verdict.

## Operating Context
Opened on a laptop or phone from a link. One image at a time, a short session. The README, `docs/decisions.md` and `results/` plots in the GitHub repo are the deep-dive behind the page.

## Capabilities and Constraints
- Model: ResNet-50 fine-tuned on GenImage (7 generators from 2022–23), bias-controlled preprocessing (D8). One forward pass gives p(fake) and a 7×7 CAM heatmap (D28).
- Measured limits that the page must state: GenImage test accuracy 0.929 / AUC 0.980; unseen 2025–26 generators AUC ~0.60 (near chance); about 3 in 10 unfamiliar real photos flagged as fake (DOCCI real recall 0.694); the heatmap finds pasted fake regions 79 % of the time (chance 18 %), but it shows where the model looks, not proof.
- Static site on GitHub Pages, no backend, no upload, no analytics. Model ~25 MB, downloaded once.
- Threshold 0.5. The verdict wording is "leans AI-generated / leans real", never certainty.
- Undecided: a better model (M9) will replace the weights; the page must not hard-code claims that only hold for this model outside one data block.

## Brand Commitments
Name: AI Image Detector. Voice: plain, precise, honest English. Every number on the page comes from the shared eval harness (`results/`); no invented statistics.

## Evidence on Hand
Metrics JSONs and plots in `results/` (per-generator, leave-one-generator-out, unseen generators, heatmap sanity checks). There are no sample images that may be redistributed: do not ship demo photos.

## Product Principles
- Measure, then claim: every number shown is traceable to `results/`.
- Honesty over confidence: limits are part of the product, not a footnote.
- Private by construction: nothing leaves the device, and the page says so.
- One task, done clearly: drop, read the verdict, inspect the map, understand the limits.

## Accessibility & Inclusion
WCAG 2.2 AA. The heatmap's red/blue must not be the only carrier of meaning: give a text summary and a legend.
