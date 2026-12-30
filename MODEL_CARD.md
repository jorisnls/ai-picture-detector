# Model card: AI Image Detector (`resnet50_v2`)

Numbers come from [`results/v2/`](results/v2), at the app's 82 % line unless stated otherwise.

## Model details
- **What it does:** takes one image, returns p(AI-generated). It does not say which generator made it, or where in the image.
- **Architecture:** ResNet-50, starting from ImageNet weights (torchvision `IMAGENET1K_V2`), fine-tuned for 3 epochs.
- **File:** `web/public/models/detector.onnx`, 94 MB, 32-bit floats. An 8-bit version was four times smaller but lost too much accuracy (D37).
- **Date:** December 2026. **Contact:** issues on [GitHub](https://github.com/jorisnls/ai-picture-detector/issues).

## Intended use
- Trying out AI-image detection, and seeing where it fails.
- A first hint about an image you are curious about, alongside other evidence.

**Not for:** accusing people, moderation, journalism or legal decisions without independent evidence, commercial use, or any setting where
someone has a reason to fool it. It was not built for or tested on edited photos, video frames, screenshots of text, or
face swaps.

## Verdicts

| p(AI-generated) | Verdict |
|---|---|
| below 50 % | Leans real |
| 50 % to below 82 % | Unclear |
| 82 % and above | Leans AI-generated |

The 82 % line was set on validation data: the lowest one at which at most 5 % of real photos from each training source are flagged (D36).

## Training data
57,536 images, half real:
- **GenImage** (Kaggle subset): ImageNet photos, and fakes from ADM, BigGAN, GLIDE, Midjourney, Stable Diffusion 1.5, VQDM and Wukong.
- **OpenFake** (a slice of `core/train`): LAION web photos, Pexels stock photos, and fakes from 65 mostly newer generators.

Test generators and exact duplicates of test images were kept out and checked for. Near-duplicates were not searched for.

**Preprocessing**, identical for real and fake: RGB, short side to 256 px (bicubic), centre crop, JPEG quality 95, no metadata.

## Evaluation

### GenImage test set (7,000 images, generators seen in training)
91.0 % correct, AUC 0.980. 84.9 % of AI images caught, 97.1 % of real photos kept.

| Generator | Correct | AUC |
|---|---|---|
| ADM | 84.0 % | 0.960 |
| BigGAN | 97.6 % | 0.998 |
| GLIDE | 97.0 % | 0.995 |
| Midjourney | 86.8 % | 0.971 |
| Stable Diffusion 1.5 | 90.3 % | 0.979 |
| VQDM | 90.9 % | 0.985 |
| Wukong | 90.5 % | 0.974 |

### Outside test sets (18,255 images)

| Source | Mean AUC | AI images caught (mean) | Real photos wrongly flagged |
|---|---|---|---|
| OpenFake test, 17 generators of 2025–26, not in training | 0.818 | 57.3 % | 10.7 % (DOCCI) |
| Synthbuster, 9 generators of 2022–23, several in training | 0.890 | 59.7 % | 3.3 % (RAISE) |

Weakest: DALL·E 2 (9 % caught), Firefly (17 %), Flux.2 Klein (20 %), Recraft v3 (20 %). All generators:
[chart](results/v2/plots/unseen.png).

### Everyday damage (simulated)

| | GenImage caught | 2025–26 generators caught |
|---|---|---|
| Original | 86.0 % | 57.2 % |
| Screenshot | 86.3 % | 56.9 % |
| Upload (at most 1080 px, JPEG 75) | 46.0 % | 53.8 % |

These use a smaller sample than the tables above, so the originals' numbers differ slightly.
[All conditions](results/v2/robustness/plots/robustness.png).

### Attacks
An attacker with the model file who changes each pixel by at most 1 of 255 levels gets 100 % of caught AI images through and 99 % of correctly
judged real photos accused. Attacks made on an older model of ours carry over in part: 68 % and 43 %. There is no defence.

## Calibration
On the GenImage test set the percentage behaves like a probability: the average gap between score and truth (ECE) is 0.012. On the outside
test sets it is **0.229**. Part of that gap comes from the mix: 86 % of those images are AI-generated, against half in training. The rest is
AI images that get low scores. For an image unlike the training data, read the percentage as a score, not as a chance of being right.

## Known biases
- **Compression reads as "real".** 46 % of JPEG fakes are caught outside, against 64 % of PNG fakes. The generators differ between
  the two groups, so this may not be compression alone.
- **Very small pictures read as "fake".** Of GenImage's real photos shrunk to a quarter of their width, 64 % are flagged.
- **Original sizes differ by source,** and strong shrinking changes how an image looks to the model (D26).
- **What photos show was not balanced** by region, culture or subject. How errors differ between them, or between groups of people, was not measured.
- **The test sets were known** from an earlier model before this one was trained. No choice was made on them, but they are not perfectly fresh.

## Licence
- **Model file:** non-commercial use only. Its training data is restricted: OpenFake is CC BY-NC 4.0, GenImage is CC BY-NC-SA 4.0 with
  additional terms, and ImageNet is offered for non-commercial research and education. Whether such terms carry over to a trained model is legally
  unsettled; this is the careful reading, not legal advice.
- **Code:** [MIT](LICENSE).
