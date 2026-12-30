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

## M4 — CLIP + linear probe (phase A)
- **Embedding.** CLIP is a network OpenAI trained on 400 M image–caption pairs to match pictures with their
  descriptions. We use only its image half and never change it (*frozen*). For each image it outputs a list of numbers
  (512 for the smaller ViT-B/16, 768 for the larger ViT-L/14) — the *embedding*, a compact summary of what the image
  contains and how it looks. We compute it once per image on Kaggle and save it.
- **Linear probe.** On top sits the simplest possible classifier: a weighted sum of the embedding numbers, squashed
  into a probability (*logistic regression*). Training it takes seconds, so every experiment below is nearly free once
  the embeddings exist. A simple head can't memorize tiny quirks of one generator — the hope is that it relies on
  broad traces that carry over to generators it hasn't seen.
- **Why crop, not resize?** Our images are 256×256, CLIP wants 224×224. Shrinking would blur the faint pixel patterns
  generators leave behind, so we cut out the middle 224×224 instead.
- **Result — the trade-off, in numbers** (leave-one-generator-out, mean over 7 folds):

  | model | seen generators | unseen generator | gap | unseen AUC |
  |---|---|---|---|---|
  | ResNet-50 (fine-tuned) | **0.929** | 0.796 | 0.133 | 0.889 |
  | CLIP ViT-B/16 + probe | 0.868 | 0.813 | 0.055 | 0.896 |
  | CLIP ViT-L/14 + probe | 0.902 | **0.852** | **0.050** | **0.934** |

- **What it means.** The fine-tuned ResNet is the best at generators it has seen, and loses most when a new one
  shows up. CLIP L/14 is a bit worse on familiar generators but holds up much better on new ones — the gap shrinks
  from 13 to 5 points. Biggest wins exactly where ResNet failed: VQDM 0.58 → 0.86, ADM 0.67 → 0.81. Not a clean
  sweep: on Wukong ResNet is still better (0.87 vs. 0.84), and Midjourney stays hard for everyone (~0.77).
  Since new generators keep appearing, the unseen number is the one that matters for a real detector.
- **Bigger CLIP helps.** The small B/16 is barely better than ResNet on unseen generators (0.81 vs. 0.80). The
  advantage from the paper (D3) shows up with L/14, which is also 3× bigger to ship to the browser — M6 has to
  weigh that.
- **Cross-generator matrix** (train on one generator only, test on each): the 7 generators form two families.
  ADM, BigGAN, GLIDE and VQDM (older, pixel-space models) teach each other well, e.g. trained on VQDM → 0.93 on BigGAN.
  Midjourney, Stable Diffusion and Wukong (modern *latent diffusion* models, which generate in a compressed space
  and then decode to pixels) also transfer among themselves (SD → Wukong 0.87). Across the families: near chance
  (~0.5–0.6). Lesson: a detector is only as general as the variety of generators it was trained on — and the newer
  generators of phase B are all latent-diffusion-like, so that family matters most.
- **Calibration** stays good (ECE 0.015 for L/14): the percentage the app will show is trustworthy on familiar
  generators.
- **Practical note.** The whole run (tests + two backbones + all experiments) took ~21 minutes on one T4; extracting
  the L/14 embeddings was most of it.


## M4 — Never-seen generators (phase B)
- **What "unseen" means here.** The models were trained only on GenImage (7 generators from 2022–23, ImageNet real
  photos). Nothing was retrained. We just scored them on 18,255 images from places they never saw: Synthbuster (9
  generators of the same era, real photos from the RAISE camera collection) and OpenFake (17 generators from
  2025–26 such as Flux.2, GPT-image-2, Midjourney 7, Sora 2, real photos from DOCCI). Chart:
  `results/plots/unseen/unseen.png`.
- **How to read the chart.** For fake generators the bar is "share of fakes caught". For the two real groups
  (marked "(real)") it is "share of real photos correctly let through". A model that shouts "fake!" at everything
  gets tall fake bars and a tiny real bar — so always look at both.
- **Results (AUC = how well the score separates real from fake, 0.5 = guessing):**

  | model | 2022–23 generators | 2025–26 generators | RAISE reals kept | DOCCI reals kept |
  |---|---|---|---|---|
  | ResNet-50 | 0.835 | **0.601** | **0.745** | **0.694** |
  | CLIP ViT-B/16 + probe | 0.832 | 0.505 | 0.530 | 0.193 |
  | CLIP ViT-L/14 + probe | 0.835 | 0.588 | 0.428 | 0.276 |

- **What it means.**
  - On the 2022–23 generators all three models do fine (~0.83). Related ones are easiest: GLIDE (also in
    training) ~0.92–0.96; Stable Diffusion 1.x, close to GenImage's SD 1.5, ~0.80–0.83.
  - On the 2025–26 generators every model is close to guessing. ResNet even scores Flux.2 and GPT-image-2 as
    *more real than real photos* (AUC 0.18 and 0.42): these images are cleaner than what it learned "fake" looks like.
  - CLIP catches more fakes (87 % vs. 64 %), but only because it calls almost everything unfamiliar fake: it flags
    72 % of DOCCI real photos. In an app that means most of your own photos would be labelled AI. That is the
    phase-A lesson again, stronger: a detector only generalises as far as the variety of its training data.
    Phase A's "CLIP generalises better" held inside one era, not across eras.
  - Known side effect (D26): RAISE photos are huge and get shrunk ~11× before scoring, which changes how they look.
    It is the same resize the app does, so it reflects real use.
- **So what.** A detector trained on GenImage alone is not shippable for today's images. The next step is to add
  newer generators and more varied real photos to *training*, keeping this unseen set (or a held-out part of it)
  as the honest final test.
- **Practical note.** Building the set (CPU notebook, ~68 GB OpenFake streamed shard by shard) took about an hour;
  scoring all three models on a T4 about 18 minutes. One RAISE photo in the Kaggle mirror is truncated and was
  skipped (listed in `unseen_summary.json`).


## M5 — Heatmaps: does the "suspicious region" mean anything?
- **What a heatmap is here.** Red = this part of the image pushed the model towards "fake", blue = towards "real".
  Each map is scaled to its own strongest spot, so compare *where* things are, not how strong across images. Charts:
  `results/plots/explain/heatmaps_<model>.png`. (Captions like "real: midjourney" mean an ImageNet photo from the real
  set matched to the Midjourney subset — real photos keep their subset's name, D9.)
- **Why a "one-pass" map.** The app runs in your browser, so the heatmap must come out of the same single model run as
  the percentage. For ResNet this is exact: the score literally *is* the average of the 7×7 map (CAM). For CLIP we
  tried the analogous trick on its small image patches.
- **How we checked it — three tests where we know the answer.**
  1. *Splice test:* paste a square from a fake image into a real photo. A good map lights up the square. Guessing
     blindly hits it 18 % of the time.
  2. *Occlusion:* the slow, model-independent way — grey out one patch at a time (169 times per image) and see how much
     the score drops. A one-pass map should roughly agree.
  3. *Randomization:* scramble the model's learned weights. If the map hardly changes, it was only showing edges and
     textures, not what the model learned.
- **Results.** ResNet's map finds the pasted square 79 % of the time (chance 18 %) — it works. But even a scrambled
  ResNet finds it 50 % of the time, so part of what the map shows is simply "this square doesn't fit its
  surroundings". CLIP's patch map fails every test (L/14: 17 %, below chance) — CLIP decides from one summary token,
  and its patches don't speak the same language, so the map is noise dressed up as an explanation.
- **Surprises.** Greying out a patch makes CLIP think the image is *more* fake — the grey square is itself unnatural,
  so occlusion can't be used to explain CLIP. And CLIP is better at *noticing* a splice (its score jumps from 20 % to
  53 %) while ResNet is better at *locating* it (its score barely moves, 10 % → 20 %).
- **So what.** If the app shows a heatmap, today only ResNet's is honest. The map should be presented as "where the
  model looks", never as proof: it can light up a region while the verdict stays "real". This feeds into the M6 model
  choice.
- **Practical note.** Whole run ~20 min on one T4 (most of it occlusion on CLIP L/14). First attempt failed in the
  notebook's test step: on GPU the models compute in half precision, so "map average = score" holds only to ~0.004, not
  the 0.001 the test demanded. Loosened for GPU; the exact check stays in full precision.

## M6 — The browser app: shipping the model to the visitor
- **What ONNX is.** PyTorch models only run inside Python. ONNX is a neutral file format for the same network
  (layers + weights), and ONNX Runtime Web runs it inside the browser (via WebAssembly). So the visitor's computer
  does the work: no server, no upload, the image never leaves the device.
- **What int8 quantization is, and why it didn't ship.** Normally every weight and intermediate value is a 32-bit
  float. int8 squeezes them into 256 steps, which makes the file 4× smaller (23 MB instead of 94 MB). For photo
  classification that usually costs almost nothing. Here it cost 3.4 points of accuracy even after a careful second
  attempt. That makes sense: this detector works on tiny pixel-level traces, exactly the detail that rounding to
  256 steps blurs. We fixed the bar beforehand (lose at most 0.5 points), so the full 94 MB model ships.
- **Parity, checked twice.** (1) On Kaggle: PyTorch vs. the ONNX file on all 7,000 test images. Identical answers,
  differences around 0.00006 in the raw score. (2) Locally: Python's preprocessing vs. the browser's, on 20 sample
  images. That's where it broke.
- **Why the browser was off, and the fix.** Every image is first resized to 256 px. The browser's built-in resize
  smooths pixels slightly differently than Python's (PIL). Invisible to a person, but this model is a detector of
  exactly such traces: real photos moved about 2.5 points on the raw-score scale towards "fake", and one verdict flipped.
  The fix was to copy PIL's resize formula exactly into the web app (tested byte-for-byte against PIL). After
  that, browser and Python agree to the 4th decimal place.
- **A criterion we had to correct, openly.** The first export run failed because the heatmap check used a fixed limit
  (0.001) although heatmap values are much larger than the score, so ordinary rounding exceeded it. We changed it to a
  relative limit with the owner's OK and wrote down that it happened after seeing the results. Changing a rule after
  the fact is only honest if it's visible and has a reason that isn't "so it passes".
- **Why everything runs on the device.** Privacy (people may test personal photos), zero hosting cost (GitHub Pages
  serves static files only), and no server that could be attacked or go down. The price: a 94 MB download on the first
  visit.
- **So what.** The app now shows the model's answer, its map and its limits, with every number traced to a results
  file. Resampling sensitivity is itself a finding: a detector this sensitive to how an image was resized will also
  react to recompression and resizing done by social media. That is the M7 robustness question.
- **Practical note.** Three Kaggle runs: criterion failure, out of memory (the percentile calibration keeps all
  activations in memory, fixed by calibrating 32 images at a time), success. The Chrome extension wasn't connected, so
  the browser checks ran in headless Chrome driven by a small script.

## M9 — A better detector with a worse heatmap
- **What we did.** Trained the same kind of model again, on newer AI images and more varied real photos.
- **What got better.** On 2025–26 generators the ranking score (AUC: 0.5 = guessing, 1 = perfect) rose from 0.60 to 0.82.
  Of the unfamiliar real photos, 89–97 % are now left alone, up from 69–75 %. So more varied training data was the right lever.
- **What got worse.** We paste a piece of an AI image into a real photo and check whether the heatmap's hottest point lands on
  it. The old model managed 79 %, the new one 58 %. An untrained network gets 49 %, so the new map says little about
  what the model learned.
- **Why the heatmap is gone.** We wrote the pass marks down before training, and the heatmap needed 60 %. It missed narrowly.
  Our rule said: keep the old model. We didn't lower the mark. Instead the owner decided to drop the heatmap and ship the
  detector, because the part that failed is no longer shown. That overrides the rule, so it is written down as D37.
- **Three verdicts.** The page says "AI-generated" only from 82 %, "Unclear" from 50 %, and "Leans real" below. A higher line
  means fewer real photos wrongly accused, but more fakes missed: it catches 57 % of the newest ones, and would catch 71 % at 50 %.
- **So what.** Knowing *whether* an image is fake and showing *where* are separate skills. Improving one can hurt the other.

## M7 — How easily does the detector break?
- **What we did.** We took about 3,000 original images, damaged them the way the internet does, and checked the verdicts again.
  Then we attacked our own detector on purpose.
- **Everyday damage.** Screenshots don't matter. Compression does: after a simulated social-media upload the detector catches
  46 % of GenImage's AI images instead of 86 %. On the newest generators it only drops from 57 % to 54 %, but it was weak there already.
  Compression makes fakes look real, and hardly ever makes real photos look fake.
- **Tiny pictures are the exception.** Shrink ordinary photos to a quarter of their width and 64 % get called AI-generated.
  Most likely the app's enlarging of small pictures looks like the output of older generators, which made small images.
- **What an attack is.** The model is a long calculation, so you can ask it: "which way should each pixel move to lower the score?"
  Then you nudge every pixel a tiny bit that way. FGSM does it once, PGD does it in 20 small steps.
- **Result.** Moving each pixel by 1 of 255 brightness levels, which nobody can see, flips practically every verdict, in both
  directions. Random noise of the same size flips 9 % of fakes and almost no real photos, so it is the *direction* that does it.
- **Hiding the model wouldn't save us.** An attack made on our older model still gets 68 % of fakes past the new one at that size.
- **So what.** The detector is a helper for honest images, not a security tool. Someone who wants to fool it can. The usual
  defence is to train on attacked images, which costs accuracy and never fully closes the hole. We measured and said so instead.
- **A check that paid off.** The run first stopped itself because scores were up to 2 points off the old ones. Cause: the old run
  rounded numbers more coarsely (half precision) on the GPU. We made the check stricter instead of raising its limit, and it passed.

## M8 — Presenting the project honestly
- **What a model card is.** A fact sheet that travels with a model: what it was trained on, how well it works on what, what it must not
  be used for, and who may use it. Ours is `MODEL_CARD.md`.
- **Why "95 %" is not always a 95 % chance.** On images like the training data the percentage can be taken literally: of the images scored
  around 75 %, 75 % really are AI-generated. The average gap (ECE) is 1 point there, but 23 points on the unfamiliar images, partly because
  that set has far more AI images than real ones, partly because many of them get low scores. There it is only a score.
- **The demo got one wrong, and we kept it.** We chose the two pictures before scoring them. The real lighthouse photo came out as "AI-generated"
  at 95 %. Swapping it for a photo that works would have been easy and misleading. About 1 in 10 unfamiliar real photos in our DOCCI test ends this way.
- **Two licences.** Our code is free to reuse (MIT). The model learned from data that is only free for non-commercial use, so we pass that limit on.
- **Numbers that can't go stale.** A test compares the figures in the README and the model card with the result files and fails if they differ.
