---
version: 1
slug: "web-index-html"
primary_target: "web/index.html"
related_targets: []
---

# Surface: detector page (web/index.html)

Scope: the single page of the M6 browser app. Mode: Operate. Audience: recruiters and technical reviewers (PRODUCT.md). Job: drop one image, read the verdict, inspect where the model looked, understand how far to trust it. Proof: numbers generated from results/ JSONs into one data file; no demo photos. Constraints: no backend, no upload, no third-party requests, WCAG 2.2 AA, heatmap meaning also in text.

## Direction contract

- **THESIS:** The result is a figure, not a badge. Every analysis is set as "Figure 1" with panels a (the crop the model saw), b (its activation map), c (this score placed on the measured test-score distribution) and a caption that states method and limits in the same breath as the verdict. Refuses the category default: big red percentage, a toggle, and a yellow disclaimer box under it.
- **OWN-WORLD:** White page, near-black ink #141414, grey #5E5E5E secondary, hairline rules #D9D9D9; the two data colours red #E34948 (towards fake) and blue #2A78D6 (towards real) are the only colour. System sans for UI, labels and numerals (tabular); a serif for captions only. Bold lowercase panel letters a b c. Thin axes, no card chrome, no radius beyond 4 px on buttons.
- **STORY:** The visitor drops an image, sees the three panels fill in place, reads the caption that turns the result into a sentence with its uncertainty, then scrolls to the measured limits (per-generator table, unseen generators, false alarms, heatmap sanity check) each with its source file.
- **FIRST VIEWPORT:** Top bar: name, "runs on this device" model status, links (Method, Limits, GitHub). Below, the figure: before a drop, panel a is the drop target (dashed frame, pick/paste hint), b and c show their empty axes; after a drop, a/b/c at 400 px each across a 1440 desktop, verdict numeral above c, caption beneath, actions "Try another image" and "Read the method". Phone: panels stack a, b, c full width.
- **FORM:** journal figure plate, IMPECCABLE’S PICK (my top grounded candidate, position 1 of 7); seed:919dd12ebca9af43
- **FINISH:** "unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance"

Signature move: panel c, the image's score drawn as a marker on the real/fake histogram of the test set, with the calibration sentence ("of test images scoring 80–90 %, 43 % were actually fake").
