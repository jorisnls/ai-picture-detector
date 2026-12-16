---
name: AI Image Detector
description: Drop an image, read the probability it is AI-generated as a journal figure with its limits.
colors:
  paper: "#ffffff"
  ink: "#141414"
  ink-secondary: "#5e5e5e"
  caption-ink: "#2a2a2a"
  rule: "#d9d9d9"
  rule-strong: "#bdbdbd"
  rule-faint: "#eeeeee"
  data-fake: "#e34948"
  data-real: "#2a78d6"
  text-fake: "#c4302f"
  text-real: "#1f63b8"
  error-ink: "#a3261f"
  wash: "#fafafa"
  hover-wash: "#f2f2f2"
typography:
  display:
    fontFamily: "ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif"
    fontSize: "64px"
    fontWeight: 600
    lineHeight: 1
    letterSpacing: "-0.03em"
    fontFeature: "tnum"
  headline:
    fontFamily: "ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif"
    fontSize: "36px"
    fontWeight: 600
    lineHeight: 1.1
    letterSpacing: "-0.02em"
    fontFeature: "tnum"
  title:
    fontFamily: "ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif"
    fontSize: "24px"
    fontWeight: 650
    letterSpacing: "-0.01em"
  body:
    fontFamily: "ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.55
  caption:
    fontFamily: "Georgia, Iowan Old Style, Times New Roman, serif"
    fontSize: "17px"
    fontWeight: 400
    lineHeight: 1.6
  label:
    fontFamily: "ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif"
    fontSize: "13px"
    fontWeight: 400
  source:
    fontFamily: "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
    fontSize: "12px"
    lineHeight: 1.5
rounded:
  key: "2px"
  button: "4px"
spacing:
  gutter: "80px"
  gutter-phone: "16px"
  panel: "400px"
  section: "56px"
components:
  button-primary:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper}"
    rounded: "{rounded.button}"
    padding: "0 16px"
    height: "40px"
  button-secondary:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.button}"
    padding: "0 16px"
    height: "40px"
  button-secondary-hover:
    backgroundColor: "{colors.hover-wash}"
  drop-target:
    backgroundColor: "{colors.wash}"
    width: "400px"
  tooltip:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper}"
    rounded: "{rounded.button}"
    padding: "6px 10px"
---

# Design System: AI Image Detector

## Overview
**Creative North Star: "The Journal Figure"**

Every analysis is typeset as Figure 1 of a paper: panel **a** is the crop the model saw, **b** its activation map, **c**
this score placed on the measured distribution of test scores, and a serif caption states the result and its limits
in the same breath. The page refuses the category default of a big red percentage, a toggle and a yellow disclaimer
box. Below the figure, the limits are reported like a results section: each claim with its number and the results file
it came from.

The world is print-plain: white page, near-black ink, hairline rules, no card chrome, no shadows on content. Colour is
data, never decoration.

**Key Characteristics:**
- Bold lowercase panel letters (a, b, c) hung outside the panel edge on wide screens.
- One serif voice, reserved for the figure caption; everything else is sans with tabular numerals.
- Red and blue appear only where they encode "towards AI-generated" and "towards real".
- Every number on the page traces to a file in `results/`, printed under it in monospace.

## Colors
A monochrome page with exactly two data colours.

### Primary
- **Ink** (#141414): text, primary button fill, chart marker, tooltip ground.
- **Paper** (#ffffff): the page; the figure sits directly on it.

### Neutral
- **Secondary Ink** (#5e5e5e): status line, ledes, table heads, legends, source lines.
- **Caption Ink** (#2a2a2a): the serif caption, a shade softer than body ink.
- **Rule** (#d9d9d9) / **Strong Rule** (#bdbdbd) / **Faint Rule** (#eeeeee): section dividers, the dashed drop frame and link underlines, table row lines.
- **Wash** (#fafafa): empty panel grounds; **Hover Wash** (#f2f2f2): secondary button hover.

### Data
- **Towards AI-generated** (#e34948) and **Towards real** (#2a78d6): heatmap tint, histogram bars, legend keys. As text they darken to **#c4302f** and **#1f63b8** to reach 4.5:1.
- **Error Ink** (#a3261f): the one error line under the caption.

### Named Rules
**The Colour Is Data Rule.** Red and blue mean "towards AI-generated" and "towards real" and nothing else: no red buttons, no blue links, no accent tints. A third hue needs a new data meaning.

## Typography
**Sans:** the platform UI sans (`ui-sans-serif, system-ui, …`) for UI, labels and every numeral, with tabular figures.
**Serif:** Georgia (fallbacks Iowan Old Style, Times New Roman), for the figure caption only.
**Mono:** `ui-monospace` stack, for source file paths and code only.

The display and headline numerals use the platform sans because the build ships that way (the direction contract's
choice). The craft floor refuses system faces as a display voice, so this is recorded as current state, not a rule
for new surfaces: a self-hosted face for the numerals is the open upgrade.

### Hierarchy
- **Display** (600, 64px, line-height 1, −0.03em, tabular; 52px on phones): the score numeral in panel c.
- **Headline** (600, 36px, 1.1, −0.02em, tabular): the one claim per limits block ("93 % correct").
- **Title** (650, 24px, −0.01em): section headings. h3 is 16px/650.
- **Body** (400, 16px/1.55): ledes, method steps, limit text, measure 60–76ch.
- **Caption** (serif 17px/1.6, max 76ch): "Figure 1." and panel letters inside it switch to bold sans.
- **Label** (13–15px): legends, chart ticks, status, nav (15px), drop note (13px).
- **Source** (mono 12px/1.5): the results file under each claim.

### Named Rules
**The One Serif Rule.** The serif belongs to the caption. A serif anywhere else turns the figure caption into a style instead of a voice.

## Layout
Full-bleed sections with an 80px side gutter (16px on phones). The figure is a three-column grid: two 400px square
panels and panel c at `minmax(320px, 1fr)`. Below 1360px, a and b stay side by side and c drops beneath; below 720px
all three stack and the panel letters move from hanging outside the panel to above it. Sections are separated by
hairline rules and 56px vertical padding; the limits are an auto-fit grid of 300px-minimum columns with 40px × 56px gaps.
On phones, the empty map frame collapses to 96px until an image is dropped, and the result scrolls into view after.

## Elevation & Depth
Flat. Content never casts a shadow. The only shadow is the chart tooltip (`0 4px 12px rgba(0, 0, 0, 0.18)`), which
floats above the chart it annotates.

## Shapes
Square panels with no radius; the drop target is a 1px dashed strong-rule frame. Buttons and the tooltip round to
4px; legend keys to 2px; the status dot is a circle. Nothing rounds beyond 4px.

## Components
**Panel letter.** Bold lowercase 19px sans, hung 24px left of the panel on wide screens.

**Drop target (panel a).** Wash ground, dashed frame, centred "Drop an image here" (19px/600) with a pick/paste hint;
the frame darkens on drag-over; a soft light sweep runs while busy (off under reduced motion).

**Readout (panel c).** Display numeral + verdict word in the matching text colour (grey "No image yet" when idle).

**Histogram (panel c).** Inline SVG, log count axis with the axis title on its own row, red/blue bars with 4px rounded
tops, an ink marker line labelled "this image". Keyboard and hover tooltips; a "Panel c as a table" disclosure carries
the same numbers.

**Buttons.** 40px tall, 4px radius, 600 15px sans. Primary: ink fill, white text, #333 on hover. Secondary: white with
ink border, hover wash. Disabled: strong-rule border, hover-wash fill, #8a8a8a text. Focus: 2px blue outline, 2px offset.

**Limit block.** h3, headline claim, body text, optional table and disclosure, then the source path in mono.

## Do's and Don'ts
### Do:
- **Do** set every result as a figure: panels a/b/c plus one caption that says what the number means and how far to trust it.
- **Do** print the results file under every measured claim (mono 12px, secondary ink).
- **Do** keep numerals tabular (`font-variant-numeric: tabular-nums`).
- **Do** give heatmap meaning in text too (caption sentence and `aria-label`).

### Don't:
- **Don't** use red (#e34948) or blue (#2a78d6) for anything but the two data meanings.
- **Don't** add card chrome, shadows on content, or radii above 4px.
- **Don't** add warning banners or badge verdicts; uncertainty belongs in the caption.
- **Don't** load third-party fonts, scripts or images: the page makes no request off its own origin.
