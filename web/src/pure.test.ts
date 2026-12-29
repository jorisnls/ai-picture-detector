import { describe, expect, it } from "vitest";
import { CROP, centerCrop, pyRound, resizeDims, toTensor } from "./preprocess";
import { sigmoid, verdict } from "./verdict";

describe("preprocess math matches ml/data/preprocess.py", () => {
  it("scales the short side to 256 with Python rounding", () => {
    expect(resizeDims(4288, 2848)).toEqual({ w: 385, h: 256 }); // 385.43 -> 385
    expect(resizeDims(500, 375)).toEqual({ w: 341, h: 256 }); // 341.33
    expect(resizeDims(256, 256)).toEqual({ w: 256, h: 256 });
    expect(resizeDims(64, 64)).toEqual({ w: 256, h: 256 }); // upscales small images
    expect(resizeDims(100, 1000)).toEqual({ w: 256, h: 2560 });
  });

  it("rounds halves to even like Python", () => {
    expect([0.5, 1.5, 2.5, 3.5, -2.5, 2.4, 2.6].map(pyRound)).toEqual([0, 2, 2, 4, -2, 2, 3]);
  });

  it("center-crops with floor division", () => {
    expect(centerCrop(341, 256, 256)).toEqual({ left: 42, top: 0 });
    expect(centerCrop(256, 256, CROP)).toEqual({ left: 16, top: 16 });
  });

  it("normalizes RGBA into CHW planes", () => {
    // 2 x 2 image: pixel 0 = (255, 0, 128), the rest black; alpha is ignored
    const rgba = new Uint8ClampedArray(16);
    rgba.set([255, 0, 128, 7]);
    const t = toTensor(rgba, 2);
    expect(t.length).toBe(12);
    expect(t[0]).toBeCloseTo((1 - 0.485) / 0.229, 5); // R plane, pixel 0
    expect(t[1]).toBeCloseTo((0 - 0.485) / 0.229, 5); // R plane, pixel 1
    expect(t[4]).toBeCloseTo((0 - 0.456) / 0.224, 5); // G plane, pixel 0
    expect(t[8]).toBeCloseTo((128 / 255 - 0.406) / 0.225, 5); // B plane, pixel 0
  });
});

describe("verdict", () => {
  it("has three answers and never shows 0 or 100 %", () => {
    expect(verdict(0.499, 0.82)).toEqual({ percent: 49, label: "Leans real", leans: "real" });
    expect(verdict(0.5, 0.82)).toEqual({ percent: 50, label: "Unclear", leans: "unclear" });
    expect(verdict(0.8199, 0.82)).toEqual({ percent: 81, label: "Unclear", leans: "unclear" });
    expect(verdict(0.82, 0.82)).toEqual({ percent: 82, label: "Leans AI-generated", leans: "fake" });
    expect(verdict(0.9999).percent).toBe(99);
    expect(verdict(0.0001).percent).toBe(1);
    expect(sigmoid(0)).toBe(0.5);
  });
});
