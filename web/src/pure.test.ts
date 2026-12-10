import { describe, expect, it } from "vitest";
import { overlay, redShare, upsample } from "./heatmap";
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

describe("heatmap", () => {
  it("upsampling a constant map keeps it constant", () => {
    const m = upsample(new Float32Array(49).fill(2), 7, 224);
    expect(m.length).toBe(224 * 224);
    expect(Math.min(...m)).toBeCloseTo(2);
    expect(Math.max(...m)).toBeCloseTo(2);
  });

  it("upsampling aligns pixel centers and clamps edges like PIL", () => {
    const cam = Float32Array.from({ length: 49 }, (_, i) => i % 7); // grows left to right
    const row = upsample(cam, 7, 224).slice(16 * 224, 17 * 224);
    // 32 px per cell; cell 0's center lies between pixels 15 and 16
    expect(row[16]).toBeCloseTo(1 / 64, 6);
    expect(row[48]).toBeCloseTo(1 + 1 / 64, 6);
    expect(row[0]).toBe(0); // clamped, not extrapolated
    expect(row[223]).toBe(6);
    for (let x = 1; x < 224; x++) expect(row[x]).toBeGreaterThanOrEqual(row[x - 1]);
  });

  it("overlay tints red for fake, blue for real, none at zero", () => {
    const photo = new Uint8ClampedArray([100, 100, 100, 255, 100, 100, 100, 255, 100, 100, 100, 255]);
    const out = overlay(photo, Float32Array.from([1, -1, 0]));
    expect(out[0]).toBeGreaterThan(out[2]); // red pixel
    expect(out[6]).toBeGreaterThan(out[4]); // blue pixel
    expect([...out.slice(8, 12)]).toEqual([100, 100, 100, 255]);
  });

  it("red share", () => {
    expect(redShare([1, -1])).toBe(0.5);
    expect(redShare([0, 0])).toBe(0);
    expect(redShare([3, -1])).toBe(0.75);
  });
});

describe("verdict", () => {
  it("uses the 0.5 threshold and never shows 0 or 100 %", () => {
    expect(verdict(0.5).leansFake).toBe(true);
    expect(verdict(0.49).label).toBe("Leans real");
    expect(verdict(0.999).percent).toBe(99);
    expect(verdict(0.0001).percent).toBe(1);
    expect(sigmoid(0)).toBe(0.5);
  });
});
