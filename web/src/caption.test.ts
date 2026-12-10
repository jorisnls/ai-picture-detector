import { describe, expect, it } from "vitest";
import { binOf, calibrationSentence, cellWords, mapSentence } from "./caption";

const H = { edges: [0, 0.5, 1], real: [90, 5], fake: [10, 15] };

describe("caption", () => {
  it("bins p(fake), with 1.0 in the last bin", () => {
    expect([0, 0.49, 0.5, 1].map((p) => binOf(p, H.edges))).toEqual([0, 0, 1, 1]);
  });

  it("states the measured share of fakes in the image's bin", () => {
    expect(calibrationSentence(0.7, H)).toBe(
      "Of the 20 test images that scored between 50 and 100 %, 75 % were AI-generated.",
    );
    expect(calibrationSentence(0.7, { ...H, real: [90, 0], fake: [10, 0] })).toMatch(/No test image/);
  });

  it("names cells of a 7 x 7 map", () => {
    expect(cellWords(0, 7)).toBe("upper left");
    expect(cellWords(6, 7)).toBe("upper right");
    expect(cellWords(24, 7)).toBe("centre");
    expect(cellWords(48, 7)).toBe("lower right");
    expect(cellWords(21, 7)).toBe("middle left");
    expect(cellWords(3, 7)).toBe("upper middle");
  });

  it("describes the map in words", () => {
    const cam = new Float32Array(49);
    cam[6] = 3;
    cam[42] = -1;
    expect(mapSentence(cam, 7)).toBe(
      '75 % of the map\'s weight points towards "AI-generated"; strongest in the upper right; the most "real"-looking area is the lower left.',
    );
  });
});
