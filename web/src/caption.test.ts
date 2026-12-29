import { describe, expect, it } from "vitest";
import { binOf, calibrationSentence } from "./caption";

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
});
