import { describe, expect, it } from "vitest";
import ref from "./pil_bicubic.fixture.json";
import { resizeWindow } from "./resize";

function rgba(rgb: number[]): Uint8ClampedArray {
  const out = new Uint8ClampedArray((rgb.length / 3) * 4);
  for (let i = 0; i < rgb.length / 3; i++) {
    out.set(rgb.slice(3 * i, 3 * i + 3), 4 * i);
    out[4 * i + 3] = 255;
  }
  return out;
}

const src = rgba(ref.src.rgb);

describe("resizeWindow matches PIL's BICUBIC exactly", () => {
  for (const c of ref.cases) {
    it(`${ref.src.w}x${ref.src.h} -> ${c.w}x${c.h}`, () => {
      const out = resizeWindow(src, ref.src.w, ref.src.h, c.w, c.h, 0, 0, c.w, c.h);
      expect(Array.from(out)).toEqual(Array.from(rgba(c.rgb)));
    });
  }

  it("a window equals the same crop of the full resize", () => {
    const c = ref.cases[1]; // 17x13
    const win = resizeWindow(src, ref.src.w, ref.src.h, c.w, c.h, 3, 2, 10, 9);
    const full = rgba(c.rgb);
    for (let y = 0; y < 9; y++) {
      const row = full.slice(((y + 2) * c.w + 3) * 4, ((y + 2) * c.w + 13) * 4);
      expect(Array.from(win.slice(y * 40, (y + 1) * 40))).toEqual(Array.from(row));
    }
  });
});
