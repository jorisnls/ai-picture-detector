/**
 * The 7x7 CAM (D28) drawn the same way as results/plots/explain (ml/explain/plots.py):
 * greyscale photo, red = this region pushed towards "fake", blue = towards "real",
 * opacity 0.7 * |value| / strongest value, so every map is scaled to its own maximum.
 */

export const FAKE_RGB = [0xe3, 0x49, 0x48];
export const REAL_RGB = [0x2a, 0x78, 0xd6];
const MAX_ALPHA = 0.7;

/** Bilinear (g x g) -> (size x size), pixel centers aligned and edges clamped like PIL. */
export function upsample(cam: ArrayLike<number>, g: number, size: number): Float32Array {
  const out = new Float32Array(size * size);
  const scale = g / size;
  for (let y = 0; y < size; y++) {
    const sy = Math.min(Math.max((y + 0.5) * scale - 0.5, 0), g - 1);
    const y0 = Math.floor(sy);
    const y1 = Math.min(y0 + 1, g - 1);
    const fy = sy - y0;
    for (let x = 0; x < size; x++) {
      const sx = Math.min(Math.max((x + 0.5) * scale - 0.5, 0), g - 1);
      const x0 = Math.floor(sx);
      const x1 = Math.min(x0 + 1, g - 1);
      const fx = sx - x0;
      const top = cam[y0 * g + x0] * (1 - fx) + cam[y0 * g + x1] * fx;
      const bottom = cam[y1 * g + x0] * (1 - fx) + cam[y1 * g + x1] * fx;
      out[y * size + x] = top * (1 - fy) + bottom * fy;
    }
  }
  return out;
}

/** Greyscale photo + tint, as RGBA pixels. `photo` and the result are size x size. */
export function overlay(photo: Uint8ClampedArray, map: Float32Array): Uint8ClampedArray<ArrayBuffer> {
  let vmax = 0;
  for (const v of map) vmax = Math.max(vmax, Math.abs(v));
  vmax ||= 1;
  const out = new Uint8ClampedArray(photo.length);
  for (let i = 0; i < map.length; i++) {
    const grey = (photo[4 * i] + photo[4 * i + 1] + photo[4 * i + 2]) / 3;
    const tint = map[i] > 0 ? FAKE_RGB : REAL_RGB;
    const a = (MAX_ALPHA * Math.abs(map[i])) / vmax;
    for (let c = 0; c < 3; c++) out[4 * i + c] = grey * (1 - a) + tint[c] * a;
    out[4 * i + 3] = 255;
  }
  return out;
}

/** Share of the map's total |value| that lies in its red part: 0 = all "real", 1 = all "fake". */
export function redShare(cam: ArrayLike<number>): number {
  let pos = 0;
  let all = 0;
  for (let i = 0; i < cam.length; i++) {
    pos += Math.max(cam[i], 0);
    all += Math.abs(cam[i]);
  }
  return all ? pos / all : 0;
}
