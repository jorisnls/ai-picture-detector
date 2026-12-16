/**
 * PIL's bicubic resize (Pillow src/libImaging/Resample.c), reproduced bit for bit (D32).
 * The browser's own canvas scaling filters differently, and the detector reacts to exactly those
 * pixel-level differences: parity run 1 showed +2.5 logits on downscaled real photos.
 *
 * Separable: horizontal pass, then vertical, each rounding to 8 bits like PIL. Only the requested
 * output window is computed (each output pixel depends only on its own coefficients, so cropping
 * after a full resize gives the same pixels).
 */

const PRECISION_BITS = 32 - 8 - 2; // Resample.c, 8 bits per channel
const ONE = 2 ** PRECISION_BITS;
const HALF = 2 ** (PRECISION_BITS - 1);

/** Bicubic kernel with a = -0.5, as in Resample.c. Support 2. */
function bicubic(x: number): number {
  const a = -0.5;
  x = Math.abs(x);
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

interface Coeffs {
  start: Int32Array; // first input index per output index
  count: Int32Array; // taps per output index
  k: Float64Array; // fixed-point weights, `taps` per output index
  taps: number;
}

/** precompute_coeffs + normalize_coeffs_8bpc, for output indices [from, from + n). */
function coeffs(inSize: number, outSize: number, from: number, n: number): Coeffs {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1);
  const support = 2 * filterscale;
  const taps = Math.ceil(support) * 2 + 1;
  const start = new Int32Array(n);
  const count = new Int32Array(n);
  const k = new Float64Array(n * taps);
  for (let i = 0; i < n; i++) {
    const center = (from + i + 0.5) * scale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    const w = new Float64Array(xmax);
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      w[x] = bicubic((x + xmin - center + 0.5) / filterscale);
      ww += w[x];
    }
    for (let x = 0; x < xmax; x++) {
      const v = ww === 0 ? w[x] : w[x] / ww;
      k[i * taps + x] = Math.trunc(v < 0 ? -0.5 + v * ONE : 0.5 + v * ONE); // C (int) cast
    }
    start[i] = xmin;
    count[i] = xmax;
  }
  return { start, count, k, taps };
}

function clip8(ss: number): number {
  if (ss >= ONE * 256) return 255;
  if (ss <= 0) return 0;
  return Math.floor(ss / ONE);
}

/**
 * RGBA `src` (w x h) -> RGBA window [left, left + outW) x [top, top + outH) of the image
 * resized to newW x newH with PIL's BICUBIC. Alpha is set to 255 (PIL converts to RGB first).
 */
export function resizeWindow(
  src: Uint8ClampedArray,
  w: number,
  h: number,
  newW: number,
  newH: number,
  left: number,
  top: number,
  outW: number,
  outH: number,
): Uint8ClampedArray<ArrayBuffer> {
  const ch = coeffs(w, newW, left, outW);
  const cv = coeffs(h, newH, top, outH);
  // input rows the vertical pass needs
  const y0 = cv.start[0];
  const y1 = cv.start[outH - 1] + cv.count[outH - 1];

  // horizontal pass on rows y0..y1 (PIL skips it when the width is unchanged; with an identity
  // kernel the result is the same, so we only skip it for speed)
  const rows = y1 - y0;
  const mid = new Uint8ClampedArray(rows * outW * 3);
  for (let y = 0; y < rows; y++) {
    const rowBase = (y + y0) * w * 4;
    for (let x = 0; x < outW; x++) {
      const o = (y * outW + x) * 3;
      if (newW === w) {
        const s = rowBase + (x + left) * 4;
        mid[o] = src[s];
        mid[o + 1] = src[s + 1];
        mid[o + 2] = src[s + 2];
        continue;
      }
      const xmin = ch.start[x];
      const kb = x * ch.taps;
      let r = HALF;
      let g = HALF;
      let b = HALF;
      for (let t = 0; t < ch.count[x]; t++) {
        const s = rowBase + (xmin + t) * 4;
        const kk = ch.k[kb + t];
        r += src[s] * kk;
        g += src[s + 1] * kk;
        b += src[s + 2] * kk;
      }
      mid[o] = clip8(r);
      mid[o + 1] = clip8(g);
      mid[o + 2] = clip8(b);
    }
  }

  // vertical pass
  const out = new Uint8ClampedArray(outW * outH * 4);
  for (let y = 0; y < outH; y++) {
    const ymin = cv.start[y] - y0;
    const kb = y * cv.taps;
    for (let x = 0; x < outW; x++) {
      const o = (y * outW + x) * 4;
      out[o + 3] = 255;
      if (newH === h) {
        const s = ((y + top - y0) * outW + x) * 3;
        out[o] = mid[s];
        out[o + 1] = mid[s + 1];
        out[o + 2] = mid[s + 2];
        continue;
      }
      let r = HALF;
      let g = HALF;
      let b = HALF;
      for (let t = 0; t < cv.count[y]; t++) {
        const s = ((ymin + t) * outW + x) * 3;
        const kk = cv.k[kb + t];
        r += mid[s] * kk;
        g += mid[s + 1] * kk;
        b += mid[s + 2] * kk;
      }
      out[o] = clip8(r);
      out[o + 1] = clip8(g);
      out[o + 2] = clip8(b);
    }
  }
  return out;
}
