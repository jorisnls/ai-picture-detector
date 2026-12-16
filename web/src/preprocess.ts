/**
 * Browser copy of the canonical preprocessing (ml/data/preprocess.py, D8) + the model's eval
 * transform (ml/models/resnet.py), D32:
 *   short side -> 256, center crop 256, JPEG q95 round-trip, center crop 224, ImageNet normalize.
 * The resize is PIL's bicubic reproduced exactly (resize.ts): the canvas's own scaling moved
 * real photos by ~2.5 logits. The JPEG encoder/decoder is the browser's; in Chrome it matched
 * PIL to ~0 logits on the fixtures. The gap is measured on fixtures (parity.html), not assumed.
 */

import { resizeWindow } from "./resize";

export const SIZE = 256; // ml.data.preprocess.SIZE
export const JPEG_QUALITY = 0.95; // ml.data.preprocess.JPEG_QUALITY
export const CROP = 224; // ml.models.resnet.CROP
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

/** New size after scaling the short side to `size`, exactly as the Python code rounds. */
export function resizeDims(w: number, h: number, size = SIZE): { w: number; h: number } {
  const scale = size / Math.min(w, h);
  return { w: Math.max(size, pyRound(w * scale)), h: Math.max(size, pyRound(h * scale)) };
}

/** Top-left corner of a centered `size` x `size` crop (Python: (w - size) // 2). */
export function centerCrop(w: number, h: number, size: number): { left: number; top: number } {
  return { left: Math.floor((w - size) / 2), top: Math.floor((h - size) / 2) };
}

/** Python's round(): halves go to the even neighbour (2.5 -> 2), unlike Math.round. */
export function pyRound(x: number): number {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

/** RGBA pixels (size x size) -> CHW float32, scaled to [0, 1] then ImageNet-normalized. */
export function toTensor(rgba: Uint8ClampedArray, size = CROP): Float32Array {
  const n = size * size;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      out[c * n + i] = (rgba[4 * i + c] / 255 - MEAN[c]) / STD[c];
    }
  }
  return out;
}

export interface Prepared {
  input: Float32Array; // (3, 224, 224) model input
  crop: ImageData; // the 224 x 224 pixels the model saw, for display under the heatmap
  original: { w: number; h: number };
}

function canvas(w: number, h: number): OffscreenCanvasRenderingContext2D {
  const ctx = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("Canvas 2D is not available in this browser.");
  return ctx;
}

/** Any image file the browser can decode -> model input + the crop it covers. */
export async function prepare(file: Blob): Promise<Prepared> {
  // applies EXIF orientation (PIL in training did not; a sideways crop helps no one here).
  // No colour-profile conversion: PIL ignores embedded ICC profiles too.
  const bitmap = await createImageBitmap(file, { colorSpaceConversion: "none" });
  const { width: w, height: h } = bitmap;
  const original = { w, h };
  const full = canvas(w, h);
  full.drawImage(bitmap, 0, 0);
  bitmap.close();
  const pixels = full.getImageData(0, 0, w, h).data;

  // 1. short side -> 256 (PIL bicubic) and center crop 256, computing only the crop
  const dims = resizeDims(w, h);
  const { left, top } = centerCrop(dims.w, dims.h, SIZE);
  const a = canvas(SIZE, SIZE);
  a.putImageData(new ImageData(resizeWindow(pixels, w, h, dims.w, dims.h, left, top, SIZE, SIZE), SIZE, SIZE), 0, 0);

  // 2. JPEG q95 round-trip: training images were all re-encoded this way (D8). Transparent
  //    pixels become black, as with every JPEG encoder.
  const jpeg = await a.canvas.convertToBlob({ type: "image/jpeg", quality: JPEG_QUALITY });
  const decoded = await createImageBitmap(jpeg);
  const b = canvas(SIZE, SIZE);
  b.drawImage(decoded, 0, 0);
  decoded.close();

  // 3. center crop 224 (the model's eval transform) + normalize
  const off = centerCrop(SIZE, SIZE, CROP);
  const crop = b.getImageData(off.left, off.top, CROP, CROP);
  return { input: toTensor(crop.data), crop, original };
}
