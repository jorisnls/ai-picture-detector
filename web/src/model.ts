/**
 * The exported ResNet-50 (ml/export/onnx.py, D30-D31) in ONNX Runtime Web, WASM backend.
 * One run -> logit + 7x7 CAM. Everything stays on the device (D2).
 */
import * as ort from "onnxruntime-web/wasm";
import { CROP } from "./preprocess";
import { sigmoid } from "./verdict";

// GitHub Pages can't send the COOP/COEP headers that WASM threads need (D33).
ort.env.wasm.numThreads = 1;

export const MODEL_URL = `${import.meta.env.BASE_URL}models/detector.onnx`;
export const GRID = 7;

export interface Result {
  logit: number;
  pFake: number;
  cam: Float32Array; // GRID x GRID cell logits, row-major; mean(cam) == logit
  ms: number; // inference time
}

/** Download the model with progress (0..1, or null if the size is unknown), then load it. */
export async function loadModel(
  onProgress: (fraction: number | null) => void,
  url = MODEL_URL,
): Promise<ort.InferenceSession> {
  const res = await fetch(url);
  // a static host may answer a missing file with its HTML page and status 200
  if (!res.ok || !res.body || res.headers.get("content-type")?.includes("text/html")) {
    throw new Error(`model download failed (HTTP ${res.status}, ${res.headers.get("content-type")})`);
  }
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(total ? received / total : null);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    bytes.set(c, offset);
    offset += c.length;
  }
  return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
}

export async function predict(session: ort.InferenceSession, input: Float32Array): Promise<Result> {
  const t0 = performance.now();
  const out = await session.run({ image: new ort.Tensor("float32", input, [1, 3, CROP, CROP]) });
  const ms = performance.now() - t0;
  const logit = (out.logit.data as Float32Array)[0];
  const cam = Float32Array.from(out.cam.data as Float32Array);
  return { logit, pFake: sigmoid(logit), cam, ms };
}
