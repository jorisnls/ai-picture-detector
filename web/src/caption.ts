/** Plain-English sentences for the figure caption. Pure functions, unit-tested. */

export interface Histogram {
  edges: number[]; // bin edges of p(fake), 0..1
  real: number[];
  fake: number[];
}

/** Index of the bin p falls into (the last bin includes 1.0). */
export function binOf(p: number, edges: number[]): number {
  for (let i = 0; i < edges.length - 2; i++) if (p < edges[i + 1]) return i;
  return edges.length - 2;
}

export const pct = (x: number) => `${Math.round(x * 100)} %`;

/** "Of the 216 test images that scored between 80 and 90 %, 74 % were AI-generated." */
export function calibrationSentence(p: number, h: Histogram): string {
  const i = binOf(p, h.edges);
  const n = h.real[i] + h.fake[i];
  const lo = Math.round(h.edges[i] * 100);
  const hi = Math.round(h.edges[i + 1] * 100);
  if (!n) return `No test image scored between ${lo} and ${hi} %.`;
  const share = Math.round((100 * h.fake[i]) / n);
  return `Of the ${n.toLocaleString("en")} test images that scored between ${lo} and ${hi} %, ${share} % were AI-generated.`;
}
