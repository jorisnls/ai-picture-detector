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

/** Where in a g x g map a cell sits, in words ("upper right", "centre"). */
export function cellWords(index: number, g: number): string {
  const third = (k: number) => (k < g / 3 - 0.5 ? 0 : k > (2 * g) / 3 - 0.5 ? 2 : 1);
  const row = third(Math.floor(index / g));
  const col = third(index % g);
  if (row === 1 && col === 1) return "centre";
  const v = ["upper", "", "lower"][row];
  const h = ["left", "", "right"][col];
  return v && h ? `${v} ${h}` : v ? `${v} middle` : `middle ${h}`;
}

/** Text version of the heatmap, so its meaning never rests on red and blue alone. */
export function mapSentence(cam: ArrayLike<number>, g: number): string {
  let hi = 0;
  let lo = 0;
  let pos = 0;
  let all = 0;
  for (let i = 0; i < cam.length; i++) {
    if (cam[i] > cam[hi]) hi = i;
    if (cam[i] < cam[lo]) lo = i;
    pos += Math.max(cam[i], 0);
    all += Math.abs(cam[i]);
  }
  const red = all ? Math.round((100 * pos) / all) : 0;
  const parts = [`${red} % of the map's weight points towards "AI-generated"`];
  if (cam[hi] > 0) parts.push(`strongest in the ${cellWords(hi, g)}`);
  if (cam[lo] < 0) parts.push(`the most "real"-looking area is the ${cellWords(lo, g)}`);
  return `${parts.join("; ")}.`;
}
