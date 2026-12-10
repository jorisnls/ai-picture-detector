/** p(fake) -> what the page says. Threshold 0.5, as in every reported metric (D12). */

export const THRESHOLD = 0.5;

export function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}

export interface Verdict {
  percent: number; // p(fake) in whole percent, clamped to 1..99 so it never claims certainty
  label: string;
  leansFake: boolean;
}

export function verdict(pFake: number): Verdict {
  const leansFake = pFake >= THRESHOLD;
  return {
    percent: Math.min(99, Math.max(1, Math.round(pFake * 100))),
    label: leansFake ? "Leans AI-generated" : "Leans real",
    leansFake,
  };
}
