/** p(fake) -> what the page says. The line for "AI-generated" is the measured one (D36). */
import evidence from "./evidence.json";

export const THRESHOLD = evidence.threshold;

export function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}

export interface Verdict {
  percent: number; // p(fake) in whole percent, clamped to 1..99 so it never claims certainty
  label: string;
  leans: "real" | "unclear" | "fake";
}

export function verdict(pFake: number, threshold = THRESHOLD): Verdict {
  const leans = pFake >= threshold ? "fake" : pFake >= 0.5 ? "unclear" : "real";
  return {
    // rounded down, so the number shown never reaches a line that the score didn't
    percent: Math.min(99, Math.max(1, Math.floor(pFake * 100))),
    label: { real: "Leans real", unclear: "Unclear", fake: "Leans AI-generated" }[leans],
    leans,
  };
}
