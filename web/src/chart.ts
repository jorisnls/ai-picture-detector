/**
 * Panel b: scores of the GenImage test images (real vs AI-generated per p(fake) bin) as grouped
 * bars on a log count axis, plus a marker for the current image. Inline SVG; hover and keyboard
 * focus show the same tooltip, and a table view carries every value (dataviz skill).
 */
import type { Histogram } from "./caption";

const NS = "http://www.w3.org/2000/svg";
const W = 400;
const H = 276;
const M = { top: 44, right: 8, bottom: 40, left: 44 }; // top: axis title row + marker label row
const PW = W - M.left - M.right;
const PH = H - M.top - M.bottom;
const TICKS = [1, 10, 100, 1000];
const MAX = 10000;

function el<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number>,
  parent?: Element,
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  parent?.appendChild(node);
  return node;
}

const y = (n: number) => M.top + PH - (PH * Math.log10(Math.max(n, 1))) / Math.log10(MAX);
const x = (p: number) => M.left + PW * p;

/** Bar with a 4 px rounded top, square at the baseline. */
function barPath(x0: number, w: number, top: number, base: number): string {
  const r = Math.min(4, w / 2, base - top);
  if (base - top < 0.5) return "";
  return `M${x0},${base}V${top + r}Q${x0},${top} ${x0 + r},${top}H${x0 + w - r}Q${x0 + w},${top} ${x0 + w},${top + r}V${base}Z`;
}

export interface Chart {
  svg: SVGSVGElement;
  mark: (p: number | null) => void;
}

export function histogramChart(h: Histogram, threshold: number, tooltip: HTMLElement): Chart {
  const svg = el("svg", {
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": "Histogram of p(fake) for the GenImage test images, real versus AI-generated, log scale.",
    class: "chart",
  });
  const base = M.top + PH;
  for (const t of TICKS) {
    el("line", { x1: M.left, x2: W - M.right, y1: y(t), y2: y(t), class: "grid" }, svg);
    const label = el("text", { x: M.left - 8, y: y(t) + 4, class: "tick", "text-anchor": "end" }, svg);
    label.textContent = t.toLocaleString("en");
  }
  const yTitle = el("text", { x: M.left - 36, y: 12, class: "tick" }, svg); // own row: the marker label sits below it
  yTitle.textContent = "images (log scale)";

  const bins = h.edges.length - 1;
  const slot = PW / bins;
  const barW = (slot - 6) / 2; // two bars, 2 px gap between them, 4 px between bins
  for (let i = 0; i < bins; i++) {
    const x0 = M.left + i * slot + 2;
    el("path", { d: barPath(x0, barW, y(h.real[i]), base), class: "bar real" }, svg);
    el("path", { d: barPath(x0 + barW + 2, barW, y(h.fake[i]), base), class: "bar fake" }, svg);
    // hit target: the whole bin column, larger than the marks
    const hit = el("rect", { x: M.left + i * slot, y: M.top, width: slot, height: PH, class: "hit", tabindex: 0 }, svg);
    const lo = Math.round(h.edges[i] * 100);
    const hi = Math.round(h.edges[i + 1] * 100);
    const text = `${lo}–${hi} %: ${h.real[i].toLocaleString("en")} real, ${h.fake[i].toLocaleString("en")} AI-generated`;
    hit.setAttribute("aria-label", text);
    const show = () => {
      tooltip.textContent = text;
      tooltip.style.left = `${(100 * (x0 + slot / 2)) / W}%`;
      tooltip.hidden = false;
    };
    const hide = () => (tooltip.hidden = true);
    hit.addEventListener("pointerenter", show);
    hit.addEventListener("focus", show);
    hit.addEventListener("pointerleave", hide);
    hit.addEventListener("blur", hide);
  }
  el("line", { x1: M.left, x2: W - M.right, y1: base, y2: base, class: "axis" }, svg);
  for (const p of [0, 0.5, threshold, 1]) {
    const t = el("text", { x: x(p), y: base + 16, class: "tick", "text-anchor": p === 0 ? "start" : p === 1 ? "end" : "middle" }, svg);
    t.textContent = `${Math.round(p * 100)} %`;
  }
  el("line", { x1: x(threshold), x2: x(threshold), y1: M.top, y2: base, class: "threshold" }, svg);
  const xTitle = el("text", { x: M.left + PW / 2, y: base + 34, class: "tick", "text-anchor": "middle" }, svg);
  xTitle.textContent = "p(AI-generated) given by the model";

  const marker = el("g", { class: "marker", visibility: "hidden" }, svg);
  const line = el("line", { y1: M.top - 4, y2: base, class: "marker-line" }, marker);
  const label = el("text", { y: M.top - 10, class: "marker-label" }, marker);
  label.textContent = "this image";

  return {
    svg,
    mark(p) {
      if (p === null) return marker.setAttribute("visibility", "hidden");
      const px = x(p);
      line.setAttribute("x1", String(px));
      line.setAttribute("x2", String(px));
      label.setAttribute("x", String(px));
      label.setAttribute("text-anchor", p > 0.75 ? "end" : p < 0.25 ? "start" : "middle");
      marker.setAttribute("visibility", "visible");
    },
  };
}

/** The same numbers as a table (dataviz: tooltips never gate a value). */
export function histogramTable(h: Histogram): HTMLTableElement {
  const table = document.createElement("table");
  table.innerHTML = "<thead><tr><th>p(AI-generated)</th><th class=n>Real</th><th class=n>AI-generated</th></tr></thead>";
  const body = table.createTBody();
  for (let i = 0; i < h.real.length; i++) {
    const r = body.insertRow();
    r.insertCell().textContent = `${Math.round(h.edges[i] * 100)}–${Math.round(h.edges[i + 1] * 100)} %`;
    for (const v of [h.real[i], h.fake[i]]) {
      const c = r.insertCell();
      c.className = "n";
      c.textContent = v.toLocaleString("en");
    }
  }
  return table;
}
