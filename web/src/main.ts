import "./style.css";
import type { InferenceSession } from "onnxruntime-web/wasm";
import evidence from "./evidence.json";
import { calibrationSentence, mapSentence, pct } from "./caption";
import { histogramChart, histogramTable } from "./chart";
import { overlay, upsample } from "./heatmap";
import { GRID, loadModel, predict } from "./model";
import { CROP, prepare } from "./preprocess";
import { verdict } from "./verdict";

type Evidence = typeof evidence;
const ev: Evidence = evidence;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = $("status");
const drop = $<HTMLLabelElement>("drop");
const dropHint = $("drop-hint");
const fileInput = $<HTMLInputElement>("file");
const cropCanvas = $<HTMLCanvasElement>("crop");
const mapFrame = $("map-frame");
const mapCanvas = $<HTMLCanvasElement>("map");
const mapEmpty = $("map-empty");
const pctEl = $("pct");
const verdictEl = $("verdict");
const caption = $("caption");
const errorEl = $("error");
const again = $<HTMLButtonElement>("again");

const GENIMAGE: Record<string, string> = {
  adm: "ADM",
  biggan: "BigGAN",
  glide: "GLIDE",
  midjourney: "Midjourney v5",
  sdv5: "Stable Diffusion 1.5",
  vqdm: "VQDM",
  wukong: "Wukong",
};
const POOLS: Record<string, { title: string; text: string }> = {
  synthbuster: {
    title: "Synthbuster, 2022–23 generators",
    text: "DALL·E 2 and 3, Firefly, Midjourney v5, Stable Diffusion 1.3–XL, GLIDE. Some are related to the training generators.",
  },
  openfake: {
    title: "OpenFake, 2025–26 generators",
    text: "Flux.2, GPT-image, Midjourney 7, Seedream, Sora 2 and more. None were around when the training data was made.",
  },
};

// ---------- panel c and the evidence-driven text ----------

const chart = histogramChart(ev.histogram, $("tooltip"));
$("chart").prepend(chart.svg);
$("table").append(histogramTable(ev.histogram));

const fmt: Record<string, (v: number) => string> = {
  "heatmap.pointing_game": pct,
  "heatmap.random_baseline": pct,
  "export.size_mb": (v) => `${Math.round(v)} MB`,
  "data.train": (v) => v.toLocaleString("en"),
};
for (const node of document.querySelectorAll<HTMLElement>("[data-ev]")) {
  const key = node.dataset.ev!;
  const value = key.split(".").reduce<unknown>((o, k) => (o as Record<string, unknown> | null)?.[k], ev);
  node.textContent = typeof value === "number" ? fmt[key](value) : "about 25 MB";
}

const PANEL_TEXT =
  "<b>a</b>, The 224 × 224 px crop the model saw. <b>b</b>, Where the model looked: red regions pushed the score towards “AI-generated”, blue towards “real”; this shows what the model reacts to, not proof. " +
  `<b>c</b>, Scores the model gave the ${ev.test.n.toLocaleString("en")} GenImage test images (blue: real photos, red: AI-generated).`;

function idleCaption() {
  caption.innerHTML = `<b>Figure 1.</b> Drop an image into panel a to analyse it. ${PANEL_TEXT} It is right on ${pct(ev.test.accuracy)} of them, but close to guessing on the newest generators (see below).`;
}

function resultCaption(pFake: number, cam: Float32Array) {
  const v = verdict(pFake);
  caption.innerHTML =
    `<b>Figure 1.</b> The model gives this image ${v.percent} %: it ${v.leansFake ? "leans AI-generated" : "leans real"}. ` +
    `${calibrationSentence(pFake, ev.histogram)} Map: ${mapSentence(cam, GRID)} ${PANEL_TEXT} ` +
    `On 2025–26 generators its scores are barely better than chance (AUC ${ev.unseen.pools.openfake.mean_auc.toFixed(2)}), ` +
    `and it calls ${pct(1 - ev.unseen.real_photos.docci.real_recall)} of unfamiliar real photos AI-generated.`;
}

function renderLimits() {
  const t = ev.test;
  const rows = Object.entries(t.per_generator)
    .map(([g, v]) => `<tr><td>${GENIMAGE[g] ?? g}</td><td class=n>${pct(v.accuracy)}</td><td class=n>${v.roc_auc.toFixed(3)}</td></tr>`)
    .join("");
  const pools = Object.entries(ev.unseen.pools)
    .map(([k, p]) => {
      const list = p.generators
        .map((g) => `<tr><td>${g.name}</td><td class=n>${g.auc.toFixed(2)}</td><td class=n>${pct(g.fake_recall)}</td></tr>`)
        .join("");
      return `<p><b>${POOLS[k]?.title ?? k}:</b> mean AUC <b>${p.mean_auc.toFixed(2)}</b>. ${POOLS[k]?.text ?? ""}</p>
        <details><summary>All ${p.generators.length} generators</summary>
        <table><thead><tr><th>Generator</th><th class=n>AUC</th><th class=n>Fakes caught</th></tr></thead><tbody>${list}</tbody></table></details>`;
    })
    .join("");
  const reals = Object.values(ev.unseen.real_photos)
    .map((r) => `<tr><td>${r.label}</td><td class=n>${pct(1 - r.real_recall)}</td></tr>`)
    .join("");
  const h = ev.heatmap;
  const src = (k: string) => `<p class=source>${(ev.sources as Record<string, string>)[k] ?? ""}</p>`;
  $("limits-body").innerHTML = `
    <article class="limit">
      <h3>On the generators it learned from</h3>
      <p class="big">${pct(t.accuracy)} correct</p>
      <p>${t.n.toLocaleString("en")} held-out test images from the same 7 generators, half real. AUC ${t.roc_auc.toFixed(3)} (1.0 = always ranks a fake above a real photo, 0.5 = coin flip).</p>
      <table><thead><tr><th>Generator</th><th class=n>Correct</th><th class=n>AUC</th></tr></thead><tbody>${rows}</tbody></table>
      ${src("test")}
    </article>
    <article class="limit">
      <h3>On generators it never saw</h3>
      <p class="big">AUC ${ev.unseen.pools.openfake.mean_auc.toFixed(2)} on 2025–26 images</p>
      ${pools}
      ${src("unseen")}
    </article>
    <article class="limit">
      <h3>On real photos unlike its training photos</h3>
      <p class="big">${pct(1 - ev.unseen.real_photos.docci.real_recall)} false alarms</p>
      <p>It learned "real" from ImageNet photos. Other real photos get flagged as AI-generated this often:</p>
      <table><thead><tr><th>Photo set</th><th class=n>Called AI-generated</th></tr></thead><tbody>${reals}</tbody></table>
      ${src("unseen")}
    </article>
    <article class="limit">
      <h3>Does the map mean anything?</h3>
      <p class="big">${pct(h.pointing_game)} vs. ${pct(h.random_baseline)} by chance</p>
      <p>In ${h.n} real photos with a pasted fake patch, the map's hottest spot fell on the patch ${pct(h.pointing_game)} of the time. A model with scrambled weights still hits it ${pct(h.random_backbone)} of the time, so part of what the map shows is simply "this area differs from its surroundings".</p>
      ${src("explain")}
    </article>`;
}

// ---------- model + analysis ----------

let session: Promise<InferenceSession> | null = null;
let current = 0; // ignore results of an older image when a newer one arrives

function startModel() {
  status.dataset.state = "loading";
  status.textContent = "Loading the model…";
  session = loadModel((f) => {
    status.textContent = f === null ? "Loading the model…" : `Loading the model… ${Math.round(f * 100)} %`;
  });
  session.then(
    () => {
      status.dataset.state = "ready";
      status.textContent = "Model ready · runs on this device, nothing is uploaded";
    },
    (err: unknown) => {
      status.dataset.state = "error";
      status.innerHTML = "";
      console.error("[detector]", err);
      status.append("The model couldn't be loaded. Check your connection, then ");
      const retry = document.createElement("button");
      retry.className = "btn";
      retry.textContent = "Retry";
      retry.onclick = startModel;
      status.append(retry);
      session = null;
    },
  );
}

function showError(message: string | null) {
  errorEl.hidden = !message;
  errorEl.textContent = message ?? "";
}

function busy(on: boolean) {
  drop.classList.toggle("busy", on);
  mapFrame.classList.toggle("busy", on);
  drop.setAttribute("aria-busy", String(on));
}

async function analyse(file: File) {
  const id = ++current;
  showError(null);
  if (!file.type.startsWith("image/")) {
    showError(`“${file.name}” is not an image. Try a JPEG, PNG, WebP or AVIF file.`);
    return;
  }
  busy(true);
  delete pctEl.dataset.idle;
  pctEl.textContent = "…";
  verdictEl.textContent = "Analysing";
  delete verdictEl.dataset.leans;
  try {
    const prepared = await prepare(file);
    if (id !== current) return;
    const ctxA = cropCanvas.getContext("2d")!;
    ctxA.putImageData(prepared.crop, 0, 0);
    cropCanvas.hidden = false;
    dropHint.hidden = true;
    drop.classList.add("has-image");

    if (!session) startModel();
    const result = await predict(await session!, prepared.input);
    if (id !== current) return;

    const map = upsample(result.cam, GRID, CROP);
    const pixels = overlay(prepared.crop.data, map);
    mapCanvas.getContext("2d")!.putImageData(new ImageData(pixels, CROP, CROP), 0, 0);
    mapCanvas.hidden = false;
    mapEmpty.hidden = true;
    mapFrame.classList.add("has-image");
    mapCanvas.setAttribute("aria-label", `Activation map. ${mapSentence(result.cam, GRID)}`);

    const v = verdict(result.pFake);
    pctEl.textContent = `${v.percent} %`;
    verdictEl.textContent = v.label;
    verdictEl.dataset.leans = v.leansFake ? "fake" : "real";
    chart.mark(result.pFake);
    resultCaption(result.pFake, result.cam);
    again.textContent = "Try another image";
    revealReadout();
    console.info(`[detector] p(fake)=${result.pFake.toFixed(4)} logit=${result.logit.toFixed(4)} ${result.ms.toFixed(0)} ms`);
  } catch (err) {
    if (id !== current) return;
    console.error(err);
    showError("Couldn't read that image. It may be damaged or in a format this browser can't open; try a JPEG or PNG.");
    pctEl.textContent = "–";
    verdictEl.textContent = "No result";
  } finally {
    if (id === current) busy(false);
  }
}

/** On a phone the panels stack and the score sits two screens below the drop target: bring it
 *  into view. On a desktop it is already visible, so nothing moves. */
function revealReadout() {
  const r = pctEl.getBoundingClientRect();
  if (r.top >= 0 && r.bottom <= window.innerHeight) return;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  pctEl.closest(".panel")?.scrollIntoView({ block: "start", behavior: reduce ? "auto" : "smooth" });
}

// ---------- input: picker, drag and drop anywhere, paste ----------

fileInput.addEventListener("change", () => {
  const f = fileInput.files?.[0];
  if (f) analyse(f);
  fileInput.value = "";
});
again.addEventListener("click", () => fileInput.click());

let depth = 0;
window.addEventListener("dragenter", (e) => {
  if (!e.dataTransfer?.types.includes("Files")) return;
  depth++;
  drop.classList.add("over");
});
window.addEventListener("dragleave", () => {
  depth = Math.max(0, depth - 1);
  if (!depth) drop.classList.remove("over");
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  depth = 0;
  drop.classList.remove("over");
  const f = e.dataTransfer?.files[0];
  if (f) analyse(f);
});
window.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files ?? [])].find((x) => x.type.startsWith("image/"));
  if (f) analyse(f);
});

idleCaption();
renderLimits();
startModel();
