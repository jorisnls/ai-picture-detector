/** Dev-only parity check (D32): browser preprocessing + ONNX vs. the Python reference. */
import { loadModel, predict } from "./model";
import { prepare } from "./preprocess";
import { verdict } from "./verdict";

interface Row {
  file: string;
  label: number;
  generator: string;
  logit: number;
  p_fake: number;
}

// parity.html?set=attack: the attacked images of M7 (fixtures/attack/)
const set = new URLSearchParams(location.search).get("set") === "attack" ? "attack/" : "";
const base = `${import.meta.env.BASE_URL}fixtures/${set}`;
const summary = document.getElementById("summary")!;
const tbody = document.getElementById("rows") as HTMLTableSectionElement;

async function run() {
  const expected: Row[] = await (await fetch(`${base}expected.json`)).json();
  const session = await loadModel(() => {});
  const out: { dp: number; dlogit: number; ms: number; same: boolean }[] = [];
  for (const row of expected) {
    const blob = await (await fetch(base + encodeURIComponent(row.file))).blob();
    const r = await predict(session, (await prepare(blob)).input);
    const d = {
      file: row.file,
      expected: row.p_fake,
      browser: r.pFake,
      dp: Math.abs(r.pFake - row.p_fake),
      dlogit: Math.abs(r.logit - row.logit),
      same: verdict(r.pFake).leans === verdict(row.p_fake).leans,
      ms: r.ms,
    };
    out.push(d);
    const tr = tbody.insertRow();
    for (const v of [d.file, d.expected.toFixed(4), d.browser.toFixed(4), d.dp.toFixed(4), d.dlogit.toFixed(3), d.same ? "yes" : "NO"]) {
      tr.insertCell().textContent = v;
    }
  }
  const mean = (k: "dp" | "dlogit" | "ms") => out.reduce((s, d) => s + d[k], 0) / out.length;
  const result = {
    n: out.length,
    mean_abs_dp: +mean("dp").toFixed(4),
    max_abs_dp: +Math.max(...out.map((d) => d.dp)).toFixed(4),
    mean_abs_dlogit: +mean("dlogit").toFixed(3),
    max_abs_dlogit: +Math.max(...out.map((d) => d.dlogit)).toFixed(3),
    verdict_flips: out.filter((d) => !d.same).length,
    mean_ms: Math.round(mean("ms")),
    user_agent: navigator.userAgent,
  };
  summary.textContent = `n=${result.n} · mean |Δp| ${result.mean_abs_dp} · max |Δp| ${result.max_abs_dp} · verdict flips ${result.verdict_flips} · ${result.mean_ms} ms/image`;
  (window as unknown as { __parity: unknown }).__parity = result;
  console.log("[parity]", JSON.stringify(result));
}

run().catch((e) => {
  summary.textContent = `Failed: ${e}`;
  console.error(e);
});
