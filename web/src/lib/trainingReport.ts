// Training report of one network (scripts/train_neural.py, export_training): fills the elements of
// components/TrainingReport.astro. Used by the Training and Pre-training tabs.
import { lineChart, type Line } from "./linechart";

export type Training = {
  model_id?: string; model?: string; maxent_T?: number; start?: string; architecture: string;
  features: string[]; parameters: number; device: string;
  settings: { learning_rate: number; patience: number; max_minutes: number; optimizer: string;
    validation_fraction: number; min_pull?: number | null; equal_sampling?: boolean; maxent_points?: number;
    equal_pull?: boolean; child_years?: [number, number] | null };
  source_units?: Record<string, "people" | "cells">;
  pooled?: boolean;  // nhanes_* trace keys hold all people of all sources
  trained_at?: string;  // when the stored model (models/<id>.json) was trained
  outcome: { epochs: number; best_epoch: number; minutes: number; stop_reason: string; best_val: number };
  sources: { name: string; rows: number; unit: string; person_years: number; deaths: number; weight_share: number;
    multiplier?: number; pull?: number }[];
  history: { epoch: number; train: number; val: number }[];
  trace: Record<string, number>[];
};

export const COLORS = ["#13294d", "#e07a2e", "#2f8f5b", "#8e44ad"];
const $ = (id: string) => document.getElementById(id)!;
const fmt = (v: number) => v >= 1e9 ? `${(v / 1e9).toFixed(1)} billion` : v >= 1e6 ? `${(v / 1e6).toFixed(1)} million`
  : Math.round(v).toLocaleString("en");
export const pct = (v: number) => v >= 0.001 ? `${(100 * v).toFixed(1)}%` : `${(100 * v).toPrecision(2)}%`;
export const sig = (v: number) => +v.toPrecision(3) + "";
/** Short display name of a data source ("CDC infants (age 0)" -> "CDC (age 0)"). The data keep
 *  the long names: they are part of the training data's fingerprint. */
/** One fixed colour per data source, the same on every chart (Pre-training, Training). */
const SOURCE_COLORS: Record<string, string> = {
  NHANES: "#e07a2e", NHIS: "#2f8f5b", NHEFS: "#8e44ad",
  "CDC infants (age 0)": "#c94f6d", "CDC children (ages 1-17)": "#2a9db5",
};
export const sourceColor = (name: string, i = 0) =>
  SOURCE_COLORS[name] ?? ["#b8860b", "#5fb985", "#7f8c8d"][i % 3];
/** Style of the data lines next to a model line: solid, 65% transparent. */
export const DATA_OPACITY = 0.35;
export const POOLED_COLOR = "#777", UN_COLOR = "#c0392b";
export const sourceLabel = (name: string) => name
  .replace(/^CDC infants \(age 0\)$/, "CDC (age 0)")
  .replace(/^CDC children \(ages 1-17\)$/, "CDC (ages 1-17)")
  .replace(/^UN life tables \(not trained on\)$/, "UN (not trained on)");
const range = (vs: number[], pad = 0.05) => {
  const lo = Math.min(...vs), hi = Math.max(...vs), d = (hi - lo) * pad || Math.abs(hi) * 0.01 || 1;
  return [lo - d, hi + d];
};
/** Two y axes with the SAME scale, differing only in offset: training on the left, held out on
 *  the right, each centred on its own curve. The constant gap between the two (who happened to
 *  be held out) drops away, while a change of 0.001 looks the same on both. */
const pairedAxes = (ytr: number[], yva: number[]) => {
  const [a, b] = range(ytr), [c, d] = range(yva.length ? yva : ytr);
  const span = Math.max(b - a, d - c), mid1 = (a + b) / 2, mid2 = (c + d) / 2;
  return { lo: mid1 - span / 2, hi: mid1 + span / 2, lo2: mid2 - span / 2, hi2: mid2 + span / 2 };
};

export const lossText = (t: Training) =>
  t.maxent_T ? `cross-entropy − ${t.maxent_T} × mean entropy of the predicted age at death at
    ${(t.settings.maxent_points ?? 0).toLocaleString("en")} random points spread uniformly over the inputs and
    starting age, new every epoch (maximum entropy, uniform prior)` : "cross-entropy";

export function renderTraining(t: Training) {
  $("stats").innerHTML = [
    [t.outcome.epochs.toLocaleString("en"), "epochs"],
    [`${t.outcome.minutes.toFixed(1)} min`, `training time (${t.device})`],
    [t.outcome.best_epoch.toLocaleString("en"), "epoch of the selected model"],
    [sig(t.outcome.best_val), "held-out loss of the selected model"],
    [t.parameters.toLocaleString("en"), "network parameters"],
  ].map(([v, l]) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`).join("");
  $("stop").innerHTML = `${t.trained_at ? `<b>Last updated:</b> ${t.trained_at} (when this network was trained). ` : ""}<b>Started from:</b> ${t.start ?? "a Gompertz curve (older run)"}.
    <b>Why it stopped:</b> ${t.outcome.stop_reason}.`;

  // Pull: share of multiplier x sqrt(person-years). A source off by its own noise level
  // (~1/sqrt(N)) drags the network with a force ~ m x N x 1/sqrt(N) = m x sqrt(N).
  const rootSum = t.sources.reduce((a, s) => a + (s.multiplier ?? 1) * Math.sqrt(s.person_years), 0);
  const pullOf = (s: Training["sources"][number]) => s.pull ?? (s.multiplier ?? 1) * Math.sqrt(s.person_years) / rootSum;
  const bar = (v: number) => `<span class="bar" style="width:${Math.max(2, 120 * v)}px"></span> ${pct(v)}`;
  const minPull = t.settings.min_pull;
  $("sources-table").innerHTML = `<table><thead><tr><th>Source</th><th>Rows</th><th>Person-years</th>
    <th>Deaths</th><th>Loss weight</th><th>Pull</th></tr></thead><tbody>` +
    t.sources.map((s) => `<tr><td>${sourceLabel(s.name)}</td><td>${s.rows.toLocaleString("en")} ${s.unit}</td>
      <td>${fmt(s.person_years)}</td><td>${fmt(s.deaths)}</td>
      <td>${bar(s.weight_share)}${s.multiplier && Math.abs(s.multiplier - 1) > 1e-3
        ? ` <span class="hint">(×${sig(s.multiplier)} per person-year)</span>` : ""}</td>
      <td>${bar(pullOf(s))}</td></tr>`).join("") +
    "</tbody></table>" +
    `<p class="note"><b>Pull</b>: how strongly each source steers the network. The random error of a
    death rate shrinks like 1/√N, so a source with 100× the data only has to be matched 10× more
    closely, and pulls 10× harder, not 100×: pull is the share of √person-years.
    ${t.settings.equal_sampling ? `<b>Equal sampling</b>: every source contributes the same number of
    people (the smallest source's size), spread as evenly as possible over birth decade × sex ×
    income band. Every person weighs the same in the loss; sources with longer follow-up have
    more person-years. ` : ""}
    ${t.settings.equal_pull ? `<b>Equal pull</b>: every source, participants and counted deaths
    alike, steers the network equally, whatever its size: each is weighted (×, per person-year)
    so its pull is 1 / number of sources. Counted deaths cover billions of person-years, so they
    get a small weight per person-year and the surveys a large one.
    <b>Loss weight</b>: each source's share of the weighted person-years in the loss.`
    : minPull ? `Every source is given a pull of at least ${pct(minPull)}: smaller sources are
    weighted up (×, per person-year) until they reach it, and the others keep their proportions.
    <b>Loss weight</b>: each source's share of the weighted person-years in the loss.`
    : `<b>Loss weight</b>: share of the person-years.`}</p>`;

  const best = [{ x: t.outcome.best_epoch, label: "selected model" }];
  const skip = (e: number) => e >= Math.min(50, t.outcome.epochs / 10);  // first epochs flatten the charts

  const hist = t.history.filter((r) => skip(r.epoch));
  // Shown per 1,000 person-years (× 1000): the raw values (~0.01) are hard to read
  const ktr = hist.map((r) => 1000 * r.train), kva = hist.map((r) => 1000 * r.val);
  const ax = pairedAxes(ktr, kva);
  $("loss").innerHTML = "<b>Loss per 1,000 person-years, all sources</b>" + lineChart(
    hist.map((r) => r.epoch),
    [{ label: "training data", y: ktr, color: COLORS[0] },
     { label: "held out", y: kva, color: COLORS[1], right: true }],
    { xLabel: "Epoch", yLabel: "Loss × 1000, training data", yMin: ax.lo, yMax: ax.hi, yFormat: sig, markers: best, logX: true,
      y2: { min: ax.lo2, max: ax.hi2, label: "Loss × 1000, held out", color: COLORS[1] } });

  const tr = t.trace;
  // Trace keys: nhanes_* for the NHANES participants, "<source>|train" / "<source>|val" for cells.
  // Older runs have only "<source>" (training cells).
  const names = [...new Set(Object.keys(tr[0]).filter((k) => k !== "epoch" && !k.startsWith("nhanes"))
    .map((k) => k.split("|")[0]))];
  const isPeople = (n: string) => t.source_units?.[n] === "people";
  const cellNames = names.filter((n) => !isPeople(n)), peopleNames = names.filter(isPeople);
  const cellValue = (r: Record<string, number>, n: string, split: "train" | "val") =>
    r[`${n}|${split}`] ?? (split === "train" ? r[n] : undefined);
  if (cellNames.length) {
    const logs = cellNames.map((n) => tr.map((r) => Math.log10(Math.max(cellValue(r, n, "train")!, 1e-9))));
    const flat = logs.flat();
    $("sources").innerHTML = "<b>Distance to each source's death rates</b>" + lineChart(
      tr.map((r) => r.epoch),
      cellNames.map((n, i) => ({ label: sourceLabel(n), y: logs[i], color: COLORS[(i + 2) % COLORS.length] })),
      { xLabel: "Epoch", yLabel: "Extra cross-entropy (log)", yMin: Math.floor(Math.min(...flat)),
        yMax: Math.ceil(Math.max(...flat)), yFormat: (v: number) => sig(10 ** v), markers: best, logX: true });
  } else {
    $("sources").innerHTML = '<p class="note">No cell sources in this run: every source is people, see the curves per source above.</p>';
  }

  // Learning curves per source: training part and held-out part, each source on its own scale
  const shown = tr.filter((r) => skip(r.epoch));
  const panels = [
    { title: t.pooled ? "All participants (all sources)" : "NHANES participants", yLabel: "Cross-entropy per person",
      get: (r: Record<string, number>, s: "train" | "val") => s === "train" ? r.nhanes_train : r.nhanes_val },
    ...peopleNames.map((n) => ({ title: `${n} participants`, yLabel: "Cross-entropy per person",
      get: (r: Record<string, number>, s: "train" | "val") => cellValue(r, n, s) })),
    ...cellNames.map((n) => ({ title: sourceLabel(n), yLabel: "Extra cross-entropy",
      get: (r: Record<string, number>, s: "train" | "val") => cellValue(r, n, s) })),
  ];
  // Share of the improvement (first shown epoch -> best epoch) made in the last 10% of epochs
  const atEpoch = (e: number) => shown.reduce((a, r) => Math.abs(r.epoch - e) < Math.abs(a.epoch - e) ? r : a);
  const lateShare = (get: (r: Record<string, number>) => number | undefined) => {
    const v0 = get(shown[0]), vA = get(atEpoch(0.9 * t.outcome.best_epoch)), vB = get(atEpoch(t.outcome.best_epoch));
    if (v0 === undefined || vA === undefined || vB === undefined) return "–";
    if (v0 - vB <= 0) return "no net improvement";
    return pct((vA - vB) / (v0 - vB)).replace(/^-/, "−");
  };
  $("per-source").innerHTML = panels.map((p) => {
    const ytr = shown.map((r) => p.get(r, "train") ?? null), yva = shown.map((r) => p.get(r, "val") ?? null);
    const hasVal = yva.some((v) => v !== null);
    const num = (ys: (number | null)[]) => ys.filter((v): v is number => v !== null);
    const ax = pairedAxes(num(ytr), num(yva));
    const lines: Line[] = [{ label: "training part", y: ytr, color: COLORS[0] }];
    if (hasVal) lines.push({ label: "held out", y: yva, color: COLORS[1], right: true });
    const late = `last 10%: training ${lateShare((r) => p.get(r, "train"))}` +
      (hasVal ? `, held out ${lateShare((r) => p.get(r, "val"))}` : " (no held-out record in this run)");
    return `<div class="card"><div class="chart"><b>${p.title}</b> <span class="hint">${late}</span>` +
      lineChart(shown.map((r) => r.epoch), lines,
        { xLabel: "Epoch", yLabel: p.yLabel, yMin: ax.lo, yMax: ax.hi, yFormat: sig, markers: best, logX: true, height: 240,
          ...(hasVal ? { y2: { min: ax.lo2, max: ax.hi2, color: COLORS[1] } } : {}) }) +
      "</div></div>";
  }).join("");

  // Predictions of the NHANES participants: distance from the population curve, and spread
  const one = (key: string, el: string, title: string, label: string, yLabel: string, color: string) => {
    const rows = tr.filter((r) => r[key] !== undefined && skip(r.epoch));
    if (!rows.length) { $(el).innerHTML = `<p class="note">${title}: not recorded for this run.</p>`; return; }
    const [a, b] = range(rows.map((r) => r[key]));
    $(el).innerHTML = `<b>${title}</b>` + lineChart(rows.map((r) => r.epoch), [{ label, y: rows.map((r) => r[key]), color }],
      { xLabel: "Epoch", yLabel, yMin: Math.min(a, 0), yMax: b, yFormat: sig, markers: best, logX: true, height: 240 });
  };
  const who = t.pooled ? "all participants" : "NHANES participants";
  one("nhanes_kl", "kl", `Distance from the population curve (${who})`, "mean KL divergence",
    "KL (nats)", COLORS[3]);
  const ent = tr.filter((r) => r.nhanes_entropy !== undefined && skip(r.epoch));
  if (ent.some((r) => r.space_entropy !== undefined)) {
    const [a, b] = range(ent.flatMap((r) => [r.nhanes_entropy, r.space_entropy ?? r.nhanes_entropy]));
    $("entropy").innerHTML = "<b>Entropy of the predicted age at death</b>" + lineChart(ent.map((r) => r.epoch),
      [{ label: who, y: ent.map((r) => r.nhanes_entropy), color: COLORS[2] },
       { label: "random points over the whole input space", y: ent.map((r) => r.space_entropy ?? null), color: COLORS[1] }],
      { xLabel: "Epoch", yLabel: "Entropy (nats)", yMin: a, yMax: b, yFormat: sig, markers: best, logX: true, height: 240 });
  } else {
    one("nhanes_entropy", "entropy", `Entropy of the predicted age at death (${who})`, "mean entropy",
      "Entropy (nats)", COLORS[2]);
  }

  $("settings").innerHTML = `<table class="settings">
    <tr><td>Network</td><td>${t.architecture}</td></tr>
    <tr><td>Inputs</td><td>${[...t.features, "age"].join(", ")}</td></tr>
    <tr><td>Starting point</td><td>${t.start ?? "Gompertz curve (older run)"}</td></tr>
    <tr><td>Loss</td><td>${lossText(t)}</td></tr>
    ${t.settings.equal_sampling ? `<tr><td>Sampling</td><td>the same number of people from every source, spread evenly over birth decade × sex × income band</td></tr>` : ""}
    ${t.settings.min_pull ? `<tr><td>Source weights</td><td>every source's pull at least ${pct(t.settings.min_pull)}</td></tr>` : ""}
    ${t.settings.equal_pull ? `<tr><td>Source weights</td><td>equal pull for every source</td></tr>` : ""}
    ${t.settings.child_years ? `<tr><td>Children (0–17)</td><td>CDC counted deaths, calendar years ${t.settings.child_years[0]}–${t.settings.child_years[1]} (infants from 1995, ages 1–17 from 1999); later years kept out as a test</td></tr>` : ""}
    <tr><td>Optimizer</td><td>${t.settings.optimizer}, learning rate ${t.settings.learning_rate}</td></tr>
    <tr><td>Stopping</td><td>after ${t.settings.patience} epochs without improvement on the held-out
      ${Math.round(100 * t.settings.validation_fraction)}%, or after ${t.settings.max_minutes} minutes</td></tr>
  </table>`;
}
