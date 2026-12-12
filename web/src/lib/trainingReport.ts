// Training report of one network (scripts/train_neural.py, export_training): fills the elements of
// components/TrainingReport.astro. Used by the Training and Pre-training tabs.
import { lineChart, type Line } from "./linechart";

export type Training = {
  model_id?: string; model?: string; maxent_T?: number; regu_lambda?: number; regu_curvature?: boolean; start?: string; architecture: string;
  features: string[]; parameters: number; device: string;
  settings: { learning_rate: number; patience: number; max_minutes: number; optimizer: string;
    selection?: string; lr_schedule?: { halve_after: number; factor: number; min_factor: number };
    validation_fraction: number; min_pull?: number | null; equal_sampling?: boolean; maxent_points?: number;
    equal_pull?: boolean; child_years?: [number, number] | null };
  source_units?: Record<string, "people" | "cells">;
  pooled?: boolean;  // nhanes_* trace keys hold all people of all sources
  trained_at?: string;  // when the stored model (models/<id>.json) was trained
  outcome: { epochs: number; best_epoch: number; minutes: number; stop_reason: string; best_val: number; best_train?: number | null };
  sources: { name: string; rows: number; unit: string; person_years: number; deaths: number; weight_share: number;
    multiplier?: number; pull?: number;
    // rows per step: downloaded -> usable -> sampled -> (80%) training set = rows -> (85%) used
    downloaded?: number; usable?: number; sampled?: number; used?: number; used_person_years?: number;
    sampled_person_years?: number; sampled_deaths?: number }[];
  history: { epoch: number; train: number; val: number }[];
  trace: Record<string, number>[];
};

export const COLORS = ["#13294d", "#e07a2e", "#2f8f5b", "#8e44ad"];
const $ = (id: string) => document.getElementById(id)!;
const fmt = (v: number) => v >= 1e9 ? `${(v / 1e9).toFixed(1)} billion` : v >= 1e6 ? `${(v / 1e6).toFixed(1)} million`
  : Math.round(v).toLocaleString("en");
export const pct = (v: number) => v >= 0.001 ? `${(100 * v).toFixed(1)}%` : `${(100 * v).toPrecision(2)}%`;
export const sig = (v: number) => +v.toPrecision(3) + "";
/** One fixed colour per data source, the same on every chart (Pre-training, Training). */
const SOURCE_COLORS: Record<string, string> = { NHANES: "#e07a2e", NHIS: "#2f8f5b", NHEFS: "#8e44ad" };
export const sourceColor = (name: string, i = 0) =>
  SOURCE_COLORS[name] ?? ["#b8860b", "#5fb985", "#7f8c8d"][i % 3];
/** Style of the data lines next to a model line: solid, 65% transparent. */
export const DATA_OPACITY = 0.35;
export const POOLED_COLOR = "#777", UN_COLOR = "#c0392b";
export const sourceLabel = (name: string) => name;
// The CDC counted deaths are downloaded but not used (train_neural.WITH_CHILDREN): off the site,
// also in older training files that still list them
const SHOWN = (name: string) => !name.startsWith("CDC");
const range = (vs: number[], pad = 0.05) => {
  const lo = Math.min(...vs), hi = Math.max(...vs), d = (hi - lo) * pad || Math.abs(hi) * 0.01 || 1;
  return [lo - d, hi + d];
};
/** Two y axes with the SAME scale, differing only in offset: training on the left, test on the
 *  right, each with its own curve in view. The constant gap between the two (who happened to be
 *  in which set) drops away, while a change of 0.001 looks the same on both. Gridlines at round
 *  values: multiples of one step of 1, 2, 2.5 or 5 x a power of 10, as many as the curves need
 *  (at most 6 steps), so the axis ends at the first round value past the data. ticks: the left
 *  gridlines (the right axis is labelled at the same heights); fmt: just enough decimals. */
const pairedAxes = (ytr: number[], yva: number[]) => {
  const [a, b] = range(ytr, 0.01), [c, d] = range(yva.length ? yva : ytr, 0.01);
  const mag = 10 ** Math.floor(Math.log10(Math.max(b - a, d - c) / 6 || 1));
  const steps = [1, 2, 2.5, 5, 10, 20, 25, 50, 100].map((f) => f * mag);
  const count = (st: number) => Math.max(Math.ceil(b / st) - Math.floor(a / st), Math.ceil(d / st) - Math.floor(c / st), 1);
  const step = steps.find((st) => count(st) <= 6) ?? steps[steps.length - 1];
  const n = count(step), lo = Math.floor(a / step) * step, lo2 = Math.floor(c / step) * step;
  const dec = (String(+step.toPrecision(6)).split(".")[1] ?? "").length;  // 2.5 -> 1, 0.05 -> 2, 5 -> 0
  return { lo, hi: lo + n * step, lo2, hi2: lo2 + n * step, fmt: (v: number) => v.toFixed(dec),
    ticks: Array.from({ length: n + 1 }, (_, i) => lo + i * step) };
};

export const lossText = (t: Training) =>
  t.regu_lambda && t.maxent_T ? `cross-entropy − ${t.maxent_T} × entropy of the predicted age at death + ${t.regu_lambda} ×
    ${t.regu_curvature ? "curvature (bend of the log-odds in age and the inputs)" : "input influence"}, both at ${(t.settings.maxent_points ?? 0).toLocaleString("en")} random points spread uniformly over the
    inputs, new every epoch (maximum entropy and regularisation together)` :
  t.regu_lambda && t.regu_curvature ? `cross-entropy + ${t.regu_lambda} × curvature: the mean squared second derivative
    (bend) of the log-odds of dying, in age and in every input with more than two values (sex is left free), at
    ${(t.settings.maxent_points ?? 0).toLocaleString("en")} random points spread uniformly over the inputs, new every
    epoch (regularised fit: straight lines cost nothing, so trends are extended in straight lines)` :
  t.regu_lambda ? `cross-entropy + ${t.regu_lambda} × input influence: the mean squared change of the log-odds of
    dying per input (slope per standard deviation; for sex the female–male difference), over every age, at
    ${(t.settings.maxent_points ?? 0).toLocaleString("en")} random points spread uniformly over the inputs, new every
    epoch (regularised fit: every input pulled towards no influence, the age curve left to the data)` :
  t.maxent_T ? `cross-entropy − ${t.maxent_T} × mean entropy of the predicted age at death at
    ${(t.settings.maxent_points ?? 0).toLocaleString("en")} random points spread uniformly over the inputs and
    starting age, new every epoch (maximum entropy, uniform prior)` : "cross-entropy";

let curveChoice = "All sources";  // learning-curve switch: kept when another model is chosen

export function renderTraining(t: Training) {
  t = { ...t, sources: t.sources.filter((s) => SHOWN(s.name)) };
  $("stats").innerHTML = [
    [t.outcome.epochs.toLocaleString("en"), "epochs"],
    [`${t.outcome.minutes.toFixed(1)} min`, `training time (${t.device})`],
    [t.outcome.best_epoch.toLocaleString("en"), "epoch of the selected model"],
    t.outcome.best_train != null ? [sig(t.outcome.best_train), "training loss of the selected model"]
      : [sig(t.outcome.best_val), "held-out loss of the selected model"],
    [t.parameters.toLocaleString("en"), "network parameters"],
  ].map(([v, l]) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`).join("");
  $("stop").innerHTML = `<b>Last updated:</b> ${t.trained_at ?? "unknown"}.
    <b>Why it stopped:</b> ${t.outcome.stop_reason}.`;

  // Pull: share of multiplier x sqrt(person-years). A source off by its own noise level
  // (~1/sqrt(N)) drags the network with a force ~ m x N x 1/sqrt(N) = m x sqrt(N).
  const rootSum = t.sources.reduce((a, s) => a + (s.multiplier ?? 1) * Math.sqrt(s.person_years), 0);
  const pullOf = (s: Training["sources"][number]) => s.pull ?? (s.multiplier ?? 1) * Math.sqrt(s.person_years) / rootSum;
  const bar = (v: number) => `<span class="bar" style="width:${Math.max(2, 120 * v)}px"></span> ${pct(v)}`;
  const minPull = t.settings.min_pull;
  const n = (v?: number) => (v === undefined ? `<span class="hint">–</span>` : v.toLocaleString("en"));
  if ($("sources-table").dataset.layout === "simple") {  // Pre-training: rows and what is used of them
    // Rows used: every row of the source used this run (training and test set alike)
    const totalUsed = t.sources.reduce((a, s) => a + (s.sampled_person_years ?? 0), 0);
    $("sources-table").innerHTML = `<table><thead><tr><th>Source</th><th>Unit</th><th class="num">Rows</th>
      <th class="num">Rows used</th><th class="num">Person-years</th><th>Share of data</th></tr></thead><tbody>` +
      t.sources.map((s) => `<tr><td>${sourceLabel(s.name)}</td><td>${s.unit}</td>
        <td class="num">${n(s.downloaded)}</td><td class="num">${n(s.sampled)}</td>
        <td class="num">${s.sampled_person_years === undefined ? n() : fmt(s.sampled_person_years)}</td>
        <td>${s.sampled_person_years === undefined ? n() : bar(s.sampled_person_years / totalUsed)}</td></tr>`).join("") +
      // Total: only what adds up across sources (rows used, person-years, the whole share)
      (() => {
        const td = (html: string, num = false) =>
          `<td${num ? ' class="num"' : ""} style="font-weight:600;border-top:2px solid #13294d">${html}</td>`;
        const rowsUsed = t.sources.reduce((a, s) => a + (s.sampled ?? 0), 0);
        return `</tbody><tfoot><tr>${td("Total")}${td("")}${td("", true)}${td(n(rowsUsed), true)}` +
          `${td(fmt(totalUsed), true)}${td("100%")}</tr></tfoot></table>`;
      })();
  } else $("sources-table").innerHTML = `<table><thead><tr><th>Source</th><th>Unit</th><th class="num">Downloaded</th>
    <th class="num">Usable</th><th class="num">Rows used</th>
    <th>Person-years</th><th>Deaths</th><th>Loss weight</th><th>Pull</th></tr></thead><tbody>` +
    t.sources.map((s) => `<tr><td>${sourceLabel(s.name)}</td><td>${s.unit}</td>
      <td class="num">${n(s.downloaded)}</td><td class="num">${n(s.usable)}</td><td class="num"><b>${n(s.sampled)}</b></td>
      <td>${s.sampled_person_years === undefined ? n() : fmt(s.sampled_person_years)}</td>
      <td>${s.sampled_deaths === undefined ? n() : fmt(s.sampled_deaths)}</td>
      <td>${bar(s.weight_share)}${s.multiplier && Math.abs(s.multiplier - 1) > 1e-3
        ? ` <span class="hint">(×${sig(s.multiplier)} per person-year)</span>` : ""}</td>
      <td>${bar(pullOf(s))}</td></tr>`).join("") +
    "</tbody></table>" +
    `<p class="note"><b>From download to training</b>, rows per source at each step.
    <b>Downloaded</b>: every participant linked to the death records, as downloaded.
    <b>Usable</b>: left after leaving out top-coded ages (the real age is unknown), unknown income
    and no follow-up. <b>Rows used</b>: every row of the dataset used in this run${t.settings.equal_sampling
      ? " (the same number from every source, all of a source that has fewer)" : ""}: the training
    set (80%) and the test set (20%) alike. Person-years and deaths
    are those of the rows used. – = not recorded for this run.</p>` +
    `<p class="note"><b>Pull</b>: how strongly each source steers the network. The random error of a
    death rate shrinks like 1/√N, so a source with 100× the data only has to be matched 10× more
    closely, and pulls 10× harder, not 100×: pull is the share of √person-years.
    ${t.settings.equal_sampling ? `<b>Equal sampling</b>: every source contributes the same number of
    people (all of a source that has fewer), spread as evenly as possible over birth decade × sex ×
    income band. Every person weighs the same in the loss; sources with longer follow-up have
    more person-years. ` : ""}
    ${t.settings.equal_pull ? `<b>Equal pull</b>: every source steers the network equally, whatever
    its size: each is weighted (×, per person-year) so its pull is 1 / number of sources.
    <b>Loss weight</b>: each source's share of the weighted person-years in the loss.`
    : minPull ? `Every source is given a pull of at least ${pct(minPull)}: smaller sources are
    weighted up (×, per person-year) until they reach it, and the others keep their proportions.
    <b>Loss weight</b>: each source's share of the weighted person-years in the loss.`
    : `<b>Loss weight</b>: share of the person-years.`}</p>`;

  const best = [{ x: t.outcome.best_epoch, label: "selected model" }];
  const skip = (e: number) => e >= Math.min(50, t.outcome.epochs / 10);  // first epochs flatten the charts

  const tr = t.trace;
  // Trace keys: nhanes_* for the NHANES participants, "<source>|train" / "<source>|val" for cells.
  // Older runs have only "<source>" (training cells).
  const names = [...new Set(Object.keys(tr[0]).filter((k) => k !== "epoch" && !k.startsWith("nhanes"))
    .map((k) => k.split("|")[0]))];
  const cellValue = (r: Record<string, number>, n: string, split: "train" | "val") =>
    r[`${n}|${split}`] ?? (split === "train" ? r[n] : undefined);
  // Learning curves: one chart, a switch for all sources or one source. Loss × 1000 (the raw
  // values are hard to read). "test data" = the test set, only recorded (older runs: a held-out
  // part of the training set, which then picked the kept epoch).
  type Curve = { epochs: number[]; train: (number | null)[]; val: (number | null)[] };
  const hist = t.history.filter((r) => skip(r.epoch));
  const shown = tr.filter((r) => skip(r.epoch));
  const k = (v: number | undefined) => (v === undefined ? null : 1000 * v);
  // Only the data sources (the trace also holds other per-epoch values, e.g. space_entropy)
  const perSource = ["NHEFS", "NHANES", "NHIS"].filter((n) => names.includes(n));
  const curves: [string, Curve][] = [
    ["All sources", { epochs: hist.map((r) => r.epoch), train: hist.map((r) => k(r.train)), val: hist.map((r) => k(r.val)) }],
    ...perSource.map((n): [string, Curve] => [sourceLabel(n), { epochs: shown.map((r) => r.epoch),
      train: shown.map((r) => k(cellValue(r, n, "train"))), val: shown.map((r) => k(cellValue(r, n, "val"))) }]),
  ];
  if (!curves.some(([name]) => name === curveChoice)) curveChoice = "All sources";
  const drawCurve = () => {
    const c = curves.find(([name]) => name === curveChoice)![1];
    const num = (ys: (number | null)[]) => ys.filter((v): v is number => v !== null);
    const ax = pairedAxes(num(c.train), num(c.val));
    const hasVal = c.val.some((v) => v !== null);
    const lines: Line[] = [{ label: "training data", y: c.train, color: COLORS[0] }];
    if (hasVal) lines.push({ label: "test data", y: c.val, color: COLORS[1], right: true });
    $("loss").innerHTML = lineChart(c.epochs, lines,
      { xLabel: "Epoch", yLabel: "Loss × 1000", yMin: ax.lo, yMax: ax.hi, yFormat: ax.fmt, yTicks: ax.ticks, markers: best, logX: true,
        ...(hasVal ? { y2: { min: ax.lo2, max: ax.hi2, color: COLORS[1] } } : {}) });
  };
  $("curve-pill").innerHTML = curves.map(([name]) =>
    `<button type="button" data-curve="${name}" aria-pressed="${name === curveChoice}">${name}</button>`).join("");
  $("curve-pill").querySelectorAll<HTMLButtonElement>("button").forEach((b) => b.addEventListener("click", () => {
    curveChoice = b.dataset.curve!;
    $("curve-pill").querySelectorAll("button").forEach((o) => o.setAttribute("aria-pressed", String(o === b)));
    drawCurve();
  }));
  drawCurve();

  // Stopped on the training loss (with a learning-rate schedule): runs that record best_train
  const onTraining = t.settings.selection?.startsWith("training") || t.outcome.best_train != null;
  const sched = t.settings.lr_schedule ?? (onTraining ? { halve_after: 20, factor: 0.5, min_factor: 1e-3 } : undefined);
  $("settings").innerHTML = `<table class="settings">
    <tr><td>Network</td><td>${t.architecture}</td></tr>
    <tr><td>Inputs</td><td>${[...t.features, "age"].join(", ")}</td></tr>
    <tr><td>Starting point</td><td>${t.start ?? "Gompertz curve (older run)"}</td></tr>
    <tr><td>Loss</td><td>${lossText(t)}</td></tr>
    ${t.settings.equal_sampling ? `<tr><td>Sampling</td><td>the same number of people from every source, spread evenly over birth decade × sex × income band</td></tr>` : ""}
    ${t.settings.min_pull ? `<tr><td>Source weights</td><td>every source's pull at least ${pct(t.settings.min_pull)}</td></tr>` : ""}
    ${t.settings.equal_pull ? `<tr><td>Source weights</td><td>equal pull for every source</td></tr>` : ""}
    <tr><td>Optimizer</td><td>${t.settings.optimizer}, learning rate ${t.settings.learning_rate}${sched
      ? `, halved after ${sched.halve_after} epochs without improvement of the training loss (down to at most
        ${+(t.settings.learning_rate * sched.min_factor).toPrecision(2)})` : ""}</td></tr>
    <tr><td>Stopping</td><td>${onTraining
      ? `after ${t.settings.patience} epochs without improvement of the training loss`
      : `after ${t.settings.patience} epochs without improvement on the held-out ${Math.round(100 * t.settings.validation_fraction)}%`},
      or after ${t.settings.max_minutes} minutes</td></tr>
  </table>`;
}
