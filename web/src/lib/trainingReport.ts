// Training report of one network (scripts/train_neural.py, export_training): fills the elements of
// components/TrainingReport.astro. Used by the Training and Pre-training tabs.
import { lineChart, type Line } from "./linechart";

export type Training = {
  model_id?: string; model?: string; maxent_T?: number; regu_lambda?: number; regu_curvature?: boolean; start?: string; architecture: string;
  features: string[]; parameters: number; device: string;
  settings: { learning_rate: number; min_learning_rate?: number | null; patience: number; max_minutes: number; optimizer: string;
    selection?: string; lr_schedule?: { snr?: number; raise?: number; max_factor?: number; halve_after: number; factor: number; min_factor: number };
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
  history: { epoch: number; train: number; val: number; train_ce?: number; val_ce?: number }[];
  trace: Record<string, number>[];
  pooled?: boolean;  // nhanes_* trace keys = all people of all sources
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

// The settings table, in plain sentences. Numbers as written by hand (0.00003, not 3e-5)
const num = (v: number) => v.toLocaleString("en", { maximumSignificantDigits: 3 });
const INPUT_NAMES: Record<string, string> = { birth_decade: "birth year", male: "sex",
  income_poverty_ratio: "income (× poverty line)", age: "age" };
const inputName = (f: string) => INPUT_NAMES[f] ?? f.replace(/_/g, " ");
const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

/** The loss: the formula with this network's T and λ, then how the extra terms are measured */
export const lossText = (t: Training) => {
  const T = t.maxent_T, lam = t.regu_lambda, points = (t.settings.maxent_points ?? 0).toLocaleString("en");
  const bend = t.regu_curvature ? "curvature of the predicted log-odds of dying" : "input influence";
  const terms = [
    ...(T ? [{ formula: `− ${num(T)} × mean entropy of the predicted age at death`, name: "Entropy" }] : []),
    ...(lam ? [{ formula: `+ ${num(lam)} × ${bend}`, name: t.regu_curvature ? "Curvature" : "Input influence" }] : []),
  ];
  if (!terms.length) return `<span class="formula">cross-entropy</span>`;
  const names = terms.map((x, i) => (i ? x.name.toLowerCase() : x.name)).join(" and ");
  return `<span class="formula">cross-entropy ${terms.map((x) => x.formula).join(" ")}</span>. ${names}
    ${terms.length > 1 ? "are" : "is"} measured using ${points} random (uniformly) sampled points. New random points are
    selected every epoch.`;
};

// Stat cards stacked beside the learning curves (Training tab): the figure card is made as tall
// as the cards, the chart keeping the shape of the default 760 × 320 and taking the width that
// gives. Drawn at that size in SVG units, shown 1:1, so its text keeps its size. Returns the size,
// or null when there is no such row or the cards are below the chart (narrow screen).
const ASPECT = 760 / 320;
function sizeToStats(): { width: number; height: number } | null {
  const row = document.querySelector<HTMLElement>(".curve-row.beside");
  const svg = row?.querySelector<SVGSVGElement>("#loss svg");
  const stats = row?.querySelector<HTMLElement>(".stats");
  if (!row || !svg || !stats || getComputedStyle(row).flexDirection === "column") return null;
  const card = svg.closest<HTMLElement>(".card")!, cs = getComputedStyle(card);
  const padX = parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight) + parseFloat(cs.borderLeftWidth) + parseFloat(cs.borderRightWidth);
  const other = card.offsetHeight - svg.getBoundingClientRect().height;  // padding, title, legend
  const room = row.clientWidth - stats.offsetWidth - parseFloat(getComputedStyle(row).columnGap) - padX;
  const height = Math.max(180, stats.offsetHeight - other);
  const width = Math.min(room, height * ASPECT);
  return { width: Math.round(width), height: Math.round(height) };  // little room: narrower, same height
}
let redrawCurve = () => {};
if (typeof window !== "undefined") window.addEventListener("resize", () => redrawCurve());

// Learning curves (× 1000) from a network's history, without the first epochs (they flatten the
// chart). "ce": the cross-entropy alone, for runs that recorded it (train_ce, val_ce); null if not.
type Curve = { epochs: number[]; train: number[]; val: (number | null)[] };
const isCrossEnt = (t: Training) => !t.maxent_T && !t.regu_lambda;
export function curveOf(t: Training, kind: "loss" | "ce"): Curve | null {
  const first = Math.min(50, t.outcome.epochs / 10);
  const h = t.history.filter((r) => r.epoch >= first);
  const tr = (r: Training["history"][number]) => (kind === "ce" && !isCrossEnt(t) ? r.train_ce : r.train);
  const va = (r: Training["history"][number]) => (kind === "ce" && !isCrossEnt(t) ? r.val_ce : r.val);
  const rows = h.filter((r) => tr(r) != null);
  if (kind === "ce" && !isCrossEnt(t) && rows.length < h.length / 2) return traceCe(t, first);
  if (!rows.length) return null;
  return { epochs: rows.map((r) => r.epoch), train: rows.map((r) => 1000 * tr(r)!),
    val: rows.map((r) => (va(r) == null ? null : 1000 * va(r)!)) };
}
// Runs that did not record train_ce: the trace's cross-entropy of all training and test people
// (nhanes_train / nhanes_val; "pooled" runs: all sources, not NHANES only), every 10 epochs. The
// same quantity: for Regularized λ=0.01 it matches the evaluation (1.4157 vs 1.4156, test 1.3968
// vs 1.3967) and lies the λ term below the loss.
function traceCe(t: Training, first: number): Curve | null {
  if (!t.pooled) return null;
  const rows = t.trace.filter((r) => r.epoch >= first && r.nhanes_train != null);
  return rows.length ? { epochs: rows.map((r) => r.epoch), train: rows.map((r) => 1000 * r.nhanes_train),
    val: rows.map((r) => (r.nhanes_val == null ? null : 1000 * r.nhanes_val)) } : null;
}
let chosenMetric: "loss" | "ce" = "loss";  // the switch: kept when another network is chosen

export function renderTraining(t: Training) {
  t = { ...t, sources: t.sources.filter((s) => SHOWN(s.name)) };
  $("stats").innerHTML = [
    [t.outcome.epochs.toLocaleString("en"), "epochs"],
    [`${t.outcome.minutes.toFixed(1)} min`, `training time (${t.device})`],
    [t.outcome.best_epoch.toLocaleString("en"), "epoch of the selected model"],
    t.outcome.best_train != null ? [t.outcome.best_train.toFixed(4), "training loss of the selected model"]
      : [t.outcome.best_val.toFixed(4),"held-out loss of the selected model"],
  ].map(([v, l]) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`).join("");
  // the stored reason holds the numbers (signal-to-noise, epochs, rate): said briefly here
  const why = t.outcome.stop_reason.startsWith("training loss no longer falling")
    ? "training loss no longer falling significantly (signal-to-noise below threshold)" : t.outcome.stop_reason;
  $("stop").innerHTML = `Why it stopped: ${why}.`;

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
    $("sources-table").innerHTML = `<table><thead><tr><th>Source</th><th>Unit</th>
      <th class="num">Rows used</th><th class="num">Person-years</th><th>Share of data</th></tr></thead><tbody>` +
      t.sources.map((s) => `<tr><td>${sourceLabel(s.name)}</td><td>${s.unit}</td>
        <td class="num">${n(s.sampled)}</td>
        <td class="num">${s.sampled_person_years === undefined ? n() : fmt(s.sampled_person_years)}</td>
        <td>${s.sampled_person_years === undefined ? n() : bar(s.sampled_person_years / totalUsed)}</td></tr>`).join("") +
      // Total: only what adds up across sources (rows used, person-years, the whole share)
      (() => {
        const td = (html: string, num = false) =>
          `<td${num ? ' class="num"' : ""} style="font-weight:600;border-top:2px solid #13294d">${html}</td>`;
        const rowsUsed = t.sources.reduce((a, s) => a + (s.sampled ?? 0), 0);
        return `</tbody><tfoot><tr>${td("Total")}${td("")}${td(n(rowsUsed), true)}` +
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

  // Learning curves of all sources together, × 1000 (the raw values are hard to read). "Test
  // data" = the test set, only recorded (older runs: a held-out part of the training set, which
  // then picked the kept epoch). A switch shows the loss or the cross-entropy alone.
  const loss = curveOf(t, "loss")!, ce = curveOf(t, "ce");
  // CrossEnt: its loss is the cross-entropy, so no switch. Older runs did not record the
  // cross-entropy alone: the switch is there, and says so on cross-entropy
  const metric = () => (isCrossEnt(t) ? "ce" : chosenMetric);
  const pill = $("metric-pill");
  pill.hidden = isCrossEnt(t);
  const logBox = $("loss-logx") as HTMLInputElement;  // epoch axis: linear by default
  const drawCurve = () => {
    const m = metric(), c = m === "ce" ? ce ?? loss : loss;
    if (m === "ce" && !ce) {  // the size stays, so the cards beside it do not jump
      $("loss").innerHTML = `<p class="note" style="min-height:240px">The cross-entropy alone was not recorded for this
        network: it is recorded from its next training run on. Switch to Loss to see this run.</p>`;
      return;
    }
    const val = c.val.filter((v): v is number => v !== null);
    const ax = pairedAxes(c.train, val);
    const hasVal = val.length > 0;
    const lines: Line[] = [{ label: "Training data", y: c.train, color: COLORS[0] }];
    if (hasVal) lines.push({ label: "Test data", y: c.val, color: COLORS[1], right: true });
    const draw = (size: { width: number; height: number } | null) => {
      $("loss").innerHTML = lineChart(c.epochs, lines,
        { xLabel: "Epoch", yLabel: m === "ce" ? "Cross-entropy × 1000" : "Loss × 1000", yMin: ax.lo, yMax: ax.hi,
          yFormat: ax.fmt, yTicks: ax.ticks, markers: best, logX: logBox.checked, axisNote: false,
          xFormat: (v) => v.toLocaleString("en"),  // epochs: 1,000,000
          ...(size ?? {}), ...(hasVal ? { y2: { min: ax.lo2, max: ax.hi2, color: COLORS[1] } } : {}) });
      const svg = $("loss").querySelector("svg")!;
      if (size) { svg.style.width = `${size.width}px`; svg.style.maxWidth = "none"; }
    };
    draw(null);           // default size first, to measure the title and legend around it
    const size = sizeToStats();
    if (size) draw(size);
    // Elements marked .match-figure (the Training tab's model picker): as wide as figure + cards
    const row = document.querySelector<HTMLElement>(".curve-row.beside");
    const right = row ? Math.max(...[...row.children].map((c) => c.getBoundingClientRect().right)) : 0;
    document.querySelectorAll<HTMLElement>(".match-figure").forEach((el) => {
      el.style.boxSizing = "border-box";
      el.style.width = size && row ? `${right - row.getBoundingClientRect().left}px` : "";
    });
  };
  pill.innerHTML = (["loss", "ce"] as const).map((m) =>
    `<button type="button" data-metric="${m}" aria-pressed="${m === metric()}">${m === "ce" ? "Cross-entropy" : "Loss"}</button>`).join("");
  pill.querySelectorAll<HTMLButtonElement>("button").forEach((b) => b.onclick = () => {
    chosenMetric = b.dataset.metric as "loss" | "ce";
    pill.querySelectorAll("button").forEach((o) => o.setAttribute("aria-pressed", String(o === b)));
    drawCurve();
  });
  redrawCurve = drawCurve;
  logBox.onchange = drawCurve;  // onchange, not addEventListener: renderTraining runs again per model
  drawCurve();

  // Stopped on the training loss (with a learning-rate schedule): runs that record best_train
  const onTraining = t.settings.selection?.startsWith("training") || t.outcome.best_train != null;
  const sched = t.settings.lr_schedule ?? (onTraining ? { halve_after: 20, factor: 0.5, min_factor: 1e-3 } : undefined);
  // "inputs 3 + age -> 32 -> 32 -> 1 (...)": the layer sizes
  const layers = [...t.architecture.matchAll(/->\s*(\d+)/g)].map((m) => m[1]);
  const inputs = [...t.features, "age"];
  const start = t.start === "from scratch" ? "From scratch (random weights)"
    : t.start?.replace(/^pre-trained: (.*?)( \(pre-training\))?$/, "Pre-trained network: $1")
      .replace(/^trained network: /, "Trained network: ") ?? "Gompertz curve (older run)";
  const lowest = sched ? num(t.settings.min_learning_rate ?? t.settings.learning_rate * sched.min_factor) : "";
  const rate = !sched ? `${num(t.settings.learning_rate)}, fixed`
    : "snr" in sched && sched.snr
      ? `Starts at ${num(t.settings.learning_rate)}. Halved when the training loss is not clearly falling over the latest
        ${sched.halve_after.toLocaleString("en")} epochs (signal-to-noise below ${sched.snr}), down to ${lowest}.`
      : `Starts at ${num(t.settings.learning_rate)}. Halved after ${sched.halve_after.toLocaleString("en")} epochs without
        improvement of the training loss, down to ${lowest}.${"raise" in sched && sched.raise ? ` Raised by
        ${Math.round(100 * (sched.raise - 1))}% while the loss is clearly falling, up to
        ${num(t.settings.learning_rate * (sched.max_factor ?? 1))}.` : ""}`;
  const stop = onTraining
    ? sched && "snr" in sched && sched.snr
      ? `When the training loss no longer falls over ${t.settings.patience.toLocaleString("en")} epochs at the lowest learning rate`
      : `After ${t.settings.patience.toLocaleString("en")} epochs without improvement of the training loss`
    : `After ${t.settings.patience.toLocaleString("en")} epochs without improvement on the held-out ${Math.round(100 * t.settings.validation_fraction)}%`;
  const row = (name: string, html: string) => `<tr><td>${name}</td><td>${html}</td></tr>`;
  $("settings").innerHTML = `<table class="settings">` + [
    row("Network", `${inputs.length} input${inputs.length > 1 ? "s" : ""} → ${layers.join(" → ")}. The output is the log-odds
      of dying within the year of age; there is no built-in age curve.`),
    row("Inputs", cap(inputs.map(inputName).join(", "))),
    row("Starting point", start),
    row("Loss", lossText(t)),
    t.settings.equal_sampling ? row("Sampling", "The same number of people from every source, spread evenly over birth decade × sex × income band.") : "",
    t.settings.min_pull ? row("Source weights", `Every source's pull is at least ${pct(t.settings.min_pull)}.`) : "",
    t.settings.equal_pull ? row("Source weights", "Equal pull for every source.") : "",
    row("Optimizer", t.settings.optimizer),
    row("Learning rate", rate),
    row("Stopping", `${stop}, or after ${num(t.settings.max_minutes)} minutes.`),
  ].join("") + `</table>`;
}
