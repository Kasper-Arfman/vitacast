// "Fit to the data" charts by sex, income and birth year: the observed death rate (dots, faint)
// next to the network's (dashed) for the same people. Used by the Training tab and Validation
// (Fit: the training people; Prediction: the test people). Data: training[_<id>].json,
// fit_by_group / fit_by_x (and *_test), written by scripts/train_neural.py and refresh_fit_charts.py.
import { COLORS, sig, DATA_OPACITY } from "./trainingReport";
import { lineChart } from "./linechart";

export type Pair = { observed: (number | null)[]; predicted: (number | null)[]; person_years?: number };
export type FitByGroup = { ages: number[]; sex?: Record<string, Pair>; income: Record<string, Pair>; birth_year: Record<string, Pair> };
export type ByX = { x: number[]; bands: string[]; observed: (number | null)[][]; predicted: (number | null)[][] };
export type Factor = "sex" | "income" | "birth_year";

const NOT_RECORDED = '<p class="note">Not recorded for this network: rerun scripts/refresh_fit_charts.py to see it.</p>';
const log = (v: number | null) => (v === null || v <= 0 ? null : Math.log10(v));
const yFormat = (v: number) => { const p = 10 ** v; return p >= 0.01 ? `${+(100 * p).toPrecision(2)}%` : `${sig(100 * p)}%`; };

// One factor by age: per group, data (dots, faint) and the network (dashed), in the group's colour
function groupsChart(ages: number[], groups: Record<string, Pair> | undefined): string {
  if (!groups) return NOT_RECORDED;
  const entries = Object.entries(groups).filter(([, g]) => g.observed.some((v) => v !== null));  // too small: no line
  // As on Pre-training: above 100 only a handful of person-years (shown as no data)
  const MAX_DATA_AGE = 100;
  const upTo100 = (y: (number | null)[]) => y.map((v, a) => (ages[a] > MAX_DATA_AGE ? null : v));
  const data = entries.map(([label, g], i) => ({ label: label.replace(/^born /, ""), y: upTo100(g.observed.map(log)),
    color: COLORS[i % COLORS.length], opacity: DATA_OPACITY, points: true }));
  // The network over every age: beyond the data, its extrapolation
  const lines = [...data,
    ...entries.map(([label, g], i) => ({ label: `${label}: network`, y: g.predicted.map(log),
      color: COLORS[i % COLORS.length], dashed: true, legend: false })),
  ];
  const all = lines.flatMap((l) => l.y).filter((v): v is number => v !== null);
  const yMin = Math.floor(Math.max(Math.min(...all), -5)), yMax = Math.min(0, Math.ceil(Math.max(...all)));
  // Shaded: ages without data in any group
  const firstData = Math.min(...data.map((l) => l.y.findIndex((v) => v !== null)).filter((i) => i >= 0));
  const lastData = Math.max(...data.map((l) => l.y.findLastIndex((v) => v !== null)));
  const shades = [...(firstData > 0 ? [{ from: ages[0], to: ages[firstData], label: "no data" }] : []),
                  ...(lastData < ages.length - 1 ? [{ from: ages[lastData + 1], to: ages[ages.length - 1], label: "no data" }] : [])];
  return lineChart(ages,
    lines.map((l) => ({ ...l, y: l.y.map((v) => (v === null ? null : Math.max(v, yMin))) })),
    { xLabel: "Age", yLabel: "Risk per year (log)", yMin, yMax, height: 360, yFormat, shades,
      yTicks: Array.from({ length: yMax - yMin + 1 }, (_, i) => yMin + i) });
}

// Income and birth year on the x axis, one line per age band: dots where they have enough
// person-years, the network dashed for the same people
const X_AXIS: Record<string, { label: string; ticks: number[]; min: number; max: number }> = {
  income: { label: "Household income (ratio to the poverty line; 5 = 5 or more)", ticks: [0, 1, 2, 3, 4, 5], min: 0, max: 5 },
  birth_year: { label: "Birth year", ticks: [1890, 1900, 1910, 1920, 1930, 1940, 1950, 1960, 1970, 1980, 1990, 2000], min: 1885, max: 2005 },
};
function byXChart(f: ByX | undefined, key: string): string {
  if (!f) return NOT_RECORDED;
  const ax = X_AXIS[key];
  const x = [ax.min, ...f.x, ax.max];  // the ends of the axis, without values
  const pad = (v: (number | null)[]) => [null, ...v.map(log), null];
  const lines = [
    ...f.bands.map((b, j) => ({ label: `age ${b}`, y: pad(f.observed[j]), color: COLORS[j % COLORS.length],
      opacity: DATA_OPACITY, points: true })),
    ...f.bands.map((b, j) => ({ label: `${b}: network`, y: pad(f.predicted[j]), color: COLORS[j % COLORS.length],
      dashed: true, legend: false })),
  ];
  const all = lines.flatMap((l) => l.y).filter((v): v is number => v !== null);
  const yMin = Math.floor(Math.max(Math.min(...all), -5)), yMax = Math.min(0, Math.ceil(Math.max(...all)));
  return lineChart(x, lines, { xLabel: ax.label, yLabel: "Risk per year (log)", yMin, yMax, height: 360, yFormat,
    xTicks: ax.ticks, yTicks: Array.from({ length: yMax - yMin + 1 }, (_, i) => yMin + i) });
}

// The chart of one factor: sex by age (fit_by_group), income and birth year on the x axis (fit_by_x)
export function fitChart(factor: Factor, byGroup: FitByGroup | undefined, byX: Record<string, ByX> | undefined): string {
  return factor === "sex" ? groupsChart(byGroup?.ages ?? [], byGroup?.sex) : byXChart(byX?.[factor], factor);
}
