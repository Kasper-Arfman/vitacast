// Grouped bar chart as an SVG string, for query results rendered in the browser.
// categories: x-axis labels; series: one entry per bar colour, values aligned with categories.

export interface Series {
  name: string;
  values: (number | null)[];
  color?: string;  // default: the palette, by order
}

const COLORS = ["#13294d", "#e07a2e", "#3a8f6b", "#8e5bb5", "#c94f6d", "#4f9fc9", "#9a8a3a", "#666"];

export const esc = (s: unknown) =>
  String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

function niceTicks(max: number): number[] {
  if (max <= 0) return [0, 1];
  const mag = 10 ** Math.floor(Math.log10(max));
  const r = max / mag;
  const step = mag * (r > 5 ? 2 : r > 2 ? 1 : 0.5);
  const top = Math.ceil(max / step) * step;
  return Array.from({ length: Math.round(top / step) + 1 }, (_, i) => +(i * step).toFixed(10));
}

/** Axis titles: x under the categories, y along the value axis, series as the legend's title. */
export interface AxisLabels {
  x?: string;
  y?: string;
  series?: string;
  /** an extra x label one step past the last category (e.g. ages 0-119 end on "120") */
  xEnd?: string;
}

/** A "\n" in a category name starts a new line under the axis.
 *  yMax: fixed top of the value axis (so charts compared side by side keep one scale); default from the data. */
export function groupedBarChart(categories: string[], series: Series[], labels: AxisLabels = {}, height = 320, yMax?: number): string {
  const width = 760;
  const m = { top: 16, right: labels.xEnd !== undefined ? 22 : 10, bottom: (labels.x ? 52 : 34) + 16 * (Math.max(...categories.map((c) => c.split("\n").length)) - 1), left: labels.y ? 70 : 50 };
  const innerW = width - m.left - m.right;
  const innerH = height - m.top - m.bottom;

  const all = series.flatMap((s) => s.values.filter((v): v is number => v !== null));
  const ticks = niceTicks(Math.max(yMax ?? 0, ...(yMax === undefined ? all : [])));
  const top = ticks[ticks.length - 1];
  const y = (v: number) => innerH - (Math.max(v, 0) / top) * innerH;

  const band = innerW / Math.max(categories.length, 1);
  const groupW = band * 0.8;
  const barW = groupW / Math.max(series.length, 1);
  const showValues = categories.length * series.length <= 24;
  // Thin out x labels when there are many categories.
  const labelEvery = [1, 2, 5, 10, 20, 50].find((k) => categories.length / k <= 16) ?? 100;

  const grid = ticks.map((t) =>
    `<line x1="0" x2="${innerW}" y1="${y(t)}" y2="${y(t)}" stroke="#e6e6e6"/>` +
    `<text x="-8" y="${y(t)}" class="tick" text-anchor="end" dominant-baseline="middle">${t}</text>`).join("");

  const bars = categories.map((c, ci) => {
    const x0 = ci * band + (band - groupW) / 2;
    const rects = series.map((s, si) => {
      const v = s.values[ci];
      if (v === null || v === undefined) return "";
      const x = x0 + si * barW;
      const color = s.color ?? COLORS[si % COLORS.length];
      return `<rect x="${x + 1}" y="${y(v)}" width="${Math.max(barW - 2, 1)}" height="${innerH - y(v)}" rx="2" fill="${color}">` +
        `<title>${esc(s.name)} · ${esc(c)}: ${v}</title></rect>` +
        (showValues ? `<text x="${x + barW / 2}" y="${y(v) - 4}" class="value" text-anchor="middle">${v}</text>` : "");
    }).join("");
    const label = ci % labelEvery === 0
      ? `<text x="${ci * band + band / 2}" y="${innerH + 18}" class="tick" text-anchor="middle">${c.split("\n").map((line, li) =>
          `<tspan x="${ci * band + band / 2}" dy="${li ? 16 : 0}">${esc(line)}</tspan>`).join("")}</text>` : "";
    return rects + label;
  }).join("") +
    (labels.xEnd !== undefined && categories.length % labelEvery === 0
      ? `<text x="${categories.length * band + band / 2}" y="${innerH + 18}" class="tick" text-anchor="middle">${esc(labels.xEnd)}</text>` : "");

  const axes =
    (labels.x ? `<text x="${innerW / 2}" y="${innerH + 42}" class="axis-label" text-anchor="middle">${esc(labels.x)}</text>` : "") +
    (labels.y ? `<text transform="translate(${-m.left + 16},${innerH / 2}) rotate(-90)" class="axis-label" text-anchor="middle">${esc(labels.y)}</text>` : "");

  const legend = series.length > 1
    ? `<div class="legend">${labels.series ? `<b>${esc(labels.series)}:</b>` : ""}${series.map((s, i) =>
        `<span><i style="background:${s.color ?? COLORS[i % COLORS.length]}"></i>${esc(s.name)}</span>`).join("")}</div>`
    : "";

  return legend +
    `<svg viewBox="0 0 ${width} ${height}" role="img"><g transform="translate(${m.left},${m.top})">${grid}${bars}${axes}</g></svg>`;
}
