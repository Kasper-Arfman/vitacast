// Grouped bar chart as an SVG string, for query results rendered in the browser.
// categories: x-axis labels; series: one entry per bar colour, values aligned with categories.

export interface Series {
  name: string;
  values: (number | null)[];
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

export function groupedBarChart(categories: string[], series: Series[], height = 300): string {
  const width = 760;
  const m = { top: 16, right: 10, bottom: 34, left: 50 };
  const innerW = width - m.left - m.right;
  const innerH = height - m.top - m.bottom;

  const all = series.flatMap((s) => s.values.filter((v): v is number => v !== null));
  const ticks = niceTicks(Math.max(0, ...all));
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
      const color = COLORS[si % COLORS.length];
      return `<rect x="${x + 1}" y="${y(v)}" width="${Math.max(barW - 2, 1)}" height="${innerH - y(v)}" rx="2" fill="${color}">` +
        `<title>${esc(s.name)} · ${esc(c)}: ${v}</title></rect>` +
        (showValues ? `<text x="${x + barW / 2}" y="${y(v) - 4}" class="value" text-anchor="middle">${v}</text>` : "");
    }).join("");
    const label = ci % labelEvery === 0
      ? `<text x="${ci * band + band / 2}" y="${innerH + 18}" class="tick" text-anchor="middle">${esc(c)}</text>` : "";
    return rects + label;
  }).join("");

  const legend = series.length > 1
    ? `<div class="legend">${series.map((s, i) =>
        `<span><i style="background:${COLORS[i % COLORS.length]}"></i>${esc(s.name)}</span>`).join("")}</div>`
    : "";

  return legend +
    `<svg viewBox="0 0 ${width} ${height}" role="img"><g transform="translate(${m.left},${m.top})">${grid}${bars}</g></svg>`;
}
