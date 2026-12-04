// Line chart as an SVG string, for charts rendered in the browser.
import { esc } from "./barchart";

export interface Line {
  label: string;
  y: number[];
  color: string;
  dashed?: boolean;
}

export function lineChart(x: number[], lines: Line[], opts: {
  xLabel?: string; yLabel?: string; yMax?: number; yFormat?: (v: number) => string;
  markers?: { x: number; label: string }[]; height?: number;
  shades?: { from: number; to: number; label: string }[]; // grey bands, e.g. extrapolated ranges
} = {}): string {
  const { xLabel = "", yLabel = "", yMax = 1, height = 320, markers = [], shades = [],
    yFormat = (v: number) => `${Math.round(v * 100)}%` } = opts;
  const width = 760;
  const m = { top: 16, right: 20, bottom: 42, left: 54 };
  const iw = width - m.left - m.right, ih = height - m.top - m.bottom;
  const x0 = x[0], x1 = x[x.length - 1];
  const sx = (v: number) => ((v - x0) / Math.max(x1 - x0, 1)) * iw;
  const sy = (v: number) => ih - (v / yMax) * ih;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * yMax);
  const step = x1 - x0 > 40 ? 10 : 5;
  const xTicks: number[] = [];
  for (let t = Math.ceil(x0 / step) * step; t <= x1; t += step) xTicks.push(t);

  const grid = yTicks.map((t) =>
    `<line x1="0" x2="${iw}" y1="${sy(t)}" y2="${sy(t)}" stroke="#e6e6e6"/>` +
    `<text x="-8" y="${sy(t)}" class="tick" text-anchor="end" dominant-baseline="middle">${yFormat(t)}</text>`).join("") +
    xTicks.map((t) => `<text x="${sx(t)}" y="${ih + 18}" class="tick" text-anchor="middle">${t}</text>`).join("");

  const shade = shades.filter((b) => b.to > b.from).map((b) => {
    const a = sx(Math.max(b.from, x0)), z = sx(Math.min(b.to, x1));
    return `<rect x="${a}" y="0" width="${z - a}" height="${ih}" fill="#f1f1f1"/>` +
      `<text x="${(a + z) / 2}" y="${ih - 8}" class="mark" text-anchor="middle">${esc(b.label)}</text>`;
  }).join("");

  const marks = markers.map((mk) =>
    `<line x1="${sx(mk.x)}" x2="${sx(mk.x)}" y1="0" y2="${ih}" stroke="#999" stroke-dasharray="3 3"/>` +
    `<text x="${sx(mk.x) + 4}" y="12" class="mark">${esc(mk.label)}</text>`).join("");

  const paths = lines.map((l) => {
    const d = l.y.map((v, i) => `${i ? "L" : "M"}${sx(x[i]).toFixed(1)},${sy(v).toFixed(1)}`).join("");
    return `<path d="${d}" fill="none" stroke="${l.color}" stroke-width="2.4"` +
      `${l.dashed ? ' stroke-dasharray="6 4"' : ""}><title>${esc(l.label)}</title></path>`;
  }).join("");

  const axes =
    `<text x="${iw / 2}" y="${ih + 36}" class="axis" text-anchor="middle">${esc(xLabel)}</text>` +
    `<text transform="translate(-42,${ih / 2}) rotate(-90)" class="axis" text-anchor="middle">${esc(yLabel)}</text>`;

  const legend = `<div class="legend">${lines.map((l) =>
    `<span><i style="background:${l.color}${l.dashed ? ";opacity:0.6" : ""}"></i>${esc(l.label)}</span>`).join("")}</div>`;

  return legend + `<svg viewBox="0 0 ${width} ${height}" role="img">` +
    `<g transform="translate(${m.left},${m.top})">${shade}${grid}${marks}${paths}${axes}</g></svg>`;
}
