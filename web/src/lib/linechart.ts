// Line chart as an SVG string, for charts rendered in the browser.
import { esc } from "./barchart";

export interface Line {
  label: string;
  y: (number | null)[];  // null = no value (line breaks there)
  color: string;
  // Site convention: data solid, model fits dashed, the UN tables (reference) dash-dot
  dashed?: boolean;
  dashdot?: boolean;
  opacity?: number;  // e.g. 0.5 for data lines under a model line
  connect?: boolean; // draw straight across missing values instead of breaking the line
  legend?: boolean;  // false: drawn, but not listed in the legend
  right?: boolean;   // plotted against the second (right) y axis, see opts.y2
}

export function lineChart(x: number[], lines: Line[], opts: {
  xLabel?: string; yLabel?: string; yMax?: number; yMin?: number; yFormat?: (v: number) => string;
  markers?: { x: number; label: string }[]; height?: number;
  shades?: { from: number; to: number; label: string }[]; // grey bands, e.g. extrapolated ranges
  logX?: boolean;  // logarithmic x axis (x <= 0 is left out), e.g. epochs
  // Second y axis on the right, for lines with right: true (its own range, so only shapes compare)
  y2?: { min: number; max: number; label?: string; format?: (v: number) => string; color?: string };
} = {}): string {
  const { xLabel = "", yLabel = "", yMax = 1, yMin = 0, height = 320, markers = [], shades = [],
    yFormat = (v: number) => `${Math.round(v * 100)}%`, logX = false, y2 } = opts;
  const width = 760;
  const m = { top: 16, right: y2 ? 60 : 20, bottom: 42, left: 54 };
  const iw = width - m.left - m.right, ih = height - m.top - m.bottom;
  const pos = logX ? x.filter((v) => v > 0) : x;
  const x0 = pos[0], x1 = pos[pos.length - 1];
  const sx = logX
    ? (v: number) => ((Math.log10(v) - Math.log10(x0)) / Math.max(Math.log10(x1 / x0), 1e-9)) * iw
    : (v: number) => ((v - x0) / Math.max(x1 - x0, 1)) * iw;
  const sy = (v: number) => ih - ((v - yMin) / (yMax - yMin)) * ih;
  const sy2 = (v: number) => (y2 ? ih - ((v - y2.min) / (y2.max - y2.min || 1)) * ih : sy(v));

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => yMin + f * (yMax - yMin));
  // Ages and years: every 5 or 10. Larger ranges (e.g. epochs): a round step, ~10 ticks.
  // Log axis: 1, 2, 5 × every power of 10.
  const niceStep = (range: number) => {
    const raw = range / 10, mag = 10 ** Math.floor(Math.log10(raw));
    return [1, 2, 5, 10].map((f) => f * mag).find((s) => s >= raw)!;
  };
  const xTicks: number[] = [];
  if (logX) {
    for (let p = 10 ** Math.floor(Math.log10(x0)); p <= x1; p *= 10)
      for (const f of [1, 2, 5]) if (f * p >= x0 && f * p <= x1) xTicks.push(f * p);
  } else {
    const step = x1 - x0 > 130 ? niceStep(x1 - x0) : x1 - x0 > 40 ? 10 : 5;
    for (let t = Math.ceil(x0 / step) * step; t <= x1; t += step) xTicks.push(t);
  }

  const grid = yTicks.map((t) =>
    `<line x1="0" x2="${iw}" y1="${sy(t)}" y2="${sy(t)}" stroke="#e6e6e6"/>` +
    `<text x="-8" y="${sy(t)}" class="tick" text-anchor="end" dominant-baseline="middle">${yFormat(t)}</text>`).join("") +
    xTicks.map((t) => `<text x="${sx(t)}" y="${ih + 18}" class="tick" text-anchor="middle">${t}</text>`).join("") +
    // Right axis: ticks at the same heights as the left grid, in its own units (and colour)
    (y2 ? [0, 0.25, 0.5, 0.75, 1].map((f) => {
      const v = y2.min + f * (y2.max - y2.min);
      return `<text x="${iw + 8}" y="${sy2(v)}" class="tick" text-anchor="start" dominant-baseline="middle"` +
        `${y2.color ? ` style="fill:${y2.color}"` : ""}>${(y2.format ?? yFormat)(v)}</text>`;
    }).join("") : "");

  const shade = shades.filter((b) => b.to > b.from).map((b) => {
    const a = sx(Math.max(b.from, x0)), z = sx(Math.min(b.to, x1));
    return `<rect x="${a}" y="0" width="${z - a}" height="${ih}" fill="#f1f1f1"/>` +
      `<text x="${(a + z) / 2}" y="${ih - 8}" class="mark" text-anchor="middle">${esc(b.label)}</text>`;
  }).join("");

  const marks = markers.filter((mk) => !logX || mk.x > 0).map((mk) =>
    `<line x1="${sx(mk.x)}" x2="${sx(mk.x)}" y1="0" y2="${ih}" stroke="#999" stroke-dasharray="3 3"/>` +
    `<text x="${sx(mk.x) + 4}" y="12" class="mark">${esc(mk.label)}</text>`).join("");

  const paths = lines.map((l) => {
    let d = "", pen = false;
    l.y.forEach((v, i) => {
      if (logX && x[i] <= 0) { pen = false; return; }
      if (v === null) { if (!l.connect) pen = false; return; }
      d += `${pen ? "L" : "M"}${sx(x[i]).toFixed(1)},${(l.right ? sy2(v) : sy(v)).toFixed(1)}`;
      pen = true;
    });
    return `<path d="${d}" fill="none" stroke="${l.color}" stroke-width="2.4"` +
      `${l.dashdot ? ' stroke-dasharray="9 4 2 4"' : l.dashed ? ' stroke-dasharray="6 4"' : ""}${l.opacity !== undefined ? ` stroke-opacity="${l.opacity}"` : ""}>` +
      `<title>${esc(l.label)}</title></path>`;
  }).join("");

  const axes =
    `<text x="${iw / 2}" y="${ih + 36}" class="axis" text-anchor="middle">${esc(xLabel)}</text>` +
    `<text transform="translate(-42,${ih / 2}) rotate(-90)" class="axis" text-anchor="middle">${esc(yLabel)}</text>` +
    (y2?.label ? `<text transform="translate(${iw + 52},${ih / 2}) rotate(90)" class="axis" text-anchor="middle"` +
      `${y2.color ? ` style="fill:${y2.color}"` : ""}>${esc(y2.label)}</text>` : "");

  const legend = `<div class="legend">${lines.filter((l) => l.legend !== false).map((l) =>
    `<span><i style="background:${l.color};opacity:${l.opacity ?? 1}"></i>${esc(l.label)}${y2 ? (l.right ? " (right axis)" : " (left axis)") : ""}</span>`).join("")}</div>`;

  return legend + `<svg viewBox="0 0 ${width} ${height}" role="img">` +
    `<g transform="translate(${m.left},${m.top})">${shade}${grid}${marks}${paths}${axes}</g></svg>`;
}
