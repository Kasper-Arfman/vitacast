// Line chart as an SVG string, for charts rendered in the browser.
import { esc } from "./barchart";

export interface Line {
  label: string;
  y: (number | null)[];  // null = no value (line breaks there)
  color: string;
  // Site convention: data solid, model fits dashed, the UNWPP tables (reference) dash-dot
  dashed?: boolean;
  dashdot?: boolean;
  opacity?: number;  // e.g. 0.5 for data lines under a model line
  connect?: boolean; // draw straight across missing values instead of breaking the line
  legend?: boolean;  // false: drawn, but not listed in the legend
  right?: boolean;   // plotted against the second (right) y axis, see opts.y2
  points?: boolean;  // data points: one dot per value instead of a line (connect is ignored)
}

// A shaded range between two curves, e.g. a model's 10-90% range (drawn under the lines)
export interface Band {
  label: string;
  lo: (number | null)[];
  hi: (number | null)[];
  color: string;
  opacity?: number;  // default 0.15
  legend?: boolean;
  edges?: boolean;   // thin dashed lines along both edges, in the band's colour
}

export function lineChart(x: number[], lines: Line[], opts: {
  xLabel?: string; yLabel?: string; yMax?: number; yMin?: number; yFormat?: (v: number) => string;
  markers?: { x: number; label: string }[]; height?: number;
  axisNote?: boolean;  // false: no "(left/right axis)" after the legend names (the colours tell)
  width?: number;  // in SVG units (default 760); drawn at 1:1 it keeps the text at its CSS size
  shades?: { from: number; to: number; label: string }[]; // grey bands, e.g. extrapolated ranges
  logX?: boolean;  // logarithmic x axis (x <= 0 is left out), e.g. epochs
  yTicks?: number[];  // gridlines at these y values (default: 5 evenly spaced)
  xTicks?: number[];  // x labels at these values (default: chosen from the range)
  xFormat?: (v: number) => string;  // x label text (default: the number as is; years must stay 2020, not 2,020)
  // Second y axis on the right, for lines with right: true (its own range, so only shapes compare)
  y2?: { min: number; max: number; label?: string; format?: (v: number) => string; color?: string };
  bands?: Band[];
  // Labels to the right of the plot at these heights (e.g. what each line's end means), pushed
  // apart so they never overlap. The chart gets endLabelWidth extra units on the right for them,
  // so the plot keeps its size: show the SVG that much wider (its width is 760 + endLabelWidth).
  endLabels?: { y: number; label: string; color?: string }[];
  endLabelWidth?: number;
  // Values marked on the plot: a dot at (x, y) with its label beside it (to the right, or left
  // near the right edge), on a white halo; labels pushed apart vertically so they never overlap
  pointLabels?: { x: number; y: number; label: string; color?: string }[];
} = {}): string {
  const { xLabel = "", yLabel = "", yMax = 1, yMin = 0, height = 320, markers = [], shades = [],
    yFormat = (v: number) => `${Math.round(v * 100)}%`, logX = false, y2 } = opts;
  const extra = opts.endLabels?.length ? opts.endLabelWidth ?? 90 : 0;
  const width = (opts.width ?? 760) + extra;
  const m = { top: 16, right: (y2 ? 60 : 20) + extra, bottom: 42, left: 64 };  // room for tick labels like 1372.5 and the axis title
  const iw = width - m.left - m.right, ih = height - m.top - m.bottom;
  const pos = logX ? x.filter((v) => v > 0) : x;
  const x0 = pos[0], x1 = pos[pos.length - 1];
  const sx = logX
    ? (v: number) => ((Math.log10(v) - Math.log10(x0)) / Math.max(Math.log10(x1 / x0), 1e-9)) * iw
    : (v: number) => ((v - x0) / Math.max(x1 - x0, 1)) * iw;
  const sy = (v: number) => ih - ((v - yMin) / (yMax - yMin)) * ih;
  const sy2 = (v: number) => (y2 ? ih - ((v - y2.min) / (y2.max - y2.min || 1)) * ih : sy(v));

  const yTicks = opts.yTicks ?? [0, 0.25, 0.5, 0.75, 1].map((f) => yMin + f * (yMax - yMin));
  // Ages and years: every 5 or 10. Larger ranges (e.g. epochs): a round step, ~10 ticks.
  // Log axis: 1, 2, 5 × every power of 10.
  const niceStep = (range: number) => {
    const raw = range / 10, mag = 10 ** Math.floor(Math.log10(raw));
    return [1, 2, 5, 10].map((f) => f * mag).find((s) => s >= raw)!;
  };
  const xTicks: number[] = opts.xTicks ? [...opts.xTicks] : [];
  if (opts.xTicks) { /* given */ } else if (logX) {
    for (let p = 10 ** Math.floor(Math.log10(x0)); p <= x1; p *= 10)
      for (const f of [1, 2, 5]) if (f * p >= x0 && f * p <= x1) xTicks.push(f * p);
  } else {
    const step = x1 - x0 > 130 ? niceStep(x1 - x0) : x1 - x0 > 40 ? 10 : 5;
    for (let t = Math.ceil(x0 / step) * step; t <= x1; t += step) xTicks.push(t);
  }

  const grid = yTicks.map((t) =>
    `<line x1="0" x2="${iw}" y1="${sy(t)}" y2="${sy(t)}" stroke="#e6e6e6"/>` +
    `<text x="-8" y="${sy(t)}" class="tick" text-anchor="end" dominant-baseline="middle">${yFormat(t)}</text>`).join("") +
    xTicks.map((t) => `<text x="${sx(t)}" y="${ih + 18}" class="tick" text-anchor="middle">${opts.xFormat ? opts.xFormat(t) : t}</text>`).join("") +
    // Right axis: ticks at the same heights as the left grid, in its own units (and colour)
    (y2 ? yTicks.map((t) => {
      const v = y2.min + ((t - yMin) / (yMax - yMin)) * (y2.max - y2.min);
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
    // label left of the line (near the left edge: right of it), so it is never cut off at the right
    (sx(mk.x) > 100 ? `<text x="${sx(mk.x) - 4}" y="12" class="mark" text-anchor="end">${esc(mk.label)}</text>`
      : `<text x="${sx(mk.x) + 4}" y="12" class="mark">${esc(mk.label)}</text>`)).join("");

  // Bands: one closed shape per unbroken stretch where both edges have a value
  const bandSvg = (opts.bands ?? []).map((b) => {
    const runs: number[][] = [];
    let run: number[] = [];
    x.forEach((xv, i) => {
      if (b.lo[i] == null || b.hi[i] == null || (logX && xv <= 0)) { if (run.length) runs.push(run); run = []; }
      else run.push(i);
    });
    if (run.length) runs.push(run);
    return runs.map((r) => {
      const top = r.map((i) => `${sx(x[i]).toFixed(1)},${sy(b.hi[i]!).toFixed(1)}`);
      const bottom = r.slice().reverse().map((i) => `${sx(x[i]).toFixed(1)},${sy(b.lo[i]!).toFixed(1)}`);
      const edge = (pts: string[]) => `<path d="M${pts.join("L")}" fill="none" stroke="${b.color}" stroke-width="1"` +
        ` stroke-dasharray="4 3"/>`;
      return `<path d="M${[...top, ...bottom].join("L")}Z" fill="${b.color}" fill-opacity="${b.opacity ?? 0.15}" stroke="none">` +
        `<title>${esc(b.label)}</title></path>` + (b.edges ? edge(top) + edge(bottom) : "");
    }).join("");
  }).join("");

  const paths = lines.map((l) => {
    if (l.points) return `<g fill="${l.color}"${l.opacity !== undefined ? ` fill-opacity="${l.opacity}"` : ""}>` +
      `<title>${esc(l.label)}</title>` + l.y.map((v, i) => (v === null || (logX && x[i] <= 0) ? "" :
        `<circle cx="${sx(x[i]).toFixed(1)}" cy="${(l.right ? sy2(v) : sy(v)).toFixed(1)}" r="2.6"/>`)).join("") + "</g>";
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
    `<text transform="translate(-52,${ih / 2}) rotate(-90)" class="axis" text-anchor="middle">${esc(yLabel)}</text>` +
    (y2?.label ? `<text transform="translate(${iw + 52},${ih / 2}) rotate(90)" class="axis" text-anchor="middle"` +
      `${y2.color ? ` style="fill:${y2.color}"` : ""}>${esc(y2.label)}</text>` : "");

  const bandLegend = (opts.bands ?? []).filter((b) => b.legend !== false).map((b) =>
    `<span><i style="background:${b.color};opacity:${Math.min(1, 2.5 * (b.opacity ?? 0.15))}"></i>${esc(b.label)}</span>`).join("");
  const legend = `<div class="legend">${bandLegend}${lines.filter((l) => l.legend !== false).map((l) =>
    `<span><i style="background:${l.color};opacity:${l.opacity ?? 1}${l.points ? ";border-radius:50%" : ""}"></i>${esc(l.label)}${y2 && opts.axisNote !== false ? (l.right ? " (right axis)" : " (left axis)") : ""}</span>`).join("")}</div>`;

  // End labels: in height order, each at least GAP below the previous, then shifted back up
  // as a block if the last one ran past the bottom
  const GAP = 13;
  const ends = (opts.endLabels ?? []).map((e) => ({ ...e, at: sy(e.y) })).sort((a, b) => a.at - b.at);
  ends.forEach((e, i) => { if (i && e.at < ends[i - 1].at + GAP) e.at = ends[i - 1].at + GAP; });
  const over = ends.length ? ends[ends.length - 1].at - ih : 0;
  if (over > 0) ends.forEach((e) => { e.at -= over; });
  const endSvg = ends.map((e) =>
    `<text x="${iw + 8}" y="${e.at.toFixed(1)}" class="mark" dominant-baseline="middle"` +
    `${e.color ? ` style="fill:${e.color}"` : ""}>${esc(e.label)}</text>`).join("");

  const pts = (opts.pointLabels ?? []).map((pl) => ({ ...pl, px: sx(pl.x), py: sy(pl.y), at: sy(pl.y) }))
    .sort((a, b) => a.py - b.py);
  pts.forEach((pl, i) => { if (i && pl.at < pts[i - 1].at + GAP) pl.at = pts[i - 1].at + GAP; });
  const pOver = pts.length ? pts[pts.length - 1].at - (ih - 4) : 0;
  if (pOver > 0) pts.forEach((pl) => { pl.at -= pOver; });
  const pointSvg = pts.map((pl) => {
    const left = pl.px > iw - 60, tx = pl.px + (left ? -7 : 7);
    return `<circle cx="${pl.px.toFixed(1)}" cy="${pl.py.toFixed(1)}" r="3" fill="${pl.color ?? "#13294d"}" stroke="#fff" stroke-width="1"/>` +
      `<text x="${tx.toFixed(1)}" y="${pl.at.toFixed(1)}" class="point-label" dominant-baseline="middle"` +
      ` text-anchor="${left ? "end" : "start"}" paint-order="stroke" stroke="#fff" stroke-width="3"` +
      ` style="fill:${pl.color ?? "#13294d"}">${esc(pl.label)}</text>`;
  }).join("");

  return legend + `<svg viewBox="0 0 ${width} ${height}" role="img">` +
    `<g transform="translate(${m.left},${m.top})">${shade}${grid}${bandSvg}${marks}${paths}${axes}${endSvg}${pointSvg}</g></svg>`;
}
