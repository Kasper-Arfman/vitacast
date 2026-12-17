// L-curves (Compare and Training tabs): accuracy against how much a network assumes, one point per
// network, joined in order of its knob. Linear axes, so CrossEnt (knob 0) is an ordinary point.
export type LPt = { name: string; label: string; x: number; y: number; color: string; off?: boolean };  // off: not on the line

// Points blue; the setting meant for use (or the network shown) green
export const POINT_COLOR = "#13294d";
export const CHOSEN_COLOR = "#3a8f6b";

const dec = (step: number) => Math.max(0, -Math.floor(Math.log10(step)));
const niceTicks = (lo: number, hi: number, n = 5) => {
  const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((f) => f * mag).find((s) => s >= raw)!;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-12; t += step) out.push(+t.toFixed(10));
  return { ticks: out, step };
};

// Log axis ticks: every power of 10 in [lo, hi] (log10 values), with 2x and 5x when it spans few decades
const logTicks = (lo: number, hi: number) => {
  const mult = hi - lo < 3 ? [1, 2, 5] : [1];
  const out: number[] = [];
  for (let k = Math.floor(lo); k <= Math.ceil(hi); k++)
    for (const f of mult) { const v = Math.log10(f) + k; if (v >= lo - 1e-9 && v <= hi + 1e-9) out.push(v); }
  return out;
};
const logLabel = (v: number) => { const x = 10 ** v; return x >= 1 ? String(Math.round(x)) : String(+x.toPrecision(1)); };

/** The chart as an SVG string. flipX: larger x to the left (so "assumes less" is on the left).
 *  logX / logY: logarithmic axis (values must be > 0), e.g. for the classic log-log L-curve. */
export const lCurveSvg = (pts: LPt[], xLabel: string, xName: string, flipX = false, yLabel = "Reduced Loss",
                          logX = false, logY = false, yName = "cross-entropy", tilt = false) => {
  // tilt: point labels at 20 degrees, rising to the upper right (no overlaps where points crowd);
  // the plot then leaves room above and to the right for them
  const fx = (v: number) => (logX ? Math.log10(v) : v);
  const fy = (v: number) => (logY ? Math.log10(v) : v);
  const W = 760, H = 380, m = { top: tilt ? 45 : 20, right: tilt ? 110 : 30, bottom: 56, left: 70 };
  const iw = W - m.left - m.right, ih = H - m.top - m.bottom;
  const span = (v: number[]) => { const lo = Math.min(...v), hi = Math.max(...v), pad = (hi - lo || Math.abs(hi) * 0.01 || 1) * 0.15;
    return [lo - pad, hi + pad]; };
  const [x0, x1] = span(pts.map((p) => fx(p.x))), [y0, y1] = span(pts.map((p) => fy(p.y)));
  // sx takes a data value; on a log axis the tick positions (already log10) go through sxl
  const sxl = (v: number) => (flipX ? (x1 - v) / (x1 - x0) : (v - x0) / (x1 - x0)) * iw;
  // syl: position of an axis value (log10 on a log axis); sy: of a data value
  const syl = (v: number) => ih - ((v - y0) / (y1 - y0)) * ih;
  const sx = (v: number) => sxl(fx(v)), sy = (v: number) => syl(fy(v));
  const nt = niceTicks(x0, x1);
  const xt = logX ? logTicks(x0, x1).map((v) => ({ pos: sxl(v), text: logLabel(v) }))
    : nt.ticks.map((t) => ({ pos: sxl(t), text: t.toFixed(dec(nt.step)) }));
  const nty = niceTicks(y0, y1);
  const yt = logY ? logTicks(y0, y1).map((v) => ({ pos: syl(v), text: logLabel(v) }))
    : nty.ticks.map((t) => ({ pos: syl(t), text: t.toFixed(dec(nty.step)) }));
  const grid = yt.map((t) => `<line x1="0" x2="${iw}" y1="${t.pos}" y2="${t.pos}" stroke="#e6e6e6" class="grid"/>` +
      `<text x="-8" y="${t.pos}" class="tick" text-anchor="end" dominant-baseline="middle">${t.text}</text>`).join("") +
    xt.map((t) => `<line x1="${t.pos}" x2="${t.pos}" y1="${ih}" y2="${ih + 4}" stroke="#999"/>` +
      `<text x="${t.pos}" y="${ih + 18}" class="tick" text-anchor="middle">${t.text}</text>`).join("");
  // axis lines: along the bottom and the left of the plot
  const axisLines = `<line x1="0" x2="${iw}" y1="${ih}" y2="${ih}" stroke="#999"/>` +
    `<line x1="0" x2="0" y1="0" y2="${ih}" stroke="#999"/>`;
  const path = pts.filter((p) => !p.off).map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join("");
  // Tilted labels where points crowd (a linear λ-curve): the lowest point's label goes below it, and
  // the others move up just enough to run clear of each other (line: height of a label's baseline at x = 0).
  // A label that would end up far from its point is left out (hovering the point still names it)
  const SLOPE = Math.tan(Math.PI / 9), GAP = 17;
  const near = (p: LPt, q: LPt) => Math.abs(sx(q.x) - sx(p.x)) < 70;
  const line = (p: LPt) => sy(p.y) - 6 + SLOPE * sx(p.x);
  const low = pts.reduce((a, p) => (sy(p.y) > sy(a.y) ? p : a), pts[0]);
  const below = pts.some((q) => q !== low && Math.abs(sx(q.x) - sx(low.x)) < 25 && Math.abs(sy(q.y) - sy(low.y)) < GAP) ? low : null;
  const labelY = new Map<LPt, number>();
  for (const p of pts.filter((p) => p !== below).sort((a, b) => line(b) - line(a))) {
    let at = line(p);
    for (const [q, y] of labelY) if (near(p, q)) at = Math.min(at, y + SLOPE * sx(q.x) - GAP);
    if (line(p) - at < 30) labelY.set(p, at - SLOPE * sx(p.x));
  }
  const dots = pts.map((p) => {
    const right = sx(p.x) < iw * 0.7;
    const label = tilt && p !== below && !labelY.has(p) ? ""
      : tilt && p === below
      ? `<text x="${sx(p.x) + 6}" y="${sy(p.y) + 20}" class="pt" style="fill:${p.color}" text-anchor="start">${p.label}</text>`
      : tilt
      ? `<text x="${sx(p.x) + 6}" y="${labelY.get(p)}" class="pt" style="fill:${p.color}" text-anchor="start"` +
        ` transform="rotate(-20 ${sx(p.x) + 6} ${labelY.get(p)})">${p.label}</text>`
      : `<text x="${sx(p.x) + (right ? 9 : -9)}" y="${sy(p.y) - 8}" class="pt" style="fill:${p.color}" text-anchor="${right ? "start" : "end"}">${p.label}</text>`;
    return `<circle cx="${sx(p.x)}" cy="${sy(p.y)}" r="5" fill="${p.color}"><title>${p.name}: ${yName} ${p.y.toFixed(4)}, ${xName} ${p.x.toFixed(3)}</title></circle>` + label;
  }).join("");
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="L-curve"><g transform="translate(${m.left},${m.top})">${grid}${axisLines}` +
    `<path d="${path}" fill="none" stroke="#13294d" stroke-width="1.5" stroke-dasharray="5 4"/>${dots}` +
    `<text x="${iw / 2}" y="${ih + 46}" class="axis" text-anchor="middle">${xLabel}</text>` +
    `<text transform="translate(-54,${ih / 2}) rotate(-90)" class="axis" text-anchor="middle">${yLabel}</text>` +
    `</g></svg>`;
};

/** The λ-curve's x: the typical (root mean square) bend of the log-odds. The stored curvature is the
 *  mean SQUARED bend (what Regu penalises); squared, CrossEnt's bends dwarf all others on a linear axis. */
export const typicalBend = (curvature: number) => Math.sqrt(curvature);
export const BEND_NAME = "typical bend (root of the curvature)";
// The λ-curve's x axis (Regu penalises curvature)
export const LAMBDA_X_LABEL = "← assumes less     Curvature (squared bend of the log-odds, log scale)";
export const LAMBDA_Y_LABEL = "Cross-entropy, training data";
// The T-curve's x axis (MaxEnt rewards entropy; the axis runs right to left)
export const T_X_LABEL = "← assumes less     Entropy over the input space (nats)";

/** The λ-curve's points as excess cross-entropy: each network's training cross-entropy minus the
 *  lowest on the curve (normally CrossEnt, λ = 0). On a log axis the corner shows; the reference
 *  itself (excess 0) cannot be drawn there and is named under the chart instead. */
export function excess<P extends { name: string; y: number }>(pts: P[]): { pts: P[]; ref: P | undefined } {
  const ref = pts.reduce<P | undefined>((a, p) => (!a || p.y < a.y ? p : a), undefined);
  if (!ref) return { pts: [], ref };
  return { pts: pts.filter((p) => p !== ref).map((p) => ({ ...p, y: p.y - ref.y })).filter((p) => p.y > 0), ref };
}
export const refNote = (ref: { name: string; y: number } | undefined) =>
  ref ? `<p class="note ref">Reference (excess 0, not drawn on the log axis): ${ref.name}, training cross-entropy ${ref.y.toFixed(4)}.</p>` : "";
