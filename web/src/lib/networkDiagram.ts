// The network every model shares (src/vitacast/neural.py, HazardNet): inputs → two hidden layers
// → the yearly risk of dying, as an SVG string, so page text can place it with {{diagram}}
// (see content/models/intro.md). Layer size read from the exported weights (lib/network.ts).
import { HIDDEN } from "./network";

const INPUTS = ["Birth year", "Sex", "Income", "Age"];
const W = 640, H = 190, ROW_H = 38, TOP = (H - ROW_H * INPUTS.length) / 2 + ROW_H / 2;
const IN_X = 70, L1_X = 250, L2_X = 400, OUT_X = 560;
const BOX = { w: 96, h: 120 };
const iy = (i: number) => TOP + i * ROW_H;

const STYLE = `
  .net { width: 100%; max-width: 640px; height: auto; display: block; margin: 8px auto 4px; }
  .net .edge { stroke: #8a94a8; stroke-width: 1.3; }
  .net .input { fill: #eef1f6; stroke: #13294d; stroke-width: 1; }
  .net .layer { fill: #fff; stroke: #13294d; stroke-width: 1.5; }
  .net .output { fill: #13294d; }
  .net text { text-anchor: middle; dominant-baseline: middle; fill: #13294d; font-family: system-ui, sans-serif; }
  .net .label { font-size: 13px; font-weight: 600; }
  .net .big { font-size: 22px; font-weight: 700; }
  .net .small { font-size: 12px; }
  .net .light { fill: #fff; }`;

export function networkDiagram(): string {
  const mid = H / 2;
  const edges = INPUTS.map((_, i) =>
    `<line x1="${IN_X + 52}" y1="${iy(i)}" x2="${L1_X - BOX.w / 2}" y2="${mid}" class="edge"/>`).join("");
  const inputs = INPUTS.map((name, i) =>
    `<rect x="${IN_X - 52}" y="${iy(i) - 13}" width="104" height="26" rx="13" class="input"/>` +
    `<text x="${IN_X}" y="${iy(i)}" class="label">${name}</text>`).join("");
  const layers = [L1_X, L2_X].map((x) =>
    `<rect x="${x - BOX.w / 2}" y="${mid - BOX.h / 2}" width="${BOX.w}" height="${BOX.h}" rx="10" class="layer"/>` +
    `<text x="${x}" y="${mid - 10}" class="big">${HIDDEN}</text>` +
    `<text x="${x}" y="${mid + 14}" class="small">neurons</text>` +
    `<text x="${x}" y="${mid + 32}" class="small">ReLU</text>`).join("");
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Network: inputs, two hidden layers, output" class="net">` +
    `<style>${STYLE}</style>` +
    `<defs><marker id="net-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">` +
    `<path d="M0,0 L10,5 L0,10 z" fill="#8a94a8"/></marker></defs>` +
    edges +
    `<line x1="${L1_X + BOX.w / 2}" y1="${mid}" x2="${L2_X - BOX.w / 2 - 2}" y2="${mid}" class="edge" marker-end="url(#net-arrow)"/>` +
    `<line x1="${L2_X + BOX.w / 2}" y1="${mid}" x2="${OUT_X - 62}" y2="${mid}" class="edge" marker-end="url(#net-arrow)"/>` +
    inputs + layers +
    `<rect x="${OUT_X - 60}" y="${mid - 30}" width="130" height="60" rx="10" class="output"/>` +
    `<text x="${OUT_X + 5}" y="${mid - 8}" class="label light">Risk of dying</text>` +
    `<text x="${OUT_X + 5}" y="${mid + 12}" class="small light">this year (0–1)</text>` +
    `</svg>`;
}
