// The trained networks the site can run, and the user's choice (remembered across tabs).
// Every web/src/data/predictor*.json is a model (written by scripts/export_predictor.py);
// whichever exist are offered, the standard one (predictor.json) first.
import type standard from "../data/predictor.json";
import type { PredictorData } from "./predictor";

type Data = PredictorData & typeof standard;
export type Model = { id: string; label: string; data: Data };

// Trained networks kept on disk but left off the whole site (their files stay; remove an id
// here to show it again)
export const HIDDEN_IDS = new Set(["regu_0.0003", "regu_0.003", "regu_0.03",
  // Combined: only the chosen T and λ (both_0.01_0.3) is shown; the other T's were its T-curve
  "both_0.001_0.3", "both_0.03_0.3", "both_0.1_0.3", "both_0.3_0.3", "both_1_0.3"]);
/** An evaluation.json entry belongs to a hidden network (its model_file is "<id>:<stamp>") */
export const hiddenEval = (m: { model_file?: string }) => HIDDEN_IDS.has((m.model_file ?? "").split(":")[0]);

const files = import.meta.glob<Data>("../data/predictor*.json", { eager: true, import: "default" });
// Max-entropy temperature from the label ("... T=0.01)"); the standard network has T = 0
// Regu (regularised, "λ=...") after them, by lambda
const temperature = (label: string) => label.startsWith("Both") ? 2e6 : label.startsWith("Regu")
  ? 1e6 + +(label.match(/λ=([\d.e-]+)/)?.[1] ?? 0) : +(label.match(/T=([\d.e-]+)/)?.[1] ?? 0);
export const MODELS: Model[] = Object.values(files)
  .map((d) => ({ id: d.model_id ?? "standard", label: d.model_label ?? "CrossEnt", data: d }))
  .filter((m) => !HIDDEN_IDS.has(m.id))
  .sort((a, b) => temperature(a.label) - temperature(b.label));  // standard first, then by increasing T

const KEY = "vitacast-model";
export function chosenModel(): Model {
  const id = localStorage.getItem(KEY);
  return MODELS.find((m) => m.id === id) ?? MODELS[0];
}

// ---- Model families. Only one setting per family is meant for use (CHOSEN); the others exist to
// draw the T- and λ-curves on Compare. The picker: a family box, and next to it a box with the
// family's settings (the chosen one marked and picked by default).
export const FAMILIES = [
  { key: "crossent", label: "CrossEnt", match: (id: string) => id === "standard" },
  { key: "maxent", label: "MaxEnt", match: (id: string) => id === "maxent" || id.startsWith("maxent_") },
  { key: "regu", label: "Regularized", match: (id: string) => id.startsWith("regu_") },
  { key: "both", label: "Combined", match: (id: string) => id.startsWith("both_") },
];
// The family we recommend: marked "(best)" in the model boxes
export const BEST_FAMILY = "both";
export const CHOSEN: Record<string, string> = { maxent: "maxent_0.01", regu: "regu_0.3", both: "both_0.01_0.3" };
export const isChosen = (id: string) => Object.values(CHOSEN).includes(id);
const familyOf = (id: string) => FAMILIES.find((f) => f.match(id)) ?? FAMILIES[0];
/** The name shown for a network: its family (CrossEnt, MaxEnt, Regularized, Combined) */
export const familyName = (id: string | undefined) => familyOf(id ?? "standard").label;
// The setting from the id: maxent = T 0.1, maxent_<T>, regu_<λ>, both_<T>_<λ>
const setting = (id: string): { text: string; sort: number } => {
  if (id === "maxent") return { text: "T = 0.1", sort: 0.1 };
  const [kind, a, b] = id.split("_");
  if (kind === "maxent") return { text: `T = ${a}`, sort: +a };
  if (kind === "regu") return b === "age" ? { text: `λ = ${a}, age too`, sort: +a + 1e-9 }
    : b === "curv" ? { text: `λ = ${a}, curvature`, sort: +a + 2e-9 } : { text: `λ = ${a}`, sort: +a };
  if (kind === "both") return { text: `T = ${a}, λ = ${b}`, sort: +a * 1e3 + +b };
  return { text: "", sort: 0 };
};

/** Two boxes: family (`first`) and its setting (a box added right after it, hidden for CrossEnt).
 *  ids: the model ids this page has. Remembers the choice across tabs; calls onChange(id).
 *  chosenMark: the word after the chosen setting ("chosen"; Forecast says "best"). */
export function modelPicker(first: HTMLSelectElement, ids: string[], onChange: (id: string) => void,
                            chosenMark = "chosen"): string {
  const second = document.createElement("select");
  second.className = first.className;
  // Astro scopes a page's styles with data-astro-cid-* attributes: copy them, so the page's
  // select style applies to this script-made box too
  for (const a of Array.from(first.attributes))
    if (a.name.startsWith("data-astro-cid")) second.setAttribute(a.name, a.value);
  second.setAttribute("aria-label", "Setting");
  second.style.minWidth = "160px";
  first.insertAdjacentElement("afterend", second);
  first.style.minWidth = "160px";
  const fams = FAMILIES.filter((f) => ids.some(f.match));
  first.innerHTML = fams.map((f) => `<option value="${f.key}">${f.label}${f.key === BEST_FAMILY ? " (best)" : ""}</option>`).join("");
  const fill = (key: string) => {
    const f = FAMILIES.find((x) => x.key === key)!;
    const opts = ids.filter(f.match).sort((a, b) => setting(a).sort - setting(b).sort);
    second.innerHTML = opts.map((id) => `<option value="${id}">${setting(id).text}${id === CHOSEN[key] ? ` (${chosenMark})` : ""}</option>`).join("");
    second.hidden = key === "crossent";
    return opts;
  };
  // The URL names the model shown (?model=<family> for its chosen setting, or ?model=<id>), so a
  // link can open a page on a given model and the address always matches the page
  const toUrl = (id: string) => {
    const f = familyOf(id).key;
    const url = new URL(location.href);
    url.searchParams.set("model", CHOSEN[f] === id || (f === "crossent" && id === "standard") ? f : id);
    try { history.replaceState(null, "", url); } catch { /* e.g. a page opened from disk */ }
  };
  const fromUrl = (p: string | null): string | null => {
    if (!p) return null;
    if (ids.includes(p)) return p;
    const f = FAMILIES.find((x) => x.key === p);
    const opts = f ? ids.filter(f.match) : [];
    return opts.includes(CHOSEN[p]) ? CHOSEN[p] : opts[0] ?? null;
  };
  const pick = (id: string) => { localStorage.setItem(KEY, id); toUrl(id); onChange(id); };
  const stored = localStorage.getItem(KEY);
  const linked = fromUrl(new URLSearchParams(location.search).get("model"));
  const start = linked ?? (stored && ids.includes(stored) ? stored : ids.includes("standard") ? "standard" : ids[0]);
  if (linked) localStorage.setItem(KEY, linked);  // a linked model becomes the choice on the other tabs too
  toUrl(start);
  first.value = familyOf(start).key;
  fill(first.value);
  second.value = start;
  first.addEventListener("change", () => {
    const opts = fill(first.value);
    const id = opts.includes(CHOSEN[first.value]) ? CHOSEN[first.value] : opts[0];
    second.value = id;
    pick(id);
  });
  second.addEventListener("change", () => pick(second.value));
  return start;
}

/** A <select> (plus its setting box) for the predictor models; calls onChange(model). */
export function modelSelect(el: HTMLSelectElement, onChange: (m: Model) => void, chosenMark = "chosen"): Model {
  const id = modelPicker(el, MODELS.map((m) => m.id), (id) => onChange(MODELS.find((m) => m.id === id)!), chosenMark);
  return MODELS.find((m) => m.id === id)!;
}
