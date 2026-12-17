// The trained networks the site can run, and the user's choice (remembered across tabs).
// Every web/src/data/predictor*.json is a model (written by scripts/export_predictor.py);
// whichever exist are offered, the standard one (predictor.json) first.
import type standard from "../data/predictor.json";
import type { PredictorData } from "./predictor";

type Data = PredictorData & typeof standard;
export type Model = { id: string; label: string; data: Data };

// Trained networks kept on disk but left off the whole site (their files stay; remove an id
// here to show it again)
export const HIDDEN_IDS = new Set(["regu_0.0003", "regu_0.003", "regu_0.03", "regu_0.3",
  // Combined: only the chosen setting, T = 0.01 and λ = 0.1 (the λ = 0.3 ones were its T-curve)
  "both_0.001_0.3", "both_0.01_0.3", "both_0.03_0.3", "both_0.1_0.3", "both_0.3_0.3", "both_1_0.3", "both_0.01_0.01"]);
/** An evaluation.json entry belongs to a hidden network (its model_file is "<id>:<stamp>") */
export const hiddenEval = (m: { model_file?: string }) => HIDDEN_IDS.has((m.model_file ?? "").split(":")[0]);

const files = import.meta.glob<Data>("../data/predictor*.json", { eager: true, import: "default" });
// The order of the Models tab (1-4): CrossEnt, Regu by λ, MaxEnt by T, Both (values read from the label)
const order = (label: string) => label.startsWith("Both") ? 2e6 : label.startsWith("MaxEnt")
  ? 1e6 + +(label.match(/T=([\d.e-]+)/)?.[1] ?? 0) : +(label.match(/λ=([\d.e-]+)/)?.[1] ?? 0);
export const MODELS: Model[] = Object.values(files)
  .map((d) => ({ id: d.model_id ?? "standard", label: d.model_label ?? "CrossEnt", data: d }))
  .filter((m) => !HIDDEN_IDS.has(m.id))
  .sort((a, b) => order(a.label) - order(b.label));  // standard first

const KEY = "vitacast-model";
export function chosenModel(): Model {
  const id = localStorage.getItem(KEY);
  return MODELS.find((m) => m.id === id) ?? MODELS.find((m) => m.id === defaultId(MODELS.map((x) => x.id)))!;
}

// ---- Model families. Only one setting per family is meant for use (CHOSEN); the others exist to
// draw the T- and λ-curves on Compare. The picker: a family box, and next to it a box with the
// family's settings (the chosen one marked and picked by default).
// Order as numbered on the Models tab: 1. Fit, 2. Prediction, 3. Assumption, 4. Combined.
export const FAMILIES = [
  { key: "crossent", label: "CrossEnt", match: (id: string) => id === "standard" },
  { key: "regu", label: "Regularized", match: (id: string) => id.startsWith("regu_") },
  { key: "maxent", label: "MaxEnt", match: (id: string) => id === "maxent" || id.startsWith("maxent_") },
  { key: "both", label: "Combined", match: (id: string) => id.startsWith("both_") },
];
// The family we recommend: marked "(best)" in the model boxes
export const BEST_FAMILY = "both";
export const CHOSEN: Record<string, string> = { crossent: "standard", maxent: "maxent_0.01", regu: "regu_0.01", both: "both_0.01_0.1" };
/** The model shown until the visitor picks one: the best family at its chosen setting */
export const defaultId = (ids: string[]) =>
  [CHOSEN[BEST_FAMILY], "standard"].find((id) => ids.includes(id)) ?? ids[0];
export const isChosen = (id: string) => Object.values(CHOSEN).includes(id);
const familyOf = (id: string) => FAMILIES.find((f) => f.match(id)) ?? FAMILIES[0];
/** The name shown for a network: its family (CrossEnt, MaxEnt, Regularized, Combined) */
export const familyName = (id: string | undefined) => familyOf(id ?? "standard").label;
// The setting from the id: standard (CrossEnt: one setting), maxent = T 0.1, maxent_<T>, regu_<λ>, both_<T>_<λ>
const setting = (id: string): { text: string; sort: number } => {
  if (id === "standard") return { text: "", sort: 0 };
  if (id === "maxent") return { text: "T = 0.1", sort: 0.1 };
  const [kind, a, b] = id.split("_");
  if (kind === "maxent") return { text: `T = ${a}`, sort: +a };
  if (kind === "regu") return b === "age" ? { text: `λ = ${a}, age too`, sort: +a + 1e-9 }
    : b === "curv" ? { text: `λ = ${a}, curvature`, sort: +a + 2e-9 } : { text: `λ = ${a}`, sort: +a };
  if (kind === "both") return { text: `T = ${a}, λ = ${b}`, sort: +a * 1e3 + +b };
  return { text: "", sort: 0 };
};
/** The name of a network's setting within its family, e.g. "λ = 0.3" or "from scratch" */
export const settingText = (id: string) => setting(id).text;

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
    second.hidden = opts.length < 2;  // a family with one setting needs no box
    return opts;
  };
  // The URL names the model shown (?model=<family> for its chosen setting, or ?model=<id>), so a
  // link can open a page on a given model and the address always matches the page
  const toUrl = (id: string) => {
    const f = familyOf(id).key;
    const url = new URL(location.href);
    // "maxent" is both a family and the id of MaxEnt T = 0.1: in the URL that network is "maxent_0.1"
    url.searchParams.set("model", CHOSEN[f] === id ? f : id === "maxent" ? "maxent_0.1" : id);
    try { history.replaceState(null, "", url); } catch { /* e.g. a page opened from disk */ }
  };
  const fromUrl = (p: string | null): string | null => {
    if (!p) return null;
    if (p === "maxent_0.1" && ids.includes("maxent")) return "maxent";
    const f = FAMILIES.find((x) => x.key === p);
    if (!f && ids.includes(p)) return p;  // a family name means its chosen setting (also "maxent")
    const opts = f ? ids.filter(f.match) : [];
    return opts.includes(CHOSEN[p]) ? CHOSEN[p] : opts[0] ?? null;
  };
  // Elements with data-family-note="<family>" (Forecast: a line describing each family): the chosen family's shown
  const notes = (id: string) => document.querySelectorAll<HTMLElement>("[data-family-note]")
    .forEach((el) => (el.hidden = el.dataset.familyNote !== familyOf(id).key));
  const pick = (id: string) => { localStorage.setItem(KEY, id); toUrl(id); notes(id); onChange(id); };
  const stored = localStorage.getItem(KEY);
  const linked = fromUrl(new URLSearchParams(location.search).get("model"));
  // A stored setting this page does not offer (Forecast: chosen settings only): its family's chosen one
  const start = linked ?? (stored && ids.includes(stored) ? stored : (stored && fromUrl(familyOf(stored).key)) || defaultId(ids));
  if (linked) localStorage.setItem(KEY, linked);  // a linked model becomes the choice on the other tabs too
  toUrl(start);
  notes(start);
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

/** A <select> (plus its setting box) for the predictor models; calls onChange(model).
 *  chosenOnly: only each family's chosen setting, so no setting box (Forecast) */
export function modelSelect(el: HTMLSelectElement, onChange: (m: Model) => void, chosenMark = "chosen",
                            chosenOnly = false): Model {
  const ids = MODELS.map((m) => m.id).filter((id) => !chosenOnly || isChosen(id));
  const id = modelPicker(el, ids, (id) => onChange(MODELS.find((m) => m.id === id)!), chosenMark);
  return MODELS.find((m) => m.id === id)!;
}
