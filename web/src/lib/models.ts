// The trained networks the site can run, and the user's choice (remembered across tabs).
// Every web/src/data/predictor*.json is a model (written by scripts/export_predictor.py);
// whichever exist are offered, the standard one (predictor.json) first.
import type standard from "../data/predictor.json";
import type { PredictorData } from "./predictor";

type Data = PredictorData & typeof standard;
export type Model = { id: string; label: string; data: Data };

const files = import.meta.glob<Data>("../data/predictor*.json", { eager: true, import: "default" });
// Max-entropy temperature from the label ("... T=0.01)"); the standard network has T = 0
const temperature = (label: string) => +(label.match(/T=([\d.e-]+)/)?.[1] ?? 0);
export const MODELS: Model[] = Object.values(files)
  .map((d) => ({ id: d.model_id ?? "standard", label: d.model_label ?? "Neural network", data: d }))
  .sort((a, b) => temperature(a.label) - temperature(b.label));  // standard first, then by increasing T

const KEY = "vitacast-model";
export function chosenModel(): Model {
  const id = localStorage.getItem(KEY);
  return MODELS.find((m) => m.id === id) ?? MODELS[0];
}

/** Fill a <select> with the models; calls onChange(model) when the user picks another. */
export function modelSelect(el: HTMLSelectElement, onChange: (m: Model) => void): Model {
  el.innerHTML = MODELS.map((m) => `<option value="${m.id}">${m.label}</option>`).join("");
  const current = chosenModel();
  el.value = current.id;
  el.addEventListener("change", () => {
    localStorage.setItem(KEY, el.value);
    onChange(MODELS.find((m) => m.id === el.value)!);
  });
  return current;
}
