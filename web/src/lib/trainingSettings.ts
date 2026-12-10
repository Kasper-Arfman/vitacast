// Training settings and the trained MaxEnt temperatures, for the model descriptions
// (from the training records written by scripts/train_neural.py).
import t from "../data/training.json";

export const settings = t.settings;

const runs = Object.values(import.meta.glob<{ maxent_T?: number }>("../data/training*.json",
  { eager: true, import: "default" }));
export const temperatures: number[] =
  [...new Set(runs.map((r) => r.maxent_T ?? 0).filter((T) => T > 0))].sort((a, b) => a - b);
