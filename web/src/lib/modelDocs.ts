// Model descriptions for the Models tab: one Markdown file per model in web/src/models/.
// Frontmatter: label (tab name), order (tab position). Body: ## Description, ## Minimizes,
// ## Architecture, ## Remarks. {{name}} placeholders are filled in from PLACEHOLDERS below.
import { settings as s, temperatures } from "./trainingSettings";
import { FEATURE_COUNT, HIDDEN } from "./network";

const inputs = FEATURE_COUNT + 1;  // the features + age
const parameters = (inputs + 1) * HIDDEN + (HIDDEN + 1) * HIDDEN + HIDDEN + 1;

/** Values for the {{placeholders}} in the model files. */
const PLACEHOLDERS: Record<string, string> = {
  learning_rate: String(s.learning_rate),
  patience: s.patience.toLocaleString("en"),
  max_minutes: String(s.max_minutes),
  maxent_points: (s.maxent_points ?? 0).toLocaleString("en"),
  temperatures: temperatures.map((T) => `T = ${T}`).join(", "),
  data_weighting: s.population_weights
    ? "Weighted to the US population: every survey person-year counts for the Americans of its age band and sex it stands for."
    : "Every data source steers the network equally.",
  // Size of our network (src/vitacast/neural.py, HazardNet), read from the exported weights.
  inputs: String(inputs),
  hidden: String(HIDDEN),
  parameters: parameters.toLocaleString("en"),
};

function fill(html: string, file: string): string {
  return html
    .replace(/\{\{(\w+)\}\}/g, (_, name: string) => {
      if (!(name in PLACEHOLDERS)) throw new Error(`${file}: unknown placeholder {{${name}}}`);
      return PLACEHOLDERS[name];
    });
}

type MdModule = { frontmatter: { label?: string; order?: number }; compiledContent: () => string | Promise<string> };
const files = import.meta.glob<MdModule>("../models/*.md", { eager: true });

export interface ModelDoc { id: string; label: string; html: string }

export async function modelDocs(): Promise<ModelDoc[]> {
  const docs = await Promise.all(Object.entries(files).map(async ([path, mod]) => {
    const name = path.split("/").pop()!.replace(/\.md$/, "");
    const label = mod.frontmatter.label ?? name;
    return {
      // "2. Prediction" -> "prediction": the tab's address (/vitacast/model/#prediction)
      id: label.replace(/^\d+\.\s*/, "").toLowerCase().replace(/[^a-z0-9]+/g, "-"),
      label,
      order: mod.frontmatter.order ?? Infinity,
      html: fill(await mod.compiledContent(), path),
    };
  }));
  return docs.sort((a, b) => a.order - b.order || a.label.localeCompare(b.label))
    .map(({ id, label, html }) => ({ id, label, html }));
}
