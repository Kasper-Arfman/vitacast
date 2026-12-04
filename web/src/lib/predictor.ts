// The trained survival network, evaluated in the browser. Mirrors the Python code:
// HazardNet.forward (vitacast/neural.py) and the averaging in scripts/export_predictor.py.
// Self-contained (no imports) so it can also be tested directly with Node.

export interface PredictorData {
  current_year: number;
  age_min: number; age_max: number;
  features: string[];                 // ["birth_decade", "male", "income_poverty_ratio", "income_known"]
  feature_mean: number[]; feature_std: number[];
  age_center: number; age_scale: number;
  base_logit: number[];               // Gompertz start curve, one per age bin
  layers: { W: number[][]; b: number[] }[];  // Linear layers; ReLU between them
  population: { male: number[]; income: number[]; count: number[] };
}

export interface Person {
  age: number;                // age today (whole years)
  sex?: "Female" | "Male";    // undefined = not provided
  income?: number;            // income-to-poverty ratio; undefined = not provided
}

const relu = (v: number) => (v > 0 ? v : 0);

/** Hazard per age bin for one standardised feature vector. */
function hazards(d: PredictorData, x: number[]): Float64Array {
  const [L1, L2, L3] = d.layers;
  const nBins = d.base_logit.length;
  // First layer: the feature part is the same for every age; only the age column changes.
  const fixed = L1.W.map((row, j) => L1.b[j] + x.reduce((s, xi, i) => s + row[i] * xi, 0));
  const ageW = L1.W.map((row) => row[x.length]);
  const h = new Float64Array(nBins);
  const h1 = new Float64Array(fixed.length), h2 = new Float64Array(L2.b.length);
  for (let k = 0; k < nBins; k++) {
    const a = (d.age_min + k - d.age_center) / d.age_scale;
    for (let j = 0; j < h1.length; j++) h1[j] = relu(fixed[j] + ageW[j] * a);
    for (let j = 0; j < h2.length; j++) {
      let s = L2.b[j];
      const w = L2.W[j];
      for (let i = 0; i < h1.length; i++) s += w[i] * h1[i];
      h2[j] = relu(s);
    }
    let z = L3.b[0];
    for (let i = 0; i < h2.length; i++) z += L3.W[0][i] * h2[i];
    h[k] = 1 / (1 + Math.exp(-(d.base_logit[k] + z)));
  }
  return h;
}

/** Survival from `age` (inclusive, = 1) to age_max, averaging over the training population for
 *  every input that is not provided. */
export function predictSurvival(d: PredictorData, p: Person): number[] {
  const birthDecade = (d.current_year - p.age) / 10;
  const k0 = p.age - d.age_min;
  const n = d.age_max - p.age + 1;
  const total = new Float64Array(n);
  let weight = 0;

  const { male, income, count } = d.population;
  for (let r = 0; r < count.length; r++) {
    if (p.sex !== undefined && male[r] !== (p.sex === "Male" ? 1 : 0)) continue;
    const raw = [birthDecade, male[r], p.income ?? income[r], 1];  // population rows: income known
    const x = raw.map((v, i) => (v - d.feature_mean[i]) / d.feature_std[i]);
    const h = hazards(d, x);
    let s = 1;
    total[0] += count[r];
    for (let k = 1; k < n; k++) {
      s *= 1 - h[k0 + k - 1];
      total[k] += count[r] * s;
    }
    weight += count[r];
  }
  return Array.from(total, (v) => v / weight);
}

/** Survival from `age` for an age-only hazard curve (the life table). */
export function survivalFromHazard(d: PredictorData, hazard: number[], age: number): number[] {
  const out = [1];
  for (let k = age - d.age_min; k < hazard.length; k++) out.push(out[out.length - 1] * (1 - hazard[k]));
  return out;
}

/** Age by which a fraction q has died (linear interpolation); null if not reached by age_max. */
export function ageAtDeath(survival: number[], age: number, q: number): number | null {
  for (let k = 1; k < survival.length; k++) {
    if (survival[k] <= 1 - q) {
      const s0 = survival[k - 1], s1 = survival[k];
      return age + k - 1 + (s0 - (1 - q)) / Math.max(s0 - s1, 1e-12);
    }
  }
  return null;
}

/** Expected age at death: trapezoid area under the survival curve. */
export function lifeExpectancy(survival: number[], age: number): number {
  let area = 0;
  for (let k = 1; k < survival.length; k++) area += (survival[k] + survival[k - 1]) / 2;
  return age + area;
}
