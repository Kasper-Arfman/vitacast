// The trained survival network, evaluated in the browser. Mirrors the Python code:
// HazardNet.forward (vitacast/neural.py) and the averaging in scripts/export_predictor.py.
// Self-contained (no imports) so it can also be tested directly with Node.

export interface PredictorData {
  current_year: number;
  age_min: number; age_max: number;
  features: string[];                 // ["birth_decade", "male", "income_poverty_ratio"]
  feature_mean: number[]; feature_std: number[];
  age_center: number; age_scale: number;
  base_logit: number[];               // fixed offset per age bin (0: no built-in age curve)
  layers: { W: number[][]; b: number[] }[];  // Linear layers; ReLU between them
  sex_counts: number[];               // [women, men] in the training data: weights if sex unknown
  income_deciles: number[];           // incomes averaged over if income unknown
}

const SEXES = ["Female", "Male"] as const;

export interface Person {
  age: number;                // age in whole years, today or in `birthYear + age`
  birthYear?: number;         // default: this year - age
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

/** Survival from `age` (inclusive, = 1) to age_max. Sex not provided: women and men weighted by
 *  their numbers in the training data. Income not provided: average of the survival curves at
 *  the 10 income deciles of the training participants. */
export function predictSurvival(d: PredictorData, p: Person): number[] {
  const birthDecade = (p.birthYear ?? d.current_year - p.age) / 10;
  const k0 = p.age - d.age_min;
  const n = d.age_max - p.age + 1;
  const total = new Float64Array(n);
  let weight = 0;

  const incomes = p.income === undefined ? d.income_deciles : [p.income];
  for (let male = 0; male < 2; male++) {
    if (p.sex !== undefined && p.sex !== SEXES[male]) continue;
    const w = d.sex_counts[male] / incomes.length;
    for (const income of incomes) {
      const h = hazards(d, standardise(d, [birthDecade, male, income]));
      let s = 1;
      total[0] += w;
      for (let k = 1; k < n; k++) {
        s *= 1 - h[k0 + k - 1];
        total[k] += w * s;
      }
      weight += w;
    }
  }
  return Array.from(total, (v) => v / weight);
}

/** The network's own inputs, standardised, picked by name from [birth decade, male, income]: all
 *  three for most networks, none for an age-only one (it then ignores sex, income and birth year). */
const NAMES = ["birth_decade", "male", "income_poverty_ratio"];
const standardise = (d: PredictorData, raw: number[]) =>
  d.features.map((f, i) => (raw[NAMES.indexOf(f)] - d.feature_mean[i]) / d.feature_std[i]);

/** Expected age at death at `age` in calendar `year`, PERIOD style: every later age at that
 *  year's risk (as official life tables do). Unknown income: yearly death probability averaged
 *  over the income deciles. Unknown sex = average of women and men. */
export function periodAgeAtDeath(d: PredictorData, p: Omit<Person, "age">, age: number, year: number): number {
  const t = new Trends(d, p.income);
  const sexes = p.sex ? [p.sex] : (["Female", "Male"] as const);
  return sexes.reduce((s, sex) => s + t.period(sex, age, year), 0) / sexes.length;
}

/** Expected age at death at `age` in calendar `year`, COHORT style: follows this person's own
 *  life, each later age at the risk of the year they reach it (so future improvements count,
 *  as the model extrapolates them). Same conventions for unknown sex and income. */
export function cohortAgeAtDeath(d: PredictorData, p: Omit<Person, "age">, age: number, year: number): number {
  const t = new Trends(d, p.income);
  const sexes = p.sex ? [p.sex] : (["Female", "Male"] as const);
  return sexes.reduce((s, sex) => s + t.cohort(sex, age, year), 0) / sexes.length;
}

/** Period and cohort expected age at death for one sex, from hazard rows per birth year that are
 *  computed once and cached (a page asks for many ages and years). Unknown income: the row is
 *  the yearly death probability averaged over the income deciles (as a group's death rate). */
export class Trends {
  private rows = new Map<string, Float64Array>();
  private d: PredictorData;
  private income?: number;
  constructor(d: PredictorData, income?: number) { this.d = d; this.income = income; }

  /** Hazard per age bin for someone of this sex born in `birthYear`. */
  private row(sex: "Female" | "Male", birthYear: number): Float64Array {
    const key = `${sex}${birthYear}`;
    let h = this.rows.get(key);
    if (!h) {
      const { d, income } = this;
      const incomes = income === undefined ? d.income_deciles : [income];
      const male = sex === "Male" ? 1 : 0;
      const sum = new Float64Array(d.base_logit.length);
      for (const inc of incomes) {
        const hi = hazards(d, standardise(d, [birthYear / 10, male, inc]));
        for (let k = 0; k < sum.length; k++) sum[k] += hi[k] / incomes.length;
      }
      h = sum;
      this.rows.set(key, h);
    }
    return h;
  }

  private expected(age: number, hazardAtAge: (a: number) => number): number {
    const d = this.d;
    let s = 1, area = 0;
    for (let k = age - d.age_min; k < d.base_logit.length; k++) {
      const next = s * (1 - hazardAtAge(d.age_min + k));
      area += (s + next) / 2;
      s = next;
    }
    return age + area;
  }

  /** Probability of dying before the next birthday, at `age` in calendar `year`. */
  hazard(sex: "Female" | "Male", age: number, year: number): number {
    return this.row(sex, year - age)[age - this.d.age_min];
  }

  period(sex: "Female" | "Male", age: number, year: number): number {
    return this.expected(age, (a) => this.row(sex, year - a)[a - this.d.age_min]);
  }

  cohort(sex: "Female" | "Male", age: number, year: number): number {
    const h = this.row(sex, year - age);
    return this.expected(age, (a) => h[a - this.d.age_min]);
  }

  /** Cohort survival of someone this age in `year`, added (times `weight`) into `into`, indexed
   *  by age from age_min to age_max: 1 up to their current age, then their own life's risks. */
  addCohortSurvival(into: Float64Array, weight: number, sex: "Female" | "Male", age: number, year: number) {
    const d = this.d, h = this.row(sex, year - age);
    let s = 1;
    for (let k = 0; k < into.length; k++) {
      into[k] += weight * s;
      if (d.age_min + k >= age && k < h.length) s *= 1 - h[k];
    }
  }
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
