// Checks that the in-browser network gives the same predictions as Python.
// Run:  node web/tests/predictor.test.ts      (Node 22.6+ runs TypeScript directly)
import { readdirSync, readFileSync } from "node:fs";
import { ageAtDeath, cohortAgeAtDeath, lifeExpectancy, periodAgeAtDeath, predictSurvival } from "../src/lib/predictor.ts";

let failed = 0;
// Every exported network (predictor.json, predictor_<id>.json)
const files = readdirSync(new URL("../src/data/", import.meta.url)).filter((f) => /^predictor(_\w+)?\.json$/.test(f));
for (const file of files) {
const data = JSON.parse(readFileSync(new URL(`../src/data/${file}`, import.meta.url), "utf8"));
console.log(`-- ${file} (${data.model_label})`);

for (const ref of data.references) {
  const person = { age: ref.age, sex: ref.sex ?? undefined, income: ref.income ?? undefined };
  const t0 = performance.now();
  const s = predictSurvival(data, person);
  const ms = performance.now() - t0;
  const maxDiff = Math.max(...s.map((v: number, i: number) => Math.abs(v - ref.survival[i])));
  const median = ageAtDeath(s, ref.age, 0.5);  // null: over half still alive at the last age
  const exp = lifeExpectancy(s, ref.age);
  const sameMedian = median === null || ref.median === null ? median === ref.median : Math.abs(median - ref.median) < 0.01;
  const ok = maxDiff < 1e-4 && sameMedian && Math.abs(exp - ref.expectancy) < 0.01;
  if (!ok) failed++;
  console.log(`${ok ? "OK  " : "FAIL"} age ${ref.age} sex ${ref.sex} income ${ref.income}: ` +
    `median ${median?.toFixed(3) ?? "beyond the last age"} (python ${ref.median}), expectancy ${exp.toFixed(3)} ` +
    `(python ${ref.expectancy}), max curve diff ${maxDiff.toExponential(1)}, ${ms.toFixed(0)} ms`);
}
for (const ref of data.trend_references) {
  const p = { sex: ref.sex ?? undefined, income: ref.income ?? undefined };
  const t0 = performance.now();
  const v = (ref.cohort ? cohortAgeAtDeath : periodAgeAtDeath)(data, p, ref.age, ref.year);
  const ms = performance.now() - t0;
  const ok = Math.abs(v - ref.age_at_death) < 0.01;
  if (!ok) failed++;
  console.log(`${ok ? "OK  " : "FAIL"} ${ref.cohort ? "cohort" : "period"}: age ${ref.age} sex ${ref.sex} income ${ref.income} year ${ref.year}: ` +
    `${v.toFixed(3)} (python ${ref.age_at_death}), ${ms.toFixed(1)} ms`);
}
}
process.exit(failed ? 1 : 0);
