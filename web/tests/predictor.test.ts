// Checks that the in-browser network gives the same predictions as Python.
// Run:  node web/tests/predictor.test.ts      (Node 22.6+ runs TypeScript directly)
import { readFileSync } from "node:fs";
import { ageAtDeath, lifeExpectancy, predictSurvival } from "../src/lib/predictor.ts";

const data = JSON.parse(readFileSync(new URL("../src/data/predictor.json", import.meta.url), "utf8"));
let failed = 0;

for (const ref of data.references) {
  const person = { age: ref.age, sex: ref.sex ?? undefined, income: ref.income ?? undefined };
  const t0 = performance.now();
  const s = predictSurvival(data, person);
  const ms = performance.now() - t0;
  const maxDiff = Math.max(...s.map((v: number, i: number) => Math.abs(v - ref.survival[i])));
  const median = ageAtDeath(s, ref.age, 0.5)!;
  const exp = lifeExpectancy(s, ref.age);
  const ok = maxDiff < 1e-4 && Math.abs(median - ref.median) < 0.01 && Math.abs(exp - ref.expectancy) < 0.01;
  if (!ok) failed++;
  console.log(`${ok ? "OK  " : "FAIL"} age ${ref.age} sex ${ref.sex} income ${ref.income}: ` +
    `median ${median.toFixed(3)} (python ${ref.median}), expectancy ${exp.toFixed(3)} ` +
    `(python ${ref.expectancy}), max curve diff ${maxDiff.toExponential(1)}, ${ms.toFixed(0)} ms`);
}
process.exit(failed ? 1 : 0);
