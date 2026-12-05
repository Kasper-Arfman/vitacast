// Tables available in the Explore tab, with their pivot dimensions and measures.

export interface ExploreTable {
  id: string;                  // DuckDB table name
  file: string;                // Parquet file under /vitacast/files/
  label: string;
  dims: string[];
  measures: { id: string; label: string; sql: string }[];
  defaults: { rows: string; cols: string; measure: string };
  filter?: { column: string; label: string; default: string };  // optional single-value filter
  description: string;
}

const ex = (age: number) => ({
  id: `e${age}`, label: `Life expectancy at ${age} (years)`, sql: `round(avg(life_expectancy_at_${age}), 2)`,
});

export const TABLES: ExploreTable[] = [
  {
    id: "participants",
    file: "participants.parquet",
    label: "NHANES participants (individuals)",
    dims: ["age_group", "sex", "ethnicity", "education", "died", "cause_of_death", "cycle", "region"],
    measures: [
      { id: "count", label: "Participants", sql: "count(*)" },
      { id: "deaths", label: "Deaths", sql: "sum(died::INT)" },
      { id: "rate", label: "Death rate (%)", sql: "round(100 * avg(died::INT), 1)" },
      { id: "age", label: "Mean age", sql: "round(avg(age), 1)" },
      { id: "fu", label: "Mean follow-up (months)", sql: "round(avg(followup_months), 1)" },
    ],
    defaults: { rows: "age_group", cols: "cycle", measure: "count" },
    description:
      "One row per adult NHANES participant: cycle, region, age, age_topcoded, age_group, sex, " +
      "ethnicity, education, income_poverty_ratio, died, followup_months, cause_of_death. Empty cells " +
      "(NULL) mean missing: education is only asked of adults 20+, cause of death only exists for " +
      "those who died. Adults only: NCHS does not link participants under 18 to death records.",
  },
  {
    id: "nhis",
    file: "nhis.parquet",
    label: "NHIS participants (individuals)",
    dims: ["age_group", "sex", "died", "cause_of_death", "survey_year", "age_topcoded"],
    measures: [
      { id: "count", label: "Participants", sql: "count(*)" },
      { id: "deaths", label: "Deaths", sql: "sum(died::INT)" },
      { id: "rate", label: "Death rate (%)", sql: "round(100 * avg(died::INT), 1)" },
      { id: "age", label: "Mean age", sql: "round(avg(age), 1)" },
      { id: "fu", label: "Mean follow-up (years)", sql: "round(avg(followup_years), 1)" },
      { id: "income", label: "Mean income (× poverty line)", sql: "round(avg(income_poverty_ratio), 2)" },
    ],
    defaults: { rows: "age_group", cols: "survey_year", measure: "count" },
    description:
      "National Health Interview Survey 1997-2018, one row per adult linked to death records " +
      "(follow-up to 2019): survey_year, age (85 = 85 or older: age_topcoded), age_group, sex, " +
      "income_poverty_ratio (midpoint of the survey's income band; NULL = unknown), died, " +
      "followup_years, cause_of_death. Training leaves out ages 85+ and unknown income.",
  },
  {
    id: "life_expectancy",
    file: "life_expectancy.parquet",
    label: "UN life tables (countries & regions)",
    dims: ["year", "sex", "location", "loc_type"],
    measures: [ex(0), ex(20), ex(40), ex(65), ex(80),
      { id: "infant", label: "Infant mortality (%)", sql: "round(100 * avg(infant_mortality), 2)" }],
    defaults: { rows: "year", cols: "sex", measure: "e0" },
    filter: { column: "location", label: "Location", default: "World" },
    description:
      "UN World Population Prospects 2024, one row per location, year (1950-2023) and sex: " +
      "location, loc_type (country, region, income group, ...), iso3, year, sex, " +
      "life_expectancy_at_0/20/40/65/80 (remaining years of life at that age, not age at death) and " +
      "infant_mortality (probability of dying before age 1).",
  },
];
