// Datasets available in the Data tab (the training data), with their pivot dimensions and measures.

export interface ExploreTable {
  id: string;                  // DuckDB table name
  file: string;                // Parquet file under /vitacast/files/
  label: string;
  dims: string[];
  measures: { id: string; label: string; sql: string }[];
  defaults: { rows: string; cols: string; measure: string };
  filter?: { column: string; label: string; default: string };  // required: one value must be picked
}

export const TABLES: ExploreTable[] = [
  {
    id: "participants",
    file: "participants.parquet",
    label: "NHANES",
    dims: ["age_group", "sex", "ethnicity", "education", "died", "cause_of_death", "cycle", "region"],
    measures: [
      { id: "count", label: "Participants", sql: "count(*)" },
      { id: "deaths", label: "Deaths", sql: "sum(died::INT)" },
      { id: "rate", label: "Death rate (%)", sql: "round(100 * avg(died::INT), 1)" },
      { id: "age", label: "Mean age", sql: "round(avg(age), 1)" },
      { id: "fu", label: "Mean follow-up (months)", sql: "round(avg(followup_months), 1)" },
    ],
    defaults: { rows: "age_group", cols: "sex", measure: "deaths" },
  },
  {
    id: "nhis",
    file: "nhis.parquet",
    label: "NHIS",
    dims: ["age_group", "sex", "died", "cause_of_death", "survey_year", "age_topcoded"],
    measures: [
      { id: "count", label: "Participants", sql: "count(*)" },
      { id: "deaths", label: "Deaths", sql: "sum(died::INT)" },
      { id: "rate", label: "Death rate (%)", sql: "round(100 * avg(died::INT), 1)" },
      { id: "age", label: "Mean age", sql: "round(avg(age), 1)" },
      { id: "fu", label: "Mean follow-up (years)", sql: "round(avg(followup_years), 1)" },
      { id: "income", label: "Mean income (× poverty line)", sql: "round(avg(income_poverty_ratio), 2)" },
    ],
    defaults: { rows: "age_group", cols: "sex", measure: "deaths" },
  },
  {
    id: "nhefs",
    file: "nhefs.parquet",
    label: "NHEFS",
    dims: ["age_group", "sex", "died", "exam_year"],
    measures: [
      { id: "count", label: "Participants", sql: "count(*)" },
      { id: "deaths", label: "Deaths", sql: "sum(died::INT)" },
      { id: "rate", label: "Death rate (%)", sql: "round(100 * avg(died::INT), 1)" },
      { id: "age", label: "Mean age", sql: "round(avg(age), 1)" },
      { id: "fu", label: "Mean follow-up (years)", sql: "round(avg(followup_years), 1)" },
      { id: "income", label: "Mean income (× poverty line)", sql: "round(avg(income_poverty_ratio), 2)" },
    ],
    defaults: { rows: "age_group", cols: "sex", measure: "deaths" },
  },
];
