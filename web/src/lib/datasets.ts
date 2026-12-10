// Documentation of the Parquet files served under /vitacast/files/ (shown on the Data tab).

export interface DatasetDoc {
  file: string;
  name: string;
  what: string;          // what the data is and where it comes from
  grain: string;         // what one row is
  size: string;
  columns: [name: string, type: string, meaning: string][];
}

export const DATASETS: DatasetDoc[] = [
  {
    file: "participants.parquet",
    name: "NHANES",
    what:
      "National Health and Nutrition Examination Survey 1988-2018.",
    grain: "One adult participant (18+)",
    size: "73,539 rows × 12 columns",
    columns: [
      ["cycle", "text", "Survey cycle, e.g. 1988-1991, 2017-2018"],
      ["region", "text", "(constant) United States of America"],
      ["age", "integer", "Age at interview, 18-90"],
      ["age_topcoded", "boolean", "True when the survey reports only \"this age or older\""],
      ["age_group", "text", "Ten-year band, e.g. 18-29, 30-39"],
      ["sex", "text", "Female or Male"],
      ["ethnicity", "text", "Self-reported race/ethnicity"],
      ["education", "text", "Highest level reached; NULL under age 20 (not asked)"],
      ["income_poverty_ratio", "decimal", "Family income ÷ poverty line, capped at 5; NULL = unknown"],
      ["died", "boolean", "Died before the end of follow-up"],
      ["followup_months", "integer", "Months from interview to death or end of follow-up"],
      ["cause_of_death", "text", "Underlying cause; NULL for those still alive"],
    ],
  },
  {
    file: "nhis.parquet",
    name: "NHIS",
    what:
      "National Health Interview Survey 1986-2018, adults linked to death records (follow-up to 2019). " +
      "Before 1997 the income-to-poverty ratio is computed from family income, family size and the " +
      "Census poverty thresholds.",
    grain: "One adult participant (18+)",
    size: "2,098,102 rows × 9 columns",
    columns: [
      ["survey_year", "integer", "Year of interview, 1986-2018"],
      ["age", "integer", "Age at interview; the top value means that age or older (99 in 1986-1995, 90 in 1996, 85 from 1997)"],
      ["age_topcoded", "boolean", "True when the age is the top value: the real age may be higher"],
      ["age_group", "text", "Ten-year band"],
      ["sex", "text", "Female or Male"],
      ["income_poverty_ratio", "decimal", "Midpoint of the survey's income band ÷ poverty line; NULL = unknown"],
      ["died", "boolean", "Died before the end of follow-up"],
      ["followup_years", "decimal", "Years from interview to death or end of follow-up"],
      ["cause_of_death", "text", "Underlying cause; NULL for those still alive"],
    ],
  },
  {
    file: "nhefs.parquet",
    name: "NHEFS",
    what:
      "NHANES I Epidemiologic Followup Study: adults 25-74 examined in NHANES I (1971-1975), " +
      "followed for death up to the 1992 follow-up wave.",
    grain: "One participant",
    size: "14,407 rows × 7 columns",
    columns: [
      ["exam_year", "integer", "Year of the NHANES I exam, 1971-1975"],
      ["age", "integer", "Age at the exam"],
      ["age_group", "text", "Ten-year band"],
      ["sex", "text", "Female or Male"],
      ["income_poverty_ratio", "decimal", "Family income ÷ poverty line at the exam, capped at 5; NULL = unknown (left out of training)"],
      ["died", "boolean", "Died before the end of follow-up (1992)"],
      ["followup_years", "decimal", "Years from the exam to death or the date last known alive"],
    ],
  },
  {
    file: "life_expectancy.parquet",
    name: "UNWPP",
    what:
      "UN World Population Prospects 1950-2024.",
    grain: "One location × year × sex.",
    size: "82,140 rows × 11 columns",
    columns: [
      ["location", "text", "Country or Aggregate name (e.g. World)"],
      ["year", "integer", "1950-2023"],
      ["sex", "text", "Female or Male"],
      ["loc_type", "text", "Country/Area, World, Income group, Subregion, …"],
      ["life_expectancy_at_0", "decimal", "Expected age at death of a newborn"],
      ["life_expectancy_at_20", "decimal", "Remaining years of life at age 20 (not age at death)"],
      ["life_expectancy_at_40", "decimal", "Remaining years of life at age 40 (not age at death)"],
      ["life_expectancy_at_65", "decimal", "Remaining years of life at age 65 (not age at death)"],
      ["life_expectancy_at_80", "decimal", "Remaining years of life at age 80 (not age at death)"],
      ["infant_mortality", "decimal", "Probability of dying before age 1"],
      ["iso3", "text", "ISO 3166 code; empty for aggregates"],
    ],
  },
];
