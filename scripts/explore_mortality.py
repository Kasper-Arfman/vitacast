"""Step 1b: link NHANES 2017-2018 demographics to mortality follow-up; summarise and export.

Run:  .venv\\Scripts\\python scripts\\explore_mortality.py
"""

import pandas as pd

from vitacast import config
from vitacast.data import mortality, nhanes
from vitacast.export import write_json

CYCLE = "2017-2018"
AGE_BINS = [18, 30, 40, 50, 60, 70, 80, 81]
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]


def main() -> None:
    demo = nhanes.load("DEMO", CYCLE)[["SEQN", "RIDAGEYR", "RIAGENDR"]]
    mort = mortality.load(CYCLE)

    df = demo.merge(mort, on="SEQN", how="left", validate="one_to_one")
    n_unmatched = df["ELIGSTAT"].isna().sum()

    print(f"\nEligibility (all {len(df):,} participants):")
    print(df["ELIGSTAT"].map({1: "eligible", 2: "under 18", 3: "ineligible"}).value_counts().to_string())
    print(f"No mortality record: {n_unmatched}")

    # Keep adults eligible for linkage with known follow-up time, then sample.
    df = df[(df["ELIGSTAT"] == 1) & df["PERMTH_EXM"].notna()]
    df = nhanes.test_sample(df)

    deaths = df[df["MORTSTAT"] == 1]
    years = df["PERMTH_EXM"] / 12
    print(f"\nTEST_MODE={config.TEST_MODE}  usable adults: {len(df):,}")
    print(f"Deaths: {len(deaths):,} ({len(deaths) / len(df):.1%})")
    print(f"Follow-up years: median {years.median():.1f}, min {years.min():.1f}, max {years.max():.1f}")

    age_group = pd.cut(df["RIDAGEYR"], AGE_BINS, right=False, labels=AGE_LABELS)
    by_age = df.groupby(age_group, observed=False)["MORTSTAT"].agg(n="size", deaths="sum")
    by_age["pct"] = (100 * by_age["deaths"] / by_age["n"]).round(1)
    print("\nDeaths by age group:")
    print(by_age.to_string())

    causes = deaths["UCOD_LEADING"].map(mortality.CAUSES).value_counts()
    print("\nLeading causes of death:")
    print(causes.to_string())

    fu_bins = list(range(0, int(years.max()) + 2))
    fu_hist = pd.cut(years, fu_bins, right=False).value_counts(sort=False)

    write_json("mortality", {
        "source": f"NHANES {CYCLE} + NCHS Linked Mortality File (follow-up to {mortality.FOLLOWUP_YEAR})",
        "n_adults": int(len(df)),
        "n_deaths": int(len(deaths)),
        "followup_years_median": round(float(years.median()), 1),
        "deaths_by_age": [{"label": str(k), "count": int(r.deaths), "n": int(r.n), "pct": float(r.pct)}
                          for k, r in by_age.iterrows()],
        "followup_years": [{"label": f"{int(iv.left)}-{int(iv.right)}", "count": int(v)}
                           for iv, v in fu_hist.items()],
        "causes": [{"label": k, "count": int(v)} for k, v in causes.items()],
    })


if __name__ == "__main__":
    main()
