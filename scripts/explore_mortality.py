"""Step 1b/1c: mortality follow-up per NHANES cycle; summarise and export for the website.

Run:  .venv\\Scripts\\python scripts\\explore_mortality.py
"""

import pandas as pd

from vitacast import config, dataset
from vitacast.data import mortality
from vitacast.export import write_json


def summarise(df: pd.DataFrame, cycle: str) -> dict:
    deaths = df[df["died"]]
    years = df["followup_months"] / 12
    by_age = df.groupby("age_group")["died"].agg(n="size", deaths="sum").reindex(dataset.AGE_LABELS)
    by_age["pct"] = (100 * by_age["deaths"] / by_age["n"]).round(1)
    causes = deaths["cause_of_death"].value_counts()

    print(f"\n--- {cycle}: {len(df):,} adults, {len(deaths):,} deaths ({len(deaths) / len(df):.1%}), "
          f"follow-up median {years.median():.1f} y (max {years.max():.1f})")
    print(by_age.T.to_string())
    print(causes.to_dict())

    return {
        "cycle": cycle,
        "n_adults": int(len(df)),
        "n_deaths": int(len(deaths)),
        "followup_years_median": round(float(years.median()), 1),
        "deaths_pct_by_age": {k: float(r.pct) for k, r in by_age.iterrows()},
        "n_by_age": {k: int(r.n) for k, r in by_age.iterrows()},
        "followup_years": pd.cut(years, range(0, 23), right=False).value_counts(sort=False)
                            .rename(lambda iv: f"{iv.left}").astype(int).to_dict(),
        "causes": {k: int(v) for k, v in causes.items()},
    }


def main() -> None:
    df = dataset.load()
    print(f"TEST_MODE={config.TEST_MODE}  participants: {len(df):,}")
    cycles = sorted(df["cycle"].unique())
    write_json("mortality", {
        "source": f"NHANES + NCHS Linked Mortality Files (follow-up to {mortality.FOLLOWUP_YEAR})",
        "age_labels": dataset.AGE_LABELS,
        "cycles": [summarise(df[df["cycle"] == c], c) for c in cycles],
    })


if __name__ == "__main__":
    main()
