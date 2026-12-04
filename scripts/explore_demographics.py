"""Step 1a: NHANES 2017-2018 demographics: print a summary and export it for the website.

Run:  .venv\\Scripts\\python scripts\\explore_demographics.py
"""

import pandas as pd

from vitacast import config
from vitacast.data import nhanes
from vitacast.export import write_json

CYCLE = "2017-2018"
AGE_BINS = [0, 18, 30, 40, 50, 60, 70, 80, 81]
AGE_LABELS = ["0-17", "18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]


def main() -> None:
    df = nhanes.load("DEMO", CYCLE)

    # RIDAGEYR = age in years (top-coded at 80); RIAGENDR: 1 = male, 2 = female
    age_groups = pd.cut(df["RIDAGEYR"], AGE_BINS, right=False, labels=AGE_LABELS)
    age_counts = age_groups.value_counts(sort=False)
    sex_counts = df["RIAGENDR"].map({1: "male", 2: "female"}).value_counts()

    print(f"\nTEST_MODE={config.TEST_MODE}")
    print(f"Rows: {len(df):,}   Columns: {df.shape[1]}")
    print(f"Unique participants (SEQN): {df['SEQN'].nunique():,}")
    print("\nAge (RIDAGEYR):")
    print(df["RIDAGEYR"].describe().round(1).to_string())
    print("\nAge groups:")
    print(age_counts.to_string())
    print("\nSex:")
    print(sex_counts.to_string())

    write_json("demographics", {
        "source": f"NHANES {CYCLE} demographics (DEMO_J)",
        "n_participants": int(len(df)),
        "n_columns": int(df.shape[1]),
        "age_median": float(df["RIDAGEYR"].median()),
        "age_groups": [{"label": k, "count": int(v)} for k, v in age_counts.items()],
        "sex": [{"label": k, "count": int(v)} for k, v in sex_counts.items()],
    })


if __name__ == "__main__":
    main()
