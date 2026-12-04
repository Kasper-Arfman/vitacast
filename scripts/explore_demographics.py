"""Step 1a: NHANES demographics per cycle (all ages): print a summary and export it for the website.

Run:  .venv\\Scripts\\python scripts\\explore_demographics.py
"""

import pandas as pd

from vitacast import config
from vitacast.data import nhanes
from vitacast.dataset import AGE_CAP, SEX
from vitacast.export import write_json

AGE_BINS = [0, 18, 30, 40, 50, 60, 70, 80, AGE_CAP + 1]
AGE_LABELS = ["0-17", "18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]


def summarise(cycle: str) -> dict:
    df = nhanes.test_sample(nhanes.load("DEMO", cycle))
    age = df["RIDAGEYR"].clip(upper=AGE_CAP)  # top-coding differs per cycle
    age_counts = pd.cut(age, AGE_BINS, right=False, labels=AGE_LABELS).value_counts(sort=False)
    sex_counts = df["RIAGENDR"].map(SEX).value_counts()

    print(f"\n--- {cycle}: {len(df):,} rows, {df.shape[1]} columns, median age {age.median():.0f}")
    print(pd.DataFrame({"n": age_counts}).T.to_string())
    print(sex_counts.to_dict())

    return {
        "cycle": cycle,
        "n_participants": int(len(df)),
        "n_columns": int(df.shape[1]),
        "age_median": float(age.median()),
        "age_groups": {k: int(v) for k, v in age_counts.items()},
        "sex": {k: int(v) for k, v in sex_counts.items()},
    }


def main() -> None:
    print(f"TEST_MODE={config.TEST_MODE}")
    write_json("demographics", {
        "source": "NHANES demographics (DEMO files), all ages",
        "age_labels": AGE_LABELS,
        "cycles": [summarise(c) for c in nhanes.CYCLES],
    })


if __name__ == "__main__":
    main()
