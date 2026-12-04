"""Step 1a: demographics per cycle, from the shared participant table; export for the website.

Run:  .venv\Scripts\python scripts\explore_demographics.py
"""

import pandas as pd

from vitacast import config, dataset
from vitacast.export import write_json


def summarise(df: pd.DataFrame, cycle: str) -> dict:
    age_counts = df["age_group"].value_counts().reindex(dataset.AGE_LABELS, fill_value=0)
    sex_counts = df["sex"].value_counts()

    print(f"\n--- {cycle}: {len(df):,} adults, median age {df['age'].median():.0f}")
    print(pd.DataFrame({"n": age_counts}).T.to_string())
    print(sex_counts.to_dict())

    return {
        "cycle": cycle,
        "n_participants": int(len(df)),
        "n_columns": int(df.shape[1]),
        "age_median": float(df["age"].median()),
        "age_groups": {k: int(v) for k, v in age_counts.items()},
        "sex": {k: int(v) for k, v in sex_counts.items()},
    }


def main() -> None:
    df = dataset.load()
    print(f"TEST_MODE={config.TEST_MODE}  participants: {len(df):,}")
    cycles = sorted(df["cycle"].unique())
    write_json("demographics", {
        "source": "NHANES demographics, adults linked to mortality follow-up",
        "n_total": int(len(df)),
        "age_labels": dataset.AGE_LABELS,
        "cycles": [summarise(df[df["cycle"] == c], c) for c in cycles],
    })


if __name__ == "__main__":
    main()
