"""Step 1a: download NHANES 2017-2018 demographics and print a short summary.

Run:  .venv\\Scripts\\python scripts\\explore_demographics.py
"""

import pandas as pd

from vitacast import config
from vitacast.data import nhanes

df = nhanes.load("DEMO", "2017-2018")

print(f"\nTEST_MODE={config.TEST_MODE}")
print(f"Rows: {len(df):,}   Columns: {df.shape[1]}")
print(f"Unique participants (SEQN): {df['SEQN'].nunique():,}")
print(f"\nColumns:\n{', '.join(df.columns)}")

# RIDAGEYR = age in years at screening (top-coded at 80)
print("\nAge (RIDAGEYR):")
print(df["RIDAGEYR"].describe().round(1).to_string())
bins = [0, 18, 30, 40, 50, 60, 70, 80, 81]
labels = ["0-17", "18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]
print("\nAge groups:")
age_groups = pd.cut(df["RIDAGEYR"], bins, right=False, labels=labels)
print(age_groups.value_counts(sort=False).to_string())

# RIAGENDR: 1 = male, 2 = female
print("\nSex (RIAGENDR):")
print(df["RIAGENDR"].map({1: "male", 2: "female"}).value_counts().to_string())
