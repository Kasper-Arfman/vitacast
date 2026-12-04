"""Survival models on the shared participant table.

Outcome: time from NHANES exam to death (months), censored at end of follow-up for survivors.
"""

import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import train_test_split

from vitacast import config

DURATION, EVENT = "followup_months", "died"

# Model features, derived from the participant table. Scaled so hazard ratios read naturally.
FEATURES = {
    "age_per_10y": "Age (per 10 years)",
    "male": "Male (vs female)",
    "income_poverty_ratio": "Income-to-poverty ratio (per unit, 0-5)",
}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix + outcome. Rows with any missing feature are dropped (for now)."""
    X = pd.DataFrame({
        "age_per_10y": df["age"] / 10,
        "male": (df["sex"] == "Male").astype(int),
        "income_poverty_ratio": df["income_poverty_ratio"],
        DURATION: df[DURATION],
        EVENT: df[EVENT].astype(int),
    })
    return X.dropna()


def split(X: pd.DataFrame, test_size: float = 0.2):
    """Reproducible train/test split, stratified on the event so both have similar death rates."""
    return train_test_split(X, test_size=test_size, random_state=config.RANDOM_SEED, stratify=X[EVENT])


def fit_cox(train: pd.DataFrame, features: list[str]) -> CoxPHFitter:
    return CoxPHFitter().fit(train[features + [DURATION, EVENT]], DURATION, EVENT)


def c_index(model: CoxPHFitter, data: pd.DataFrame) -> float:
    """Harrell's C: share of comparable pairs where the higher-risk person dies first.
    0.5 = random, 1.0 = perfect ranking."""
    risk = model.predict_partial_hazard(data)
    return float(concordance_index(data[DURATION], -risk, data[EVENT]))
