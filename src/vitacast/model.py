"""Survival modelling on the AGE axis, shared by every model.

Each person is an observation window on the age axis: they enter at their age at the exam
(we only know they were alive then: "left truncation") and leave at death or end of follow-up.
Every model produces the same output: for each person, a hazard per year of age,
    h[a] = P(die during age a | alive at the start of age a),   a = AGE_MIN ... AGE_MAX - 1.
Survival curves, life expectancy and all validation are derived from that hazard matrix.
"""

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import train_test_split

from vitacast import config

AGE_MIN, AGE_MAX = 18, 105
AGES = np.arange(AGE_MIN, AGE_MAX)  # bin k covers ages [AGES[k], AGES[k] + 1)
N_BINS = len(AGES)

ENTRY, EXIT, EVENT, FOLLOWUP = "entry_age", "exit_age", "died", "followup_months"

FEATURES = {  # model inputs; age is the time axis, not a feature
    "birth_decade": "Birth year (per decade later)",  # birth year + age = calendar year
    "male": "Male (vs female)",
    "income_poverty_ratio": "Income-to-poverty ratio (per unit, 0-5)",
}


# ---------- data ----------

def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Features + age-axis outcome. Drops top-coded ages (unknown entry age) and missing features."""
    df = df[~df["age_topcoded"]]
    entry = df["age"] + 0.5  # NHANES gives whole years: assume mid-year
    exam_year = df["cycle"].str[:4].astype(int) + 1  # middle of the 2-year cycle
    exit_ = entry + (df[FOLLOWUP] + 0.5) / 12  # whole months: assume mid-month
    X = pd.DataFrame({
        "birth_decade": (exam_year - entry) / 10,
        "male": (df["sex"] == "Male").astype(int),
        "income_poverty_ratio": df["income_poverty_ratio"],
        ENTRY: entry,
        EXIT: exit_.clip(upper=AGE_MAX),
        EVENT: (df[EVENT] & (exit_ <= AGE_MAX)).astype(int),  # beyond the last bin = censored
        FOLLOWUP: df[FOLLOWUP],
    })
    return X.dropna()


def split(X: pd.DataFrame, test_size: float = 0.2):
    """Reproducible train/test split, stratified on the event so both have similar death rates."""
    return train_test_split(X, test_size=test_size, random_state=config.RANDOM_SEED, stratify=X[EVENT])


def to_bins(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per person: entry bin, exit bin, died, and whether a censored person survived their exit bin.

    Deaths count in the bin they occurred. A censored person counts as surviving their last
    bin only if they were followed for at least half of it (actuarial convention).
    """
    entry_idx = (np.floor(df[ENTRY].to_numpy()) - AGE_MIN).astype(int)
    exit_age = df[EXIT].to_numpy()
    exit_idx = np.minimum(np.floor(exit_age) - AGE_MIN, N_BINS - 1).astype(int)
    died = df[EVENT].to_numpy().astype(bool)
    survived_last = ~died & ((exit_age % 1) >= 0.5)
    return entry_idx, exit_idx, died, survived_last


# ---------- turning hazards into answers ----------

def hazards_from_survival(surv: np.ndarray) -> np.ndarray:
    """S at the age-bin edges (n, N_BINS + 1) -> yearly hazards (n, N_BINS)."""
    return np.clip(1 - surv[:, 1:] / np.maximum(surv[:, :-1], 1e-12), 0, 1)


def survival_from_age(H: np.ndarray, from_age: int) -> np.ndarray:
    """P(alive at age a | alive at from_age), for a = from_age ... AGE_MAX. Shape (n, AGE_MAX - from_age + 1)."""
    k0 = from_age - AGE_MIN
    return np.concatenate([np.ones((H.shape[0], 1)), np.cumprod(1 - H[:, k0:], axis=1)], axis=1)


def followup_survival(H: np.ndarray, entry_age: np.ndarray, years: int = 21) -> np.ndarray:
    """Per person: P(alive y years after the exam), y = 1..years. Shape (n, years).
    Used for validation against the observed follow-up."""
    k0 = (np.floor(entry_age) - AGE_MIN).astype(int)
    idx = np.minimum(k0[:, None] + np.arange(years)[None, :], N_BINS - 1)
    return np.cumprod(1 - np.take_along_axis(H, idx, axis=1), axis=1)


def age_at_death_quantiles(surv: np.ndarray, from_age: int, qs=(0.1, 0.5, 0.9)) -> np.ndarray:
    """Age by which a fraction q has died, for survival curves from survival_from_age.
    NaN if not reached before AGE_MAX. Linear interpolation between whole ages."""
    ages = np.arange(from_age, AGE_MAX + 1)
    out = np.full((surv.shape[0], len(qs)), np.nan)
    for i, s in enumerate(surv):
        for j, q in enumerate(qs):
            below = np.nonzero(s <= 1 - q)[0]
            if len(below):
                k = below[0]
                s0, s1 = s[k - 1], s[k]
                out[i, j] = ages[k - 1] + (s0 - (1 - q)) / max(s0 - s1, 1e-12)
    return out


def life_expectancy(surv: np.ndarray, from_age: int) -> np.ndarray:
    """Expected age at death (trapezoid area under the survival curve), truncated at AGE_MAX."""
    return from_age + ((surv[:, 1:] + surv[:, :-1]) / 2).sum(axis=1)


# ---------- models (each exposes .hazards(df) -> (n, N_BINS)) ----------

class LifeTable:
    """No-skill reference: survival by age only (Kaplan-Meier with delayed entry). Same for everyone."""

    def fit(self, train: pd.DataFrame):
        km = KaplanMeierFitter().fit(train[EXIT], train[EVENT], entry=train[ENTRY])
        s = km.survival_function_at_times(np.arange(AGE_MIN, AGE_MAX + 1)).to_numpy()
        s = np.nan_to_num(s, nan=1.0)  # before the first entry nobody is observed yet: S = 1
        self.h = hazards_from_survival(s[None, :])[0]
        return self

    def hazards(self, df: pd.DataFrame) -> np.ndarray:
        return np.tile(self.h, (len(df), 1))


class Cox:
    """Cox proportional hazards on the age axis (baseline hazard = function of age)."""

    def fit(self, train: pd.DataFrame, features: list[str]):
        self.features = features
        self.cph = CoxPHFitter().fit(train[features + [ENTRY, EXIT, EVENT]], EXIT, EVENT, entry_col=ENTRY)
        return self

    def hazards(self, df: pd.DataFrame) -> np.ndarray:
        s = self.cph.predict_survival_function(df[self.features], times=np.arange(AGE_MIN, AGE_MAX + 1))
        return hazards_from_survival(s.T.to_numpy())


def c_index(H: np.ndarray, df: pd.DataFrame, years: int = 10) -> float:
    """Harrell's C on follow-up time, ranking by predicted risk of death within `years` of the exam.
    0.5 = random, 1.0 = perfect."""
    risk = 1 - followup_survival(H, df[ENTRY].to_numpy(), years)[:, -1]
    return float(concordance_index(df[FOLLOWUP], -risk, df[EVENT]))
