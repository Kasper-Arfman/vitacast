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

AGE_MIN, AGE_MAX = 0, 120
AGES = np.arange(AGE_MIN, AGE_MAX)  # bin k covers ages [AGES[k], AGES[k] + 1)
# The model covers the full age range. The data only covers ~18 to ~104 (adults, follow-up to 2019):
# ages outside the observed range are extrapolated (network: its own curve; life table/Cox: Gompertz).
N_BINS = len(AGES)

ENTRY, EXIT, EVENT, FOLLOWUP = "entry_age", "exit_age", "died", "followup_months"

FEATURES = {  # network inputs; age is the time axis, not a feature
    "birth_decade": "Birth year (per decade later)",  # birth year + age = calendar year
    "male": "Male (vs female)",
    "income_poverty_ratio": "Income-to-poverty ratio (per unit, 0-5)",
}
COX_FEATURES = ["birth_decade", "male", "income_poverty_ratio"]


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


def to_bins(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per person: entry bin, exit bin, died, and the fraction of the entry and exit bins followed.

    Deaths count in the bin they occurred. Years survived count by the share of the year the
    person was followed: whole years 1, the first year (from the exam) and, for someone still
    alive, the last year (to the end of follow-up) a fraction. So every year of age with data
    holds its survivors as well as its deaths, and the fitted risk is deaths per person-year.
    (Until 2026-12-08 a partly followed last year counted fully if followed at least half, else
    not at all: the years around the end of follow-up then held deaths but almost no survivors.)
    first_w applies only when the entry bin comes before the exit bin; last_w is 0 for deaths.
    """
    entry = df[ENTRY].to_numpy(dtype=float)
    exit_age = df[EXIT].to_numpy(dtype=float)
    entry_idx = (np.floor(entry) - AGE_MIN).astype(int)
    exit_idx = np.minimum(np.floor(exit_age) - AGE_MIN, N_BINS - 1).astype(int)
    died = df[EVENT].to_numpy().astype(bool)
    first_w = np.clip(entry_idx + AGE_MIN + 1 - entry, 0, 1)
    last_w = np.where(died, 0.0, np.clip(exit_age - np.maximum(entry, exit_idx + AGE_MIN), 0, 1))
    return entry_idx, exit_idx, died, first_w, last_w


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


def gompertz_fit(train: pd.DataFrame) -> np.ndarray:
    """Hazard per age bin from a Gompertz curve (log-hazard linear in age), fitted to the raw
    death rates (deaths / person-years at each age). Used to start the network, and to extend
    the life table and Cox beyond the oldest observed age."""
    e, x, died, first_w, last_w = to_bins(train)
    # Per age bin: deaths in it, and exposure in it, as the loss counts it (to_bins): whole bins
    # between entry and exit 1, the entry bin first_w, the exit bin of the living last_w.
    # Counted from where people enter and leave (no people x ages array: works for millions).
    deaths = np.bincount(x[died], minlength=N_BINS)[:N_BINS]
    ok_p = x > e  # bins e .. x-1 survived
    start = np.bincount(e[ok_p], minlength=N_BINS + 1)[:N_BINS + 1]
    stop = np.bincount(x[ok_p], minlength=N_BINS + 1)[:N_BINS + 1]
    exposure = np.cumsum(start - stop)[:N_BINS].astype(float)
    exposure -= np.bincount(e[ok_p], weights=1 - first_w[ok_p], minlength=N_BINS)[:N_BINS]
    exposure += np.bincount(x, weights=last_w, minlength=N_BINS)[:N_BINS]
    exposure += np.bincount(x[died], minlength=N_BINS)[:N_BINS]  # the year of death counts once
    ok = (deaths > 0) & (exposure > 0)
    slope, icept = np.polyfit(AGES[ok], np.log(deaths[ok] / exposure[ok]), 1, w=np.sqrt(deaths[ok]))
    return np.clip(np.exp(icept + slope * AGES), 1e-5, 0.9)


def _last_observed_bin(train: pd.DataFrame) -> int:
    return int(np.floor(train[EXIT].max())) - AGE_MIN


def _first_observed_bin(train: pd.DataFrame) -> int:
    return int(np.floor(train[ENTRY].min())) - AGE_MIN


def observed_age_range(train: pd.DataFrame) -> tuple[int, int]:
    """Youngest and oldest age at which anyone is observed: outside this, curves are extrapolated."""
    return int(np.floor(train[ENTRY].min())), int(np.floor(train[EXIT].max()))


# ---------- models (each exposes .hazards(df) -> (n, N_BINS)) ----------

class LifeTable:
    """No-skill reference: survival by age only (Kaplan-Meier with delayed entry). Same for everyone."""

    def fit(self, train: pd.DataFrame):
        km = KaplanMeierFitter().fit(train[EXIT], train[EVENT], entry=train[ENTRY])
        s = km.survival_function_at_times(np.arange(AGE_MIN, AGE_MAX + 1)).to_numpy()
        s = np.nan_to_num(s, nan=1.0)  # before the first entry nobody is observed yet: S = 1
        self.h = hazards_from_survival(s[None, :])[0]
        first, last, g = _first_observed_bin(train), _last_observed_bin(train), gompertz_fit(train)
        self.h[:first], self.h[last:] = g[:first], g[last:]  # outside the data: extrapolate
        return self

    def hazards(self, df: pd.DataFrame) -> np.ndarray:
        return np.tile(self.h, (len(df), 1))


class Cox:
    """Cox proportional hazards on the age axis (baseline hazard = function of age)."""

    def fit(self, train: pd.DataFrame, features: list[str]):
        self.features = features
        self.cph = CoxPHFitter().fit(train[features + [ENTRY, EXIT, EVENT]], EXIT, EVENT, entry_col=ENTRY)
        self.first, self.last = _first_observed_bin(train), _last_observed_bin(train)
        self.tail = gompertz_fit(train)
        return self

    def hazards(self, df: pd.DataFrame) -> np.ndarray:
        s = self.cph.predict_survival_function(df[self.features], times=np.arange(AGE_MIN, AGE_MAX + 1))
        H = hazards_from_survival(s.T.to_numpy())
        # Outside the data the baseline is flat (no deaths observed): use Gompertz scaled by this
        # person's relative risk, h = 1 - (1 - g) ** exp(beta . (x - mean)).
        rel = self.cph.predict_partial_hazard(df[self.features]).to_numpy()[:, None]
        outside = np.r_[0:self.first, self.last:N_BINS]
        H[:, outside] = 1 - (1 - self.tail[None, outside]) ** rel
        return H


def c_index(H: np.ndarray, df: pd.DataFrame, years: int = 10) -> float:
    """Harrell's C on follow-up time, ranking by predicted risk of death within `years` of the exam.
    0.5 = random, 1.0 = perfect."""
    risk = 1 - followup_survival(H, df[ENTRY].to_numpy(), years)[:, -1]
    return float(concordance_index(df[FOLLOWUP], -risk, df[EVENT]))
