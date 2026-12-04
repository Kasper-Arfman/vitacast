"""Model validation for survival predictions, with correct handling of censoring.

All functions take `surv`: predicted survival probabilities at the end of each year after the
exam, shape (n_people, n_years), where surv[:, k] = P(alive at year k + 1).
"""

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter


def _km(months: np.ndarray, events: np.ndarray) -> KaplanMeierFitter:
    return KaplanMeierFitter().fit(months, events)


def calibration(surv: np.ndarray, months: np.ndarray, died: np.ndarray, year: int,
                n_groups: int = 10) -> list[dict]:
    """Predicted vs observed risk of death within `year` years, per group of predicted risk.

    People are sorted by predicted risk into equal-size groups. Observed risk per group is
    1 - Kaplan-Meier survival at `year`, which uses censored people for as long as they were seen.
    A perfectly calibrated model has predicted == observed in every group.
    """
    risk = 1 - surv[:, year - 1]
    groups = pd.qcut(pd.Series(risk).rank(method="first"), n_groups, labels=False).to_numpy()
    out = []
    for g in range(n_groups):
        m = groups == g
        km = _km(months[m], died[m])
        observed = 1 - float(km.survival_function_at_times(year * 12).iloc[0])
        out.append({"predicted": round(float(risk[m].mean()), 4),
                    "observed": round(observed, 4), "n": int(m.sum())})
    return out


def brier_scores(surv: np.ndarray, months: np.ndarray, died: np.ndarray,
                 years: list[int]) -> dict[int, float]:
    """Censoring-corrected (IPCW) Brier score at each year: mean squared error of S(t).

    At time t, a person who died before t should have had S(t) = 0; one still under observation
    after t should have had S(t) = 1. People censored before t are unknown: they get weight 0, and
    the others are up-weighted by 1 / P(still under observation), so the average stays unbiased.
    """
    censor_km = _km(months, 1 - died)  # "event" = being censored
    G = lambda t: np.maximum(censor_km.survival_function_at_times(t).to_numpy(), 1e-6)
    G_at_death = G(np.maximum(months - 1e-6, 0))  # G just before each person's own time

    scores = {}
    for y in years:
        t = y * 12
        s = surv[:, y - 1]
        died_before = (months <= t) & (died == 1)
        alive_after = months > t
        contrib = np.where(died_before, s ** 2 / G_at_death, 0.0) + \
                  np.where(alive_after, (1 - s) ** 2 / G(np.array([t]))[0], 0.0)
        scores[y] = float(contrib.mean())
    return scores


def integrated_brier(scores: dict[int, float]) -> float:
    """Average Brier score over the evaluated years (lower = better)."""
    return float(np.mean(list(scores.values())))


def population_survival(train_months: np.ndarray, train_died: np.ndarray, n_people: int,
                        n_years: int) -> np.ndarray:
    """'No-skill' reference: everyone gets the same Kaplan-Meier survival curve of the training set."""
    km = _km(train_months, train_died)
    s = km.survival_function_at_times(np.arange(1, n_years + 1) * 12).to_numpy()
    return np.tile(s, (n_people, 1))
