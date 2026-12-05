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


# ---- Calibration of the whole age-at-death distribution, confidence, entropy -------------------
# These take a hazard matrix H (n_people, N_BINS): H[:, k] = P(die during age k | alive at its start),
# as every model gives with .hazards(df).

def km_curve(times: np.ndarray, events: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier survival at each grid point, and the number still at risk there."""
    order = np.argsort(times, kind="stable")
    t, e = times[order], events[order]
    n = len(t)
    S = np.cumprod(np.where(e == 1, 1 - 1 / (n - np.arange(n)), 1.0))
    seen = np.searchsorted(t, grid, side="right")  # people with time <= grid point
    return np.where(seen > 0, S[np.maximum(seen - 1, 0)], 1.0), n - seen


def _log_surv_at(H: np.ndarray, age: np.ndarray) -> np.ndarray:
    """log P(alive at `age` | alive at age 0) per person, with a constant hazard within each year."""
    from vitacast.model import AGE_MIN
    logq = np.log(np.clip(1 - H, 1e-12, 1))
    C = np.concatenate([np.zeros((len(H), 1)), np.cumsum(logq, axis=1)], axis=1)  # at whole ages
    a = np.clip(age - AGE_MIN, 0, H.shape[1] - 1e-9)
    k = np.floor(a).astype(int)
    rows = np.arange(len(H))
    return C[rows, k] + (a - k) * logq[rows, k]


def pit(H: np.ndarray, entry_age: np.ndarray, exit_age: np.ndarray) -> np.ndarray:
    """Predicted probability of dying between the exam and the end of follow-up (or death).
    For someone who died, this is where their death fell in their own predicted distribution
    (the probability integral transform): for a calibrated model, uniform between 0 and 1.
    For someone censored, the true value is larger (they died later, or not yet)."""
    return 1 - np.exp(_log_surv_at(H, exit_age) - _log_surv_at(H, entry_age))


def distribution_calibration(u: np.ndarray, died: np.ndarray, min_at_risk: int = 50) -> dict:
    """Calibration of the whole predicted age-at-death distribution (D-calibration).

    For a calibrated model a fraction p of people die before their own predicted p-quantile of
    age at death, for every p: the PIT values are uniform. Censored people are handled with
    Kaplan-Meier on the PIT scale (they are known to lie above their value). Returns observed vs
    predicted fraction per p, up to where fewer than `min_at_risk` people remain, and the mean
    absolute gap."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    S, at_risk = km_curve(u, died, grid)
    keep = at_risk >= min_at_risk
    observed = 1 - S[keep]
    return {"p": grid[keep].tolist(), "observed": np.round(observed, 4).tolist(),
            "at_risk": at_risk[keep].astype(int).tolist(),
            "error": round(float(np.mean(np.abs(observed - grid[keep]))), 4) if keep.any() else None}


def confidence_reliability(p_die: np.ndarray, months: np.ndarray, died: np.ndarray, year: int,
                           edges=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)) -> list[dict]:
    """Is the model confident when it is right, and unsure when it is wrong?

    Each person's prediction for `year` years after the exam is "dies" (p_die > 0.5) or "lives",
    with confidence max(p_die, 1 - p_die). Per confidence bin: mean confidence vs the share of
    correct predictions, estimated with Kaplan-Meier (separately for the "dies" and "lives"
    predictions in the bin, then weighted by their counts). Calibrated: accuracy == confidence."""
    conf = np.maximum(p_die, 1 - p_die)
    says_dies = p_die > 0.5
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) if hi < 1 else (conf <= hi))
        if m.sum() < 20:
            continue
        correct = 0.0
        for side in (True, False):
            g = m & (says_dies == side)
            if g.any():
                S, _ = km_curve(months[g], died[g], np.array([year * 12.0]))
                risk = 1 - float(S[0])
                correct += g.sum() * (risk if side else 1 - risk)
        out.append({"bin": [lo, hi], "confidence": round(float(conf[m].mean()), 4),
                    "accuracy": round(correct / m.sum(), 4), "n": int(m.sum()),
                    "says_dies": int((m & says_dies).sum())})
    return out


def death_age_entropy(H: np.ndarray, start_age: np.ndarray) -> np.ndarray:
    """Entropy (nats) of each person's predicted age-at-death distribution, given alive at
    `start_age` (whole years): -sum_k p_k log p_k over the ages from there, plus the chance of
    living past the last age. Same quantity as neural.death_age_entropy, per person, in numpy."""
    from vitacast.model import AGE_MIN
    n, K = H.shape
    k0 = np.clip(np.floor(start_age).astype(int) - AGE_MIN, 0, K - 1)
    observed = np.arange(K)[None, :] >= k0[:, None]
    h = np.where(observed, np.clip(H, 1e-12, 1 - 1e-12), 0.0)
    S_before = np.cumprod(np.concatenate([np.ones((n, 1)), 1 - h[:, :-1]], axis=1), axis=1)
    p = np.concatenate([S_before * h, (S_before[:, -1] * (1 - h[:, -1]))[:, None]], axis=1)
    return -(p * np.log(np.where(p > 0, p, 1.0))).sum(axis=1)

