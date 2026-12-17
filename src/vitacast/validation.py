"""Model validation for survival predictions, with correct handling of censoring.

All functions take `surv`: predicted survival probabilities at the end of each year after the
exam, shape (n_people, n_years), where surv[:, k] = P(alive at year k + 1).
"""

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from vitacast import model


CHUNK = 50_000  # people per chunk: the hazard matrix of a million people does not fit in memory


def chunks(df: pd.DataFrame):
    """df in consecutive pieces of CHUNK rows (concatenated results keep df's order)."""
    for i in range(0, len(df), CHUNK):
        yield df.iloc[i:i + CHUNK]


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


def risk_bins(surv: np.ndarray, months: np.ndarray, died: np.ndarray, year: int,
              width: float = 0.01, min_people: int = 50) -> list[dict]:
    """Calibration on linearly spaced risks: people grouped by predicted risk of death within
    `year` years, in bins of `width` (0-1%, 1-2%, ...). Per bin with at least `min_people`:
    the mean predicted risk and the share that died (1 - Kaplan-Meier at `year`, so follow-up
    that ended early counts for as long as it lasted). Calibrated: observed == predicted."""
    risk = 1 - surv[:, year - 1]
    b = np.minimum((risk / width).astype(int), int(round(1 / width)) - 1)
    out = []
    for k in np.unique(b):
        m = b == k
        if m.sum() < min_people:
            continue
        S, _ = km_curve(months[m], died[m], np.array([year * 12.0]))
        out.append({"bin": [round(float(k * width), 4), round(float((k + 1) * width), 4)],
                    "predicted": round(float(risk[m].mean()), 4),
                    "observed": round(1 - float(S[0]), 4), "n": int(m.sum())})
    return out


def risk_gap(bins: list[dict]) -> float | None:
    """Mean |observed - predicted| over the risk bins, weighted by people (lower = better)."""
    n = sum(b["n"] for b in bins)
    return round(sum(b["n"] * abs(b["observed"] - b["predicted"]) for b in bins) / n, 4) if n else None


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


# Training tab, "Fit to the data": death rate per year of the training people against one input
# (x, fine bins), one line per age band; observed (deaths / person-years) and the network's
# prediction (as a rate per person-year, -ln(1 - h)) for the same people and years. Data cells with too few person-years are left empty, so
# where the data is (and is not) shows; the prediction goes on over the whole axis.
FIT_X = {"income": ("income_poverty_ratio", 1.0, np.arange(0, 5.01, 0.25)),   # ratio to the poverty line
         "birth_year": ("birth_decade", 10.0, np.arange(1885, 2006, 5))}     # birth year
FIT_AGE_BANDS = [(18, 40), (40, 60), (60, 80), (80, 100)]
FIT_MIN_PERSON_YEARS = 500


def fit_by_x(mdl, people: pd.DataFrame) -> dict:
    """people: the training people of the run (every row it was trained on)."""
    ages = np.asarray(model.AGES)
    band_of_age = np.full(len(ages), -1)
    for j, (lo, hi) in enumerate(FIT_AGE_BANDS):
        band_of_age[(ages >= lo) & (ages < hi)] = j
    acc = {k: np.zeros((3, len(FIT_AGE_BANDS), len(edges) - 1)) for k, (_, _, edges) in FIT_X.items()}  # py, deaths, predicted
    for c in chunks(people):
        H = mdl.hazards(c)
        entry, exit_ = c[model.ENTRY].to_numpy(), c[model.EXIT].to_numpy()
        # person-years lived at each age (fractions at the first and last age)
        E = np.clip(np.minimum(exit_[:, None], ages[None, :] + 1) - np.maximum(entry[:, None], ages[None, :]), 0, 1)
        died = c[model.EVENT].to_numpy() == 1
        death_age = np.clip(np.floor(exit_).astype(int) - model.AGE_MIN, 0, len(ages) - 1)
        D = np.zeros_like(E)
        D[np.flatnonzero(died), death_age[died]] = 1
        # rate per person-year, like deaths / person-years. float64: in float32 1 - 1e-9 is 1, and a
        # predicted risk of exactly 1 would give -log(0) = inf (gaps in the curves)
        P = E * -np.log1p(-np.clip(H.astype(np.float64), 0, 1 - 1e-9))
        for k, (col, scale, edges) in FIT_X.items():
            xb = _bin(c[col].to_numpy() * scale, edges)
            ok = (xb >= 0) & (xb < len(edges) - 1)
            for j in range(len(FIT_AGE_BANDS)):
                cols = band_of_age == j
                for q, M in enumerate((E, D, P)):
                    np.add.at(acc[k][q, j], xb[ok], M[ok][:, cols].sum(1))
        del H, E, D, P
    out = {}
    for k, (col, scale, edges) in FIT_X.items():
        py, d, pr = acc[k]
        enough = py >= FIT_MIN_PERSON_YEARS
        centre = (edges[:-1] + edges[1:]) / 2
        predicted = np.where(enough, pr / np.maximum(py, 1e-9), np.nan)
        # Beyond the data the network's line goes on: the people of the nearest bin with enough
        # person-years (same ages, weighted as there), moved to this bin's value of the input
        xb_all = _bin(people[col].to_numpy() * scale, edges)
        for j in range(len(FIT_AGE_BANDS)):
            have = np.flatnonzero(enough[j])
            if not len(have):
                continue
            cols = band_of_age == j
            for b in np.flatnonzero(~enough[j]):
                s = have[np.abs(have - b).argmin()]
                c = people[xb_all == s].copy()
                c[col] = c[col] + (centre[b] - centre[s]) / scale
                num = den = 0.0
                for cc in chunks(c):
                    E = np.clip(np.minimum(cc[model.EXIT].to_numpy()[:, None], ages[None, :] + 1)
                                - np.maximum(cc[model.ENTRY].to_numpy()[:, None], ages[None, :]), 0, 1)[:, cols]
                    num += float((E * -np.log1p(-np.clip(mdl.hazards(cc)[:, cols].astype(np.float64), 0, 1 - 1e-9))).sum())
                    den += float(E.sum())
                predicted[j, b] = num / den if den > 0 else np.nan
        rate = lambda v: [[round(float(x), 6) if e else None for x, e in zip(row, en)] for row, en in zip(v / np.maximum(py, 1e-9), enough)]
        out[k] = {"x": [round(float(x), 3) for x in centre],
                  "bands": [f"{lo}–{hi - 1}" for lo, hi in FIT_AGE_BANDS],
                  "observed": rate(d),
                  "predicted": [[None if not np.isfinite(x) else round(float(x), 6) for x in row] for row in predicted],
                  "person_years": [[round(float(x)) for x in row] for row in py]}
    return out


def _bin(v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin index of each value (-1 or len(edges)-1: outside); the last bin includes its upper edge."""
    xb = np.digitize(v, edges) - 1
    return np.where(v == edges[-1], len(edges) - 2, xb)
