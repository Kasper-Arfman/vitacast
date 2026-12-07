"""Person-level survival data from several sources in one form, and an equal, even sample of them.

Every source becomes one row per person with the network inputs (birth_decade, male,
income_poverty_ratio) and the outcome on the age axis (entry_age, exit_age, died,
followup_months), plus a "source" column:
  NHANES  NHANES III and continuous NHANES (1988-2018), deaths to 2019
  NHIS    National Health Interview Survey 1997-2018, deaths to 2019
  NHEFS   NHANES I follow-up study (exams 1971-75), deaths to 1992

Simplified test case (TODO.md): take the SAME number of people from every source (the size of
the smallest), and within a source spread them as evenly as possible over the input space, so
no source and no common kind of person dominates. Strata: birth decade x sex x income band;
every stratum gets the same quota where it can (all of a small stratum, an equal random share
of the large ones), see even_sample.
"""

import numpy as np
import pandas as pd

from vitacast import config, dataset, model
from vitacast.data import nhefs, nhis

COLUMNS = ["source", *model.FEATURES, model.ENTRY, model.EXIT, model.EVENT, model.FOLLOWUP]
INCOME_BANDS = [0, 1, 2, 3, np.inf]  # income-to-poverty ratio bands for the strata


def _finish(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Common columns; follow-up beyond the last age bin is censored there; no-follow-up rows dropped."""
    df = df.assign(source=source)
    died_in_range = df[model.EVENT].astype(bool) & (df[model.EXIT] <= model.AGE_MAX)
    df[model.EXIT] = df[model.EXIT].clip(upper=model.AGE_MAX)
    df[model.EVENT] = died_in_range.astype(int)
    df[model.FOLLOWUP] = (df[model.EXIT] - df[model.ENTRY]) * 12
    df = df[df[model.EXIT] > df[model.ENTRY]]
    return df[COLUMNS].dropna().reset_index(drop=True)


def nhanes_people() -> pd.DataFrame:
    return _finish(model.prepare(dataset.load()), "NHANES")


def nhis_people() -> pd.DataFrame:
    """NHIS adults (built by nhis.build_cells). Interview at mid-year; same conventions as NHANES:
    age a at interview = a + 0.5. Top-coded ages and unknown income left out."""
    d = pd.read_parquet(nhis.PEOPLE_PATH)
    d = d[~d["age_topcoded"] & d["income_poverty_ratio"].notna()]
    entry = d["age"] + 0.5
    return _finish(pd.DataFrame({
        "birth_decade": (d["survey_year"] + 0.5 - entry) / 10,
        "male": (d["sex"] == "Male").astype(int),
        "income_poverty_ratio": d["income_poverty_ratio"].astype(float),
        model.ENTRY: entry, model.EXIT: entry + d["followup_years"],
        model.EVENT: d["died"].astype(int),
    }), "NHIS")


def nhefs_people() -> pd.DataFrame:
    d = nhefs.load()
    return _finish(pd.DataFrame({
        "birth_decade": d["birth"] / 10, "male": d["male"],
        "income_poverty_ratio": d["income_poverty_ratio"],
        model.ENTRY: d["exam"] - d["birth"], model.EXIT: d["end"] - d["birth"],
        model.EVENT: d["died"],
    }), "NHEFS")


SOURCES = {"NHANES": nhanes_people, "NHIS": nhis_people, "NHEFS": nhefs_people}


def strata(df: pd.DataFrame) -> pd.Series:
    """Birth decade x sex x income band, as one label per person."""
    decade = (np.floor(df["birth_decade"])).astype(int).astype(str)
    band = pd.cut(df["income_poverty_ratio"], INCOME_BANDS, right=False, labels=False).astype(str)
    return decade + "|" + df["male"].astype(str) + "|" + band


def even_sample(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """n people spread as evenly as possible over the strata: the largest common quota q with
    sum over strata of min(size, q) <= n; the few left over go to random strata with room."""
    groups = strata(df)
    sizes = groups.value_counts()
    if n >= len(df):
        return df
    lo, hi = 0, int(sizes.max())
    while lo < hi:  # largest q that fits
        q = (lo + hi + 1) // 2
        lo, hi = (q, hi) if np.minimum(sizes, q).sum() <= n else (lo, q - 1)
    take = np.minimum(sizes, lo)
    room = sizes[sizes > lo].index.to_numpy()
    extra = rng.choice(room, size=n - int(take.sum()), replace=False) if n > take.sum() else []
    take[extra] += 1
    picks = [rng.choice(np.flatnonzero(groups.to_numpy() == g), size=int(k), replace=False)
             for g, k in take.items() if k > 0]
    return df.iloc[np.sort(np.concatenate(picks))].reset_index(drop=True)


def equal_sample(sources=tuple(SOURCES)) -> pd.DataFrame:
    """The same number of people from every source (the smallest source's size), each an even
    sample over its strata. Reproducible (config.RANDOM_SEED)."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    tables = {s: SOURCES[s]() for s in sources}
    n = min(len(t) for t in tables.values())
    out = pd.concat([even_sample(t, n, rng) for t in tables.values()], ignore_index=True)
    print("[pooled] " + ", ".join(f"{s}: {len(t):,} people" for s, t in tables.items())
          + f" -> {n:,} from each ({len(out):,} in all)")
    return out


def counts_by_age(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(deaths, person-years) per year of age (model.AGES)."""
    entry, exit_ = df[model.ENTRY].to_numpy(), df[model.EXIT].to_numpy()
    k = model.AGES[:, None]
    exposure = np.clip(np.minimum(exit_[None, :], k + 1) - np.maximum(entry[None, :], k), 0, None).sum(1)
    death_bin = np.floor(exit_).astype(int)
    deaths = np.bincount(death_bin[df[model.EVENT].to_numpy() == 1] - model.AGE_MIN, minlength=model.N_BINS)[:model.N_BINS]
    return deaths.astype(float), exposure


def rates_by_age(df: pd.DataFrame) -> np.ndarray:
    """Deaths / person-years per year of age (model.AGES), NaN where nobody was observed."""
    deaths, exposure = counts_by_age(df)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(exposure > 0, deaths / exposure, np.nan)


def pooled_rates(people: pd.DataFrame, cells: pd.DataFrame | None = None,
                 min_exposure: float = 0.0) -> np.ndarray:
    """All training data in one curve: total deaths / total exposure per year of age, over the
    participants of every survey and the cells of counted deaths (each cell once, however many
    income rows it has). Every source counts by its true size. NaN where there are no data, or
    fewer than `min_exposure` person-years (too few to estimate a rate)."""
    deaths, exposure = counts_by_age(people)
    if cells is not None and len(cells):
        c = cells.drop_duplicates("cell_id") if "cell_id" in cells else cells
        idx = c["age_idx"].to_numpy(dtype=int)
        deaths = deaths + np.bincount(idx, weights=(c["qx"] * c["exposure"]).to_numpy(), minlength=model.N_BINS)[:model.N_BINS]
        exposure = exposure + np.bincount(idx, weights=c["exposure"].to_numpy(dtype=float), minlength=model.N_BINS)[:model.N_BINS]
<<<<<<< Updated upstream
=======
    return deaths, exposure


def population_band(age) -> np.ndarray:
    """Age groups for weighting to the population: age 0 (-2), ages 1-17 (-1; the CDC counts),
    then 10-year bands from 18 (0 = 18-27, ..., 7 = 88+). Coarse enough that every band holds
    thousands of survey person-years. Also used in SQL on the Fit tab (keep the two the same)."""
    age = np.asarray(age)
    return np.where(age == 0, -2, np.where(age < 18, -1, (np.minimum(age, 88) - 18) // 10))


def population_weights(people: pd.DataFrame, population: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Weight per person so that the survey participants together stand for the US population:
    each person-year in group g (age band x sex, population_band) counts population_g / sample_g,
    where population_g is the person-years of the whole US population in that group
    (`population`: columns age_idx, male, exposure, for the calendar years of the data; the UN
    tables, head counts only, no death rates) and sample_g the person-years of all `people`
    (every survey together) in it. A person's weight is the mean over their own follow-up.
    Returns (weights, table of groups) for the report."""
    entry, exit_ = people[model.ENTRY].to_numpy(), people[model.EXIT].to_numpy()
    E = np.clip(np.minimum(exit_[:, None], model.AGES[None, :] + 1)
                - np.maximum(entry[:, None], model.AGES[None, :]), 0, None)  # (n, K) person-years
    i, k = np.nonzero(E)
    male = people["male"].to_numpy().astype(int)
    sample = pd.DataFrame({"band": population_band(model.AGES[k]), "male": male[i], "e": E[i, k]})
    pop = (pd.DataFrame({"band": population_band(population["age_idx"].to_numpy() + model.AGE_MIN),
                         "male": population["male"].to_numpy().astype(int),
                         "population": population["exposure"].to_numpy(dtype=float)})
           .groupby(["band", "male"])["population"].sum())
    groups = sample.groupby(["band", "male"])["e"].sum().rename("sample").to_frame().join(pop)
    groups["weight"] = groups["population"] / groups["sample"]
    keys = pd.MultiIndex.from_arrays([sample["band"], sample["male"]])
    w_cell = groups["weight"].reindex(keys).fillna(0.0).to_numpy()  # no population count: weight 0
    num = np.bincount(i, weights=E[i, k] * w_cell, minlength=len(people))
    den = np.bincount(i, weights=E[i, k], minlength=len(people))
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(den > 0, num / den, 0.0)
    return w, groups.reset_index()


def pooled_rates(people: pd.DataFrame, cells: pd.DataFrame | None = None,
                 min_exposure: float = 0.0) -> np.ndarray:
    """All training data in one curve: total deaths / total exposure per year of age (see
    pooled_counts). NaN where there are no data, or fewer than `min_exposure` person-years (too
    few to estimate a rate)."""
    deaths, exposure = pooled_counts(people, cells)
>>>>>>> Stashed changes
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((exposure > 0) & (exposure >= min_exposure), deaths / exposure, np.nan)
