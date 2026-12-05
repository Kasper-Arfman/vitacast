"""Step 3b: model evaluation for the Validation page (web/src/data/evaluation.json).

Runs on the trained (cached) models; trains nothing. Per model, on the test set unless noted:
  accuracy         cross-entropy (test, train, per source), C-index
  calibration      whole age-at-death distribution (PIT / D-calibration) and confidence vs
                   accuracy of the 5- and 10-year predictions
  entropy          how spread out the predicted ages at death are: for the test people, and at
                   random points spread uniformly over the input space (also where there is no data)
  overfitting      train vs test cross-entropy, overall and per source
  self-consistency births per year x the model's survival curves -> deaths and population per
                   calendar year, compared with the UN's US numbers

Run:  .venv\\Scripts\\python scripts\\evaluate_models.py
"""

import numpy as np
import pandas as pd

from vitacast import config, external, model, neural, validation
from vitacast.data import births, wpp
from vitacast.export import write_json

import validate_external
from export_predictor import income_deciles
from train_neural import fit_models

RELIABILITY_YEARS = [5, 10]
N_POINTS = 4096           # random input points for the entropy over the input space
CONSISTENCY_YEARS = (1950, 2023)
AGE_PROFILE_YEARS = [1980, 2000, 2019]
MALE_BIRTH_SHARE = 0.512  # about 105 boys per 100 girls


def random_points(train: pd.DataFrame, n: int) -> pd.DataFrame:
    """Inputs drawn uniformly over their training range (0/1 inputs: equal chance), and a
    starting age from 0 to the oldest age at the exam. Same idea as neural.InputSpace."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    pts = {}
    for f in model.FEATURES:
        v = train[f].to_numpy(dtype=float)
        pts[f] = rng.integers(0, 2, n).astype(float) if set(np.unique(v)) <= {0.0, 1.0} \
            else rng.uniform(v.min(), v.max(), n)
    pts["start_age"] = rng.integers(0, int(np.floor(train[model.ENTRY].max())) + 1, n)
    return pd.DataFrame(pts)


def per_source(H: np.ndarray, df: pd.DataFrame) -> dict[str, dict]:
    if "source" not in df:
        return {}
    return {s: {"cross_entropy": round(neural.score_hazards(H[m], df[m]), 4), "n": int(m.sum())}
            for s in pd.unique(df["source"]) for m in [(df["source"] == s).to_numpy()]}


def cohort_curves(mdl, deciles: list[float], born: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per birth year: P(alive at the start of age a) and P(die during age a), from birth.
    Mix of both sexes (birth sex ratio) and the 10 income deciles (equal weights)."""
    rows = pd.DataFrame([{"birth_decade": b / 10, "male": m, "income_poverty_ratio": inc}
                         for b in born for m in (0, 1) for inc in deciles])
    H = mdl.hazards(rows).reshape(len(born), 2, len(deciles), -1)
    S = np.cumprod(np.concatenate([np.ones(H.shape[:3] + (1,)), 1 - H[..., :-1]], axis=-1), axis=-1)
    w = np.array([1 - MALE_BIRTH_SHARE, MALE_BIRTH_SHARE])[None, :, None, None] / len(deciles)
    return (S * w).sum((1, 2)), (S * H * w).sum((1, 2))


def un_usa() -> pd.DataFrame:
    """UN US deaths (mx x person-years) and population by year and single age, both sexes."""
    t = wpp.load()
    t = t[t["iso3"] == "USA"]
    t = t.assign(deaths=t["mx"] * t["exposure"])
    return t.groupby(["year", "age"], observed=True)[["deaths", "exposure"]].sum().reset_index()


def self_consistency(models: dict, deciles: list[float]) -> dict:
    """Births x survival -> deaths and population per calendar year, for people born from the
    first year with birth counts on (older people are left out on both sides)."""
    b = births.us_births()
    born, n_born = b["year"].to_numpy(), b["births"].to_numpy(dtype=float)
    first_born = int(born.min())
    years = np.arange(CONSISTENCY_YEARS[0], CONSISTENCY_YEARS[1] + 1)
    un = un_usa()
    un = un[un["year"].between(*CONSISTENCY_YEARS)]
    un = un[un["age"] <= un["year"] - first_born]  # same people: born first_born or later
    un_year = un.groupby("year")[["deaths", "exposure"]].sum()

    out = {"years": years.tolist(), "first_born": first_born,
           "un_deaths": un_year["deaths"].reindex(years).round().astype(int).tolist(),
           "un_population": un_year["exposure"].reindex(years).round().astype(int).tolist(),
           "profile_years": AGE_PROFILE_YEARS, "profile_ages": list(range(0, 101)),
           "un_profile": {}, "models": {}}
    for y in AGE_PROFILE_YEARS:
        u = un[un["year"] == y].set_index("age").reindex(range(0, 101))
        out["un_profile"][str(y)] = {"deaths": u["deaths"].round().fillna(0).astype(int).tolist(),
                                     "population": u["exposure"].round().fillna(0).astype(int).tolist()}

    for name, mdl in models.items():
        S, D = cohort_curves(mdl, deciles, born)  # (cohorts, ages)
        deaths, pop, prof = [], [], {}
        for y in years:
            age = y - born
            ok = (age >= 0) & (age < S.shape[1])
            deaths.append(float((n_born[ok] * D[ok, age[ok]]).sum()))
            # Population in mid-year ~ the average of alive at the start of age a and a + 1
            S_mid = (S[ok, age[ok]] + np.where(age[ok] + 1 < S.shape[1], S[ok, np.minimum(age[ok] + 1, S.shape[1] - 1)], 0)) / 2
            pop.append(float((n_born[ok] * S_mid).sum()))
        for y in AGE_PROFILE_YEARS:
            d = np.zeros(101)
            p = np.zeros(101)
            for i, bb in enumerate(born):
                a = y - bb
                if 0 <= a <= 100:
                    d[a] = n_born[i] * D[i, a]
                    p[a] = n_born[i] * (S[i, a] + S[i, a + 1]) / 2
            prof[str(y)] = {"deaths": d.round().astype(int).tolist(), "population": p.round().astype(int).tolist()}
        out["models"][name] = {"deaths": np.round(deaths).astype(int).tolist(),
                               "population": np.round(pop).astype(int).tolist(), "profile": prof}
        i = years.tolist().index(2019)
        print(f"  {name}: 2019 deaths {deaths[i]:,.0f} (UN {out['un_deaths'][i]:,}), "
              f"population {pop[i]:,.0f} (UN {out['un_population'][i]:,})")
    return out


def un_resemblance(models: dict, train: pd.DataFrame) -> dict[str, dict]:
    """Per model, the same test as validate_external (official method, UN never trained on):
    mean |model - UN| remaining life expectancy at its ages, and the US rank among all countries
    by closeness of death rates, over its years and both sexes."""
    un = wpp.load()
    countries = un[un["loc_type"] == "Country/Area"]
    out = {}
    for name, mdl in models.items():
        gaps, ranks = [], []
        for year in validate_external.YEARS:
            un_year = countries[countries["year"] == year]
            for sex, male in validate_external.SEXES.items():
                pop = train[train["male"] == male][list(model.FEATURES)]
                q = external.period_hazards(mdl, pop, year)
                us = un_year[(un_year["iso3"] == "USA") & (un_year["sex"] == sex)].set_index("age")
                gaps += [abs(external.remaining_life_expectancy(q, a) - float(us.loc[a, "ex"]))
                         for a in validate_external.EX_AGES]
                ranked = external.closest_locations(q, un_year[un_year["sex"] == sex],
                                                    validate_external.COMPARE_AGES, top=10_000)
                ranks.append(int(ranked.query("location == 'United States of America'").index[0]) + 1)
        out[name] = {"mean_abs_gap_years": round(float(np.mean(gaps)), 3), "mean_us_rank": round(float(np.mean(ranks)), 2)}
        print(f"  {name}: remaining life expectancy off by {np.mean(gaps):.2f} y on average, US rank {np.mean(ranks):.1f}")
    return out


def main() -> None:
    train, test, models, _ = fit_models()
    entry, exit_ = test[model.ENTRY].to_numpy(), test[model.EXIT].to_numpy()
    months = test[model.FOLLOWUP].to_numpy().astype(float)
    died = test[model.EVENT].to_numpy().astype(int)
    pts = random_points(train, N_POINTS)

    out = {"n_test": int(len(test)), "deaths_test": int(died.sum()), "n_train": int(len(train)),
           "reliability_years": RELIABILITY_YEARS, "n_points": N_POINTS, "models": []}
    for name, mdl in models.items():
        H_te, H_tr = mdl.hazards(test), mdl.hazards(train)
        ce_te, ce_tr = neural.score_hazards(H_te, test), neural.score_hazards(H_tr, train)
        s = model.followup_survival(H_te, entry)
        u = validation.pit(H_te, entry, exit_)
        dcal = validation.distribution_calibration(u, died)
        rel = {str(y): validation.confidence_reliability(1 - s[:, y - 1], months, died, y)
               for y in RELIABILITY_YEARS}
        ent_people = validation.death_age_entropy(H_te, entry)
        ent_points = validation.death_age_entropy(mdl.hazards(pts), pts["start_age"].to_numpy())
        out["models"].append({
            "name": name,
            "accuracy": {"cross_entropy_test": round(ce_te, 4), "cross_entropy_train": round(ce_tr, 4),
                         "c_index_test": round(model.c_index(H_te, test), 4)},
            "per_source": {"test": per_source(H_te, test), "train": per_source(H_tr, train)},
            "calibration": {"distribution": dcal, "reliability": rel},
            "entropy": {"test_people": round(float(ent_people.mean()), 4),
                        "random_points": round(float(ent_points.mean()), 4),
                        # entropy by starting age, at the random points (10-year groups)
                        "by_start_age": pts.assign(e=ent_points).groupby(pts["start_age"] // 10 * 10)["e"]
                                           .mean().round(4).to_dict()},
            "overfitting": {"gap": round(ce_te - ce_tr, 4)},
        })
        print(f"== {name}: CE test {ce_te:.4f} train {ce_tr:.4f}; D-calibration error {dcal['error']}; "
              f"entropy people {ent_people.mean():.3f} points {ent_points.mean():.3f}")

    for m in out["models"]:  # JSON keys must be strings
        m["entropy"]["by_start_age"] = {str(int(k)): v for k, v in m["entropy"]["by_start_age"].items()}
    print("== self-consistency (births x survival)")
    out["self_consistency"] = self_consistency(models, income_deciles(train))
    print("== resemblance to the UN life tables")
    out["un"] = un_resemblance(models, train)
    out["un_years"], out["un_ages"] = validate_external.YEARS, validate_external.EX_AGES
    write_json("evaluation", out)


if __name__ == "__main__":
    main()
