"""Export the trained network so the website can run it in the browser (Predict and Trends tabs).

Exports: network weights, input standardisation, the (zero) base offset, the life table, the
training population's sex counts and income deciles. The browser handles every input the user
leaves empty exactly as done here in Python:
  - sex not provided: average over women and men, weighted by their numbers in the training data
  - income not provided: average over the 10 income deciles of the training participants
    (Predict: of the survival curves; Trends: of the yearly death probabilities)

Also exports reference predictions computed in Python, used to test the JavaScript version.

Run:  .venv\\Scripts\\python scripts\\export_predictor.py
"""

import numpy as np
import pandas as pd

from vitacast import external, model, pooled
from vitacast.export import write_json

import train_neural
from train_neural import CURRENT_YEAR, fit_models

REFERENCE_CASES = [  # (age, sex or None, income ratio or None)
    (40, None, None), (40, "Female", None), (40, "Male", 1.0), (70, None, 3.5), (0, None, None),
]
TREND_CASES = [  # (age, sex or None, income or None, calendar year)
    (40, None, None, 2000), (40, "Female", None, 2023), (70, "Male", 2.0, 2050), (0, None, None, 1960),
]
TREND_YEARS = (1950, 2075)


def income_deciles(train: pd.DataFrame) -> list[float]:
    """Middle of each tenth of the training participants' incomes: used for 'income not provided'."""
    return [round(float(v), 4) for v in train["income_poverty_ratio"].quantile(np.arange(0.05, 1, 0.1))]


def income_median(train: pd.DataFrame) -> float:
    """The median income ratio of the training participants: half have less, half more."""
    return round(float(train["income_poverty_ratio"].median()), 1)


def income_top_share(train: pd.DataFrame) -> int:
    """Percent of the training participants at the income cap (5 or more): the wealthiest group."""
    return round(100 * float((train["income_poverty_ratio"] >= 5).mean()))


def trend_python(nn_model, deciles: list[float], age: int, sex, income, year: int, cohort: bool) -> float:
    """Expected age at death at `age` in calendar year `year`. Period: every later age at that
    year's risk. Cohort: every later age at the risk of the year it is reached (own birth year).
    Unknown income: yearly death probability averaged over the income deciles.
    Unknown sex: average of women and men."""
    values = []
    for s in ([sex] if sex else ["Female", "Male"]):
        incomes = [income] if income is not None else deciles
        people = pd.DataFrame({"birth_decade": 0.0, "male": int(s == "Male"), "income_poverty_ratio": incomes})
        if cohort:
            people["birth_decade"] = (year - age) / 10
            q = nn_model.hazards(people).mean(axis=0)
        else:
            q = external.period_hazards(nn_model, people, year)
        values.append(age + external.remaining_life_expectancy(q, age))
    return float(np.mean(values))


def predict_python(nn_model, sex_counts: dict[int, int], deciles: list[float], age: int, sex, income) -> np.ndarray:
    """Survival from `age`. Unknown sex: women and men weighted by their training counts.
    Unknown income: average of the survival curves at the income deciles."""
    incomes = [income] if income is not None else deciles
    rows, weights = [], []
    for male, n in sex_counts.items():
        if sex is not None and male != int(sex == "Male"):
            continue
        for inc in incomes:
            rows.append({"birth_decade": (CURRENT_YEAR - age) / 10, "male": male, "income_poverty_ratio": inc})
            weights.append(n / len(incomes))
    S = model.survival_from_age(nn_model.hazards(pd.DataFrame(rows)), age)
    return (S * np.array(weights)[:, None]).sum(axis=0) / sum(weights)


def main() -> None:
    train, _, models, _ = fit_models()
    for key, nn_model in train_neural.NETS.items():
        print(f"== {train_neural.LABELS[key]}")
        export_network(key, nn_model, train, models)


def pooled_hazard(nn_model, train: pd.DataFrame, models: dict) -> list:
    """Risk of dying per year of age from all training data pooled (surveys and CDC counts,
    every source by its true size, all years and both sexes), as on the other tabs. It stops
    (None) at the first old age with fewer than 50 person-years (~102): beyond that there are a
    handful of people and rates of 0, which would make the curve flat."""
    q = pooled.pooled_rates(train, nn_model.cells, min_exposure=50)
    old_gap = np.isnan(q) & (np.arange(len(q)) > 18)
    if old_gap.any():
        q[np.argmax(old_gap):] = np.nan
    return [None if np.isnan(v) else round(float(min(max(v, 0), 1)), 7) for v in q]


def export_network(key: str, nn_model, train: pd.DataFrame, models: dict) -> None:
    """predictor.json for the standard network, predictor_<key>.json for the others."""
    # The network's own inputs: all three, or none for an age-only network (chi^2 experiment);
    # the website's predictor passes only the inputs a network has, by name
    feats = list(nn_model.features)
    assert set(feats) <= {"birth_decade", "male", "income_poverty_ratio"}, feats

    mlp = nn_model.net.mlp
    to_list = lambda t: np.round(t.detach().cpu().numpy().astype(float), 7).tolist()
    weights = [{"W": to_list(mlp[i].weight), "b": to_list(mlp[i].bias)} for i in (0, 2, 4)]

    sex_counts = {int(m): int(n) for m, n in train["male"].value_counts().sort_index().items()}
    deciles = income_deciles(train)
    first, last = model.observed_age_range(train)
    if train_neural.WITH_CHILDREN:  # CDC counted deaths cover ages 0-17
        first = 0

    refs = []
    for age, sex, income in REFERENCE_CASES:
        S = predict_python(nn_model, sex_counts, deciles, age, sex, income)
        med = float(model.age_at_death_quantiles(S[None], age)[0, 1])  # NaN: over half alive at the last age
        refs.append({"age": age, "sex": sex, "income": income,
                     "survival": [round(float(v), 6) for v in S],
                     "median": None if np.isnan(med) else round(med, 3),
                     "expectancy": round(float(model.life_expectancy(S[None], age)[0]), 3)})
        print(f"  reference age {age}, sex {sex}, income {income}: median {refs[-1]['median']}, "
              f"expectancy {refs[-1]['expectancy']}")

    trend_refs = []
    for age, sex, income, year in TREND_CASES:
        for cohort in (False, True):
            v = trend_python(nn_model, deciles, age, sex, income, year, cohort)
            trend_refs.append({"age": age, "sex": sex, "income": income, "year": year,
                               "cohort": cohort, "age_at_death": round(v, 4)})
            print(f"  trend reference age {age}, sex {sex}, income {income}, year {year}, "
                  f"{'cohort' if cohort else 'period'}: {v:.2f}")

    write_json("predictor" if key == "standard" else f"predictor_{key}", {
        "model_id": key, "model_label": train_neural.LABELS[key],
        "current_year": CURRENT_YEAR,
        "data_years": list(train_neural.DATA_YEARS),  # calendar years with training data
        "age_min": model.AGE_MIN, "age_max": model.AGE_MAX,
        "data_age_min": first, "data_age_max": last,  # ages with training data
        "features": feats,
        "feature_mean": np.asarray(nn_model.mean, dtype=float).round(7).tolist(),
        "feature_std": np.asarray(nn_model.std, dtype=float).round(7).tolist(),
        "age_center": 60.0, "age_scale": 20.0,  # network age input = (age - 60) / 20
        "base_logit": to_list(nn_model.net.base),
        "layers": weights,
        **({"life_table_hazard": np.round(models["Life table (age only)"].hazards(train.iloc[:1])[0], 7).tolist()}
           if "Life table (age only)" in models else {}),
        "pooled_hazard": pooled_hazard(nn_model, train, models),
        "sex_counts": [sex_counts.get(0, 0), sex_counts.get(1, 0)],  # [women, men]
        "income_deciles": deciles,
        "income_median": income_median(train),  # the Forecast tab's income slider marks it
        "income_top_share": income_top_share(train),  # % at 5+: marked "top N%" on the slider
        "income_range": [float(train["income_poverty_ratio"].min()), float(train["income_poverty_ratio"].max())],
        "references": refs,
        "trend_years": list(TREND_YEARS),
        "trend_references": trend_refs,
    })
    print(f"[predictor] {sum(w['b'].__len__() for w in weights)} units, income deciles {deciles}")


if __name__ == "__main__":
    main()
