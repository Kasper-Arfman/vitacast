"""Predictions from a person's birth year only (age today = CURRENT_YEAR - birth year);
exported for the website's Predict tab.

The model receives the birth year; the survival curve starts at the age they have today
(they are alive now). Unknown inputs (sex, income) are averaged out: for a given age we predict for every training
participant as if they had that age and the matching birth year, and average the survival
curves. That is the expected outcome for a random person of that age.

Run:  .venv\\Scripts\\python scripts\\predict_by_age.py
"""

import numpy as np

from vitacast import model
from vitacast.export import write_json

from train_neural import CURRENT_YEAR, fit_models

PREDICT_AGES = range(0, 101)  # below 18 the model extrapolates (no data on children yet)


def summarise(S: np.ndarray, age: int) -> dict:
    """S: survival from `age` to AGE_MAX, shape (n_ages,). Returns curve, death-age density, stats."""
    q10, q50, q90 = model.age_at_death_quantiles(S[None, :], age)[0]
    r = lambda v: None if np.isnan(v) else round(float(v), 1)
    density = -np.diff(S)  # P(die during each year of age)
    return {
        "survival": [round(float(v), 4) for v in S],
        "death_density": [round(float(v), 5) for v in density],
        "median": r(q50), "p10": r(q10), "p90": r(q90),
        "expectancy": round(float(model.life_expectancy(S[None, :], age)[0]), 1),
    }


def main() -> None:
    train, _, models, _ = fit_models()
    nn_model, life = models["Neural network"], models["Life table (age only)"]

    out = {}
    for age in PREDICT_AGES:
        population = train[list(model.FEATURES)].copy()
        population["birth_decade"] = (CURRENT_YEAR - age) / 10
        S_nn = model.survival_from_age(nn_model.hazards(population), age).mean(axis=0)
        S_lt = model.survival_from_age(life.hazards(population.iloc[:1]), age)[0]
        out[str(age)] = {"neural": summarise(S_nn, age), "life_table": summarise(S_lt, age)}

    for age in (20, 40, 60, 80, 100):
        n, l = out[str(age)]["neural"], out[str(age)]["life_table"]
        print(f"  age {age:>3}: neural median {n['median']} [10-90%: {n['p10']}-{n['p90']}], "
              f"expectancy {n['expectancy']} | life table median {l['median']}")

    write_json("predict_age", {
        "current_year": CURRENT_YEAR,
        # outside this observed age range the curves are extrapolated
        "data_age_min": model.observed_age_range(train)[0],
        "data_age_max": model.observed_age_range(train)[1],
        "age_min": min(PREDICT_AGES), "age_max_input": max(PREDICT_AGES), "age_max": model.AGE_MAX,
        "n_population": int(len(train)),
        "ages": out,
    })


if __name__ == "__main__":
    main()
