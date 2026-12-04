"""Export the trained network so the website can run it in the browser (Predict tab).

Exports: network weights, input standardisation, the Gompertz base curve, the life table, and
the training population's (sex, income) combinations with counts. The browser averages over
that population for every input the user leaves empty, exactly as done here in Python.

Also exports reference predictions computed in Python, used to test the JavaScript version.

Run:  .venv\\Scripts\\python scripts\\export_predictor.py
"""

import numpy as np
import pandas as pd

from vitacast import lifetables, model
from vitacast.export import write_json

from train_neural import CURRENT_YEAR, fit_models

REFERENCE_CASES = [  # (age, sex or None, income ratio or None)
    (40, None, None), (40, "Female", None), (40, "Male", 1.0), (70, None, 3.5), (0, None, None),
]


def predict_python(nn_model, train: pd.DataFrame, age: int, sex, income) -> np.ndarray:
    """Survival from `age`, averaging over the training population for unknown inputs."""
    pop = train[list(model.FEATURES)].copy()
    if sex is not None:
        pop = pop[pop["male"] == int(sex == "Male")]
    if income is not None:
        pop["income_poverty_ratio"] = income
    pop["birth_decade"] = (CURRENT_YEAR - age) / 10
    return model.survival_from_age(nn_model.hazards(pop), age).mean(axis=0)


def main() -> None:
    train, _, models, nn_model = fit_models()
    feats = list(model.FEATURES)
    assert feats == ["birth_decade", "male", "income_poverty_ratio", "income_known"], feats

    mlp = nn_model.net.mlp
    to_list = lambda t: np.round(t.detach().cpu().numpy().astype(float), 7).tolist()
    weights = [{"W": to_list(mlp[i].weight), "b": to_list(mlp[i].bias)} for i in (0, 2, 4)]

    pop = (train[["male", "income_poverty_ratio"]].value_counts().reset_index(name="count"))
    _, last = model.observed_age_range(train)
    first = lifetables.AGES[0]  # life tables cover childhood; NHANES starts at 18

    refs = []
    for age, sex, income in REFERENCE_CASES:
        S = predict_python(nn_model, train, age, sex, income)
        refs.append({"age": age, "sex": sex, "income": income,
                     "survival": [round(float(v), 6) for v in S],
                     "median": round(float(model.age_at_death_quantiles(S[None], age)[0, 1]), 3),
                     "expectancy": round(float(model.life_expectancy(S[None], age)[0]), 3)})
        print(f"  reference age {age}, sex {sex}, income {income}: median {refs[-1]['median']}, "
              f"expectancy {refs[-1]['expectancy']}")

    write_json("predictor", {
        "current_year": CURRENT_YEAR,
        "life_table_years": list(lifetables.TRAIN_YEARS),
        "age_min": model.AGE_MIN, "age_max": model.AGE_MAX,
        "data_age_min": first, "data_age_max": last,
        "features": feats,
        "feature_mean": np.asarray(nn_model.mean, dtype=float).round(7).tolist(),
        "feature_std": np.asarray(nn_model.std, dtype=float).round(7).tolist(),
        "age_center": 60.0, "age_scale": 20.0,  # network age input = (age - 60) / 20
        "base_logit": to_list(nn_model.net.base),
        "layers": weights,
        "life_table_hazard": np.round(models["Life table (age only)"].hazards(train.iloc[:1])[0], 7).tolist(),
        "population": {"male": pop["male"].astype(int).tolist(),
                       "income": pop["income_poverty_ratio"].astype(float).tolist(),
                       "count": pop["count"].astype(int).tolist()},
        "income_range": [float(train["income_poverty_ratio"].min()), float(train["income_poverty_ratio"].max())],
        "references": refs,
    })
    print(f"[predictor] {sum(w['b'].__len__() for w in weights)} units, "
          f"population: {len(pop):,} distinct (sex, income) combinations from {len(train):,} people")


if __name__ == "__main__":
    main()
