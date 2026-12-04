"""Step 2b/2c: neural survival network on the age axis vs. Cox and a life table. Same data and split.

Run:  .venv\\Scripts\\python scripts\\train_neural.py
"""

import time

import numpy as np
import pandas as pd

from vitacast import config, dataset, lifetables, model, neural
from vitacast.export import write_json

CURRENT_YEAR = 2026
LIFE_TABLE_COUNTRY = "USA"  # official life tables used in training (UN WPP), years lifetables.TRAIN_YEARS
CELLS_WEIGHT = 1.0          # all life-table cells together weigh this x all NHANES person-years
EXAMPLES = [{"age": a, "sex": s} for a in (20, 40, 60, 80) for s in ("Female", "Male")]


def fit_models():
    """Fit life table, Cox and the neural network on the same train split.

    Returns (train, test, {name: fitted model with .hazards(df)}, nn_model).
    """
    X = model.prepare(dataset.load())
    train, test = model.split(X)
    feats = list(model.FEATURES)
    print(f"TEST_MODE={config.TEST_MODE}  device={neural.DEVICE}  train {len(train):,}  test {len(test):,}")

    cells = lifetables.cells(LIFE_TABLE_COUNTRY, float(train["income_poverty_ratio"].mean()))
    print(f"life-table cells: {len(cells):,} ({LIFE_TABLE_COUNTRY}, years "
          f"{lifetables.TRAIN_YEARS[0]}-{lifetables.TRAIN_YEARS[1]}, weight {CELLS_WEIGHT})")

    t0 = time.perf_counter()
    nn_model = neural.NeuralSurvival(feats).fit(train, cells, CELLS_WEIGHT)
    print(f"neural: {nn_model.epochs_run} epochs in {time.perf_counter() - t0:.1f}s, "
          f"best validation cross-entropy {nn_model.best_val:.4f}")

    models = {
        "Life table (age only)": model.LifeTable().fit(train),
        "Cox": model.Cox().fit(train, model.COX_FEATURES),
        "Neural network": nn_model,
    }
    return train, test, models, nn_model


def main() -> None:
    train, test, models, nn_model = fit_models()

    results = {}
    for name, mdl in models.items():
        H_test, H_train = mdl.hazards(test), mdl.hazards(train)
        results[name] = {
            "cross_entropy_test": neural.score_hazards(H_test, test),
            "cross_entropy_train": neural.score_hazards(H_train, train),
            "c_index_test": model.c_index(H_test, test),
        }
    print("\n" + pd.DataFrame(results).round(4).to_string())

    # Example people, alive today at their age: survival curve from that age onwards.
    ipr = float(train["income_poverty_ratio"].median())
    examples = []
    for e in EXAMPLES:
        person = pd.DataFrame([{"birth_decade": (CURRENT_YEAR - e["age"]) / 10,
                                "male": int(e["sex"] == "Male"), "income_poverty_ratio": ipr,
                                "income_known": 1}])
        entry = {"age": e["age"], "sex": e["sex"], "label": f"{e['sex']}, {e['age']}",
                 "born": CURRENT_YEAR - e["age"]}
        for name in ("Neural network", "Cox"):
            S = model.survival_from_age(models[name].hazards(person), e["age"])
            q10, q50, q90 = model.age_at_death_quantiles(S, e["age"])[0]
            key = "neural" if name == "Neural network" else "cox"
            entry[key] = {
                "survival": [round(float(v), 4) for v in S[0]],
                "median": None if np.isnan(q50) else round(float(q50), 1),
                "p10": None if np.isnan(q10) else round(float(q10), 1),
                "p90": None if np.isnan(q90) else round(float(q90), 1),
                "expectancy": round(float(model.life_expectancy(S, e["age"])[0]), 1),
            }
        examples.append(entry)
        n = entry["neural"]
        print(f"  {entry['label']:>11} (born {entry['born']}): neural median {n['median']} "
              f"[10-90%: {n['p10']}-{n['p90']}], Cox median {entry['cox']['median']}")

    write_json("model_neural", {
        "architecture": f"MLP {len(model.FEATURES)} -> {nn_model.hidden} -> {nn_model.hidden} "
                        f"-> {model.N_BINS} hazards (one per year of age {model.AGE_MIN}-{model.AGE_MAX - 1})",
        "device": neural.DEVICE,
        "epochs": nn_model.epochs_run,
        "training_data": {"nhanes_people": int(len(train)), "life_table_cells": int(nn_model.n_cells),
                          "life_table_country": LIFE_TABLE_COUNTRY,
                          "life_table_years": list(lifetables.TRAIN_YEARS), "cells_weight": CELLS_WEIGHT},
        "results": {k: {m: round(v, 4) for m, v in r.items()} for k, r in results.items()},
        "current_year": CURRENT_YEAR,
        "income_ratio": round(ipr, 2),
        "age_max": model.AGE_MAX,
        "examples": examples,
    })


if __name__ == "__main__":
    main()
