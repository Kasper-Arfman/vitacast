"""Step 2b: neural survival network (cross-entropy) vs. the Cox baseline, same data and split.

Run:  .venv\\Scripts\\python scripts\\train_neural.py
"""

import time

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

from vitacast import config, dataset, model, neural
from vitacast.export import write_json

EXAMPLES = [{"age": a, "sex": s} for a in (40, 60, 80) for s in ("Female", "Male")]
YEARS = np.arange(1, neural.N_BINS + 1)  # S is given at the end of each yearly bin


def c_index_at(surv: np.ndarray, df: pd.DataFrame, year: int = 10) -> float:
    """C-index using predicted risk of death by `year` years (higher risk should die first)."""
    risk = 1 - surv[:, year - 1]
    return float(concordance_index(df[model.DURATION], -risk, df[model.EVENT]))


def fit_models():
    """Fit Cox and the neural network on the same train split.

    Returns (train, test, {model name: function df -> survival matrix (n, N_BINS)}, nn_model).
    """
    df = dataset.load()
    X = model.prepare(df)
    train, test = model.split(X)
    feats = list(model.FEATURES)
    print(f"TEST_MODE={config.TEST_MODE}  device={neural.DEVICE}  train {len(train):,}  test {len(test):,}")

    t0 = time.perf_counter()
    nn_model = neural.NeuralSurvival(feats).fit(train, model.DURATION, model.EVENT)
    print(f"neural: {nn_model.epochs_run} epochs in {time.perf_counter() - t0:.1f}s, "
          f"best validation cross-entropy {nn_model.best_val:.4f}")

    # Cox, same training data, survival read off at the same yearly points
    cox = model.fit_cox(train, feats)
    cox_surv = lambda d: cox.predict_survival_function(d[feats], times=YEARS * 12).T.to_numpy()
    return train, test, {"Cox": cox_surv, "Neural network": nn_model.survival}, nn_model


def main() -> None:
    train, test, models, nn_model = fit_models()

    results = {}
    for name, surv_fn in models.items():
        s_test, s_train = surv_fn(test), surv_fn(train)
        results[name] = {
            "cross_entropy_test": neural.score_hazards(neural.hazards_from_survival(s_test), test,
                                                      model.DURATION, model.EVENT),
            "cross_entropy_train": neural.score_hazards(neural.hazards_from_survival(s_train), train,
                                                       model.DURATION, model.EVENT),
            "c_index_test": c_index_at(s_test, test),
        }
    print("\n" + pd.DataFrame(results).round(4).to_string())

    # Survival curves for the same example people as the Cox page
    ipr = float(train["income_poverty_ratio"].median())
    ex = pd.DataFrame([{"age_per_10y": e["age"] / 10, "male": int(e["sex"] == "Male"),
                        "income_poverty_ratio": ipr} for e in EXAMPLES])
    s_nn, s_cox = models["Neural network"](ex), models["Cox"](ex)
    with_start = lambda s: [1.0] + [round(float(v), 4) for v in s]
    curves = [{"label": f"{e['sex']}, {e['age']}", "age": e["age"], "sex": e["sex"],
               "neural": with_start(s_nn[i]), "cox": with_start(s_cox[i])}
              for i, e in enumerate(EXAMPLES)]
    for c in curves:
        print(f"  20-y survival {c['label']:>11}: neural {c['neural'][20]:.2f}  cox {c['cox'][20]:.2f}")

    write_json("model_neural", {
        "architecture": f"MLP {len(model.FEATURES)} -> {nn_model.hidden} -> {nn_model.hidden} -> {neural.N_BINS} yearly hazards",
        "device": neural.DEVICE,
        "epochs": nn_model.epochs_run,
        "history": [[round(a, 5), round(b, 5)] for a, b in nn_model.history],
        "results": {k: {m: round(v, 4) for m, v in r.items()} for k, r in results.items()},
        "curve_years": [0] + YEARS.tolist(),
        "curves": curves,
    })


if __name__ == "__main__":
    main()
