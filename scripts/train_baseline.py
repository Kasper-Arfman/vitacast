"""Step 2a: baseline Cox model (age, sex, income) vs. an age-only benchmark. Exports results.

Run:  .venv\\Scripts\\python scripts\\train_baseline.py
"""

import numpy as np
import pandas as pd

from vitacast import config, dataset, model
from vitacast.export import write_json

HORIZON_MONTHS = 240  # survival curves up to 20 years after the exam
EXAMPLES = [  # example people for survival curves (income = median of training data)
    {"age": a, "sex": s} for a in (40, 60, 80) for s in ("Female", "Male")
]


def main() -> None:
    df = dataset.load()
    X = model.prepare(df)
    n_dropped = len(df) - len(X)
    train, test = model.split(X)
    feats = list(model.FEATURES)

    print(f"TEST_MODE={config.TEST_MODE}  participants: {len(df):,}  "
          f"dropped (missing features): {n_dropped:,}")
    print(f"train: {len(train):,} ({int(train[model.EVENT].sum())} deaths)   "
          f"test: {len(test):,} ({int(test[model.EVENT].sum())} deaths)")

    cox = model.fit_cox(train, feats)
    age_only = model.fit_cox(train, ["age_per_10y"])
    print()
    cox.print_summary(decimals=3, columns=["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"])

    scores = {
        "full_train": model.c_index(cox, train),
        "full_test": model.c_index(cox, test),
        "age_only_test": model.c_index(age_only, test),
    }
    print("\nC-index:", {k: round(v, 3) for k, v in scores.items()})

    # Survival curves for example people
    ipr = float(train["income_poverty_ratio"].median())
    times = np.arange(0, HORIZON_MONTHS + 1, 6)
    ex = [{"age_per_10y": e["age"] / 10, "male": int(e["sex"] == "Male"), "income_poverty_ratio": ipr}
          for e in EXAMPLES]
    surv = cox.predict_survival_function(pd.DataFrame(ex), times=times)
    curves = [{"label": f"{e['sex']}, {e['age']}", "age": e["age"], "sex": e["sex"],
               "survival": [round(float(v), 4) for v in surv[i].values]}
              for i, e in enumerate(EXAMPLES)]
    for c in curves:
        print(f"  10-y / 20-y survival, {c['label']:>11}: "
              f"{c['survival'][20]:.2f} / {c['survival'][40]:.2f}")

    s = cox.summary
    write_json("model_baseline", {
        "model": "Cox proportional hazards",
        "n_participants": int(len(df)),
        "n_dropped_missing": int(n_dropped),
        "n_train": int(len(train)), "deaths_train": int(train[model.EVENT].sum()),
        "n_test": int(len(test)), "deaths_test": int(test[model.EVENT].sum()),
        "c_index": {k: round(v, 3) for k, v in scores.items()},
        "hazard_ratios": [
            {"feature": model.FEATURES[f], "hr": round(float(s.loc[f, "exp(coef)"]), 3),
             "lo": round(float(s.loc[f, "exp(coef) lower 95%"]), 3),
             "hi": round(float(s.loc[f, "exp(coef) upper 95%"]), 3),
             "p": float(s.loc[f, "p"])}
            for f in feats
        ],
        "curves_income_ratio": round(ipr, 2),
        "curve_years": [round(t / 12, 1) for t in times],
        "curves": curves,
    })


if __name__ == "__main__":
    main()
