"""Step 2a: Cox proportional hazards on the age axis (benchmark model). Exports hazard ratios.

Run:  .venv\\Scripts\\python scripts\\train_baseline.py
"""

from vitacast import config, dataset, model
from vitacast.export import write_json


def main() -> None:
    df = dataset.load()
    X = model.prepare(df)
    train, test = model.split(X)
    feats = list(model.FEATURES)
    print(f"TEST_MODE={config.TEST_MODE}  participants: {len(df):,}  usable: {len(X):,} "
          f"(dropped: {int(df['age_topcoded'].sum())} top-coded age, "
          f"{len(df) - int(df['age_topcoded'].sum()) - len(X)} missing features)")

    cox = model.Cox().fit(train, feats)
    cox.cph.print_summary(decimals=3, columns=["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"])
    s = cox.cph.summary

    write_json("model_baseline", {
        "model": "Cox proportional hazards, age as time axis",
        "n_participants": int(len(df)),
        "n_dropped_topcoded": int(df["age_topcoded"].sum()),
        "n_dropped_missing": int(len(df) - df["age_topcoded"].sum() - len(X)),
        "n_train": int(len(train)), "deaths_train": int(train[model.EVENT].sum()),
        "n_test": int(len(test)), "deaths_test": int(test[model.EVENT].sum()),
        "hazard_ratios": [
            {"feature": model.FEATURES[f], "hr": round(float(s.loc[f, "exp(coef)"]), 3),
             "lo": round(float(s.loc[f, "exp(coef) lower 95%"]), 3),
             "hi": round(float(s.loc[f, "exp(coef) upper 95%"]), 3),
             "p": float(s.loc[f, "p"])}
            for f in feats
        ],
    })


if __name__ == "__main__":
    main()
