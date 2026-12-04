"""Step 3a: validate Cox and the neural network on the test set: calibration + Brier scores.

Run:  .venv\\Scripts\\python scripts\\validate_models.py
"""

import numpy as np

from vitacast import model, neural, validation
from vitacast.export import write_json

from train_neural import fit_models

CALIBRATION_YEARS = [5, 10]
BRIER_YEARS = list(range(1, 16))  # beyond ~15 years few people remain under observation


def main() -> None:
    train, test, models, _ = fit_models()
    months = test[model.DURATION].to_numpy().astype(float)
    died = test[model.EVENT].to_numpy().astype(int)

    # Add the no-skill reference: everyone gets the training set's average survival curve.
    pop = validation.population_survival(train[model.DURATION].to_numpy().astype(float),
                                         train[model.EVENT].to_numpy().astype(int),
                                         len(test), neural.N_BINS)
    survs = {name: fn(test) for name, fn in models.items()}
    survs["Population average (no skill)"] = pop

    out = {"calibration_years": CALIBRATION_YEARS, "brier_years": BRIER_YEARS, "models": []}
    for name, s in survs.items():
        brier = validation.brier_scores(s, months, died, BRIER_YEARS)
        ibs = validation.integrated_brier(brier)
        cal = {y: validation.calibration(s, months, died, y) for y in CALIBRATION_YEARS}
        # Calibration error: mean |predicted - observed| over groups (lower = better)
        cal_err = {y: float(np.mean([abs(g["predicted"] - g["observed"]) for g in c]))
                   for y, c in cal.items()}

        print(f"\n=== {name}")
        print(f"integrated Brier (years 1-{BRIER_YEARS[-1]}): {ibs:.4f}")
        for y in CALIBRATION_YEARS:
            print(f"{y}-year calibration, mean |pred - obs| = {cal_err[y]:.3f}")
            print("   predicted: " + " ".join(f"{g['predicted']:.2f}" for g in cal[y]))
            print("   observed:  " + " ".join(f"{g['observed']:.2f}" for g in cal[y]))

        out["models"].append({
            "name": name,
            "integrated_brier": round(ibs, 4),
            "brier": [round(brier[y], 4) for y in BRIER_YEARS],
            "calibration": {str(y): cal[y] for y in CALIBRATION_YEARS},
            "calibration_error": {str(y): round(v, 4) for y, v in cal_err.items()},
        })

    out["n_test"], out["deaths_test"] = int(len(test)), int(died.sum())
    write_json("validation", out)


if __name__ == "__main__":
    main()
