"""Step 3a: validate all models on the test set: calibration + Brier scores.

The models predict per year of age; here we turn that into each person's predicted survival
over their own follow-up after the exam, and compare with what actually happened.

Run:  .venv\\Scripts\\python scripts\\validate_models.py
"""

import numpy as np

from vitacast import model, validation
from vitacast.export import write_json

from train_neural import fit_models

CALIBRATION_YEARS = [5, 10]
BRIER_YEARS = list(range(1, 16))  # beyond ~15 years few people remain under observation


def main() -> None:
    _, test, models, _ = fit_models()
    months = test[model.FOLLOWUP].to_numpy().astype(float)
    died = test[model.EVENT].to_numpy().astype(int)

    out = {"calibration_years": CALIBRATION_YEARS, "brier_years": BRIER_YEARS, "models": []}
    for name, mdl in models.items():
        s = np.concatenate([model.followup_survival(mdl.hazards(c), c[model.ENTRY].to_numpy())
                            for c in validation.chunks(test)])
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
