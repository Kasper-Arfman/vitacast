"""Experiment: maximum-entropy network with another fidelity metric, or maxent points only at ages
with data. Trains ONE network from the cached age-only network (same data, split and settings as
train_neural), touches no cache and no website file, and prints the main scores next to the
cached standard and maxent networks.

Run (from scripts/):  ..\\.venv\\Scripts\\python experiment_fidelity.py <variant>
  variants: ls_0.1, ls_0.01 (least squares, T), ce_adult_0.1 (cross-entropy, points from age 18)
"""

import json
import sys
import time

import numpy as np

from vitacast import model, neural, pooled, validation

import train_neural as tn
from evaluate_models import cohort_curves, random_points, un_usa
from export_predictor import income_deciles
from vitacast.data import births

VARIANTS = {
    "ls_0.1": dict(fidelity="least_squares", maxent_T=0.1),
    "ls_0.01": dict(fidelity="least_squares", maxent_T=0.01),
    "ce_adult_0.1": dict(fidelity="cross_entropy", maxent_T=0.1, maxent_min_age=18),
}


def scores(name, mdl, train, test, pts, deciles, un19):
    H = mdl.hazards(test)
    entry, months = test[model.ENTRY].to_numpy(), test[model.FOLLOWUP].to_numpy().astype(float)
    died = test[model.EVENT].to_numpy().astype(int)
    s = model.followup_survival(H, entry)
    ibs = validation.integrated_brier(validation.brier_scores(s, months, died, list(range(1, 16))))
    dcal = validation.distribution_calibration(validation.pit(H, entry, test[model.EXIT].to_numpy()), died)
    ent = validation.death_age_entropy(mdl.hazards(pts), pts["start_age"].to_numpy()).mean()
    b = births.us_births()
    born, n = b["year"].to_numpy(), b["births"].to_numpy(dtype=float)
    _, D = cohort_curves(mdl, deciles, born)
    a = 2019 - born
    ok = (a >= 0) & (a < D.shape[1])
    d = n[ok] * D[ok, a[ok]]
    child = d[a[ok] < 18].sum()
    out = {"model": name, "ce_test": round(neural.score_hazards(H, test), 4), "brier": round(ibs, 4),
           "dcal_gap": dcal["error"], "entropy_points": round(float(ent), 3),
           "deaths_2019_vs_un": f"{d.sum() / un19['all'] - 1:+.0%}",
           "child_deaths_2019": int(child), "un_child_deaths": int(un19["child"])}
    print(json.dumps(out), flush=True)
    return out


def main(variant: str):
    X = pooled.equal_sample(tn.SOURCES)
    train, test = model.split(X)
    pre = neural.NeuralSurvival.load(next(tn.NET_CACHE.glob("age_only_*.pt")))
    t0 = time.perf_counter()
    net = neural.NeuralSurvival(list(model.FEATURES), maxent_points=tn.MAXENT_POINTS, patience=tn.PATIENCE,
                                max_minutes=tn.MAX_MINUTES, **VARIANTS[variant]).fit(
        train, None, init=pre, init_label="pre-trained: age only")
    print(f"[{variant}] {net.epochs_run} epochs in {time.perf_counter() - t0:.0f}s ({net.stop_reason})", flush=True)

    pts, deciles = random_points(train, 4096), income_deciles(train)
    u = un_usa()
    u19 = u[(u["year"] == 2019) & (u["age"] <= 2019 - 1909)]
    un19 = {"all": u19["deaths"].sum(), "child": u19.loc[u19["age"] < 18, "deaths"].sum()}
    scores(variant, net, train, test, pts, deciles, un19)
    if variant == "ls_0.1":  # reference rows, once
        for key in ("standard", "maxent"):
            scores(f"cached {key}", neural.NeuralSurvival.load(next(tn.NET_CACHE.glob(f"{key}_*.pt"))),
                   train, test, pts, deciles, un19)


if __name__ == "__main__":
    main(sys.argv[1])
