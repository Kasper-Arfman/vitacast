"""Experiment: does longer training help? Trains the standard network (T = 0) for MINUTES from the
cached age-only network, on exactly the data, split and settings of train_neural, and compares
the test cross-entropy (all people and per source) with the cached 1-minute network. Touches no
cache and no website file.

Run (from scripts/):  ..\\.venv\\Scripts\\python experiment_longer.py [minutes]
"""

import sys
import time

import numpy as np
import pandas as pd

from vitacast import model, neural, pooled
from vitacast.data import cdc

import train_neural as tn


def data():
    """Train/test people and child cells, built as in train_neural._fit_models."""
    X = pooled.equal_sample(tn.SOURCES)
    train, test = model.split(X)
    deciles = train["income_poverty_ratio"].quantile(np.arange(0.05, 1, 0.1)).tolist()
    return train, test, cdc.cells(tn.CHILD_YEARS, deciles)


def test_scores(net, test):
    H = net.hazards(test)
    out = {"all": neural.score_hazards(H, test)}
    for s in tn.SOURCES:
        m = (test["source"] == s).to_numpy()
        out[s] = neural.score_hazards(H[m], test[m])
    return {k: round(float(v), 5) for k, v in out.items()}


def main(minutes: float):
    train, test, cells = data()
    pre = neural.NeuralSurvival.load(next(tn.NET_CACHE.glob("age_only_*.pt")))
    cached = neural.NeuralSurvival.load(next(tn.NET_CACHE.glob("standard_*.pt")))
    print(f"cached 1-min network, test: {test_scores(cached, test)}", flush=True)

    t0 = time.perf_counter()
    net = neural.NeuralSurvival(list(model.FEATURES), maxent_points=tn.MAXENT_POINTS,
                                patience=tn.PATIENCE, max_minutes=minutes).fit(
        train, cells, tn.CELLS_WEIGHT, min_pull=tn.MIN_PULL, equal_pull=tn.EQUAL_PULL,
        init=pre, init_label="pre-trained: age only")
    print(f"{minutes:g}-min network: {net.epochs_run} epochs in {time.perf_counter() - t0:.0f}s "
          f"({net.stop_reason}), best validation loss {net.best_val:.6f}", flush=True)
    print(f"{minutes:g}-min network, test: {test_scores(net, test)}", flush=True)
    # Validation loss along the way: how much is still gained per stretch of epochs
    tr = pd.DataFrame(net.trace)
    for e in (100, 500, 1000, 2000, 4000, 8000, net.epochs_run - 1):
        r = tr[tr["epoch"] <= e].tail(1)
        if len(r):
            print(f"  epoch {int(r['epoch'].iloc[0]):>6}: train {r['nhanes_train'].iloc[0]:.5f}  "
                  f"val {r['nhanes_val'].iloc[0]:.5f}")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 5)
