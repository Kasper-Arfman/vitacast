"""Step 2b/2c: neural survival network on the age axis vs. Cox and a life table. Same data and split.

Run:  .venv\\Scripts\\python scripts\\train_neural.py [--retrain standard,maxent | all]
Every trained model is stored in models/ (<id>.pt + <id>.json) and always used as stored; a model
is trained only if its file is missing, or when asked with --retrain. A newly trained network is
put on the website right away (its Training page and Predict-tab file), before the next one trains.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vitacast import config, dataset, lifetables, model, neural, pooled
from vitacast.data import cdc, mortality, nhis
from vitacast.export import write_json

CURRENT_YEAR = 2026
# Training data: survey participants (NHANES, NHIS, NHEFS; adults) and counted deaths of
# children (CDC, CHILD_YEARS). The UN life tables are kept out of training and used strictly for
# validation (validate_external.py, Pre-training tab).
UN_COUNTRY = "USA"          # UN life tables used for comparison
# Simplified test case (TODO.md): the same number of people from every source, each spread
# evenly over birth decade x sex x income band (pooled.equal_sample). False: all NHANES
# participants plus the NHIS cells.
EQUAL_SAMPLING = True
SOURCES = ("NHANES", "NHIS", "NHEFS")  # with EQUAL_SAMPLING (pooled.SOURCES)
CELLS_WEIGHT = 1.0          # cell weight = this x its person-years (1.0 = true size)
PRETRAIN_MINUTES = 1       # time limit per pre-trained network (trained once, then stored in models/)
MAX_MINUTES = 5           # time limit per network trained on top of it
# Weighting: every survey person-year stands for the US population of its age band and sex
# (pooled.population_weights: UN head counts of the data's calendar years, not their death rates);
# the CDC counts are the population already and weigh their true size. Replaces EQUAL_PULL/MIN_PULL.
POPULATION_WEIGHTS = True
MIN_PULL = 0.05             # without population weights: every source steers at least this much
EQUAL_PULL = not POPULATION_WEIGHTS  # without population weights: every source steers equally
# Children (ages 0-17): counted deaths from CDC WONDER (cdc.py), only in these calendar years
# (infants from 1995, ages 1-17 from 1999). Later years stay out: the UN's child death rates of
# 2020-2023 (and before 1995) remain an independent test.
WITH_CHILDREN = True
CHILD_YEARS = (1995, 2019)
# Pre-trained networks: learned from scratch, used only as starting points (Pre-training tab).
# Same data and split as the networks below. id: (label, inputs, starting point or None)
PRETRAINED = {
    "age_only": ("Age only (pre-training)", [], None),
}
# The networks trained and exported, each starting from a pre-trained one (new inputs at 0).
# T: maximum entropy. Loss = cross-entropy - T x mean entropy of the predicted age-at-death
# distribution at MAXENT_POINTS random points spread uniformly over the input space (inputs and
# starting age; neural.InputSpace), drawn afresh every epoch. Uniform prior, no reference curve:
# confidence must be paid for by the data, everywhere in the input space.
MAXENT_T = 0.1
MAXENT_EXTRA_T = (0.01, 0.001)  # more maximum-entropy networks, to compare values of T
MAXENT_POINTS = 4096        # ~20% extra work per epoch next to the ~21,000 training people
PATIENCE = 1000             # epochs without held-out improvement before stopping
NETWORKS = {  # id: (label, T, starting point); "maxent" keeps its id so its cached network stays valid
    # Named after their objective: CrossEnt = cross-entropy, MaxEnt = cross-entropy - T x entropy
    "standard": ("CrossEnt", 0.0, "age_only"),
    "maxent": (f"MaxEnt (T={MAXENT_T:g})", MAXENT_T, "age_only"),
    **{f"maxent_{T:g}": (f"MaxEnt (T={T:g})", T, "age_only") for T in MAXENT_EXTRA_T},
}
EXAMPLES = [{"age": a, "sex": s} for a in (20, 40, 60, 80) for s in ("Female", "Male")]


_FITTED = None  # build_all runs several steps in one process: train once, reuse
NETS: dict = {}  # id -> fitted NeuralSurvival (filled by fit_models)
PRE: dict = {}   # id -> pre-trained NeuralSurvival
DATA_YEARS: tuple[int, int] = (0, 0)  # calendar years the training data covers (set by fit_models)


def data_years(people: pd.DataFrame) -> tuple[int, int]:
    """First and last calendar year with person-years: from the first exam to the end of
    mortality follow-up (birth years are approximate, so the last year is capped at it)."""
    born = people["birth_decade"] * 10
    return int((born + people[model.ENTRY]).min()), mortality.FOLLOWUP_YEAR


def fit_models():
    """Fit life table, Cox and the neural network on the same train split.

    Returns (train, test, {name: fitted model with .hazards(df)}, nn_model).
    """
    global _FITTED
    if _FITTED is None:
        _FITTED = _fit_models()
    return _FITTED


def _fit_models():
    global DATA_YEARS
    if EQUAL_SAMPLING:
        X, cells = pooled.equal_sample(SOURCES), None  # people only, the same number per source
    else:
        X, cells = model.prepare(dataset.load()), nhis.training_cells()
    train, test = model.split(X)
    if WITH_CHILDREN:  # one row per income decile of the training people (counts have no income)
        deciles = train["income_poverty_ratio"].quantile(np.arange(0.05, 1, 0.1)).tolist()
        child = cdc.cells(CHILD_YEARS, deciles)
        if cells is not None and "cell_id" not in cells:
            cells = cells.assign(cell_id=np.arange(len(cells)))
        cells = child if cells is None else pd.concat(
            [cells, child.assign(cell_id=child["cell_id"] + cells["cell_id"].max() + 1)], ignore_index=True)
    feats = list(model.FEATURES)
    DATA_YEARS = data_years(X)
    n_cells = 0 if cells is None else (cells["cell_id"].nunique() if "cell_id" in cells else len(cells))
    print(f"TEST_MODE={config.TEST_MODE}  device={neural.DEVICE}  train {len(train):,}  test {len(test):,}; "
          f"{'equal samples per source' if EQUAL_SAMPLING else 'NHANES'} + {n_cells:,} cells; "
          f"calendar years {DATA_YEARS[0]}-{DATA_YEARS[1]}; UN tables: validation only")

    weights = None
    if POPULATION_WEIGHTS:
        weights, groups = pooled.population_weights(train, lifetables.cells(UN_COUNTRY, DATA_YEARS))
        print(f"population weights: median {np.median(weights):,.0f} US person-years per survey person-year "
              f"(range {weights.min():,.0f}-{weights.max():,.0f}, {len(groups)} age-band x sex groups)")

    models = {
        "Life table (age only)": model.LifeTable().fit(train),
        "Cox": model.Cox().fit(train, model.COX_FEATURES),
    }
    def get(key: str, label: str, inputs: list[str], T: float, start: str | None, minutes: float):
        """The stored model models/<key>.pt if there is one (always used as is), else trained
        (from `start`, or from scratch) and stored. Retrained only when asked (should_retrain)."""
        settings = {"features": inputs, "maxent_T": T, "maxent_points": MAXENT_POINTS,
                    "patience": PATIENCE, "max_minutes": minutes,
                    "cells_weight": CELLS_WEIGHT, "min_pull": MIN_PULL, "equal_pull": EQUAL_PULL,
                    "seed": config.RANDOM_SEED, "start": start,
                    "equal_sampling": EQUAL_SAMPLING, "child_years": list(CHILD_YEARS) if WITH_CHILDREN else None,
                    "population_weights": POPULATION_WEIGHTS,
                    "selection": "held-out loss (cross-entropy - T x entropy)"}
        path = MODELS_DIR / f"{key}.pt"
        if path.exists() and not should_retrain(key):
            net = neural.NeuralSurvival.load(path)
            net.cells = cells
            stored = read_info(key).get("settings")
            note = "" if stored in (None, settings) else (
                f"  NOTE: the settings changed since it was trained ({changed(stored, settings)}); "
                f"it is used as stored. To update it: build_all.py --retrain {key}")
            print(f"{label}: loaded from models/{path.name}" + ("\n" + note if note else ""))
        else:
            t0 = time.perf_counter()
            init = start and PRE[start]
            net = neural.NeuralSurvival(inputs, maxent_T=T, maxent_points=MAXENT_POINTS,
                                        patience=PATIENCE, max_minutes=minutes).fit(
                train, cells, CELLS_WEIGHT, min_pull=MIN_PULL, equal_pull=EQUAL_PULL, init=init,
                init_label=start and f"pre-trained: {PRETRAINED[start][0]}", person_weights=weights)
            print(f"{label}: {net.epochs_run} epochs in {time.perf_counter() - t0:.1f}s, "
                  f"best validation loss {net.best_val:.6f} ({net.stop_reason}); stored in models/{path.name}")
            store(key, net, label, settings)
        print("  loss weight per source: " + ", ".join(f"{k} {v:.1%}" for k, v in net.source_shares.items()))
        return net

    trains = lambda key: should_retrain(key) or not (MODELS_DIR / f"{key}.pt").exists()
    for key, (label, inputs, start) in PRETRAINED.items():
        new = trains(key)
        PRE[key] = get(key, label, inputs, 0.0, start, PRETRAIN_MINUTES)
        if new:  # on the website straight away (Pre-training tab), not after every network
            export_pretraining(train, PRE[key], key, models["Life table (age only)"])
    for key, (label, T, start) in NETWORKS.items():
        new = trains(key)
        LABELS[key] = label
        NETS[key] = models[label] = get(key, label, feats, T, start, MAX_MINUTES)
        if new:
            publish(key, NETS[key], train, models)
    return train, test, models, NETS["standard"]


# Every trained model is stored in models/: <id>.pt (the network) and <id>.json (label, settings,
# when it was trained). Stored models are always used as they are: a model is trained only if its
# file is missing, or when asked with build_all.py / train_neural.py --retrain <ids|all> (or the
# environment variable VITACAST_RETRAIN=<ids|all>).
MODELS_DIR = config.PROJECT_ROOT / "models"
LABELS: dict = {}  # network id -> label, for every network in NETS (trained or loaded)


def should_retrain(key: str) -> bool:
    asked = {k.strip() for k in os.environ.get("VITACAST_RETRAIN", "").split(",") if k.strip()}
    return "all" in asked or key in asked


def read_info(key: str) -> dict:
    p = MODELS_DIR / f"{key}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def store(key: str, net, label: str, settings: dict, **extra) -> None:
    """Write models/<key>.pt and models/<key>.json."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    net.save(MODELS_DIR / f"{key}.pt")
    (MODELS_DIR / f"{key}.json").write_text(json.dumps(
        {"id": key, "label": label, "settings": settings,
         "trained_at": time.strftime("%Y-%m-%d %H:%M"), **extra}, indent=2, ensure_ascii=False), encoding="utf-8")


def publish(key: str, net, train: pd.DataFrame, models: dict) -> None:
    """Right after a network is trained: its Training page and its Predict-tab file, so the
    website (npm run dev reloads) shows it without waiting for the other networks."""
    sys.modules.setdefault("train_neural", sys.modules[__name__])  # run as a script: share LABELS etc.
    import export_predictor
    export_training(train, net, "training" if key == "standard" else f"training_{key}",
                    key, NETWORKS[key][0], extra={"fit_by_age": fit_by_age(net, train)})
    export_predictor.export_network(key, net, train, models)
    print(f"{LABELS[key]}: on the website now (Training and Predict tabs)")


def changed(old: dict, new: dict) -> str:
    keys = sorted(set(old) | set(new))
    return ", ".join(f"{k}: {old.get(k)} -> {new.get(k)}" for k in keys if old.get(k) != new.get(k))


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
                                "male": int(e["sex"] == "Male"), "income_poverty_ratio": ipr}])
        entry = {"age": e["age"], "sex": e["sex"], "label": f"{e['sex']}, {e['age']}",
                 "born": CURRENT_YEAR - e["age"]}
        for name in (NETWORKS["standard"][0], "Cox"):
            S = model.survival_from_age(models[name].hazards(person), e["age"])
            q10, q50, q90 = model.age_at_death_quantiles(S, e["age"])[0]
            key = "neural" if name == NETWORKS["standard"][0] else "cox"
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
        "training_data": {"people": int(len(train)), "cells": int(nn_model.n_cells),
                          "people_per_source": ({s: int(n) for s, n in train["source"].value_counts(sort=False).items()}
                                                if "source" in train else {"NHANES": int(len(train))}),
                          "equal_sampling": EQUAL_SAMPLING,
                          "data_years": list(DATA_YEARS), "cells_weight": CELLS_WEIGHT,
                          "child_years": list(CHILD_YEARS) if WITH_CHILDREN else None,
                          "cells_per_source": ({} if nn_model.cells is None else
                                               nn_model.cells.drop_duplicates("cell_id")["source"].value_counts().to_dict()
                                               if "cell_id" in nn_model.cells else
                                               nn_model.cells["source"].value_counts().to_dict()),
                          "equal_pull": EQUAL_PULL},
        "results": {k: {m: round(v, 4) for m, v in r.items()} for k, r in results.items()},
        "current_year": CURRENT_YEAR,
        "income_ratio": round(ipr, 2),
        "age_max": model.AGE_MAX,
        "examples": examples,
    })

    for key, net in NETS.items():
        export_training(train, net, "training" if key == "standard" else f"training_{key}",
                        key, NETWORKS[key][0], extra={"fit_by_age": fit_by_age(net, train)})
    for key, net in PRE.items():
        export_pretraining(train, net, key, models["Life table (age only)"])


def export_pretraining(train: pd.DataFrame, net, key: str, life_table) -> None:
    """Pre-training tab: the training report, plus the learned age curve next to the data and
    next to the UN tables of the same calendar years (validation only, not trained on)."""
    # Deaths / person-years per age: per people source, per cell source, and the UN tables
    un = lifetables.cells(UN_COUNTRY, DATA_YEARS).assign(source="UN life tables (not trained on)")
    cells = pd.concat([c for c in (net.cells, un) if c is not None], ignore_index=True)
    agg = (cells.assign(deaths=cells["qx"] * cells["exposure"])
           .groupby(["source", "age_idx"])[["deaths", "exposure"]].sum())
    cell_rate = lambda src: [None if (src, k) not in agg.index else float(agg.loc[(src, k), "deaths"]
                             / agg.loc[(src, k), "exposure"]) for k in range(model.N_BINS)]
    rates = ({s: pooled.rates_by_age(g).tolist() for s, g in train.groupby("source", sort=False)}
             if "source" in train else {})
    rates.update({src: cell_rate(src) for src in cells["source"].unique()})
    clean = lambda r: [None if v is None or not np.isfinite(v) else round(float(v), 7) for v in r]
    curve = {
        "ages": model.AGES.tolist(),
        "network": np.round(net.hazards(train.iloc[:1])[0], 7).tolist(),  # age only: same for all
        "life_table": np.round(life_table.hazards(train.iloc[:1])[0], 7).tolist(),
        # All training data in one curve: every survey and the CDC counts, by true size
        "pooled": clean(pooled.pooled_rates(train, net.cells)),
        "gompertz": np.round(model.gompertz_fit(train), 7).tolist(),
        "sources": {src: clean(r) for src, r in rates.items()},
    }
    first, last = model.observed_age_range(train)
    export_training(train, net, "pretraining" if key == "age_only" else f"pretraining_{key}",
                    key, PRETRAINED[key][0],
                    extra={"age_curve": curve, "nhanes_ages": [int(first), int(last)],
                           "data_years": list(DATA_YEARS)})


def fit_by_age(net, train: pd.DataFrame, cells: pd.DataFrame | None = None) -> dict:
    """Fit to the data, per source and age: observed death rate (deaths / person-years) next to
    the rate the network predicts for the same people or cells (expected deaths / person-years).
    People: each person's person-years in every year of age, times their own predicted risk.
    Cells: each cell's predicted risk (mean over its income rows), weighted by its exposure."""
    K = model.N_BINS
    clean = lambda a: [None if not np.isfinite(v) else round(float(v), 7) for v in a]
    out = {}
    tot_d, tot_p, tot_e = np.zeros(K), np.zeros(K), np.zeros(K)  # all sources: deaths, predicted, exposure
    groups = train.groupby("source", sort=False) if "source" in train else [(neural.NHANES, train)]
    for name, g in groups:
        entry, exit_ = g[model.ENTRY].to_numpy(), g[model.EXIT].to_numpy()
        k = model.AGES[None, :]
        E = np.clip(np.minimum(exit_[:, None], k + 1) - np.maximum(entry[:, None], k), 0, None)  # (n, K)
        H = net.hazards(g)
        died = g[model.EVENT].to_numpy() == 1
        deaths = np.bincount(np.floor(exit_[died]).astype(int) - model.AGE_MIN, minlength=K)[:K]
        py = E.sum(0)
        tot_d += deaths; tot_p += (E * H).sum(0); tot_e += py
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = {"observed": clean(np.where(py > 0, deaths / py, np.nan)),
                         "predicted": clean(np.where(py > 0, (E * H).sum(0) / py, np.nan))}
    cells = net.cells if cells is None else cells  # any model: give the cells (life table, Cox)
    if cells is not None:
        H = net.hazards(cells)
        c = cells.assign(h=H[np.arange(len(cells)), cells["age_idx"].to_numpy()])
        if "cell_id" in c:  # cell risk = mean over its income rows
            c = c.groupby("cell_id", sort=False).agg(source=("source", "first"), age_idx=("age_idx", "first"),
                                                     qx=("qx", "first"), exposure=("exposure", "first"), h=("h", "mean"))
        for name, g in c.groupby("source", sort=False):
            agg = g.assign(d=g["qx"] * g["exposure"], p=g["h"] * g["exposure"]).groupby("age_idx")[["d", "p", "exposure"]].sum()
            obs, pred = np.full(K, np.nan), np.full(K, np.nan)
            obs[agg.index] = agg["d"] / agg["exposure"]
            pred[agg.index] = agg["p"] / agg["exposure"]
            out[name] = {"observed": clean(obs), "predicted": clean(pred)}
            idx = agg.index.to_numpy()
            tot_d[idx] += agg["d"].to_numpy(); tot_p[idx] += agg["p"].to_numpy(); tot_e[idx] += agg["exposure"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        # All training data in one curve (true sizes), and the network's prediction for it
        pooled_fit = {"observed": clean(np.where(tot_e > 0, tot_d / tot_e, np.nan)),
                      "predicted": clean(np.where(tot_e > 0, tot_p / tot_e, np.nan)),
                      "deaths": clean(tot_d), "exposure": clean(tot_e)}
    # UN tables (US, the data's calendar years; not trained on), for comparison
    un = lifetables.cells(UN_COUNTRY, DATA_YEARS)
    agg = un.assign(d=un["qx"] * un["exposure"]).groupby("age_idx")[["d", "exposure"]].sum()
    un_rate = np.full(K, np.nan)
    un_rate[agg.index] = agg["d"] / agg["exposure"]
    return {"ages": model.AGES.tolist(), "sources": out, "pooled": pooled_fit, "un": clean(un_rate)}


def _thin(rows: list, n: int = 600) -> list:
    """At most n evenly spaced rows (plus the last), for compact charts."""
    step = max(1, len(rows) // n)
    return rows[::step] + ([rows[-1]] if (len(rows) - 1) % step else [])


def export_training(train: pd.DataFrame, nn_model, file: str, key: str, label: str,
                    extra: dict | None = None) -> None:
    """How training went: data per source, settings, stopping, learning curves (Training tab)."""
    cells = nn_model.cells
    if cells is not None and "cell_id" in cells:  # one row per cell (not per income decile)
        cells = cells.drop_duplicates("cell_id")
    people = train.groupby("source", sort=False) if "source" in train else [(neural.NHANES, train)]
    sources = [{"name": name, "rows": int(len(g)), "unit": "people",
                "person_years": float((g[model.EXIT] - g[model.ENTRY]).sum()),
                "deaths": int(g["died"].sum())} for name, g in people]
    for name, c in (cells.groupby("source", sort=False) if cells is not None else []):
        sources.append({"name": name, "rows": int(len(c)), "unit": "cells",
                        "person_years": float(c["exposure"].sum()),
                        "deaths": float((c["qx"] * c["exposure"]).sum())})
    total = sum(s["person_years"] for s in sources)
    for s in sources:
        s["data_share"] = s["person_years"] / total
        s["weight_share"] = nn_model.source_shares[s["name"]]  # loss weight, after source_weights
        s["multiplier"] = nn_model.source_multipliers[s["name"]]
    # Pull: share of multiplier x sqrt(person-years), see neural.source_weights
    root = {s["name"]: s["multiplier"] * s["person_years"] ** 0.5 for s in sources}
    for s in sources:
        s["pull"] = root[s["name"]] / sum(root.values())
    epochs = list(range(len(nn_model.history)))
    hist = _thin([{"epoch": e, "train": tr, "val": va} for e, (tr, va) in zip(epochs, nn_model.history)])
    n_in = len(nn_model.features)
    write_json(file, {
        "model_id": key, "model": label, "trained_at": read_info(key).get("trained_at"), "maxent_T": nn_model.maxent_T, "start": nn_model.init_from,
        "architecture": (f"{f'inputs {n_in} + ' if n_in else ''}age -> {nn_model.hidden} -> "
                         f"{nn_model.hidden} -> 1 (logit hazard; no built-in age curve)"),
        "features": list(nn_model.features),
        "parameters": int(nn_model.n_params),
        "device": neural.DEVICE,
        "settings": {"learning_rate": nn_model.lr, "patience": nn_model.patience,
                     "max_minutes": nn_model.max_minutes, "optimizer": "Adam, full batch",
                     "validation_fraction": 0.15,
                     "min_pull": MIN_PULL if cells is not None and not EQUAL_PULL else None,
                     "equal_pull": bool(EQUAL_PULL and cells is not None),  # weighting applies with cells
                     "population_weights": POPULATION_WEIGHTS,
                     "equal_sampling": EQUAL_SAMPLING,
                     "child_years": list(CHILD_YEARS) if WITH_CHILDREN else None,
                     "maxent_points": nn_model.maxent_points},
        "source_units": nn_model.source_units,  # people or cells, per source
        "pooled": "source" in train,  # nhanes_* trace keys = all people of all sources
        "outcome": {"epochs": nn_model.epochs_run, "best_epoch": nn_model.best_epoch,
                    "minutes": round(nn_model.seconds / 60, 2), "stop_reason": nn_model.stop_reason,
                    "best_val": nn_model.best_val},
        "sources": sources,
        "history": [{k: (round(v, 7) if isinstance(v, float) else v) for k, v in r.items()} for r in hist],
        "trace": [{k: (round(v, 7) if isinstance(v, float) else v) for k, v in r.items()}
                  for r in _thin(nn_model.trace)],
        **(extra or {}),
    })


def retrain_arg(parser: argparse.ArgumentParser) -> None:
    """--retrain ids|all: (re)train these models and overwrite them in models/ (shared with build_all)."""
    parser.add_argument("--retrain", default="", help="model ids to retrain, comma-separated, or 'all' "
                                                     "(default: use the stored models in models/)")


def apply_retrain(args) -> None:
    if args.retrain:
        os.environ["VITACAST_RETRAIN"] = args.retrain


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    retrain_arg(p)
    apply_retrain(p.parse_args())
    main()
