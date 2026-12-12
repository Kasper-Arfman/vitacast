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

from vitacast import config, dataset, lifetables, model, neural, pooled, validation
from vitacast.data import cdc, mortality, nhis
from vitacast.export import write_json

CURRENT_YEAR = 2026
# Training data: survey participants (NHANES, NHIS, NHEFS; adults) and counted deaths of
# children (CDC, CHILD_YEARS). The UNWPP life tables are kept out of training and used strictly for
# validation (validate_external.py, Pre-training tab).
UN_COUNTRY = "USA"          # UNWPP life tables used for comparison
# Simplified test case (TODO.md): the same number of people from every source, each spread
# evenly over birth decade x sex x income band (pooled.equal_sample). False: all NHANES
# participants plus the NHIS cells.
EQUAL_SAMPLING = True
SOURCES = ("NHANES", "NHIS", "NHEFS")  # with EQUAL_SAMPLING (pooled.SOURCES)
SAMPLE_SIZE = 10_000          # with EQUAL_SAMPLING: people per source, the same for every source (NHEFS has 10,498 usable), so 33% each (None = the smallest source's size, "all" = every usable person)
BATCH_SIZE = None            # people per optimiser step (minibatches); None = full batch: every step on all training rows, no random batches (16384 for the full dataset)
CELLS_WEIGHT = 1.0          # cell weight = this x its person-years (1.0 = true size)
PRETRAIN_MINUTES = 10      # time limit per pre-trained network (trained once, then stored in models/)
FIT_REFERENCE_MODELS = False  # also fit the life table and Cox models (comparison only)
MAX_MINUTES = 10          # time limit per network trained on top of it
# Weighting: every survey person-year stands for the US population of its age band and sex
# (pooled.population_weights: UN head counts of the data's calendar years, not their death rates);
# the CDC counts are the population already and weigh their true size. Replaces EQUAL_PULL/MIN_PULL.
POPULATION_WEIGHTS = True
MIN_PULL = 0.05             # without population weights: every source steers at least this much
EQUAL_PULL = not POPULATION_WEIGHTS  # without population weights: every source steers equally
# Children (ages 0-17): counted deaths from CDC WONDER (cdc.py), only in these calendar years
# (infants from 1995, ages 1-17 from 1999). Later years stay out: the UN's child death rates of
# 2020-2023 (and before 1995) remain an independent test.
WITH_CHILDREN = False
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
MAXENT_EXTRA_T = (1, 0.3, 0.03, 0.01, 0.001)  # more maximum-entropy networks, to compare values of T
# Regularised networks (Regu): cross-entropy + lambda x curvature (neural.input_curvature): the bends
# of the risk in every input and in age are pulled flat, straight lines cost nothing (so trends are
# extended in straight lines). The slope penalty (input influence) is no longer used for Regu.
REGU_LAMBDAS = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 10, 100)
REGU_CHOSEN = 0.3  # the lambda picked on the lambda-curve (Compare); the T-curve is drawn at it
BOTH = tuple((T, REGU_CHOSEN) for T in (0.001, 0.01, 0.03, 0.1, 0.3, 1))  # (T, lambda): MaxEnt and Regu (curvature) together
MAXENT_POINTS = 4096        # ~20% extra work per epoch next to the ~21,000 training people
PATIENCE = 100              # epochs without improvement of the training loss before stopping (learning rate: neural.NeuralSurvival.LR_*)
NETWORKS = {  # id: (label, T, starting point); "maxent" keeps its id so its cached network stays valid
    # Named after their objective: CrossEnt = cross-entropy, MaxEnt = cross-entropy - T x entropy
    "standard": ("CrossEnt", 0.0, "age_only"),
    "maxent": (f"MaxEnt (T={MAXENT_T:g})", MAXENT_T, "age_only"),
    **{f"maxent_{T:g}": (f"MaxEnt (T={T:g})", T, "age_only") for T in MAXENT_EXTRA_T},
    # Regu = cross-entropy + lambda x curvature (neural.input_curvature): regularised fit
    **{f"regu_{lam:g}": (f"Regu (λ={lam:g})", 0.0, "age_only", lam, False, True) for lam in REGU_LAMBDAS},
    # Both = cross-entropy - T x entropy + lambda x curvature
    **{f"both_{T:g}_{lam:g}": (f"Both (T={T:g}, λ={lam:g})", T, "age_only", lam, False, True) for T, lam in BOTH},
}
EXAMPLES = [{"age": a, "sex": s} for a in (20, 40, 60, 80) for s in ("Female", "Male")]


_FITTED = None  # build_all runs several steps in one process: train once, reuse
NETS: dict = {}  # id -> fitted NeuralSurvival (filled by fit_models)
PRE: dict = {}   # id -> pre-trained NeuralSurvival
DATA_YEARS: tuple[int, int] = (0, 0)  # calendar years the training data covers (set by fit_models)
# Rows per source at each step before the train/test split: {source: {downloaded, usable, sampled}}
# (set by fit_models; the training report adds the split and the held-out part)
DATA_STEPS: dict[str, dict[str, int]] = {}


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
    DATA_STEPS.clear()
    saved = pooled.load_split(split_key()) if EQUAL_SAMPLING else None
    if saved:  # the split an earlier run saved: a few MB, instead of loading every source (~2 GB)
        train, test, steps = saved
        DATA_STEPS.update(steps)
        X, cells = pd.concat([train, test], ignore_index=True), None
        print(f"data: the saved training/test split ({pooled.split_path('train').parent})")
    else:
        if EQUAL_SAMPLING:
            X, cells = pooled.equal_sample(SOURCES, DATA_STEPS, SAMPLE_SIZE), None  # people only, the same number per source
        else:
            X, cells = model.prepare(dataset.load()), nhis.training_cells()
            DATA_STEPS[neural.NHANES] = {"downloaded": pooled.DOWNLOADED["NHANES"](), "usable": len(X), "sampled": len(X)}
        train, test = model.split(X)
        if "source" in X:  # for later runs and the evaluation (read in batches)
            pooled.save_split(train, test, split_key(), DATA_STEPS)
    # Rows used = every row of a source used this run: training, held out and test alike. Their
    # person-years and deaths (also when the split is read from disk)
    by = X["source"] if "source" in X else pd.Series(neural.NHANES, index=X.index)
    for name, g in X.groupby(by, sort=False):
        DATA_STEPS.setdefault(name, {}).update(sampled_person_years=float((g[model.EXIT] - g[model.ENTRY]).sum()),
                                               sampled_deaths=int(g[model.EVENT].sum()))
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

    models = {}
    if FIT_REFERENCE_MODELS:  # life table and Cox, for comparison (off: only our networks are fitted)
        models["Life table (age only)"] = model.LifeTable().fit(train)
        if not PRETRAIN_ONLY:  # Cox is not needed for the age curve (and slow on millions of people)
            models["Cox"] = model.Cox().fit(train, model.COX_FEATURES)
    def get(key: str, label: str, inputs: list[str], T: float, start: str | None, minutes: float, lam: float = 0.0,
            regu_age: bool = False, regu_curvature: bool = False):
        """The stored model models/<key>.pt if there is one (always used as is), else trained
        (from `start`, or from scratch) and stored. Retrained only when asked (should_retrain)."""
        settings = {"features": inputs, "maxent_T": T, "maxent_points": MAXENT_POINTS,
                    "patience": PATIENCE, "max_minutes": minutes, "batch_size": BATCH_SIZE,
                    "cells_weight": CELLS_WEIGHT, "min_pull": MIN_PULL, "equal_pull": EQUAL_PULL,
                    "seed": config.RANDOM_SEED, "start": start,
                    "equal_sampling": EQUAL_SAMPLING, "child_years": list(CHILD_YEARS) if WITH_CHILDREN else None,
                    "population_weights": POPULATION_WEIGHTS,
                    "selection": "training loss (cross-entropy - T x entropy)",
                    "lr_schedule": {"halve_after": neural.NeuralSurvival.LR_PATIENCE, "factor": neural.NeuralSurvival.LR_FACTOR,
                                    "min_factor": neural.NeuralSurvival.LR_MIN_FACTOR}}
        if lam:  # Regu only: the other networks keep their stored settings as they were
            settings.update(regu_lambda=lam, selection="training loss (cross-entropy + lambda x input influence)")
        if regu_age:
            settings.update(regu_age=True)
        if regu_curvature:
            settings.update(regu_curvature=True, selection="training loss (cross-entropy + lambda x curvature)")
        path = MODELS_DIR / f"{key}.pt"
        if path.exists() and should_continue(key):  # train the stored network further, `minutes` more
            prev = neural.NeuralSurvival.load(path)
            prev.cells = cells
            total = float((read_info(key).get("settings") or {}).get("max_minutes", 0)) + minutes
            t0 = time.perf_counter()
            net = neural.NeuralSurvival(inputs, maxent_T=T, maxent_points=MAXENT_POINTS, regu_lambda=lam, regu_age=regu_age, regu_curvature=regu_curvature,
                                        patience=PATIENCE, max_minutes=minutes, batch_size=BATCH_SIZE).fit(
                train, cells, CELLS_WEIGHT, min_pull=MIN_PULL, equal_pull=EQUAL_PULL,
                person_weights=weights, resume=prev, monitor=test)
            net.max_minutes = settings["max_minutes"] = total
            if net.stop_reason.startswith("time limit"):
                net.stop_reason = f"time limit ({total:g} min in total: {total - minutes:g} + {minutes:g} continued)"
            print(f"{label}: continued for {net.epochs_run - prev.epochs_run} more epochs in {time.perf_counter() - t0:.1f}s "
                  f"({net.epochs_run} in total), best validation loss {prev.best_val:.6f} -> {net.best_val:.6f} "
                  f"({net.stop_reason}); stored in models/{path.name}")
            store(key, net, label, settings)
        elif path.exists() and not should_retrain(key):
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
            net = neural.NeuralSurvival(inputs, maxent_T=T, maxent_points=MAXENT_POINTS, regu_lambda=lam, regu_age=regu_age, regu_curvature=regu_curvature,
                                        patience=PATIENCE, max_minutes=minutes, batch_size=BATCH_SIZE).fit(
                train, cells, CELLS_WEIGHT, min_pull=MIN_PULL, equal_pull=EQUAL_PULL, init=init,
                init_label=start and f"pre-trained: {PRETRAINED[start][0]}", person_weights=weights,
                monitor=test)
            print(f"{label}: {net.epochs_run} epochs in {time.perf_counter() - t0:.1f}s, "
                  f"best validation loss {net.best_val:.6f} ({net.stop_reason}); stored in models/{path.name}")
            store(key, net, label, settings)
        print("  loss weight per source: " + ", ".join(f"{k} {v:.1%}" for k, v in net.source_shares.items()))
        return net

    trains = lambda key: should_retrain(key) or should_continue(key) or not (MODELS_DIR / f"{key}.pt").exists()
    for key, (label, inputs, start) in PRETRAINED.items():
        new = trains(key)
        PRE[key] = get(key, label, inputs, 0.0, start, PRETRAIN_MINUTES)
        if new:  # on the website straight away (Pre-training tab), not after every network
            export_pretraining(train, PRE[key], key, models.get("Life table (age only)"))
    if PRETRAIN_ONLY:
        return train, test, models, None
    for key, (label, T, start, *regu) in NETWORKS.items():
        new = trains(key)
        LABELS[key] = label
        NETS[key] = models[label] = get(key, label, feats, T, start, MAX_MINUTES, regu[0] if regu else 0.0,
                                        len(regu) > 1 and regu[1], len(regu) > 2 and regu[2])
        if new:
            publish(key, NETS[key], train, test, models)
    return train, test, models, NETS["standard"]


# Every trained model is stored in models/: <id>.pt (the network) and <id>.json (label, settings,
# when it was trained). Stored models are always used as they are: a model is trained only if its
# file is missing, or when asked with build_all.py / train_neural.py --retrain <ids|all> (or the
# environment variable VITACAST_RETRAIN=<ids|all>).
MODELS_DIR = config.PROJECT_ROOT / "models"
LABELS: dict = {}  # network id -> label, for every network in NETS (trained or loaded)
PUBLISHED: set = set()  # networks trained in this run, their pages already written (publish)
PRETRAIN_ONLY = False  # --pretrain-only: train/load the pre-trained networks only, export the Pre-training tab


def split_key() -> str:
    """The data settings that decide the training/test split (see pooled.save_split)."""
    return json.dumps({"equal_sampling": EQUAL_SAMPLING, "sources": list(SOURCES), "sample_size": str(SAMPLE_SIZE),
                       "seed": config.RANDOM_SEED, "test_mode": config.TEST_MODE})


def should_retrain(key: str) -> bool:
    asked = {k.strip() for k in os.environ.get("VITACAST_RETRAIN", "").split(",") if k.strip()}
    return "all" in asked or key in asked


def should_continue(key: str) -> bool:
    """--continue ids: train these stored networks further (MAX_MINUTES more), keeping their
    learning curves; needs the same data and settings as the stored run."""
    asked = {k.strip() for k in os.environ.get("VITACAST_CONTINUE", "").split(",") if k.strip()}
    return key in asked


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


def publish(key: str, net, train: pd.DataFrame, test: pd.DataFrame, models: dict) -> None:
    """Right after a network is trained: its Training page and its Predict-tab file, so the
    website (npm run dev reloads) shows it without waiting for the other networks."""
    sys.modules.setdefault("train_neural", sys.modules[__name__])  # run as a script: share LABELS etc.
    import export_predictor
    export_training(train, net, "training" if key == "standard" else f"training_{key}",
                    key, NETWORKS[key][0], extra=fit_charts(net, train, test),
                    extra_sources=unused_sources(net))
    export_predictor.export_network(key, net, train, models)
    PUBLISHED.add(key)
    print(f"{LABELS[key]}: on the website now (Training and Predict tabs)")


def changed(old: dict, new: dict) -> str:
    keys = sorted(set(old) | set(new))
    return ", ".join(f"{k}: {old.get(k)} -> {new.get(k)}" for k in keys if old.get(k) != new.get(k))


SCORE_CHUNK = 100_000  # people per hazard table when scoring (RAM: n x 120 ages per table)


def score(mdl, df: pd.DataFrame) -> float:
    """Mean cross-entropy per person, like neural.score_hazards, in chunks of people."""
    total = 0.0
    for i in range(0, len(df), SCORE_CHUNK):
        c = df.iloc[i:i + SCORE_CHUNK]
        total += neural.score_hazards(mdl.hazards(c), c) * len(c)
    return total / len(df)


def c_index_chunked(mdl, df: pd.DataFrame, years: int = 10) -> float:
    """model.c_index, with the hazards computed in chunks of people."""
    from lifelines.utils import concordance_index
    risk = np.concatenate([1 - model.followup_survival(mdl.hazards(c), c[model.ENTRY].to_numpy(), years)[:, -1]
                           for c in (df.iloc[i:i + SCORE_CHUNK] for i in range(0, len(df), SCORE_CHUNK))])
    return float(concordance_index(df[model.FOLLOWUP], -risk, df[model.EVENT]))


def main() -> None:
    train, test, models, nn_model = fit_models()
    if PRETRAIN_ONLY:
        return

    results = {}
    for name, mdl in models.items():
        results[name] = {
            "cross_entropy_test": score(mdl, test),
            "cross_entropy_train": score(mdl, train),
            "c_index_test": c_index_chunked(mdl, test),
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
        for name in (n for n in (NETWORKS["standard"][0], "Cox") if n in models):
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
              f"[10-90%: {n['p10']}-{n['p90']}]" + (f", Cox median {entry['cox']['median']}" if "cox" in entry else ""))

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

    # Training pages: those of the networks trained in this run were written right after training
    # (publish); a stored network's page is only written if it is missing (refresh_fit_charts.py
    # rewrites the fit charts of stored networks)
    for key, net in NETS.items():
        file = "training" if key == "standard" else f"training_{key}"
        if key in PUBLISHED or (config.WEB_DATA_DIR / f"{file}.json").exists():
            continue
        export_training(train, net, file,
                        key, NETWORKS[key][0], extra=fit_charts(net, train, test),
                    extra_sources=unused_sources(net))
    for key, net in PRE.items():  # only if retrained now: its page shows the data it learned from
        if should_retrain(key):
            export_pretraining(train, net, key, models.get("Life table (age only)"))


def unused_sources(net) -> list[dict]:
    """Downloaded sources not trained on in this run, for the data tables (0 rows used): the UN
    tables (never trained on). The CDC counts, when not used, stay off the website."""
    zero = {"rows": 0, "person_years": 0.0, "deaths": 0.0, "used": 0, "used_person_years": 0.0,
            "sampled": 0, "sampled_person_years": 0.0}
    out = []
    out.append({"name": "UNWPP", "unit": "cells",
                "downloaded": len(lifetables.cells(UN_COUNTRY, DATA_YEARS)), **zero})
    return out


def export_pretraining(train: pd.DataFrame, net, key: str, life_table) -> None:
    """Pre-training tab: the training report, plus the learned age curve next to the data and
    next to the UN tables of the same calendar years (validation only, not trained on)."""
    # Deaths / person-years per age: per people source, per cell source, and the UN tables
    un = lifetables.cells(UN_COUNTRY, DATA_YEARS).assign(source="UNWPP (not trained on)")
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
        **({"life_table": np.round(life_table.hazards(train.iloc[:1])[0], 7).tolist()} if life_table else {}),
        # All training data in one curve: every survey and the CDC counts, by true size
        "pooled": clean(pooled.pooled_rates(train, net.cells)),
        "gompertz": np.round(model.gompertz_fit(train), 7).tolist(),
        "sources": {src: clean(r) for src, r in rates.items()},
    }
    first, last = model.observed_age_range(train)
    export_training(train, net, "pretraining" if key == "age_only" else f"pretraining_{key}",
                    key, PRETRAINED[key][0], extra_sources=unused_sources(net),
                    extra={"age_curve": curve, "nhanes_ages": [int(first), int(last)],
                           "data_years": list(DATA_YEARS)})


# Groups for the Training tab's fit charts: (label, lower, upper) on the income-to-poverty ratio
# (capped at 5, so the last band includes 5) and on the birth year
SEX_GROUPS = [("Female", 0, 1), ("Male", 1, 2)]  # on the "male" input (0/1)
INCOME_GROUPS = [("0-1× poverty line", 0, 1), ("1-2×", 1, 2), ("2-3×", 2, 3), ("3-4×", 3, 4), ("4-5×", 4, np.inf)]
BIRTH_GROUPS = [(f"{y}-{y + 19}", y, y + 20) for y in range(1880, 2020, 20)]
MIN_EXPOSURE = 100  # person-years: ages with less are left out of a group's curves (too noisy)


def fit_charts(net, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """The "Fit to the data" charts (Training tab, Validation > Fit) of the training people, and
    the same for the test people (Validation > Prediction)."""
    return {"fit_by_group": fit_by_group(net, train), "fit_by_x": validation.fit_by_x(net, train),
            "fit_by_group_test": fit_by_group(net, test), "fit_by_x_test": validation.fit_by_x(net, test)}


def fit_by_group(net, train: pd.DataFrame) -> dict:
    """Fit to the data by income band and by birth cohort: per group and age, the observed death
    rate (deaths / person-years) next to the rate the network predicts for the same people (each
    person's own predicted rate at every age they were observed, weighted by their time at that
    age). The network gives the probability h of dying within a year of age; as a rate per
    person-year, comparable with deaths / person-years, that is -ln(1 - h) (about 10% higher at
    h = 0.2). Beyond the ages with data the network's curve goes on over every age: there it is
    the risk of the people at the nearest age with data (weighted as there), at the other age.
    In chunks, so it works for millions of people."""
    K, chunk = model.N_BINS, 50_000
    clean = lambda a: [None if not np.isfinite(v) else round(float(v), 7) for v in a]
    k = model.AGES[None, :]
    exposure_of = lambda c: np.clip(np.minimum(c[model.EXIT].to_numpy()[:, None], k + 1)
                                    - np.maximum(c[model.ENTRY].to_numpy()[:, None], k), 0, None)

    def curves(g: pd.DataFrame) -> dict:
        deaths, _ = pooled.counts_by_age(g)
        exposure = sum((exposure_of(g.iloc[i:i + chunk]).sum(0) for i in range(0, len(g), chunk)), np.zeros(K))
        ok = exposure >= MIN_EXPOSURE
        # every age weighs the people as at itself, or (no data) as at the nearest age with data
        src = (np.flatnonzero(ok)[np.abs(np.arange(K)[:, None] - np.flatnonzero(ok)[None, :]).argmin(1)]
               if ok.any() else np.arange(K))
        predicted = np.zeros(K)
        for i in range(0, len(g), chunk):
            c = g.iloc[i:i + chunk]
            predicted += (exposure_of(c)[:, src] * -np.log1p(-np.clip(net.hazards(c), 0, 1 - 1e-9))).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return {"observed": clean(np.where(ok, deaths / exposure, np.nan)),
                    "predicted": clean(np.where(ok.any(), predicted / exposure[src], np.nan)),
                    "person_years": round(float(exposure.sum()))}

    ipr, born = train["income_poverty_ratio"], np.floor(train["birth_decade"] * 10)
    out = {"ages": model.AGES.tolist()}
    for key, col, groups in (("sex", train["male"], SEX_GROUPS), ("income", ipr, INCOME_GROUPS),
                             ("birth_year", born, BIRTH_GROUPS)):
        out[key] = {label: curves(train[(col >= lo) & (col < hi)])
                    for label, lo, hi in groups if ((col >= lo) & (col < hi)).sum() > 0}
    return out


def _thin(rows: list, n: int = 600) -> list:
    """At most n evenly spaced rows (plus the last), for compact charts."""
    step = max(1, len(rows) // n)
    return rows[::step] + ([rows[-1]] if (len(rows) - 1) % step else [])


def export_training(train: pd.DataFrame, nn_model, file: str, key: str, label: str,
                    extra: dict | None = None, extra_sources: list | None = None) -> None:
    """How training went: data per source, settings, stopping, learning curves (Training tab)."""
    cells = nn_model.cells
    if cells is not None and "cell_id" in cells:  # one row per cell (not per income decile)
        cells = cells.drop_duplicates("cell_id")
    # What the network learned from: every training row (nothing held out; the test set is only
    # recorded during training, see NeuralSurvival.fit monitor)
    people_val, cell_val = neural.held_out(len(train), 0 if cells is None else len(cells), 0.0)
    learned = (train.loc[~people_val, "source"] if "source" in train
               else pd.Series(neural.NHANES, index=train.index[~people_val])).value_counts().to_dict()
    if cells is not None:
        for name, n in cells.loc[~cell_val, "source"].value_counts().items():
            learned[name] = int(n)
    people = train.groupby("source", sort=False) if "source" in train else [(neural.NHANES, train)]
    sources = [{"name": name, "rows": int(len(g)), "unit": "people",
                "person_years": float((g[model.EXIT] - g[model.ENTRY]).sum()),
                "deaths": int(g["died"].sum()), **DATA_STEPS.get(name, {})} for name, g in people]
    for name, c in (cells.groupby("source", sort=False) if cells is not None else []):
        n = int(len(c))  # counted deaths: every cell built is used (no rows left out, no test part)
        sources.append({"name": name, "rows": n, "unit": "cells",
                        "person_years": float(c["exposure"].sum()),
                        "deaths": float((c["qx"] * c["exposure"]).sum()),
                        "downloaded": n, "usable": n, "sampled": n,
                        "sampled_person_years": float(c["exposure"].sum())})
    # Person-years of the rows the network learned from
    used_py = ((train[model.EXIT] - train[model.ENTRY])[~people_val]
               .groupby(train["source"][~people_val] if "source" in train
                        else pd.Series(neural.NHANES, index=train.index[~people_val])).sum().to_dict())
    if cells is not None:
        used_py.update(cells.loc[~cell_val].groupby("source")["exposure"].sum().to_dict())
    for s in sources:
        s["used"] = int(learned.get(s["name"], 0))  # rows the network learned from (not held out)
        s["used_person_years"] = float(used_py.get(s["name"], 0.0))
    total = sum(s["person_years"] for s in sources)
    for s in sources:
        s["data_share"] = s["person_years"] / total
        s["weight_share"] = nn_model.source_shares[s["name"]]  # loss weight, after source_weights
        s["multiplier"] = nn_model.source_multipliers[s["name"]]
    # Pull: share of multiplier x sqrt(person-years), see neural.source_weights
    root = {s["name"]: s["multiplier"] * s["person_years"] ** 0.5 for s in sources}
    for s in sources:
        s["pull"] = root[s["name"]] / sum(root.values())
    sources += extra_sources or []  # shown in the data table only (not trained on)
    epochs = list(range(len(nn_model.history)))
    hist = _thin([{"epoch": e, "train": tr, "val": va} for e, (tr, va) in zip(epochs, nn_model.history)])
    n_in = len(nn_model.features)
    write_json(file, {
        "model_id": key, "model": label, "trained_at": read_info(key).get("trained_at"), "maxent_T": nn_model.maxent_T,
        "regu_lambda": getattr(nn_model, "regu_lambda", 0.0) or 0.0, "start": nn_model.init_from,
        "regu_curvature": bool(getattr(nn_model, "regu_curvature", False)),  # penalty on bends, not slopes
        "architecture": (f"{f'inputs {n_in} + ' if n_in else ''}age -> {nn_model.hidden} -> "
                         f"{nn_model.hidden} -> 1 (logit hazard; no built-in age curve)"),
        "features": list(nn_model.features),
        "parameters": int(nn_model.n_params),
        "device": neural.DEVICE,
        "settings": {"learning_rate": nn_model.lr, "patience": nn_model.patience,
                     "max_minutes": nn_model.max_minutes, "optimizer": (f"Adam, minibatches of {nn_model.batch_size:,} people"
                                   if getattr(nn_model, "batch_size", None) and nn_model.batch_size < len(train)
                                   else "Adam, full batch"),
                     "validation_fraction": 0.0,  # no held-out part: the curves record the test set
                     "selection": "training loss",  # stopping and the kept epoch (neural.NeuralSurvival)
                     "lr_schedule": {"halve_after": neural.NeuralSurvival.LR_PATIENCE, "factor": neural.NeuralSurvival.LR_FACTOR,
                                     "min_factor": neural.NeuralSurvival.LR_MIN_FACTOR},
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
                    "best_val": nn_model.best_val, "best_train": getattr(nn_model, "best_train", None)},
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
    p.add_argument("--pretrain-only", action="store_true", help="only the pre-trained networks (Pre-training tab)")
    p.add_argument("--continue", dest="cont", default="", help="network ids to train further from where they stopped")
    p.add_argument("--minutes", type=float, help="time limit per network for this run (default MAX_MINUTES)")
    p.add_argument("--patience", type=int, help="epochs without improvement of the training loss before stopping "
                                                "(default PATIENCE; 0 = no early stopping, only the time limit)")
    args = p.parse_args()
    if args.patience is not None:
        PATIENCE = args.patience or 10 ** 9  # the best epoch is still the one kept
    apply_retrain(args)
    if args.cont:
        os.environ["VITACAST_CONTINUE"] = args.cont
    if args.minutes is not None:
        MAX_MINUTES = args.minutes
    PRETRAIN_ONLY = args.pretrain_only
    main()
