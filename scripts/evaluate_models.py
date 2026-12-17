"""Step 3b: model evaluation for the Validation page (web/src/data/evaluation.json).

Runs on the trained (cached) models; trains nothing. Per model, every score on the training
people ("fit": data it has seen) and on the test people ("prediction": data it has not seen),
see split_metrics; in the older layout, on the test set unless noted:
  accuracy         cross-entropy (test, train, per source), C-index
  calibration      whole age-at-death distribution (PIT / D-calibration) and confidence vs
                   accuracy of the 5- and 10-year predictions
  entropy          how spread out the predicted ages at death are: for the test people, and at
                   random points spread uniformly over the input space (also where there is no data)
  overfitting      train vs test cross-entropy, overall and per source
  self-consistency births per year x the model's survival curves -> deaths and population per
                   calendar year, compared with the UN's US numbers

Run:  .venv\\Scripts\\python scripts\\evaluate_models.py [--all]
Only networks whose model file (models/<id>.pt) changed since the last evaluation are scored; the
others keep their results from web/src/data/evaluation.json (same people, same code). --all: every one.
"""

import argparse
import gc
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from lifelines.utils import concordance_index

from vitacast import config, dataset, external, model, neural, pooled, validation
from vitacast.data import births, wpp
from vitacast.export import write_json

import validate_external
from export_predictor import income_deciles
import train_neural

RELIABILITY_YEARS = [5, 10]
CALIBRATION_YEARS = [5, 10]        # predicted vs observed risk, 10 groups (as validate_models)
BRIER_YEARS = list(range(1, 16))   # beyond ~15 years few people remain under observation
N_POINTS = 4096           # random input points for the entropy over the input space
CONSISTENCY_YEARS = (1950, 2050)  # UN life tables (deaths) end in 2023
AGE_PROFILE_YEARS = [1980, 2000, 2019]
MALE_BIRTH_SHARE = 0.512  # about 105 boys per 100 girls
AGE_GROUPS = [(18, 40), (40, 60), (60, 80), (80, 120)]  # age at the exam, for survival_by_age
SURVIVAL_YEARS = list(range(1, 21))
MIN_AT_RISK = 50
# Every person is scored, read from disk in batches: a batch of BATCH_ROWS people with their
# hazards (121 ages) takes ~0.1 GB, so the evaluation can run next to a training run
BATCH_ROWS = 50_000
EVAL_THREADS = 2  # CPU threads, so a training run next to it keeps most of the CPU

def random_points(train: pd.DataFrame, n: int) -> pd.DataFrame:
    """Inputs drawn uniformly over their training range (0/1 inputs: equal chance), and a
    starting age from 0 to the oldest age at the exam. Same idea as neural.InputSpace."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    pts = {}
    feats = list(model.FEATURES)
    lo, hi = neural.widened_range(train[feats].to_numpy(dtype=float), feats)
    for j, f in enumerate(feats):
        v = train[f].to_numpy(dtype=float)
        pts[f] = rng.integers(0, 2, n).astype(float) if set(np.unique(v)) <= {0.0, 1.0} \
            else rng.uniform(lo[j], hi[j], n)
    pts["start_age"] = rng.integers(0, int(np.floor(train[model.ENTRY].max())) + 1, n)
    return pd.DataFrame(pts)


def influence_at(mdl, pts: pd.DataFrame) -> float:
    """Input influence (neural.input_influence, the quantity Regu penalises) at the random points:
    how strongly the inputs move the risk; lower = assumes less. 0 for a model without inputs."""
    if not getattr(mdl, "features", None):
        return 0.0
    f32 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=neural.DEVICE)
    mean, std = np.asarray(mdl.mean, dtype=float), np.asarray(mdl.std, dtype=float)
    x = f32((pts[mdl.features].to_numpy(dtype=float) - mean) / std)
    binary = torch.as_tensor([set(np.unique(pts[f])) <= {0.0, 1.0} for f in mdl.features], device=neural.DEVICE)
    mdl.net.eval()
    with torch.no_grad():
        return float(neural.input_influence(mdl.net, x, binary, f32((0 - mean) / std), f32((1 - mean) / std)))


def curvature_at(mdl, pts: pd.DataFrame) -> float:
    """Curvature (neural.input_curvature, the quantity Regu penalises) at the random points: how
    strongly the risk bends in age and the inputs; lower = assumes less (straighter)."""
    f32 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=neural.DEVICE)
    mean, std = np.asarray(mdl.mean, dtype=float), np.asarray(mdl.std, dtype=float)
    feats = list(getattr(mdl, "features", None) or [])
    x = f32((pts[feats].to_numpy(dtype=float) - mean) / std) if feats else f32(np.zeros((len(pts), 0)))
    binary = torch.as_tensor([set(np.unique(pts[f])) <= {0.0, 1.0} for f in feats], device=neural.DEVICE, dtype=torch.bool)
    mdl.net.eval()
    with torch.no_grad():
        return float(neural.input_curvature(mdl.net, x, binary))


def score(mdl, name: str) -> dict:
    """One pass over a set of people in batches: the mean cross-entropy (overall, per source)
    and per person the predicted survival 1..21 years after the exam, the PIT value
    (validation.pit), the entropy of the predicted age at death, and the follow-up."""
    total, n, by = 0.0, 0, {}
    keep = {k: [] for k in ("s", "u", "ent", "months", "died", "entry")}
    for c in batches(name):
        H, e = mdl.hazards(c), c[model.ENTRY].to_numpy()
        total, n = total + neural.score_hazards(H, c) * len(c), n + len(c)
        for src in pd.unique(c["source"]):
            m = (c["source"] == src).to_numpy()
            t, k = by.get(src, (0.0, 0))
            by[src] = (t + neural.score_hazards(H[m], c[m]) * m.sum(), k + int(m.sum()))
        keep["s"].append(model.followup_survival(H, e).astype(np.float32))
        keep["u"].append(validation.pit(H, e, c[model.EXIT].to_numpy()).astype(np.float32))
        keep["ent"].append(validation.death_age_entropy(H, e).astype(np.float32))
        keep["months"].append(c[model.FOLLOWUP].to_numpy(dtype=float))
        keep["died"].append(c[model.EVENT].to_numpy(dtype=int))
        keep["entry"].append(e.astype(float))
        del H, c
    out = {k: np.concatenate(v) for k, v in keep.items()}
    out["cross_entropy"] = total / n
    out["per_source"] = {src: {"cross_entropy": round(t / k, 4), "n": k} for src, (t, k) in by.items()}
    return out

def survival_by_age(s: np.ndarray, entry: np.ndarray, months: np.ndarray, died: np.ndarray) -> dict:
    """Per group of age at the exam: the share still alive 1..20 years later, observed (Kaplan-Meier,
    shown while at least MIN_AT_RISK people remain under observation) and predicted (mean of the
    people's predicted survival)."""
    grid = np.array(SURVIVAL_YEARS) * 12.0
    out = {}
    for lo, hi in AGE_GROUPS:
        m = (entry >= lo) & (entry < hi)
        if m.sum() < MIN_AT_RISK:
            continue
        S, at_risk = validation.km_curve(months[m], died[m], grid)
        label = f"{lo}+" if hi >= 120 else f"{lo}-{hi - 1}"
        out[label] = {"observed": [round(float(v), 4) if r >= MIN_AT_RISK else None for v, r in zip(S, at_risk)],
                      "predicted": np.round(s[m][:, :len(SURVIVAL_YEARS)].mean(axis=0), 4).tolist(),
                      "n": int(m.sum())}
    return out


def cohort_curves(mdl, deciles: list[float], born: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per birth year: P(alive at the start of age a) and P(die during age a), from birth.
    Mix of both sexes (birth sex ratio) and the 10 income deciles (equal weights)."""
    rows = pd.DataFrame([{"birth_decade": b / 10, "male": m, "income_poverty_ratio": inc}
                         for b in born for m in (0, 1) for inc in deciles])
    H = mdl.hazards(rows).reshape(len(born), 2, len(deciles), -1)
    S = np.cumprod(np.concatenate([np.ones(H.shape[:3] + (1,)), 1 - H[..., :-1]], axis=-1), axis=-1)
    w = np.array([1 - MALE_BIRTH_SHARE, MALE_BIRTH_SHARE])[None, :, None, None] / len(deciles)
    return (S * w).sum((1, 2)), (S * H * w).sum((1, 2))


def un_usa() -> pd.DataFrame:
    """UN US deaths (mx x person-years) and population by year and single age, both sexes."""
    t = wpp.load(iso3="USA", columns=["iso3", "year", "age", "sex", "mx", "exposure"])
    t = t.assign(deaths=t["mx"] * t["exposure"])
    return t.groupby(["year", "age"], observed=True)[["deaths", "exposure"]].sum().reset_index()


def self_consistency(models: dict, deciles: list[float]) -> dict:
    """US deaths per calendar year, expected by each network for the real US population.

    UNWPP gives the US population by single year of age and sex for every year (person-years,
    1950-2023). Everyone of age a in year y was born in y - a, so the network gives their yearly
    risk of dying h (averaged over the 10 income deciles: income is unknown). Expected deaths =
    sum over ages and sexes of population x rate, with rate = -log(1 - h) per person-year (as
    UNWPP's deaths = mx x person-years). (Chance in who dies adds only about +-0.1% to that: left out.)

    After the last UNWPP year the population is projected with the network itself (so its line
    covers every year of the chart): every year each age group moves up one year of age, thinned
    by the network's risk for its birth year, age and sex; newborns are UNWPP's projected US births
    (medium variant), 51.2% boys. Migration is left out."""
    years = np.arange(CONSISTENCY_YEARS[0], CONSISTENCY_YEARS[1] + 1)
    pop = wpp.load(iso3="USA", columns=["year", "age", "sex", "mx", "exposure"])
    pop = pop[pop["year"].between(*CONSISTENCY_YEARS)].copy()
    pop["age"], pop["male"] = pop["age"].astype(int), (pop["sex"].astype(str) == "Male").astype(int)
    un_year = (pop["mx"] * pop["exposure"]).groupby(pop["year"]).sum().reindex(years)
    as_list = lambda c: [None if pd.isna(v) else int(round(v)) for v in c]
    out = {"years": years.tolist(), "method": "population",
           "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "un_deaths": as_list(un_year), "models": {}}

    last = int(pop["year"].max())  # last year with UNWPP population
    out["projected_from"] = last
    born = np.arange(int((pop["year"] - pop["age"]).min()), years[-1] + 1)  # up to the last projected year
    b_i = (pop["year"] - pop["age"] - born[0]).to_numpy()
    a_i, m_i, n_i = pop["age"].to_numpy(), pop["male"].to_numpy(), pop["exposure"].to_numpy(dtype=float)
    top = int(pop["age"].max())  # the last age group is open (top and older)
    start = np.zeros((2, top + 1))  # population of the last year, by sex and age
    end = pop[pop["year"] == last]
    np.add.at(start, (end["male"].to_numpy(), end["age"].to_numpy()), end["exposure"].to_numpy(dtype=float))
    born_future = births.us_births(last_year=int(years[-1])).set_index("year")["births"]
    share = np.array([1 - MALE_BIRTH_SHARE, MALE_BIRTH_SHARE])
    for name, mdl in models.items():
        rows = pd.DataFrame([{"birth_decade": b / 10, "male": m, "income_poverty_ratio": inc}
                             for b in born for m in (0, 1) for inc in deciles])
        H = mdl.hazards(rows).reshape(len(born), 2, len(deciles), -1).mean(axis=2)  # (born, sex, ages)
        h = H[b_i, m_i, np.minimum(a_i, H.shape[-1] - 1)]
        exp_d = pd.Series(n_i * -np.log1p(-np.clip(np.asarray(h, dtype=np.float64), 0, 1 - 1e-9))).groupby(pop["year"].to_numpy()).sum().reindex(years)
        # Projection after the last UNWPP year, with this network's own risks
        ages = np.arange(top + 1)
        risk = lambda y: np.clip(H[(y - ages - born[0])[None, :].repeat(2, 0), np.arange(2)[:, None],
                                   np.minimum(ages, H.shape[-1] - 1)[None, :]].astype(np.float64), 0, 1 - 1e-9)  # (sex, age) in year y; float64 as above
        P = start.copy()
        for y in range(last + 1, int(years[-1]) + 1):
            q = risk(y - 1)
            nxt = np.zeros_like(P)
            nxt[:, 1:] = P[:, :-1] * (1 - q[:, :-1])
            nxt[:, -1] += P[:, -1] * (1 - q[:, -1])  # the open last age group stays
            nxt[:, 0] = float(born_future.get(y, born_future.iloc[-1])) * share
            P = nxt
            exp_d.loc[y] = float((P * -np.log1p(-risk(y))).sum())
        out["models"][name] = {"deaths": as_list(exp_d)}
        i = years.tolist().index(2019)
        print(f"  {name}: 2019 deaths {exp_d.iloc[i]:,.0f}, UN {out['un_deaths'][i]:,}")
    return out


def un_resemblance(models: dict, train: pd.DataFrame) -> dict[str, dict]:
    """Per model, the same test as validate_external (official method, UN never trained on):
    mean |model - UN| remaining life expectancy at its ages, over its years and both sexes."""
    us_all = wpp.load(years=validate_external.YEARS, iso3="USA", columns=["sex", "year", "age", "ex"])
    out = {}
    for name, mdl in models.items():
        gaps, by_year = [], {}
        for year in validate_external.YEARS:
            year_gaps = []
            for sex, male in validate_external.SEXES.items():
                q = external.period_hazards(mdl, validate_external.population(train, male), year)
                us = us_all[(us_all["year"] == year) & (us_all["sex"] == sex)].set_index("age")
                year_gaps += [abs(external.remaining_life_expectancy(q, a) - float(us.loc[a, "ex"]))
                              for a in validate_external.EX_AGES]
            gaps += year_gaps
            by_year[str(year)] = round(float(np.mean(year_gaps)), 3)  # Compare splits seen / not seen years
        out[name] = {"mean_abs_gap_years": round(float(np.mean(gaps)), 3), "by_year": by_year}
        print(f"  {name}: remaining life expectancy off by {np.mean(gaps):.2f} y on average")
    return out


def split_metrics(mdl, name: str) -> dict:
    """Every score of one model on one set of people ("train": Fit; "test": Prediction),
    computed the same way on both."""
    r = score(mdl, name)
    s, u, ent, months, died = r["s"], r["u"], r["ent"], r["months"], r["died"]
    brier = validation.brier_scores(s, months, died, BRIER_YEARS)
    cal = {str(y): validation.calibration(s, months, died, y) for y in CALIBRATION_YEARS}
    # 1% wide, every group (also small ones: the Validation chart merges them into wider steps and
    # leaves out steps with fewer than 50 people)
    bins = {str(y): validation.risk_bins(s, months, died, y, min_people=1) for y in CALIBRATION_YEARS}
    return {
        "n": int(len(died)), "deaths": int(died.sum()),
        "cross_entropy": round(r["cross_entropy"], 4), "per_source": r["per_source"],
        "c_index": round(float(concordance_index(months, s[:, 9], died)), 4),  # 10-year risk
        "brier": [round(brier[y], 4) for y in BRIER_YEARS],
        "integrated_brier": round(validation.integrated_brier(brier), 4),
        "calibration": cal,
        "risk_bins": bins,  # calibration on linearly spaced risks (Validation page)
        "risk_gap": {y: validation.risk_gap([g for g in b if g["n"] >= 50]) for y, b in bins.items()},
        "calibration_error": {y: round(float(np.mean([abs(g["predicted"] - g["observed"]) for g in c])), 4)
                              for y, c in cal.items()},
        "distribution": validation.distribution_calibration(u, died),
        "reliability": {str(y): validation.confidence_reliability(1 - s[:, y - 1], months, died, y)
                        for y in RELIABILITY_YEARS},
        "survival_by_age": survival_by_age(s, r["entry"], months, died),
        "entropy_people": round(float(ent.mean()), 4),
    }


# The people: the training/test split as training saved it (pooled.save_split), read in
# batches. Only if it is missing (or from other data settings) is every person loaded once to
# rebuild it.
def ensure_split() -> None:
    if pooled.saved_split(train_neural.split_key()):
        return
    if train_neural._FITTED is not None:  # already loaded in this process (build_all): reuse it
        train, test = train_neural._FITTED[:2]
    else:
        print("people: no saved split; loading every person once to rebuild it", flush=True)
        if train_neural.EQUAL_SAMPLING:
            X = pooled.equal_sample(train_neural.SOURCES, {}, train_neural.SAMPLE_SIZE)
        else:
            X = model.prepare(dataset.load()).assign(source=neural.NHANES)
        train, test = model.split(X)
        del X
    pooled.save_split(train, test, train_neural.split_key())
    del train, test
    gc.collect()


set_path = pooled.split_path


def batches(name: str, columns: list[str] | None = None):
    """The people of one set (train / test), BATCH_ROWS at a time."""
    for b in pq.ParquetFile(set_path(name)).iter_batches(batch_size=BATCH_ROWS, columns=columns):
        yield b.to_pandas()


def read_columns(name: str, columns: list[str]) -> pd.DataFrame:
    """A few columns of every person of one set (a few bytes per person)."""
    return pq.read_table(set_path(name), columns=columns).to_pandas()


def stored_networks() -> tuple[dict, dict]:
    """({label: network}, {label: model file stamp}) for every network stored in models/ (the
    evaluation never trains). The stamp (file time) tells whether a network changed."""
    out, stamps = {}, {}
    for key, (label, *_rest) in train_neural.NETWORKS.items():
        path = train_neural.MODELS_DIR / f"{key}.pt"
        if path.exists():
            out[label] = neural.NeuralSurvival.load(path)
            stamps[label] = f"{key}:{path.stat().st_mtime_ns}"
        else:
            print(f"  {label}: not trained yet (no models/{path.name}), left out")
    return out, stamps


# Bump when a score is computed differently: every network is then scored again
EVAL_VERSION = 2


def previous(counts: dict) -> dict:
    """{label: (model entry, self-consistency entry, UN entry)} from the last evaluation, if it was
    made on the same people with this version of the code; else {}."""
    path = config.WEB_DATA_DIR / "evaluation.json"
    if not path.exists():
        return {}
    old = json.loads(path.read_text(encoding="utf-8"))
    # Written before networks carried a model_file stamp (version 1): a network counts as
    # unchanged if its file is older than that evaluation
    first = old.get("eval_version") is None
    if not first and old.get("eval_version") != EVAL_VERSION or any(old.get(k) != v for k, v in counts.items()):
        return {}
    written_ns = path.stat().st_mtime_ns
    sc, un = (old.get("self_consistency") or {}).get("models", {}), old.get("un") or {}
    out = {}
    for m in old.get("models", []):
        if m["name"] in sc and m["name"] in un:
            if first and "model_file" not in m:
                m["model_file"] = "older-than:" + str(written_ns)
            out[m["name"]] = (m, sc[m["name"]], un[m["name"]])
    return out

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="score every network again, also unchanged ones")
    everything = ap.parse_args().all
    t_start = time.perf_counter()
    torch.set_num_threads(EVAL_THREADS)
    ensure_split()
    models, stamps = stored_networks()
    # The inputs and age at the exam of the training people: a few columns, for the random
    # points, the income deciles and the population of the UN comparison
    train = read_columns("train", [*model.FEATURES, model.ENTRY])
    counts = {}
    for name in ("train", "test"):
        died = read_columns(name, [model.EVENT])[model.EVENT]
        counts[f"n_{name}"], counts[f"deaths_{name}"] = int(len(died)), int(died.sum())
    print(f"scoring {counts['n_train']:,} training and {counts['n_test']:,} test people in batches of "
          f"{BATCH_ROWS:,}; {len(models)} networks", flush=True)
    pts = random_points(train, N_POINTS)
    old = {} if everything else previous(counts)
    def unchanged(n: str) -> bool:
        f = old[n][0].get("model_file", "")
        if f.startswith("older-than:"):  # see previous()
            same = int(stamps[n].rsplit(":", 1)[1]) < int(f.split(":")[1])
            if same:
                old[n][0]["model_file"] = stamps[n]
            return same
        return f == stamps[n]
    keep = {n: old[n] for n in models if n in old and unchanged(n)}
    todo = {n: m for n, m in models.items() if n not in keep}
    print(f"{len(todo)} network(s) to score" + (f" ({', '.join(todo)})" if todo else "")
          + f"; {len(keep)} unchanged, results kept", flush=True)

    out = {**counts, "eval_version": EVAL_VERSION,
           "reliability_years": RELIABILITY_YEARS, "calibration_years": CALIBRATION_YEARS,
           "brier_years": BRIER_YEARS, "n_points": N_POINTS, "survival_years": SURVIVAL_YEARS, "models": []}
    for name, mdl in models.items():
        if name in keep:
            out["models"].append({**keep[name][0], "curvature": round(curvature_at(mdl, pts), 6)})  # cheap: always fresh
            continue
        t0 = time.perf_counter()
        print(f"== {name}: training people", flush=True)
        fit = split_metrics(mdl, "train")
        print(f"== {name}: test people", flush=True)
        pred = split_metrics(mdl, "test")
        ent_points = validation.death_age_entropy(mdl.hazards(pts), pts["start_age"].to_numpy())
        out["models"].append({
            "name": name,
            "model_file": stamps[name],  # which version of the network these scores belong to
            "fit": fit,          # the training people (seen)
            "prediction": pred,  # the test people (not seen)
            # The same numbers in the older layout (earlier version of the Validation page)
            "accuracy": {"cross_entropy_test": pred["cross_entropy"], "cross_entropy_train": fit["cross_entropy"],
                         "c_index_test": pred["c_index"]},
            "per_source": {"test": pred["per_source"], "train": fit["per_source"]},
            "calibration": {"distribution": pred["distribution"], "reliability": pred["reliability"]},
            "influence": round(influence_at(mdl, pts), 6),  # input influence (slopes) at the random points
            "curvature": round(curvature_at(mdl, pts), 6),  # curvature at the random points (Regu's L-curve)
            "entropy": {"test_people": pred["entropy_people"],
                        "random_points": round(float(ent_points.mean()), 4),
                        # entropy by starting age, at the random points (10-year groups)
                        "by_start_age": pts.assign(e=ent_points).groupby(pts["start_age"] // 10 * 10)["e"]
                                           .mean().round(4).to_dict()},
            "overfitting": {"gap": round(pred["cross_entropy"] - fit["cross_entropy"], 4)},
        })
        print(f"== {name}: CE train {fit['cross_entropy']:.4f} test {pred['cross_entropy']:.4f}; "
              f"C-index {fit['c_index']:.3f} / {pred['c_index']:.3f}; "
              f"entropy people {pred['entropy_people']:.3f} points {ent_points.mean():.3f} "
              f"({time.perf_counter() - t0:.1f}s)")

    for m in out["models"]:  # JSON keys must be strings
        m["entropy"]["by_start_age"] = {str(int(k)): v for k, v in m["entropy"]["by_start_age"].items()}
    t0 = time.perf_counter()
    print("== self-consistency (births x survival)")
    out["self_consistency"] = self_consistency(models, income_deciles(train))  # cheap: every network
    print("== resemblance to the UNWPP life tables")
    # also the kept networks whose result has no per-year gaps yet (older evaluations)
    un = un_resemblance({n: m for n, m in models.items() if n not in keep or "by_year" not in keep[n][2]}, train)
    out["un"] = {n: un.get(n) or keep[n][2] for n in models}
    print(f"(UN checks {time.perf_counter() - t0:.1f}s)")
    out["un_years"], out["un_ages"] = validate_external.YEARS, validate_external.EX_AGES
    by = read_columns("train", ["birth_decade"])["birth_decade"] * 10  # birth years with training data
    out["birth_years"] = [int(np.floor(by.min())), int(np.ceil(by.max()))]
    write_json("evaluation", out)
    print(f"evaluation done in {time.perf_counter() - t_start:.0f}s")


if __name__ == "__main__":
    main()
