"""Experiment (branch maxent-chi2): maximum entropy with a chi-squared fit to the pooled curve.

The data, all sources pooled by their true size, give one observed death rate per year of age
(deaths / exposure), each with a known confidence: binomial, sigma^2 = h (1 - h) / exposure.
The CDC counts (millions of person-years) pin the child ages down tightly; the oldest ages,
with a handful of people, hardly at all. Classic maximum entropy then fits

    minimise  chi^2 / 2 - alpha * S

where chi^2 = sum over ages of (deaths - exposure * h)^2 / (exposure * h (1 - h)) and S is the
entropy of the predicted age-at-death distribution (mean over every starting age). alpha is
chosen by the discrepancy principle: chi^2 = N, the number of data points. The fit is then
exactly as good as the noise in the data allows, and nothing more is believed.

Step 1, age only (the same task as the pre-trained network, so the two compare directly): one
point per age, an age-only network, alpha swept from large (prior dominates) to small.
Touches no network cache; writes web/src/data/maxent_chi2.json for the website tab
Training > Max. entropy (chi^2).

Run (from scripts/):  ..\\.venv\\Scripts\\python experiment_maxent_chi2.py
"""

import json
import time

import numpy as np
import torch

from vitacast import config, model, neural, pooled
from vitacast.export import write_json

import train_neural as tn
from experiment_longer import data

MIN_EXPOSURE = 50          # ages with fewer person-years are not data points (beyond ~102)
ALPHAS = [1e4, 3e3, 1e3, 3e2, 1e2, 30, 10, 3, 1, 0.3, 0.1, 0.03, 0.01]
STEPS = 4000               # Adam steps per alpha (full batch of ~100 points: seconds)
OUT = config.PROCESSED_DIR / "experiments" / "maxent_chi2_age.json"


def main():
    torch.manual_seed(config.RANDOM_SEED)
    dev = neural.DEVICE
    train, test, cells = data()
    D, E = pooled.pooled_counts(train, cells)
    ok = E >= MIN_EXPOSURE
    last = int(np.argmax(~ok & (np.arange(len(E)) > 18))) or len(E)  # first old age without data
    ok[last:] = False
    ages = np.flatnonzero(ok)
    N = len(ages)
    print(f"{N} data points: ages {ages[0]}-{ages[-1]}; deaths {D[ok].sum():,.0f}, exposure {E[ok].sum():,.0f}")

    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=dev)
    d_t, e_t, idx = t(D[ages]), t(E[ages]), torch.as_tensor(ages, device=dev)
    starts = torch.arange(0, last, device=dev)  # entropy: mean over every starting age with data
    x0 = torch.zeros(1, 0, device=dev)

    def chi2_of(h):  # Pearson chi^2 with the model's binomial variance
        h = h.double().clamp(1e-9, 1 - 1e-9)
        mu = e_t * h
        return ((d_t - mu) ** 2 / (mu * (1 - h))).sum()

    def entropy_of(H):  # H: (N_BINS,) hazard -> mean entropy over starting ages
        return neural.death_age_entropy(H[None, :].expand(len(starts), -1), starts)

    # Reference: the cached pre-trained age-only network (cross-entropy on people + cells)
    pre = neural.NeuralSurvival.load(next(tn.NET_CACHE.glob("age_only_*.pt")))
    H_pre = torch.as_tensor(pre.hazards(train.iloc[:1])[0], device=dev)
    ref = {"chi2": chi2_of(H_pre[idx]).item(), "entropy": entropy_of(H_pre.float()).item(),
           "ce_test": neural.score_hazards(np.tile(H_pre.cpu().numpy(), (len(test), 1)), test)}
    print(f"pre-trained age-only network (cross-entropy): chi2/N {ref['chi2'] / N:.1f}, "
          f"S {ref['entropy']:.3f}, test CE {ref['ce_test']:.4f}")

    net = neural.HazardNet(0, start_logit=float(np.log(D[ok].sum() / E[ok].sum()))).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    rows = []
    for alpha in ALPHAS:  # large to small: each starts from the previous solution
        t0 = time.perf_counter()
        for _ in range(STEPS):
            H = net(x0)[0]
            loss = chi2_of(H[idx]) / 2 - alpha * entropy_of(H)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            H = net(x0)[0]
            c2, S = chi2_of(H[idx]).item(), entropy_of(H).item()
        Hn = H.cpu().numpy().astype(float)
        ce = neural.score_hazards(np.tile(Hn, (len(test), 1)), test)
        rows.append({"alpha": alpha, "chi2": c2, "chi2_per_point": c2 / N, "entropy": S, "ce_test": ce,
                     "hazard": np.round(Hn, 7).tolist()})
        print(f"alpha {alpha:>8g}: chi2/N {c2 / N:10.2f}  S {S:.3f}  test CE {ce:.4f}  "
              f"h(0) {Hn[0]:.5f} h(1) {Hn[1]:.5f} h(50) {Hn[50]:.4f} h(80) {Hn[80]:.4f}  "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)

    # Discrepancy principle: the alpha whose chi^2 is closest to N (on a log scale)
    best = min(rows, key=lambda r: abs(np.log(r["chi2_per_point"])))
    print(f"\nchi2 = N at about alpha {best['alpha']:g}: chi2/N {best['chi2_per_point']:.2f}, "
          f"S {best['entropy']:.3f}, test CE {best['ce_test']:.4f}")
    obs = np.where(ok, D / np.maximum(E, 1e-12), np.nan)
    print("age  observed   maxent(chi2=N)  pre-trained")
    for a in (0, 1, 2, 5, 10, 17, 20, 30, 50, 70, 80, 90, 100):
        print(f"{a:>3}  {obs[a]:.6f}   {best['hazard'][a]:.6f}       {H_pre[a].item():.6f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"ages": ages.tolist(), "observed": [None if np.isnan(v) else v for v in obs.tolist()],
                               "exposure": E.tolist(), "n_points": N, "reference": ref, "runs": rows}))
    print(f"wrote {OUT}")

    # Website (branch maxent-chi2): Training > Max. entropy (chi^2) tab
    clean = lambda a: [None if not np.isfinite(v) else round(float(v), 8) for v in a]
    # Error bars: +-2 sigma of the observed rate (Poisson on the deaths; at 0 deaths, up to 3 / exposure)
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = np.where(D > 0, np.sqrt(D), 1.5) / E
    phi = min(r["chi2_per_point"] for r in rows)  # extra spread beyond counting noise
    write_json("maxent_chi2", {
        "n_points": N, "data_ages": [int(ages[0]), int(ages[-1])], "dispersion": round(phi, 3),
        "ages": model.AGES.tolist(),
        "observed": clean(np.where(ok, obs, np.nan)),
        "lower": clean(np.where(ok, np.maximum(obs - 2 * sd, 0), np.nan)),
        "upper": clean(np.where(ok, obs + 2 * sd, np.nan)),
        "exposure": clean(np.where(ok, E, np.nan)), "deaths": clean(np.where(ok, D, np.nan)),
        "reference": {**{k: round(v, 5) for k, v in ref.items()}, "chi2_per_point": round(ref["chi2"] / N, 3),
                      "label": "Pre-trained network (cross-entropy)",
                      "hazard": np.round(H_pre.cpu().numpy().astype(float), 7).tolist()},
        "runs": [{**{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k != "hazard"},
                  "hazard": r["hazard"]} for r in rows],
    })


if __name__ == "__main__":
    main()
