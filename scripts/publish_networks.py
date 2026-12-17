"""Put stored networks on the website, without training: their Training page and Predict-tab file.

Run:  .venv\\Scripts\\python scripts\\publish_networks.py standard,maxent_0.01
Uses the saved training/test split and models/<id>.pt, and writes what train_neural.publish writes
right after training: web/src/data/training[_<id>].json and predictor[_<id>].json. For a network
that was trained under another name, or whose page is missing. Rebuild the website afterwards.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import train_neural as tn  # noqa: E402
from vitacast import model, neural, pooled  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    ids = [k.strip() for k in sys.argv[1].split(",") if k.strip()]
    unknown = [k for k in ids if k not in tn.NETWORKS or not (tn.MODELS_DIR / f"{k}.pt").exists()]
    if unknown:
        sys.exit(f"not a stored network of the website (NETWORKS, models/): {', '.join(unknown)}")
    saved = pooled.load_split(tn.split_key())
    if not saved:
        sys.exit("no saved split for the current data settings: run train_neural.py first")
    train, test, steps = saved
    # What train_neural._fit_models sets up before publishing: the rows per source and the years
    tn.DATA_STEPS.update(steps)
    X = pd.concat([train, test], ignore_index=True)
    for name, g in X.groupby(X["source"], sort=False):
        tn.DATA_STEPS.setdefault(name, {}).update(sampled_person_years=float((g[model.EXIT] - g[model.ENTRY]).sum()),
                                                  sampled_deaths=int(g[model.EVENT].sum()))
    tn.DATA_YEARS = tn.data_years(X)
    for key in ids:
        net = neural.NeuralSurvival.load(tn.MODELS_DIR / f"{key}.pt")
        # networks saved before the lowest rate was stored keep it in models/<id>.json
        net.min_lr = net.min_lr or (tn.read_info(key).get("settings") or {}).get("min_lr")
        tn.LABELS[key] = tn.NETWORKS[key][0]
        tn.publish(key, net, train, test, {})


if __name__ == "__main__":
    main()
