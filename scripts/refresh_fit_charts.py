"""Recompute the Validation tab's sex, income and birth-year charts of stored networks, without training.

Run:  .venv\\Scripts\\python scripts\\refresh_fit_charts.py [ids]   (default: every stored network)
Uses the saved training/test split and models/<id>.pt; rewrites only fit_by_group and fit_by_x
(training people) and fit_by_group_test and fit_by_x_test (test people, Validation > Prediction)
in web/src/data/training[_<id>].json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import train_neural as tn  # noqa: E402
from vitacast import config, neural, pooled  # noqa: E402

def main() -> None:
    ids = (sys.argv[1].split(",") if len(sys.argv) > 1
           else [k for k in tn.NETWORKS if (tn.MODELS_DIR / f"{k}.pt").exists()])
    saved = pooled.load_split(tn.split_key())
    if not saved:
        sys.exit("no saved split for the current data settings: run train_neural.py first")
    train, test = saved[0], saved[1]
    for key in ids:
        path = config.WEB_DATA_DIR / ("training.json" if key == "standard" else f"training_{key}.json")
        net = neural.NeuralSurvival.load(tn.MODELS_DIR / f"{key}.pt")
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc.update(tn.fit_charts(net, train, test))
        path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(f"{key}: fit charts rewritten in {path.name}")


if __name__ == "__main__":
    main()
