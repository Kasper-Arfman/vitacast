"""Recompute the Training tab's "Fit to the data" charts of stored networks, without training.

Run:  .venv\\Scripts\\python scripts\\refresh_fit_charts.py [ids]   (default: the four chosen networks)
Uses the saved training/test split and models/<id>.pt; rewrites only fit_by_group and fit_by_x in
web/src/data/training[_<id>].json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import train_neural as tn  # noqa: E402
from vitacast import config, neural, pooled, validation  # noqa: E402

DEFAULT = ["standard", "maxent_0.01", "regu_0.03", "both_0.01_0.03"]


def main() -> None:
    ids = sys.argv[1].split(",") if len(sys.argv) > 1 else DEFAULT
    saved = pooled.load_split(tn.split_key())
    if not saved:
        sys.exit("no saved split for the current data settings: run train_neural.py first")
    train = saved[0]
    for key in ids:
        path = config.WEB_DATA_DIR / ("training.json" if key == "standard" else f"training_{key}.json")
        net = neural.NeuralSurvival.load(tn.MODELS_DIR / f"{key}.pt")
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["fit_by_group"] = tn.fit_by_group(net, train)
        doc["fit_by_x"] = validation.fit_by_x(net, train)
        path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(f"{key}: fit charts rewritten in {path.name}")


if __name__ == "__main__":
    main()
