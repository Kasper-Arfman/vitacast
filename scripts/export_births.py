"""US births per year (cohort sizes) for the website: web/src/data/births.json. Not used in training.

Run:  .venv\\Scripts\\python scripts\\export_births.py
"""

import json
from datetime import datetime, timezone

from vitacast import config
from vitacast.data import births

OUT = config.WEB_DATA_DIR / "births.json"


def main() -> None:
    us = births.us_births()
    out = {
        "meta": {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "sources": {"CDC": births.CDC_URL, "UN WPP 2024": births.WPP_URL}},
        "year": us["year"].tolist(),
        "births": us["births"].tolist(),
        "cbr": us["cbr"].round(2).tolist(),
        "tfr": [None if v != v else round(v, 3) for v in us["tfr"]],
        "source": us["source"].tolist(),
    }
    OUT.write_text(json.dumps(out), encoding="utf8")
    print(f"[export] wrote {OUT} ({len(us)} years, {us['year'].min()}-{us['year'].max()})")


if __name__ == "__main__":
    main()
