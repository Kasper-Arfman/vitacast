"""Export aggregate results as JSON for the website (web/src/data/)."""

import json
from datetime import datetime, timezone

from vitacast import config


def write_json(name: str, payload: dict) -> None:
    """Write payload to web/src/data/<name>.json, with some metadata attached."""
    config.WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    doc = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "test_mode": config.TEST_MODE,
        },
        **payload,
    }
    path = config.WEB_DATA_DIR / f"{name}.json"
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"[export] wrote {path.relative_to(config.PROJECT_ROOT)}")
