"""Wait until the training run is over, then publish networks and rebuild the website.

Run (detached):  .venv\\Scripts\\python scripts\\after_run.py standard
For networks that a run trains but does not put on the website itself (e.g. trained under another
name). Output: logs/after_run.txt.
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import run_training  # noqa: E402
from vitacast import config  # noqa: E402

ids = sys.argv[1]
with open(config.PROJECT_ROOT / "logs" / "after_run.txt", "w", encoding="utf-8") as log:
    print(time.strftime("%H:%M"), "waiting for the training run to end", file=log, flush=True)
    while run_training.running():
        time.sleep(60)
    import train_neural as tn
    for key in ids.split(","):  # the label the website uses (a run under another name stored its own)
        p = tn.MODELS_DIR / f"{key}.json"
        if p.exists():
            info = json.loads(p.read_text(encoding="utf-8"))
            info.update(id=key, label=tn.NETWORKS[key][0])
            p.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    for cmd, cwd in (([sys.executable, "-u", str(HERE / "publish_networks.py"), ids], config.PROJECT_ROOT),
                     ([shutil.which("npm"), "run", "build"], config.WEB_DIR)):
        print(time.strftime("%H:%M"), " ".join(map(str, cmd)), file=log, flush=True)
        code = subprocess.call(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        if code:
            print(f"stopped: exit code {code}", file=log, flush=True)
            sys.exit(code)
    print(time.strftime("%H:%M"), "done", file=log, flush=True)
