"""Refresh everything: run all analysis steps, then build the website.

Run:  .venv\\Scripts\\python scripts\\build_all.py            (analysis + website build)
      .venv\\Scripts\\python scripts\\build_all.py --no-web   (analysis only)

Each step reads cached raw data when available, so re-runs are fast.
Add new steps to STEPS as the project grows.
"""

import argparse
import shutil
import subprocess
import sys
import time

import export_participants  # scripts/ is on sys.path when this file is run directly
import train_baseline
import train_neural
import validate_models
import evaluate_models
import export_predictor
import export_life_tables
import export_births
import validate_external

from vitacast import config, dataset
from vitacast.data import nhis

STEPS = [
    ("0   participant table", dataset.build),  # must run first: all steps read it
    ("0b  NHIS cells", nhis.build_cells),
    ("1   explore table", export_participants.main),
    ("4a  UN life tables", export_life_tables.main),
    ("4c  births per year", export_births.main),
    ("2a  baseline Cox model", train_baseline.main),
    ("2b  neural network", train_neural.main),
    ("3a  validation", validate_models.main),
    ("3b  evaluation (Validation tabs)", evaluate_models.main),
    ("4b  external check vs UN", validate_external.main),
    ("P1  predictor for website", export_predictor.main),
]


def test_predictor() -> None:
    """The in-browser network (web/src/lib/predictor.ts) must reproduce Python's predictions."""
    node = shutil.which("node")
    if node is None:
        sys.exit("node not found: install Node.js to test the website predictor")
    subprocess.run([node, "tests/predictor.test.ts"], cwd=config.WEB_DIR, check=True)


def build_web() -> None:
    npm = shutil.which("npm")
    if npm is None:
        sys.exit("npm not found: install Node.js to build the website")
    if not (config.WEB_DIR / "node_modules").exists():
        subprocess.run([npm, "install"], cwd=config.WEB_DIR, check=True)
    subprocess.run([npm, "run", "build"], cwd=config.WEB_DIR, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-web", action="store_true", help="skip the website build")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # keep our output in order with npm's

    config.summary()
    for name, step in STEPS:
        print(f"\n===== step {name} =====")
        t0 = time.perf_counter()
        step()
        print(f"----- step {name} done in {time.perf_counter() - t0:.1f}s")

    print("\n===== test: browser predictor matches Python =====")
    test_predictor()

    if not args.no_web:
        print("\n===== website build =====")
        build_web()

    print()
    config.check_disk_budget()
    print("All done. Preview the site with:  cd web; npm run dev")


if __name__ == "__main__":
    main()
