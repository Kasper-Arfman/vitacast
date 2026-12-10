"""Central project settings.

Override any setting with an environment variable, e.g.
    $env:VITACAST_DATA_DIR = "E:/vitacast-data"   (to move data to an external drive)
    $env:VITACAST_TEST_MODE = "1"                 (small sample for fast iterations)
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Where all data lives. Change this single path to move data elsewhere.
DATA_DIR = Path(os.environ.get("VITACAST_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Test mode: work with small subsets so iterations are fast.
TEST_MODE = os.environ.get("VITACAST_TEST_MODE", "0") == "1"  # default: full data
TEST_SAMPLE_SIZE = 10_000  # participants in the one shared test sample (all cycles together)

# Disk budget for DATA_DIR, in GB. We warn when exceeding it.
DISK_BUDGET_GB = float(os.environ.get("VITACAST_DISK_BUDGET_GB", "10"))

RANDOM_SEED = 42

# Random points (entropy and input-influence terms, and their measurement) are drawn over each
# input's range in the training data, widened to cover these ranges (raw input units): the
# forecast region, so the MaxEnt/Regu terms also decide there. birth_decade = birth year / 10.
RANDOM_POINT_RANGES = {"birth_decade": (195.0, 205.0)}  # born 1950-2050

# Website: Python writes small aggregate JSON files here; Astro reads them at build time.
# Everything under web/ ends up PUBLIC. The only row-level export is the curated table in
# vitacast.dataset (web/public/vitacast/files/participants.parquet).
WEB_DIR = PROJECT_ROOT / "web"
WEB_DATA_DIR = WEB_DIR / "src" / "data"


def data_dir_size_gb() -> float:
    """Total size of all files under DATA_DIR, in GB."""
    total = sum(f.stat().st_size for f in DATA_DIR.rglob("*") if f.is_file())
    return total / 1e9


def check_disk_budget() -> float:
    """Print current data usage and warn if over budget. Returns size in GB."""
    size = data_dir_size_gb()
    status = "OK" if size <= DISK_BUDGET_GB else "WARNING: OVER BUDGET"
    print(f"[vitacast] data dir {DATA_DIR}: {size:.3f} / {DISK_BUDGET_GB:.0f} GB ({status})")
    return size


def summary() -> None:
    print(f"PROJECT_ROOT : {PROJECT_ROOT}")
    print(f"DATA_DIR     : {DATA_DIR}")
    print(f"TEST_MODE    : {TEST_MODE} (sample size {TEST_SAMPLE_SIZE})")
    check_disk_budget()


if __name__ == "__main__":
    summary()
