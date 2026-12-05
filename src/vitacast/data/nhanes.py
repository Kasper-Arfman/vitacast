"""Download and load NHANES data files (SAS transport / .xpt format).

NHANES runs in 2-year cycles. Each file name has a cycle suffix,
e.g. DEMO_J = demographics for 2017-2018.
"""

from pathlib import Path

import pandas as pd
import requests

from vitacast import config

BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{start_year}/DataFiles/{name}.xpt"

# cycle label -> (start year used in the URL, file suffix). 1999-2000 files have no suffix.
# All cycles with public mortality linkage (follow-up to 2019).
CYCLES = {
    "1999-2000": (1999, ""),
    "2001-2002": (2001, "B"),
    "2003-2004": (2003, "C"),
    "2005-2006": (2005, "D"),
    "2007-2008": (2007, "E"),
    "2009-2010": (2009, "F"),
    "2011-2012": (2011, "G"),
    "2013-2014": (2013, "H"),
    "2015-2016": (2015, "I"),
    "2017-2018": (2017, "J"),
}


def file_name(component: str, cycle: str) -> str:
    _, suffix = CYCLES[cycle]
    return f"{component}_{suffix}" if suffix else component

XPT_MAGIC = b"HEADER RECORD*******LIBRARY HEADER RECORD"


def raw_path(component: str, cycle: str) -> Path:
    return config.RAW_DIR / "nhanes" / cycle / f"{file_name(component, cycle)}.xpt"


def download(component: str, cycle: str, force: bool = False) -> Path:
    """Download one NHANES file (e.g. component='DEMO') if not already present."""
    path = raw_path(component, cycle)
    if path.exists() and not force:
        print(f"[nhanes] cached: {path.name}")
        return path

    start_year, _ = CYCLES[cycle]
    url = BASE_URL.format(start_year=start_year, name=file_name(component, cycle))
    print(f"[nhanes] downloading {url}")
    resp = requests.get(url, timeout=120, headers={"User-Agent": "vitacast-research"})
    resp.raise_for_status()

    # CDC serves an HTML page with status 200 for bad URLs, so check the content.
    if not resp.content.startswith(XPT_MAGIC):
        raise ValueError(f"Not an XPT file (got {resp.headers.get('Content-Type')}): {url}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    print(f"[nhanes] saved {path} ({len(resp.content) / 1e6:.1f} MB)")
    config.check_disk_budget()
    return path


def load(component: str, cycle: str) -> pd.DataFrame:
    """Load a full NHANES file as a DataFrame (downloading it if needed)."""
    df = pd.read_sas(download(component, cycle), format="xport")
    if "SEQN" in df.columns:
        df["SEQN"] = df["SEQN"].astype("int64")  # participant ID
    return df


def test_sample(df: pd.DataFrame) -> pd.DataFrame:
    """In TEST_MODE, return a reproducible random sample of rows; else df unchanged.

    Apply this after joining and filtering, so the sample is of usable rows.
    """
    if config.TEST_MODE and len(df) > config.TEST_SAMPLE_SIZE:
        return df.sample(config.TEST_SAMPLE_SIZE, random_state=config.RANDOM_SEED)
    return df
