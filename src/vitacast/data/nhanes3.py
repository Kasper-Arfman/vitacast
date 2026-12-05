"""NHANES III (1988-1994): the survey before continuous NHANES, linked to deaths up to 2019.

Same kind of data as continuous NHANES (nhanes.py), different file format: one fixed-width
household-adult file (adults 17+). Column positions from the CDC SAS program (adult.sas).

The survey ran in two phases, 1988-1991 and 1991-1994; we use the phase as the "cycle", so the
exam year (start of the label + 1) is the middle of each phase, as for continuous NHANES.

Docs: https://wwwn.cdc.gov/nchs/nhanes/nhanes3/
"""

from pathlib import Path

import pandas as pd
import requests

from vitacast import config

URL = "https://wwwn.cdc.gov/nchs/data/nhanes3/1a/adult.dat"  # ~67 MB
PHASES = {1: "1988-1991", 2: "1991-1994"}  # SDPPHASE -> cycle label

# name: (first column, last column), 1-based as in adult.sas
COLSPECS = {
    "SEQN": (1, 5),
    "DMARETHN": (12, 12),     # 1 non-Hispanic white, 2 non-Hispanic black, 3 Mexican American, 4 other
    "HSSEX": (15, 15),        # 1 male, 2 female
    "HSAGEIR": (18, 19),      # age at interview, years; 90 = 90 or older
    "DMPPIR": (36, 41),       # poverty income ratio; 888888 = blank
    "SDPPHASE": (42, 42),     # phase 1 (1988-91) or 2 (1991-94)
    "HFA8R": (1256, 1257),    # highest grade or year of school completed; 88 blank, 99 don't know
}
AGE_TOPCODE = 90


def raw_path() -> Path:
    return config.RAW_DIR / "nhanes3" / "adult.dat"


def download(force: bool = False) -> Path:
    path = raw_path()
    if path.exists() and not force:
        print(f"[nhanes3] cached: {path.name}")
        return path
    print(f"[nhanes3] downloading {URL}")
    resp = requests.get(URL, timeout=600, headers={"User-Agent": "vitacast-research"})
    resp.raise_for_status()
    if resp.content.lstrip()[:1] == b"<":  # HTML error page instead of data
        raise ValueError(f"Got HTML instead of the NHANES III adult file: {URL}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    print(f"[nhanes3] saved {path} ({len(resp.content) / 1e6:.1f} MB)")
    config.check_disk_budget()
    return path


def load() -> pd.DataFrame:
    """The household-adult file: one row per participant aged 17+, raw codes."""
    colspecs = [(start - 1, end) for start, end in COLSPECS.values()]
    df = pd.read_fwf(download(), colspecs=colspecs, names=list(COLSPECS), dtype="float64")
    df["SEQN"] = df["SEQN"].astype("int64")
    # The file has a decimal point (e.g. "01.918"). Continuous NHANES caps the ratio at 5: same here.
    df["DMPPIR"] = df["DMPPIR"].where(df["DMPPIR"] != 888888).clip(upper=5)
    return df
