"""NCHS Public-use Linked Mortality Files (LMF) for NHANES.

Links each adult NHANES participant to the National Death Index. Gives:
  - whether they died by the end of follow-up (MORTSTAT)
  - months of follow-up from the exam (PERMTH_EXM): time to death, or to censoring
  - leading underlying cause of death (UCOD_LEADING)

Docs: https://www.cdc.gov/nchs/data-linkage/mortality-public.htm
"""

from pathlib import Path

import pandas as pd
import requests

from vitacast import config

BASE_URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/"
FOLLOWUP_YEAR = 2019  # latest public follow-up

# Fixed-width layout (1-based columns, from the NCHS SAS/R read-in programs).
COLSPECS = {
    "SEQN": (1, 6),
    "ELIGSTAT": (15, 15),      # 1 = eligible, 2 = under 18 (not linked), 3 = ineligible
    "MORTSTAT": (16, 16),      # 0 = assumed alive, 1 = assumed deceased
    "UCOD_LEADING": (17, 19),  # leading cause of death, see CAUSES
    "DIABETES": (20, 20),      # diabetes flagged on death certificate
    "HYPERTEN": (21, 21),      # hypertension flagged on death certificate
    "PERMTH_INT": (43, 45),    # person-months of follow-up from interview
    "PERMTH_EXM": (46, 48),    # person-months of follow-up from exam
}

CAUSES = {  # short labels for charts; full NCHS names in comments
    1: "Heart",          # diseases of heart
    2: "Cancer",         # malignant neoplasms
    3: "Lung (CLRD)",    # chronic lower respiratory diseases
    4: "Accidents",      # unintentional injuries
    5: "Stroke",         # cerebrovascular diseases
    6: "Alzheimer's",
    7: "Diabetes",
    8: "Flu/pneumonia",
    9: "Kidney",         # nephritis, nephrotic syndrome and nephrosis
    10: "Other",         # all other causes (residual)
}


def raw_path(cycle: str) -> Path:
    """cycle: a continuous NHANES cycle like "1999-2000", or "III" for NHANES III (same layout)."""
    return config.RAW_DIR / "mortality" / f"NHANES_{cycle.replace('-', '_')}_MORT_{FOLLOWUP_YEAR}_PUBLIC.dat"


def download(cycle: str, force: bool = False) -> Path:
    path = raw_path(cycle)
    if path.exists() and not force:
        print(f"[mortality] cached: {path.name}")
        return path

    url = BASE_URL + path.name
    print(f"[mortality] downloading {url}")
    resp = requests.get(url, timeout=120, headers={"User-Agent": "vitacast-research"})
    resp.raise_for_status()
    if resp.content.lstrip()[:1] == b"<":  # HTML error page instead of data
        raise ValueError(f"Got HTML instead of a mortality file: {url}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    print(f"[mortality] saved {path} ({len(resp.content) / 1e6:.2f} MB)")
    config.check_disk_budget()
    return path


def load(cycle: str) -> pd.DataFrame:
    """Load the linked mortality file for one NHANES cycle (all participants)."""
    colspecs = [(start - 1, end) for start, end in COLSPECS.values()]
    df = pd.read_fwf(download(cycle), colspecs=colspecs, names=list(COLSPECS),
                     na_values=["."], dtype="float64")
    df["SEQN"] = df["SEQN"].astype("int64")
    return df
