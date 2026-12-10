"""NHEFS: the NHANES I Epidemiologic Followup Study. Adults 25-74 examined in NHANES I (1971-75),
followed for death up to the 1992 wave. Public files from CDC (fixed-width ASCII):

  N92vitl.txt  1992 vital and tracing file: all 14,407 persons, exam date and age, date of birth,
               sex, vital status, date of death, date last known alive.
               Layout: https://wwwn.cdc.gov/nchs/data/nhefs/vitl.inputs.labels.txt
  DU4233.txt   NHANES I medical examination file (ages 1-74): baseline poverty index.
               Layout: https://wwwn.cdc.gov/nchs/data/nhanes1/DU4233.sas

Linked on the 5-digit sample sequence number. Vital status (CVITALST): 1 alive, 3 dead (with a
date of death), 4-6 other / not traced: censored at the date last known alive. Poverty index:
3 digits with 2 implied decimals (247 = 2.47), 999 unknown, blank missing; capped at 5 as in
NHANES. About a quarter of the persons have no poverty index and are left out (as unknown
income is in NHANES and NHIS).

Docs: https://wwwn.cdc.gov/nchs/nhanes/nhefs/
"""

from pathlib import Path

import numpy as np
import pandas as pd
import requests

from vitacast import config

FILES = {
    "N92vitl.txt": "https://ftp.cdc.gov/pub/HEALTH_STATISTICS/NCHS/Datasets/NHEFS/N92vitl.txt",  # 4 MB
    "DU4233.txt": "https://wwwn.cdc.gov/nchs/data/nhanes1/DU4233.txt",                            # 20 MB
}
# name: (first column, last column), 1-based as in the SAS input statements
VITAL = {
    "SEQN": (12, 16), "CVITALST": (17, 17),
    "DTLKAMO": (18, 19), "DTLKAYR": (22, 23),           # date last known alive
    "NDOBMO": (25, 26), "NDOBYR": (29, 32),             # date of birth (4-digit year)
    "NEXAMMO": (33, 34), "NEXAMYR": (37, 38),           # NHANES I exam date
    "NEXAMAGE": (39, 40), "SEXSUBJ": (46, 46),          # 1 male, 2 female
    "DTDTHMO": (61, 62), "DTDTHYR": (65, 66),           # date of death
}
EXAM = {"SEQN": (1, 5), "POVIDX": (147, 149)}           # DU4233: poverty index (X.XX)
DEAD = "3"


def raw_dir() -> Path:
    return config.RAW_DIR / "nhefs"


def download(force: bool = False) -> None:
    for name, url in FILES.items():
        path = raw_dir() / name
        if path.exists() and not force:
            continue
        print(f"[nhefs] downloading {url}")
        resp = requests.get(url, timeout=600, headers={"User-Agent": "vitacast-research"})
        resp.raise_for_status()
        if resp.content.lstrip()[:1] == b"<":
            raise ValueError(f"Got HTML instead of data: {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resp.content)
    config.check_disk_budget()


def _fwf(name: str, layout: dict) -> pd.DataFrame:
    return pd.read_fwf(raw_dir() / name, colspecs=[(a - 1, b) for a, b in layout.values()],
                       names=list(layout), dtype=str)


def _date(year: pd.Series, month: pd.Series, century: int = 1900) -> pd.Series:
    """Decimal year at the middle of the month (middle of the year if the month is unknown)."""
    y = pd.to_numeric(year, errors="coerce") + century
    m = pd.to_numeric(month, errors="coerce")
    return y + (m.where(m.between(1, 12), 6.5) - 0.5) / 12


def _all() -> pd.DataFrame:
    """Every NHEFS person: birth, exam and end dates (decimal years), age at the exam, sex,
    income-to-poverty ratio (NaN = unknown), and whether they died."""
    download()
    v = _fwf("N92vitl.txt", VITAL)
    e = _fwf("DU4233.txt", EXAM)
    df = v.merge(e, on="SEQN", how="left", validate="one_to_one")
    pov = pd.to_numeric(df["POVIDX"], errors="coerce")
    died = df["CVITALST"] == DEAD
    birth = _date(df["NDOBYR"], df["NDOBMO"], century=0)
    exam = _date(df["NEXAMYR"], df["NEXAMMO"])
    end = np.where(died, _date(df["DTDTHYR"], df["DTDTHMO"]), _date(df["DTLKAYR"], df["DTLKAMO"]))
    return pd.DataFrame({
        "birth": birth, "exam": exam, "end": end,
        "age": pd.to_numeric(df["NEXAMAGE"], errors="coerce"),
        "male": (df["SEXSUBJ"] == "1").astype(int),
        "income_poverty_ratio": (pov.where(pov < 999) / 100).clip(upper=5),
        "died": died.astype(int),
    })


def load() -> pd.DataFrame:
    """One row per NHEFS person with known baseline income: birth, exam and end dates (decimal
    years), sex, income-to-poverty ratio, and whether they died."""
    out = _all().drop(columns="age")
    return out.dropna().reset_index(drop=True)


AGE_BINS = [18, 30, 40, 50, 60, 70, 80, 200]  # as the NHIS participant table
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]


def people() -> pd.DataFrame:
    """Readable one-row-per-person table of every NHEFS person (Data tab), columns like the
    NHIS participant table. Unknown income stays as NULL; training leaves those out (load)."""
    d = _all()
    d = d[d[["birth", "exam", "end", "age"]].notna().all(axis=1)]
    return pd.DataFrame({
        "exam_year": np.floor(d["exam"]).astype("int16"),
        "age": d["age"].astype("int16"),
        "age_group": pd.cut(d["age"], AGE_BINS, right=False, labels=AGE_LABELS).astype(str),
        "sex": np.where(d["male"] == 1, "Male", "Female"),
        "income_poverty_ratio": d["income_poverty_ratio"].astype("float32"),
        "died": d["died"].astype(bool),
        "followup_years": (d["end"] - d["exam"]).clip(lower=0).round(2).astype("float32"),
    }).reset_index(drop=True)
