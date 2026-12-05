"""National Health Interview Survey (NHIS) 1997-2018, linked to deaths up to 2019.

A large yearly household survey (~60,000 adults a year). Each year has fixed-width person and
family files; their layout comes from the CDC's SAS programs, which we download and parse
(column positions and value labels), so every year is read the same way.

Used here: age (top-coded at 85), sex, family income-to-poverty ratio (in bands), interview
quarter. The linked mortality files give death status, quarter and year of death.

Docs: https://www.cdc.gov/nchs/nhis/  and  https://www.cdc.gov/nchs/data-linkage/mortality-public.htm
"""

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from vitacast import config

YEARS = range(1997, 2019)
DATA_URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/{year}/{sub}{name}.zip"
SAS_URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Program_Code/NHIS/{year}/{sub}{name}.sas"
MORT_URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHIS_{year}_MORT_2019_PUBLIC.dat"
SUBDIRS = {"personsx": ["", "person/"], "familyxx": ["", "familyfile/"]}  # 2004 uses subfolders

AGE_TOPCODE = 85
INCOME_VARS = ["RAT_CAT", "RAT_CAT2", "RAT_CAT4"]  # same 01-14 bands, name changes over the years
# Bands 01-14 of the income-to-poverty ratio -> band midpoint; 14 = "5.00 and over" -> 5 (the
# NHANES cap). 15-17 ("no further detail"), 96 and 99 are treated as missing.
INCOME_MID = {1: 0.25, 2: 0.62, 3: 0.87, 4: 1.12, 5: 1.37, 6: 1.62, 7: 1.87, 8: 2.25,
              9: 2.75, 10: 3.25, 11: 3.75, 12: 4.25, 13: 4.75, 14: 5.0}
FOLLOWUP_END = 2020.0  # mortality follow-up runs through 31 December 2019

MORT_COLSPECS = {"PUBLICID": (1, 14), "ELIGSTAT": (15, 15), "MORTSTAT": (16, 16),
                 "UCOD_LEADING": (17, 19), "DODQTR": (22, 22), "DODYEAR": (23, 26)}


def _get(url: str, path: Path) -> Path:
    if path.exists():
        return path
    print(f"[nhis] downloading {url}")
    resp = requests.get(url, timeout=600, headers={"User-Agent": "vitacast-research"})
    resp.raise_for_status()
    if resp.content.lstrip()[:1] == b"<":
        raise ValueError(f"Got HTML instead of data: {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    return path


def _raw(year: int, name: str) -> Path:
    return config.RAW_DIR / "nhis" / str(year) / name


def download(year: int, name: str) -> tuple[Path, Path]:
    """The data zip and the SAS program for one file ('personsx' or 'familyxx')."""
    def fetch(url: str, path: Path) -> Path:
        for sub in SUBDIRS[name]:  # most years: top folder; 2004: a subfolder per file
            try:
                return _get(url.format(year=year, sub=sub, name=name), path)
            except requests.HTTPError:
                continue
        raise FileNotFoundError(f"no {path.name} for {year}")

    sas = fetch(SAS_URL, _raw(year, f"{name}.sas"))
    new = not _raw(year, f"{name}.zip").exists()
    data = fetch(DATA_URL, _raw(year, f"{name}.zip"))
    if new:
        config.check_disk_budget()
    return data, sas


def sas_layout(sas: Path) -> dict[str, tuple[int, int]]:
    """Column positions from the SAS INPUT statement: name -> (first, last), 1-based."""
    text = sas.read_text(encoding="latin-1")
    start = re.search(r"^\s*INPUT\s*$", text, flags=re.M | re.I)  # the statement, not "* INPUT ...;" comments
    block = text[start.end():]
    block = block[:block.index(";")]
    return {m[0].upper(): (int(m[1]), int(m[2] or m[1]))
            for m in re.findall(r"\b([A-Za-z_]\w*)\s+\$?\s*(\d+)\s*(?:-\s*(\d+))?", block)}


def check_income_labels(sas: Path, var: str) -> None:
    """Make sure band 01 is 'under 0.50' and 14 is '5.00 and over' in this year's labels."""
    text = sas.read_text(encoding="latin-1")
    fmts = re.findall(rf"\b{var}\s+([A-Z]\w*X)\.", text)
    assert fmts, f"no format for {var} in {sas}"
    value = text[text.index(f"VALUE {fmts[-1]}"):]
    value = value[:value.index(";")]
    assert re.search(r'01\s*=\s*"[^"]*Under\s*0?\.50', value), value[:200]
    assert re.search(r'14\s*=\s*"[^"]*5\.00 and over', value), value[:400]


def _read(year: int, name: str, wanted: list[str]) -> pd.DataFrame:
    """The `wanted` columns this year's file has (others are skipped), as text.
    Up to 2014 the files are fixed-width (layout from the SAS program); from 2015 CSV."""
    data, sas = download(year, name)
    with zipfile.ZipFile(data) as z:
        inner = z.namelist()[0]
        raw = z.read(inner)
    if inner.lower().endswith(".csv"):
        header = [c.strip().strip('"').upper() for c in raw[:raw.index(b"\n")].decode("latin-1").split(",")]
        cols = [c for c in wanted if c in header]
        df = pd.read_csv(io.BytesIO(raw), dtype=str, usecols=lambda c: c.upper() in cols)
        return df.rename(columns=str.upper)[cols]
    layout = sas_layout(sas)
    cols = [c for c in wanted if c in layout]
    return pd.read_fwf(io.BytesIO(raw), colspecs=[(layout[c][0] - 1, layout[c][1]) for c in cols],
                       names=cols, dtype=str)


def load_year(year: int) -> pd.DataFrame:
    """Adults (eligible for mortality linkage) of one survey year, with follow-up."""
    person = _read(year, "personsx", ["SRVY_YR", "HHX", "FMX", "PX", "FPX", "INTV_QRT", "SEX", "AGE_P"] + INCOME_VARS)
    pid = "PX" if "PX" in person.columns else "FPX"  # person number: PX until 2003
    income_var = next((v for v in INCOME_VARS if v in person.columns), None)
    if income_var is not None:
        check_income_labels(download(year, "personsx")[1], income_var)
        income = person[income_var]
    else:
        family = _read(year, "familyxx", ["HHX", "FMX"] + INCOME_VARS)
        income_var = next(v for v in INCOME_VARS if v in family.columns)
        check_income_labels(download(year, "familyxx")[1], income_var)
        income = person[["HHX", "FMX"]].merge(family, on=["HHX", "FMX"], how="left",
                                              validate="many_to_one")[income_var].to_numpy()
    person["PUBLICID"] = str(year) + person["HHX"].str.zfill(6) + person["FMX"].str.zfill(2) + person[pid].str.zfill(2)
    person["income"] = pd.to_numeric(pd.Series(income, index=person.index), errors="coerce").map(INCOME_MID)

    mort = pd.read_fwf(_get(MORT_URL.format(year=year), _raw(year, "mortality.dat")),
                       colspecs=[(a - 1, b) for a, b in MORT_COLSPECS.values()],
                       names=list(MORT_COLSPECS), dtype=str, na_values=["."])
    df = person.merge(mort, on="PUBLICID", how="inner", validate="one_to_one")
    df = df[df["ELIGSTAT"] == "1"]

    # Time in years, at the middle of the quarter: interview -> death, or -> end of follow-up
    # (2004 has no interview quarter in the public file: middle of the year)
    quarter = pd.to_numeric(df["INTV_QRT"]) if "INTV_QRT" in df else pd.Series(2.5, index=df.index)
    interview = year + (quarter - 0.5) / 4
    died = df["MORTSTAT"] == "1"
    death = pd.to_numeric(df["DODYEAR"], errors="coerce") + (pd.to_numeric(df["DODQTR"], errors="coerce") - 0.5) / 4
    end = np.where(died, death, FOLLOWUP_END)
    return pd.DataFrame({
        "year": year,
        "interview": interview.to_numpy(),
        "age": pd.to_numeric(df["AGE_P"]).astype("int16").to_numpy(),
        "male": (df["SEX"] == "1").astype("int8").to_numpy(),
        "income_poverty_ratio": df["income"].to_numpy(),
        "died": died.to_numpy(),
        "followup_years": np.maximum(end - interview.to_numpy(), 0.0),
        "cause": pd.to_numeric(df["UCOD_LEADING"], errors="coerce").to_numpy(),
    })


CELLS_PATH = config.PROCESSED_DIR / "nhis_cells.parquet"
PEOPLE_PATH = config.PROCESSED_DIR / "nhis_participants.parquet"  # one row per adult (Explore tab)
CAUSES = {1: "Heart", 2: "Cancer", 3: "Lung (CLRD)", 4: "Accidents", 5: "Stroke", 6: "Alzheimer's",
          7: "Diabetes", 8: "Flu/pneumonia", 9: "Kidney", 10: "Other"}  # as mortality.CAUSES
AGE_BINS = [18, 30, 40, 50, 60, 70, 80, 200]
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]


def people_table(d: pd.DataFrame) -> pd.DataFrame:
    """Readable one-row-per-adult table, columns like the NHANES participant table."""
    return pd.DataFrame({
        "survey_year": d["year"].astype("int16"),
        "age": d["age"].astype("int16"),
        "age_topcoded": d["age"] >= AGE_TOPCODE,
        "age_group": pd.cut(d["age"], AGE_BINS, right=False, labels=AGE_LABELS).astype(str),
        "sex": np.where(d["male"] == 1, "Male", "Female"),
        "income_poverty_ratio": d["income_poverty_ratio"].astype("float32"),
        "died": d["died"].astype(bool),
        "followup_years": d["followup_years"].round(2).astype("float32"),
        "cause_of_death": d["cause"].map(CAUSES),
    })


def person_years(d: pd.DataFrame) -> pd.DataFrame:
    """Split each person's follow-up into years of age: one row per (person, age bin) with the
    time spent at that age (exposure) and whether they died at that age.
    Same conventions as NHANES (model.prepare): age a at interview = a + 0.5 exactly."""
    entry = d["age"].to_numpy() + 0.5
    exit_ = entry + d["followup_years"].to_numpy()
    first, last = np.floor(entry).astype(int), np.floor(exit_).astype(int)
    n = last - first + 1
    idx = np.repeat(np.arange(len(d)), n)
    k = first[idx] + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))  # age bin per row
    exposure = np.minimum(exit_[idx], k + 1) - np.maximum(entry[idx], k)
    died = d["died"].to_numpy()[idx] & (k == last[idx])
    return pd.DataFrame({
        "birth_year": np.floor(d["interview"].to_numpy() - entry)[idx].astype(int),
        "age": k, "male": d["male"].to_numpy()[idx],
        "income_poverty_ratio": d["income_poverty_ratio"].to_numpy()[idx],
        "exposure": exposure, "deaths": died.astype(int),
        "survived": np.where(died, 0.0, exposure),  # time of those who did not die at this age
    })


def build_cells() -> pd.DataFrame:
    """All years -> cells (birth year, age, sex, income band) with person-years and deaths.
    Left out, as for NHANES: top-coded ages (85 = 85 or older) and unknown income."""
    parts, people, n_people, n_deaths = [], [], 0, 0
    for year in YEARS:
        d = load_year(year)
        people.append(people_table(d))
        d = d[(d["age"] < AGE_TOPCODE) & d["income_poverty_ratio"].notna()]
        n_people += len(d)
        n_deaths += int(d["died"].sum())
        py = person_years(d)
        parts.append(py.groupby(["birth_year", "age", "male", "income_poverty_ratio"], as_index=False)
                       [["exposure", "deaths", "survived"]].sum())
        print(f"[nhis] {year}: {len(d):,} adults, {int(d['died'].sum()):,} deaths", flush=True)
    cells = (pd.concat(parts).groupby(["birth_year", "age", "male", "income_poverty_ratio"], as_index=False)
               [["exposure", "deaths", "survived"]].sum())
    cells = cells[cells["deaths"] + cells["survived"] > 0]
    CELLS_PATH.parent.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(CELLS_PATH, index=False)
    pd.concat(people, ignore_index=True).to_parquet(PEOPLE_PATH, index=False, compression="zstd")
    print(f"[nhis] saved {CELLS_PATH.name}: {len(cells):,} cells from {n_people:,} adults, "
          f"{cells['exposure'].sum() / 1e6:.1f} M person-years, {int(cells['deaths'].sum()):,} deaths "
          f"(people: {n_deaths:,})")
    return cells


def load_cells() -> pd.DataFrame:
    return pd.read_parquet(CELLS_PATH) if CELLS_PATH.exists() else build_cells()


def training_cells() -> pd.DataFrame:
    """Cells as network training data, in the same form as life-table cells (lifetables.cells).

    Each cell is a set of yearly "die or not" trials: a death counts as one full trial (as for
    NHANES), the time of survivors as the fraction of a year they were followed. So
    trials = deaths + survived, qx = deaths / trials, weight = trials."""
    from vitacast import model
    c = load_cells()
    trials = c["deaths"] + c["survived"]
    return pd.DataFrame({
        "birth_decade": (c["birth_year"] + 0.5) / 10,
        "male": c["male"].astype(int),
        "income_poverty_ratio": c["income_poverty_ratio"].astype(float),
        "age_idx": (c["age"] - model.AGE_MIN).astype(int),
        "qx": c["deaths"] / trials,
        "exposure": trials,
        "source": "NHIS",
    })
