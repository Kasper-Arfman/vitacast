"""National Health Interview Survey (NHIS) 1986-2018, linked to deaths up to 2019.

A large yearly household survey (~40,000-85,000 adults a year). Each year has fixed-width person
(and from 1997 family) files; their layout comes from the CDC's SAS programs, which we download
and parse (column positions and value labels), so every year is read the same way.

Used here: age, sex, family income-to-poverty ratio (in bands), interview quarter. The linked
mortality files give death status, quarter and year of death.

Two survey designs:
  1997-2018  age top-coded at 85; income-to-poverty ratio given in bands (RAT_CAT).
  1986-1996  age exact to 98 (top-coded at 99; 1996 at 90); family income given in dollar bands
             with the family size: the ratio is computed from the Census poverty thresholds of
             the previous calendar year (the income question covers the past 12 months), then put
             in the same bands as 1997-2018. Checked against the files' own above/below-poverty
             flag (load_old_year).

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

OLD_YEARS = range(1986, 1997)  # the older survey design (see the module docstring)
YEARS = range(1986, 2019)
DATA_URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/{year}/{sub}{name}.zip"
SAS_URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Program_Code/NHIS/{year}/{sub}{name}.sas"
MORT_URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHIS_{year}_MORT_2019_PUBLIC.dat"
SUBDIRS = {"personsx": ["", "person/"], "familyxx": ["", "familyfile/"]}  # 2004 uses subfolders

AGE_TOPCODE = 85                   # 1997-2018: 85 = 85 or older
OLD_AGE_TOPCODE = {1996: 90}       # 1986-1995: 99 = 99 or older; 1996: 90 = 90 or older
INCOME_VARS = ["RAT_CAT", "RAT_CAT2", "RAT_CAT4"]  # same 01-14 bands, name changes over the years
# Bands 01-14 of the income-to-poverty ratio -> band midpoint; 14 = "5.00 and over" -> 5 (the
# NHANES cap). 15-17 ("no further detail"), 96 and 99 are treated as missing.
INCOME_MID = {1: 0.25, 2: 0.62, 3: 0.87, 4: 1.12, 5: 1.37, 6: 1.62, 7: 1.87, 8: 2.25,
              9: 2.75, 10: 3.25, 11: 3.75, 12: 4.25, 13: 4.75, 14: 5.0}
# 1986-1996 person files: the same columns every year (1-based first, last); the SAS variable
# names and labels change from year to year, the positions do not, except as noted
OLD_COLUMNS = {"sex": (25, 25), "age": (27, 28), "income": (58, 59), "poverty": (61, 61),
               "famsize": (65, 66), "quarter": (5, 5)}   # quarter: the processing quarter
OLD_COLUMNS_BY_YEAR = {1989: {"famsize": (67, 67)},         # only the recode (9 = 9 or more)
                       1995: {"quarter": (178, 178)},       # sampling quarter
                       1996: {"quarter": (178, 178)}}
# 1986-1996: the ratio is computed, then put in the bands above (lower edges of bands 02-14)
RATIO_EDGES = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
# Family income bands 00-26 (identical 1986-1996) -> dollars: the band midpoint; 26 = "$50,000 and
# over" -> $75,000 (open band; most such families are at the 5.0 cap anyway). 27 = unknown.
OLD_INCOME_DOLLARS = ({0: 500} | {k: k * 1000 + 500 for k in range(1, 20)}
                      | {20 + i: 22_500 + 5_000 * i for i in range(6)} | {26: 75_000})
# Weighted average poverty thresholds (dollars) by family size 1-9+, U.S. Census Bureau,
# "Poverty Thresholds for <year>" (www.census.gov, historical poverty thresholds; files thresh85-95)
POVERTY_THRESHOLDS = {
    1985: [5469, 6998, 8573, 10989, 13007, 14696, 16656, 18512, 22083],
    1986: [5572, 7138, 8737, 11203, 13259, 14986, 17049, 18791, 22497],
    1987: [5779, 7398, 9057, 11611, 13733, 15507, 17631, 19472, 23106],
    1988: [6022, 7704, 9435, 12092, 14304, 16146, 18232, 20253, 24129],
    1989: [6313, 8078, 9886, 12674, 14990, 16921, 19160, 21323, 25496],
    1990: [6652, 8509, 10419, 13359, 15792, 17839, 20241, 22582, 26848],
    1991: [6932, 8865, 10860, 13924, 16456, 18587, 21058, 23605, 27942],
    1992: [7146, 9140, 11187, 14335, 16950, 19135, 21589, 24056, 28749],
    1993: [7363, 9414, 11522, 14763, 17449, 19718, 22383, 24838, 29529],
    1994: [7547, 9661, 11821, 15141, 17900, 20235, 22923, 25427, 30300],
    1995: [7763, 9933, 12158, 15569, 18408, 20804, 23552, 26237, 31280],
}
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

    if year in OLD_YEARS:  # file names in capitals (PERSONSX.zip, PERSONSX.SAS)
        sas = _get(SAS_URL.format(year=year, sub="", name=name.upper()).replace(".sas", ".SAS"), _raw(year, f"{name}.sas"))
        new = not _raw(year, f"{name}.zip").exists()
        data = _get(DATA_URL.format(year=year, sub="", name=name.upper()), _raw(year, f"{name}.zip"))
        if new:
            config.check_disk_budget()
        return data, sas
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


def check_old_income_labels(sas: Path) -> None:
    """Make sure the family income bands are the ones OLD_INCOME_DOLLARS assumes."""
    text = sas.read_text(encoding="latin-1")
    assert re.search(r'00\s*=\s*"Less than\s*\$1,000"', text), sas
    assert re.search(r'19\s*=\s*"\s*19,000\s*-\s*19,999"', text), sas
    assert re.search(r'25\s*=\s*"\s*45,000\s*-\s*49,999"', text), sas
    assert re.search(r'26\s*=\s*"\$50,000 and over"', text), sas


def _link(person: pd.DataFrame, year: int, quarter: pd.Series) -> pd.DataFrame:
    """Join one year's people (PUBLICID, age, male, income, age_topcoded) to the linked
    mortality file; keep those eligible for linkage (adults); follow-up in years."""
    mort = pd.read_fwf(_get(MORT_URL.format(year=year), _raw(year, "mortality.dat")),
                       colspecs=[(a - 1, b) for a, b in MORT_COLSPECS.values()],
                       names=list(MORT_COLSPECS), dtype=str, na_values=["."])
    person = person.assign(quarter=quarter.to_numpy())
    df = person.merge(mort, on="PUBLICID", how="inner", validate="one_to_one")
    df = df[df["ELIGSTAT"] == "1"]

    # Time in years, at the middle of the quarter: interview -> death, or -> end of follow-up
    interview = year + (df["quarter"] - 0.5) / 4
    died = df["MORTSTAT"] == "1"
    death = pd.to_numeric(df["DODYEAR"], errors="coerce") + (pd.to_numeric(df["DODQTR"], errors="coerce") - 0.5) / 4
    end = np.where(died, death, FOLLOWUP_END)
    return pd.DataFrame({
        "year": year,
        "interview": interview.to_numpy(),
        "age": df["age"].astype("int16").to_numpy(),
        "age_topcoded": df["age_topcoded"].to_numpy(dtype=bool),
        "male": df["male"].astype("int8").to_numpy(),
        "income_poverty_ratio": df["income"].to_numpy(dtype=float),
        "died": died.to_numpy(),
        "followup_years": np.maximum(end - interview.to_numpy(), 0.0),
        "cause": pd.to_numeric(df["UCOD_LEADING"], errors="coerce").to_numpy(),
    })


def load_old_year(year: int) -> pd.DataFrame:
    """1986-1996: adults of one survey year, with follow-up. The person ID of the mortality file
    is the record's year + household + person number (columns 3-16)."""
    data, sas = download(year, "personsx")
    check_old_income_labels(sas)
    fields = {**OLD_COLUMNS, **OLD_COLUMNS_BY_YEAR.get(year, {})}
    with zipfile.ZipFile(data) as z:
        raw = z.read(z.namelist()[0])
    d = pd.read_fwf(io.BytesIO(raw), colspecs=[(2, 16)] + [(a - 1, b) for a, b in fields.values()],
                    names=["PUBLICID", *fields], dtype=str)
    num = {c: pd.to_numeric(d[c], errors="coerce") for c in fields}

    # The positions hold what we expect (their SAS labels are not reliable enough to look them up)
    assert set(num["sex"].unique()) <= {1, 2}, (year, "sex")
    assert set(num["quarter"].unique()) <= {1, 2, 3, 4}, (year, "quarter")
    assert num["income"].between(0, 27).all() and num["famsize"].between(1, 99).all(), (year, "income/size")
    topcode = OLD_AGE_TOPCODE.get(year, 99)
    assert num["age"].between(0, topcode).all(), (year, num["age"].max())
    dollars = num["income"].map(OLD_INCOME_DOLLARS)  # 27 (unknown) -> NaN
    size = num["famsize"].clip(1, 9).fillna(1).astype(int)
    ratio = dollars / np.asarray(POVERTY_THRESHOLDS[year - 1], dtype=float)[size - 1]
    band = np.digitize(ratio, RATIO_EDGES) + 1  # 1..14, as RAT_CAT
    income = pd.Series(np.where(ratio.notna(), band, np.nan)).map(INCOME_MID)

    # Check: below the threshold <=> the file's own flag says "below poverty" (2), where known
    known = ratio.notna() & num["poverty"].isin([1, 2])
    agree = ((ratio < 1) == (num["poverty"] == 2))[known].mean()
    assert agree > 0.97, f"{year}: computed poverty ratio agrees with the NHIS flag for only {agree:.1%}"

    person = pd.DataFrame({"PUBLICID": d["PUBLICID"], "age": num["age"], "age_topcoded": num["age"] >= topcode,
                           "male": (num["sex"] == 1).astype(int), "income": income})
    out = _link(person, year, num["quarter"])
    print(f"[nhis] {year}: income ratio agrees with the NHIS poverty flag for {agree:.1%} of people", flush=True)
    return out


def load_year(year: int) -> pd.DataFrame:
    """Adults (eligible for mortality linkage) of one survey year, with follow-up."""
    if year in OLD_YEARS:
        return load_old_year(year)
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
    age = pd.to_numeric(person["AGE_P"])
    out = pd.DataFrame({
        "PUBLICID": str(year) + person["HHX"].str.zfill(6) + person["FMX"].str.zfill(2) + person[pid].str.zfill(2),
        "age": age, "age_topcoded": age >= AGE_TOPCODE, "male": (person["SEX"] == "1").astype(int),
        "income": pd.to_numeric(pd.Series(income, index=person.index), errors="coerce").map(INCOME_MID),
    })
    # 2004 has no interview quarter in the public file: middle of the year
    quarter = pd.to_numeric(person["INTV_QRT"]) if "INTV_QRT" in person else pd.Series(2.5, index=person.index)
    return _link(out, year, quarter)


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
        "age_topcoded": d["age_topcoded"].astype(bool),  # top-code differs by year (85, 90 or 99)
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
    Left out, as for NHANES: top-coded ages (e.g. 85 = 85 or older) and unknown income."""
    parts, people, n_people, n_deaths = [], [], 0, 0
    for year in YEARS:
        d = load_year(year)
        people.append(people_table(d))
        d = d[~d["age_topcoded"] & d["income_poverty_ratio"].notna()]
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
