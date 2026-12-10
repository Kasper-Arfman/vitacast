"""UN World Population Prospects 2024: single-age life tables, 1950-2023, by location and sex.

Locations include countries and aggregates (World, continents, income groups, ...).
Per (location, year, sex, age) a life table gives:
  mx: death rate (deaths per person-year), qx: P(die before next birthday), ex: life expectancy.
From a second file, exposure: the person-years lived in that cell (the population the rates are
based on), used to weight life-table cells by the number of people behind them.

Source: https://population.un.org/wpp/  (Medium variant; 1950-2023 are estimates, not projections)
"""

from pathlib import Path

import pandas as pd
import requests

from vitacast import config

BASE_URL = "https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20(Standard)/CSV_FILES/"
FILES = {sex: f"WPP2024_Life_Table_Complete_Medium_{sex}_1950-2023.csv.gz" for sex in ("Female", "Male")}
EXPOSURE_FILE = "WPP2024_PopulationExposureBySingleAgeSex_Medium_1950-2023.csv.gz"  # ~60 MB
PROCESSED = config.PROCESSED_DIR / "wpp_life_tables.parquet"

COLUMNS = {  # source column -> our name
    "LocID": "loc_id", "ISO3_code": "iso3", "LocTypeName": "loc_type", "Location": "location",
    "Time": "year", "Sex": "sex", "AgeGrpStart": "age", "mx": "mx", "qx": "qx", "ex": "ex",
}


def download(name: str, force: bool = False) -> Path:
    path = config.RAW_DIR / "wpp" / name
    if path.exists() and not force:
        print(f"[wpp] cached: {path.name}")
        return path
    url = BASE_URL + name
    print(f"[wpp] downloading {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=600, headers={"User-Agent": "vitacast-research"}) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    config.check_disk_budget()
    return path


def build() -> pd.DataFrame:
    """Read both sexes, keep the columns we use, save as Parquet (much smaller and faster)."""
    parts = []
    for sex in FILES:
        df = pd.read_csv(download(FILES[sex]), usecols=list(COLUMNS), encoding="utf-8-sig",
                         dtype={"ISO3_code": "string", "LocTypeName": "string"})
        parts.append(df.rename(columns=COLUMNS))
    df = pd.concat(parts, ignore_index=True)
    # Person-years per (location, year, age, sex); the file is in thousands. Ages 100+ are one group.
    exp = pd.read_csv(download(EXPOSURE_FILE), usecols=["LocID", "Time", "AgeGrpStart", "PopMale", "PopFemale"],
                      encoding="utf-8-sig")
    exp = (exp.melt(id_vars=["LocID", "Time", "AgeGrpStart"], var_name="sex", value_name="exposure")
              .assign(sex=lambda e: e["sex"].map({"PopMale": "Male", "PopFemale": "Female"}),
                      exposure=lambda e: e["exposure"] * 1000)
              .rename(columns={"LocID": "loc_id", "Time": "year", "AgeGrpStart": "age"}))
    df = df.merge(exp, on=["loc_id", "year", "age", "sex"], how="left")
    df["loc_type"] = df["loc_type"].fillna("Other aggregate")  # e.g. ADB/World Bank regions
    df = df.astype({"year": "int16", "age": "int16", "loc_id": "int32",
                    "sex": "category", "loc_type": "category", "location": "category"})
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED, index=False, compression="zstd")
    print(f"[wpp] saved {PROCESSED.name}: {len(df):,} rows, {PROCESSED.stat().st_size / 1e6:.0f} MB")
    return df


def load(years: list[int] | None = None, columns: list[str] | None = None,
         countries_only: bool = False, iso3: str | None = None) -> pd.DataFrame:
    """The life tables; optionally only some years / columns / countries (read straight from
    the Parquet file, so the rest never takes memory)."""
    if not PROCESSED.exists():
        build()
    filters = []
    if years is not None:
        filters.append(("year", "in", [int(y) for y in years]))
    if countries_only:
        filters.append(("loc_type", "==", "Country/Area"))
    if iso3 is not None:
        filters.append(("iso3", "==", iso3))
    return pd.read_parquet(PROCESSED, columns=columns, filters=filters or None)
