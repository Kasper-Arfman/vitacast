"""UN World Population Prospects 2024: single-age life tables, 1950-2023, by location and sex.

Locations include countries and aggregates (World, continents, income groups, ...).
Per (location, year, sex, age) a life table gives:
  mx: death rate (deaths per person-year), qx: P(die before next birthday), ex: life expectancy.

Source: https://population.un.org/wpp/  (Medium variant; 1950-2023 are estimates, not projections)
"""

from pathlib import Path

import pandas as pd
import requests

from vitacast import config

BASE_URL = "https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20(Standard)/CSV_FILES/"
FILES = {sex: f"WPP2024_Life_Table_Complete_Medium_{sex}_1950-2023.csv.gz" for sex in ("Female", "Male")}
PROCESSED = config.PROCESSED_DIR / "wpp_life_tables.parquet"

COLUMNS = {  # source column -> our name
    "LocID": "loc_id", "ISO3_code": "iso3", "LocTypeName": "loc_type", "Location": "location",
    "Time": "year", "Sex": "sex", "AgeGrpStart": "age", "mx": "mx", "qx": "qx", "ex": "ex",
}


def download(sex: str, force: bool = False) -> Path:
    path = config.RAW_DIR / "wpp" / FILES[sex]
    if path.exists() and not force:
        print(f"[wpp] cached: {path.name}")
        return path
    url = BASE_URL + FILES[sex]
    print(f"[wpp] downloading {url} (~200 MB)")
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
        df = pd.read_csv(download(sex), usecols=list(COLUMNS), encoding="utf-8-sig",
                         dtype={"ISO3_code": "string", "LocTypeName": "string"})
        parts.append(df.rename(columns=COLUMNS))
    df = pd.concat(parts, ignore_index=True)
    df["loc_type"] = df["loc_type"].fillna("Other aggregate")  # e.g. ADB/World Bank regions
    df = df.astype({"year": "int16", "age": "int16", "loc_id": "int32",
                    "sex": "category", "loc_type": "category", "location": "category"})
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED, index=False, compression="zstd")
    print(f"[wpp] saved {PROCESSED.name}: {len(df):,} rows, {PROCESSED.stat().st_size / 1e6:.0f} MB")
    return df


def load() -> pd.DataFrame:
    if not PROCESSED.exists():
        return build()
    return pd.read_parquet(PROCESSED)
