"""Births per year: the size of each birth cohort. Not used in training.

Sources (downloaded to data/raw, see download()):
  CDC/NCHS  US births 1909-2018, crude birth rate, general fertility rate
            https://data.cdc.gov/api/views/e6fc-ccez/rows.csv
  UN WPP    World Population Prospects 2024, demographic indicators (medium variant):
            births (thousands), crude birth rate, total fertility rate, every location, 1950-2100

Use: the number of people born in a year is the starting size of that cohort. With the
model's survival curves it gives how many of each cohort are alive at a given age, which is
what is needed to turn per-person predictions into population numbers (e.g. weighting the
equal sample back to the real US population, or deaths per calendar year).
"""

import urllib.request

import pandas as pd

from vitacast import config

RAW = config.RAW_DIR
CDC_PATH = RAW / "births" / "cdc_births_1909_2018.csv"
CDC_URL = "https://data.cdc.gov/api/views/e6fc-ccez/rows.csv"
WPP_PATH = RAW / "wpp" / "WPP2024_Demographic_Indicators_Medium.csv.gz"
WPP_URL = ("https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20(Standard)/CSV_FILES/"
           "WPP2024_Demographic_Indicators_Medium.csv.gz")


def download() -> None:
    for path, url in [(CDC_PATH, CDC_URL), (WPP_PATH, WPP_URL)]:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"[births] downloading {url}")
            urllib.request.urlretrieve(url, path)


def un_births(last_year: int = 2023) -> pd.DataFrame:
    """UN WPP per location and year: iso3, location, year, births (people), cbr, tfr."""
    download()
    d = pd.read_csv(WPP_PATH, usecols=["ISO3_code", "Location", "Time", "Births", "CBR", "TFR"],
                    low_memory=False)
    d = d[d["ISO3_code"].notna() & (d["Time"] <= last_year)]
    return pd.DataFrame({"iso3": d["ISO3_code"], "location": d["Location"], "year": d["Time"].astype(int),
                         "births": (d["Births"] * 1000).round().astype("int64"),
                         "cbr": d["CBR"], "tfr": d["TFR"]}).reset_index(drop=True)


def us_births(last_year: int = 2023) -> pd.DataFrame:
    """US births per year, 1909-last_year: CDC counts up to 2018, UN estimates after.
    Columns year, births, cbr (per 1,000 people), tfr (UN, from 1950), source."""
    download()
    cdc = pd.read_csv(CDC_PATH).rename(columns={"Year": "year", "Birth Number": "births",
                                                "Crude Birth Rate": "cbr"})[["year", "births", "cbr"]]
    cdc["source"] = "CDC"
    un = un_births(last_year).query("iso3 == 'USA'")[["year", "births", "cbr", "tfr"]]
    later = un[un["year"] > cdc["year"].max()].assign(source="UN WPP 2024")
    out = pd.concat([cdc, later], ignore_index=True).merge(un[["year", "tfr"]], on="year", how="left",
                                                           suffixes=("_drop", ""))
    return out[["year", "births", "cbr", "tfr", "source"]].sort_values("year").reset_index(drop=True)
