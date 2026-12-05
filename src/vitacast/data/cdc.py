"""Counted deaths of children in the US (NCHS, via CDC WONDER), as training cells for ages 0-17.

Files in data/raw/cdc_wonder (exported by hand from wonder.cdc.gov, tab-separated text):
  infant_<years>.txt        Linked Birth / Infant Death Records, grouped by Year of Death; Sex:
                            infant deaths and live births, 1995-2024
  deaths_1_17_<years>.txt   Underlying Cause of Death, grouped by Year; Sex; Single-Year Ages
                            (1-17): deaths and population (July 1 estimate = person-years), 1999-2020

The UN's US life tables are built on the same death registrations, so for children the UN
check is only independent in the years NOT trained on (see train_neural.CHILD_YEARS).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from vitacast import config, model

RAW = config.RAW_DIR / "cdc_wonder"
INFANTS = "CDC infants (age 0)"
CHILDREN = "CDC children (ages 1-17)"


def _read(path: Path) -> pd.DataFrame:
    """WONDER export: a header line, data lines (starting with a tab), then notes after "---"."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].replace('"', "").split("\t")
    rows = [ln.replace('"', "").split("\t") for ln in lines[1:] if ln.startswith("\t")]
    return pd.DataFrame(rows, columns=header)


def infants() -> pd.DataFrame:
    """year, male, deaths, births: infant deaths (under 1 year) by year of death and sex."""
    d = pd.concat([_read(p) for p in sorted(RAW.glob("infant_*.txt"))], ignore_index=True)
    out = pd.DataFrame({"year": d["Year of Death Code"].astype(int), "male": (d["Sex Code"] == "M").astype(int),
                        "deaths": d["Deaths"].astype(float), "births": d["Births"].astype(float)})
    return out.drop_duplicates(["year", "male"]).sort_values(["year", "male"]).reset_index(drop=True)


def children() -> pd.DataFrame:
    """year, male, age, deaths, population: deaths at ages 1-17 by year, sex and single age."""
    d = pd.concat([_read(p) for p in sorted(RAW.glob("deaths_1_17_*.txt"))], ignore_index=True)
    out = pd.DataFrame({"year": d["Year Code"].astype(int), "male": (d["Sex Code"] == "M").astype(int),
                        "age": d["Single-Year Ages Code"].astype(int), "deaths": d["Deaths"].astype(float),
                        "population": d["Population"].astype(float)})
    return out.drop_duplicates(["year", "male", "age"]).sort_values(["year", "male", "age"]).reset_index(drop=True)


def cells(years: tuple[int, int], income_levels: list[float]) -> pd.DataFrame:
    """Training cells for ages 0-17 in calendar years `years` (inclusive).

    One cell per year x sex x age: qx = risk of dying during that year of age, exposure = the
    number at risk (infants: live births; ages 1-17: mid-year population = person-years, with
    qx = 1 - exp(-deaths / population)). Born in year - age - 0.5 on average. The counts have no
    income, so each cell has one row per income level (the training people's income deciles)
    and its predicted risk is the mean over them (neural.NeuralSurvival.fit, cell_id)."""
    inf, ch = infants(), children()
    inf = inf[inf["year"].between(*years)]
    ch = ch[ch["year"].between(*years)]
    base = pd.concat([
        pd.DataFrame({"year": inf["year"], "male": inf["male"], "age": 0, "qx": inf["deaths"] / inf["births"],
                      "exposure": inf["births"], "source": INFANTS}),
        pd.DataFrame({"year": ch["year"], "male": ch["male"], "age": ch["age"],
                      "qx": 1 - np.exp(-ch["deaths"] / ch["population"]), "exposure": ch["population"],
                      "source": CHILDREN}),
    ], ignore_index=True)
    base["cell_id"] = np.arange(len(base))
    base["birth_decade"] = (base["year"] - base["age"] - 0.5) / 10
    base["age_idx"] = base["age"] - model.AGE_MIN
    out = base.loc[base.index.repeat(len(income_levels))].reset_index(drop=True)
    out["income_poverty_ratio"] = np.tile(np.asarray(income_levels, dtype=float), len(base))
    return out
