"""Official life tables (UN WPP) as training data for the network.

A life-table cell (location, year, sex, age) says: of the people aged `age` in `year`, a fraction
qx died before their next birthday. For the network that is the same kind of information as an
NHANES person-year, only for very many people at once. Each cell is a training example with
target qx and the binary cross-entropy
    -[qx log h + (1 - qx) log(1 - h)],   h = network's hazard at that age for that birth year,
weighted so that all cells together count as much as `weight_ratio` x all NHANES person-years.

Life tables have no income: those inputs get income_known = 0.
"""

import pandas as pd

from vitacast import model
from vitacast.data import wpp

TRAIN_YEARS = (1950, 2015)  # later years are held out as a forecast test (validate_external.py)
AGES = (0, 99)               # age 100 is the open interval "100+" (qx = 1): not a single year


def cells(iso3: str, income_fill: float, years=TRAIN_YEARS, ages=AGES) -> pd.DataFrame:
    """Life-table cells for one country as network inputs + target."""
    un = wpp.load()
    sub = un[(un["iso3"] == iso3) & un["year"].between(*years) & un["age"].between(*ages)]
    return pd.DataFrame({
        "birth_decade": (sub["year"] - sub["age"]) / 10,  # mid-year age a in year y: born ~ y - a
        "male": (sub["sex"] == "Male").astype(int),
        "income_poverty_ratio": income_fill,               # placeholder; income_known = 0
        "income_known": 0,
        "age_idx": (sub["age"] - model.AGE_MIN).astype(int),
        "qx": sub["qx"].astype(float),
        "year": sub["year"].astype(int),
    }).reset_index(drop=True)
