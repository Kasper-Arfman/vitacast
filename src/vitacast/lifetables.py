"""Official life tables (UN WPP) as cells, in the same form as the NHIS training cells.

NOT used for training: the networks learn from NHANES and NHIS only, and the UN tables are kept
strictly for validation (validate_external.py, the age curve on the Pre-training tab): can the
survey data reproduce the official US averages?

A life-table cell (location, year, sex, age) says: of the people aged `age` in `year`, a fraction
qx died before their next birthday. For the network that is the same kind of information as an
NHANES person-year, only for very many people at once. Each cell is a training example with
target qx and the binary cross-entropy
    -[qx log h + (1 - qx) log(1 - h)],   h = network's hazard at that age for that birth year,
weighted by the cell's person-years (the UN's population exposure): a cell counts as much as
that many NHANES person-years would. The US tables rest on ~300 million people, NHANES on
thousands, so the life tables dominate what they cover (age, sex, calendar year) and NHANES
remains the only source for income.

Life tables have no income: those inputs get income_known = 0.
"""

import pandas as pd

from vitacast import model
from vitacast.data import wpp

AGES = (0, 99)               # age 100 is the open interval "100+" (qx = 1): not a single year


def cells(iso3: str, years: tuple[int, int], ages=AGES) -> pd.DataFrame:
    """Life-table cells for one country (no income: the UN tables describe everyone)."""
    un = wpp.load()
    sub = un[(un["iso3"] == iso3) & un["year"].between(*years) & un["age"].between(*ages)]
    return pd.DataFrame({
        "birth_decade": (sub["year"] - sub["age"]) / 10,  # mid-year age a in year y: born ~ y - a
        "male": (sub["sex"] == "Male").astype(int),
        "age_idx": (sub["age"] - model.AGE_MIN).astype(int),
        "qx": sub["qx"].astype(float),
        "exposure": sub["exposure"].astype(float),        # person-years behind this cell
        "year": sub["year"].astype(int),
        "source": "UN life tables",
    }).reset_index(drop=True)
