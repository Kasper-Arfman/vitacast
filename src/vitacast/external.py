"""External validation: compare NHANES-trained models with official (UN WPP) life tables.

Official life tables are PERIOD tables: the risk at every age measured in one calendar year.
To compare fairly we build a period table from our model: for calendar year Y, the hazard at
age a is the model's hazard for someone born in Y - a. Unknown inputs (income) are averaged over
the training population of that sex, as on the Predict page.

Only models trained WITHOUT UN data may be validated this way.
"""

import numpy as np
import pandas as pd

from vitacast import model


def period_hazards(nn_model, population: pd.DataFrame, year: int) -> np.ndarray:
    """Model's yearly death probability at each age in calendar year `year`, averaged over
    `population` (rows with the model's features). Shape (N_BINS,).

    Averaging is done on survival to the next birthday (1 - h), which is what a group's
    death rate is: the share of the group that dies during that year of age."""
    out = np.empty(model.N_BINS)
    pop = population.copy()
    for k, age in enumerate(model.AGES):
        pop["birth_decade"] = (year - age) / 10
        out[k] = nn_model.hazards(pop)[:, k].mean()
    return out


def remaining_life_expectancy(qx: np.ndarray, from_age: int) -> float:
    """Remaining years of life at `from_age` from yearly death probabilities, assuming deaths
    happen mid-year (as life tables do, apart from infancy)."""
    s = np.concatenate([[1.0], np.cumprod(1 - qx[from_age - model.AGE_MIN:])])
    return float(((s[1:] + s[:-1]) / 2).sum())


def closest_locations(model_qx: np.ndarray, un: pd.DataFrame, ages: range, top: int = 10) -> pd.DataFrame:
    """Rank UN locations by how close their death-probability curve is to the model's:
    mean absolute difference of log(qx) over `ages` (log: compares relative risk at every age)."""
    sub = un[un["age"].isin(ages)].pivot_table(index="location", columns="age", values="qx", observed=True)
    target = np.log(model_qx[np.array(list(ages)) - model.AGE_MIN])
    dist = np.abs(np.log(sub.to_numpy().clip(1e-6)) - target[None, :]).mean(axis=1)
    return (pd.DataFrame({"location": sub.index.astype(str), "distance": dist})
            .sort_values("distance").reset_index(drop=True).head(top))
