"""Fit tab: a table to query in the browser, comparing every model with historical deaths.

One row per (source, split, sex, age, calendar year, income band) with the observed deaths, the
person-years and, per model, the expected deaths (sum over the person-years of the model's risk
for exactly those people in exactly those years). Any grouping then gives observed rate =
deaths / person-years next to each model's rate = expected / person-years, for the same people:
explaining history, not forecasting a life (Forecast tab).

Sources:
  - survey participants (NHANES, NHIS, NHEFS): split "test" (never trained on) or "train"
  - CDC counts of child deaths (ages 0-17, 1995-2019): split "train" (all used in training)
  - UN life tables, US 1950-2023 (ages 0-99): split "not trained on"
Counts without income (CDC, UN) get the model's risk averaged over the training income deciles,
as everywhere else; their income band is "unknown".

The models' lines come from a separate grid, independent of the data selected: every age x
calendar year x sex of the US population, with each model's risk there (averaged over income).

Writes web/public/vitacast/files/fit.parquet (the data table; expected deaths, for the chi^2
scores), grid.parquet (US person-years and model risks per age, year and sex; the models'
lines and the population weights) and web/src/data/fit.json (models).

Run:  .venv\\Scripts\\python scripts\\export_fit.py
"""

import re

import numpy as np
import pandas as pd

from vitacast import config, lifetables, model
from vitacast.export import write_json

import train_neural as tn

OUT = config.WEB_DIR / "public" / "vitacast" / "files" / "fit.parquet"
OUT_GRID = OUT.with_name("grid.parquet")  # US population x model risks (population_grid)
OLD_SURVIVAL = 0.6  # population beyond the UN tables' last age: shrinks by this per year of age
UN_YEARS = (1950, 2023)
INCOME_BANDS = ([0, 1, 2, 3, 4, np.inf], ["0-1", "1-2", "2-3", "3-4", "4-5"])  # x poverty line
KEYS = ["source", "split", "sex", "age", "year", "income"]


def column(key: str) -> str:
    """SQL-safe column name of a model's expected deaths."""
    return "exp_" + re.sub(r"\W", "_", key)


def people_rows(people: pd.DataFrame, split: str, models: dict) -> pd.DataFrame:
    """Person-years and deaths per year of age, with every model's expected deaths."""
    K = model.N_BINS
    entry, exit_ = people[model.ENTRY].to_numpy(), people[model.EXIT].to_numpy()
    E = np.clip(np.minimum(exit_[:, None], model.AGES[None, :] + 1)
                - np.maximum(entry[:, None], model.AGES[None, :]), 0, None)  # (n, K) person-years
    D = np.zeros_like(E)
    died = people[model.EVENT].to_numpy() == 1
    D[np.flatnonzero(died), np.clip(np.floor(exit_[died]).astype(int) - model.AGE_MIN, 0, K - 1)] = 1
    i, k = np.nonzero(E)
    born = people["birth_decade"].to_numpy() * 10
    inc = people["income_poverty_ratio"].to_numpy()
    out = pd.DataFrame({
        "source": people["source"].to_numpy()[i], "split": split,
        "sex": np.where(people["male"].to_numpy()[i] == 1, "Male", "Female"),
        "age": model.AGES[k], "year": np.floor(born[i] + model.AGES[k]).astype(int),
        "income": pd.Series(pd.cut(inc[i], bins=INCOME_BANDS[0], labels=INCOME_BANDS[1], right=False))
                    .astype(str).replace("nan", "unknown").to_numpy(),
        "deaths": D[i, k], "exposure": E[i, k],
    })
    for key, mdl in models.items():
        out[column(key)] = (E * mdl.hazards(people))[i, k]
    return out


def count_rows(cells: pd.DataFrame, split: str, models: dict, deciles: list[float]) -> pd.DataFrame:
    """Counted deaths (deaths = qx x exposure); risk averaged over the income deciles."""
    if "income_poverty_ratio" not in cells:  # UN: one row per income decile
        cells = cells.merge(pd.DataFrame({"income_poverty_ratio": deciles}), how="cross")
    cells = cells.assign(cell=cells.groupby(["source", "year", "male", "age_idx"], sort=False).ngroup()
                         if "cell_id" not in cells else cells["cell_id"])
    first = cells.drop_duplicates("cell").set_index("cell").sort_index()
    out = pd.DataFrame({
        "source": first["source"].to_numpy(), "split": split,
        "sex": np.where(first["male"].to_numpy() == 1, "Male", "Female"),
        "age": first["age_idx"].to_numpy() + model.AGE_MIN, "year": first["year"].to_numpy().astype(int),
        "income": "unknown",
        "deaths": (first["qx"] * first["exposure"]).to_numpy(), "exposure": first["exposure"].to_numpy(),
    })
    for key, mdl in models.items():
        h = mdl.hazards(cells)[np.arange(len(cells)), cells["age_idx"].to_numpy()]
        out[column(key)] = pd.Series(h).groupby(cells["cell"].to_numpy()).mean().sort_index().to_numpy() \
            * out["exposure"].to_numpy()
    return out


def main() -> None:
    train, test, models, nn = tn.fit_models()
    ids = {label: key for key, label in tn.LABELS.items()}
    ids.update({"Life table (age only)": "life_table", "Cox": "cox"})
    by_id = {ids[label]: mdl for label, mdl in models.items()}
    deciles = train["income_poverty_ratio"].quantile(np.arange(0.05, 1, 0.1)).tolist()

    un = lifetables.cells(tn.UN_COUNTRY, UN_YEARS).assign(source="UN (not trained on)")
    parts = [people_rows(test, "test", by_id), people_rows(train, "train", by_id),
             count_rows(nn.cells, "train", by_id, deciles), count_rows(un, "not trained on", by_id, deciles)]
    df = pd.concat(parts, ignore_index=True).groupby(KEYS, as_index=False, sort=False).sum()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False, compression="zstd")
    grid = population_grid(un, by_id, deciles)
    grid.to_parquet(OUT_GRID, index=False, compression="zstd")
    print(f"[export] wrote {OUT.relative_to(config.PROJECT_ROOT)}: {len(df):,} rows "
          f"({OUT.stat().st_size / 1e6:.1f} MB); {OUT_GRID.name}: {len(grid):,} rows")
    print(df.groupby(["source", "split"])[["deaths", "exposure"]].sum().round(0).to_string())

    write_json("fit", {
        "data_years": list(tn.DATA_YEARS),
        "sources": df.groupby("source", sort=False)["split"].unique().apply(list).to_dict(),
        "models": [{"id": ids[label], "label": label, "column": column(ids[label]),
                    "grid_column": grid_column(ids[label])} for label in models],
    })


def grid_column(key: str) -> str:
    """SQL-safe column name of a model's risk on the population grid."""
    return "h_" + re.sub(r"\W", "_", key)


def population_grid(un: pd.DataFrame, models: dict, deciles: list[float]) -> pd.DataFrame:
    """Every age x calendar year x sex of the US population, with its person-years (UN head
    counts) and every model's risk there, averaged over the income deciles. The Fit tab draws
    the models from this grid (independent of the data selected) and weights the data to its
    population. The UN tables stop at age 99: older ages get the age-99 population, shrinking by
    OLD_SURVIVAL per year (only their share among ages 100+ matters, a small group)."""
    pop = un.assign(age=un["age_idx"] + model.AGE_MIN, sex=np.where(un["male"] == 1, "Male", "Female"))
    pop = pop[["age", "year", "male", "sex", "exposure"]].rename(columns={"exposure": "population"})
    top = pop[pop["age"] == pop["age"].max()]
    old = [top.assign(age=a, population=top["population"] * OLD_SURVIVAL ** (a - top["age"]))
           for a in range(int(top["age"].max()) + 1, model.AGE_MAX)]
    grid = pd.concat([pop, *old], ignore_index=True)
    # One prediction per (birth year, sex, income decile) covers all ages of that cohort
    grid["born"] = grid["year"].astype(int) - grid["age"]
    cohorts = grid[["born", "male"]].drop_duplicates().merge(
        pd.DataFrame({"income_poverty_ratio": deciles}), how="cross")
    cohorts["birth_decade"] = cohorts["born"] / 10
    key = pd.MultiIndex.from_frame(grid[["born", "male"]])
    for name, mdl in models.items():
        H = mdl.hazards(cohorts)  # (cohorts x deciles, ages)
        mean = pd.DataFrame(H).groupby([cohorts["born"], cohorts["male"]]).mean()  # over the deciles
        rows = mean.reindex(key).to_numpy()
        grid[grid_column(name)] = rows[np.arange(len(grid)), grid["age"].to_numpy() - model.AGE_MIN]
    return grid.drop(columns=["born", "male"])


if __name__ == "__main__":
    main()
