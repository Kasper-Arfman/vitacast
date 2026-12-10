"""Step 4a: UNWPP life tables -> compact table for the website's Explore tab.

One row per (location, year, sex): life expectancy at a few ages and the infant death probability.
The full single-age tables (8 million rows) stay local in data/processed/wpp_life_tables.parquet.
Also writes the US single-age values for the Trends tab: expected age at death and population.

Run:  .venv\Scripts\python scripts\export_life_tables.py
"""

import pandas as pd

from vitacast import config
from vitacast.data import wpp
from vitacast.export import write_json

OUT = config.WEB_DIR / "public" / "vitacast" / "files" / "life_expectancy.parquet"
AGES = [0, 20, 40, 65, 80]


def main() -> None:
    df = wpp.load()
    export_us(df)
    df["iso3"] = df["iso3"].fillna("")  # aggregates (World, regions) have no ISO3 code
    keys = ["location", "loc_type", "iso3", "year", "sex"]
    sub = df[df["age"].isin(AGES)]
    wide = sub.pivot_table(index=keys, columns="age", values="ex", observed=True).reset_index()
    wide.columns = keys + [f"life_expectancy_at_{a}" for a in AGES]
    infant = df[df["age"] == 0].set_index(keys)["qx"].rename("infant_mortality")
    out = wide.merge(infant.reset_index(), on=keys)
    out = out.astype({"location": str, "loc_type": str, "sex": str, "iso3": "string"}).round(3)

    us = out[(out["iso3"] == "USA") & (out["year"] == 2019)]
    print(us[["sex"] + [c for c in out.columns if c.startswith("life_")]].to_string(index=False))
    print(f"locations: {out['location'].nunique()}  rows: {len(out):,}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False, compression="zstd")
    print(f"[export] wrote {OUT.relative_to(config.PROJECT_ROOT)} ({OUT.stat().st_size / 1e3:.0f} kB)")


def export_us(df: pd.DataFrame) -> None:
    """USA per (sex, year, age 0-100): expected age at death (age + ex) and person-years lived
    (the population; age 100 = 100+). [year][age] arrays."""
    us = df[df["iso3"] == "USA"]
    years = sorted(us["year"].unique().tolist())
    out = {"source": "UN World Population Prospects 2024", "years": years, "ages": list(range(0, 101)),
           "population": {}, "qx": {}}
    for sex in ("Female", "Male"):
        s = us[us["sex"] == sex]
        ex = s.pivot_table(index="year", columns="age", values="ex", observed=True)
        out[sex] = (ex.to_numpy() + ex.columns.to_numpy()[None, :]).round(2).tolist()
        pop = s.pivot_table(index="year", columns="age", values="exposure", observed=True)
        out["population"][sex] = (pop.to_numpy() / 1000).round(1).tolist()  # thousands
        # Probability of dying before the next birthday (age 100 = 100+: 1), for the spread of
        # the age at death on the Validation page
        qx = s.pivot_table(index="year", columns="age", values="qx", observed=True)
        out["qx"][sex] = qx.to_numpy().round(5).tolist()
    write_json("un_us_life_expectancy", out)


if __name__ == "__main__":
    main()
