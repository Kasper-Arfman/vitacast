"""Step 4b: external validation of the NHANES-trained network against UN life tables (USA).

The network is trained on NHANES plus UN US life tables up to lifetables.TRAIN_YEARS[1].
Years after that are a genuine forecast test; earlier years only show how well it fits its own
training data (in-sample). With only age and sex known it should reproduce US death rates,
and not those of e.g. Uganda (see CONCERNS.md).

Run:  .venv\\Scripts\\python scripts\\validate_external.py
"""

import numpy as np

from vitacast import external, lifetables, model
from vitacast.data import wpp
from vitacast.export import write_json

from train_neural import fit_models

YEARS = [2000, 2010, 2019, 2023]     # 2019, 2023: after the life-table training years (forecast)
EX_AGES = [20, 40, 65, 80]           # remaining life expectancy compared at these ages
COMPARE_AGES = range(20, 96)         # ages with NHANES data (with margin) for the closest-country ranking
SEXES = {"Female": 0, "Male": 1}


def main() -> None:
    train, _, models, nn_model = fit_models()
    un = wpp.load()
    countries = un[un["loc_type"] == "Country/Area"]
    first, last = model.observed_age_range(train)

    results = []
    for year in YEARS:
        un_year = countries[countries["year"] == year]
        for sex, male in SEXES.items():
            pop = train[train["male"] == male][list(model.FEATURES)]
            q_model = external.period_hazards(nn_model, pop, year)
            # Reference without any model: NHANES life table (Kaplan-Meier) for this sex, all years pooled
            q_nhanes = models["Life table (age only)"].__class__().fit(train[train["male"] == male]).h
            us = un_year[(un_year["iso3"] == "USA") & (un_year["sex"] == sex)].set_index("age")
            q_un = us["qx"].reindex(model.AGES).to_numpy()  # UN ages stop at 100 (open "100+")

            ex = {a: {"model": round(external.remaining_life_expectancy(q_model, a), 2),
                      "nhanes_life_table": round(external.remaining_life_expectancy(q_nhanes, a), 2),
                      "un": round(float(us.loc[a, "ex"]), 2)} for a in EX_AGES}
            closest = external.closest_locations(q_model, un_year[un_year["sex"] == sex], COMPARE_AGES)
            usa_rank = int(external.closest_locations(q_model, un_year[un_year["sex"] == sex],
                                                      COMPARE_AGES, top=10_000)
                           .query("location == 'United States of America'").index[0]) + 1

            print(f"\n=== {year} {sex}: US rank among {un_year['location'].nunique()} countries: {usa_rank}")
            print("  remaining life expectancy (model / NHANES life table / UN):")
            for a, v in ex.items():
                print(f"    at {a}: {v['model']:.1f} / {v['nhanes_life_table']:.1f} / {v['un']:.1f}")
            print("  closest countries: " + ", ".join(closest["location"].head(5)))

            results.append({
                "year": year, "sex": sex,
                "in_training": bool(year <= lifetables.TRAIN_YEARS[1]),
                "qx_model": [round(float(v), 6) for v in q_model],
                "qx_nhanes": [round(float(v), 6) for v in q_nhanes],
                "qx_un": [None if np.isnan(v) else round(float(v), 6) for v in q_un],
                "remaining_life_expectancy": {str(a): v for a, v in ex.items()},
                "usa_rank": usa_rank,
                "closest": [{"location": r.location, "distance": round(float(r.distance), 3)}
                            for r in closest.itertuples()],
            })

    write_json("external", {
        "years": YEARS, "ex_ages": EX_AGES,
        "compare_ages": [COMPARE_AGES.start, COMPARE_AGES.stop - 1],
        "n_countries": int(countries["location"].nunique()),
        "life_table_train_years": list(lifetables.TRAIN_YEARS),
        "age_min": model.AGE_MIN, "age_max": model.AGE_MAX,
        "data_age_min": first, "data_age_max": last,
        "results": results,
    })


if __name__ == "__main__":
    main()
