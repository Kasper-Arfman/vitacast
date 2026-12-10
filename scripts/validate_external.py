"""Step 4b: external validation of the network against UNWPP life tables (USA).

The network is trained on NHANES and NHIS only; the UN tables are never trained on, so every
year is an out-of-sample test: can the survey data reproduce the official US averages? Years
within the data's calendar years test the averages, earlier years (1960, 1980) are a back-cast
and later ones a forecast. With only age and sex known it should reproduce US death rates, and
not those of e.g. Uganda (see CONCERNS.md).

Run:  .venv\\Scripts\\python scripts\\validate_external.py
"""

import numpy as np

from vitacast import config, external, model, pooled
from vitacast.data import wpp
from vitacast.export import write_json

import train_neural
from train_neural import fit_models

YEARS = [1960, 1980, 2000, 2010, 2019, 2023]  # before / within / after the data's calendar years
EX_AGES = [20, 40, 65, 80]           # remaining life expectancy compared at these ages
COMPARE_AGES = range(20, 96)         # ages with NHANES data (with margin) for the closest-country ranking
SEXES = {"Female": 0, "Male": 1}
POPULATION_SAMPLE = 20_000  # people of one sex the period rates are averaged over (all of them: too slow)


def population(train, male: int):
    """The training people of one sex (a fixed random sample of them), with the model's inputs."""
    pop = train[train["male"] == male][list(model.FEATURES)]
    return pop.sample(n=min(POPULATION_SAMPLE, len(pop)), random_state=config.RANDOM_SEED)


def main() -> None:
    train, _, models, nn_model = fit_models()
    un = wpp.load()
    countries = un[un["loc_type"] == "Country/Area"]
    first, last = model.observed_age_range(train)
    cells = nn_model.cells  # training cells (CDC child deaths), or None

    results = []
    for year in YEARS:
        un_year = countries[countries["year"] == year]
        for sex, male in SEXES.items():
            pop = population(train, male)
            q_model = external.period_hazards(nn_model, pop, year)
            # Reference without any model, if fitted: life table (Kaplan-Meier) for this sex, all years pooled
            lt = models.get("Life table (age only)")
            q_nhanes = lt.__class__().fit(train[train["male"] == male]).h if lt else None
            # All training data of this sex pooled (surveys and CDC counts, all years): deaths / exposure
            q_pooled = pooled.pooled_rates(train[train["male"] == male],
                                           None if cells is None else cells[cells["male"] == male])
            us = un_year[(un_year["iso3"] == "USA") & (un_year["sex"] == sex)].set_index("age")
            q_un = us["qx"].reindex(model.AGES).to_numpy()  # UN ages stop at 100 (open "100+")

            ex = {a: {"model": round(external.remaining_life_expectancy(q_model, a), 2),
                      "nhanes_life_table": None if q_nhanes is None else round(external.remaining_life_expectancy(q_nhanes, a), 2),
                      "un": round(float(us.loc[a, "ex"]), 2)} for a in EX_AGES}
            closest = external.closest_locations(q_model, un_year[un_year["sex"] == sex], COMPARE_AGES)
            usa_rank = int(external.closest_locations(q_model, un_year[un_year["sex"] == sex],
                                                      COMPARE_AGES, top=10_000)
                           .query("location == 'United States of America'").index[0]) + 1

            print(f"\n=== {year} {sex}: US rank among {un_year['location'].nunique()} countries: {usa_rank}")
            print("  remaining life expectancy (model / UN):")
            for a, v in ex.items():
                print(f"    at {a}: {v['model']:.1f} / {v['un']:.1f}")
            print("  closest countries: " + ", ".join(closest["location"].head(5)))

            # The same test for every trained network (the fields above are the standard one's)
            networks = {}
            for key, net in train_neural.NETS.items():
                q = q_model if key == "standard" else external.period_hazards(net, pop, year)
                ranked = external.closest_locations(q, un_year[un_year["sex"] == sex], COMPARE_AGES, top=10_000)
                networks[train_neural.LABELS[key]] = {
                    "qx": [round(float(v), 6) for v in q],
                    "remaining_life_expectancy": {str(a): round(external.remaining_life_expectancy(q, a), 2) for a in EX_AGES},
                    "usa_rank": int(ranked.query("location == 'United States of America'").index[0]) + 1,
                    "closest": ranked["location"].head(6).tolist(),
                }

            results.append({
                "year": year, "sex": sex, "networks": networks,
                "period": ("back-cast" if year < train_neural.DATA_YEARS[0]
                           else "forecast" if year > train_neural.DATA_YEARS[1] else "within data years"),
                "qx_model": [round(float(v), 6) for v in q_model],
                "qx_nhanes": None if q_nhanes is None else [round(float(v), 6) for v in q_nhanes],
                "qx_pooled": [None if np.isnan(v) else round(float(v), 7) for v in q_pooled],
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
        "data_years": list(train_neural.DATA_YEARS),
        "age_min": model.AGE_MIN, "age_max": model.AGE_MAX,
        "data_age_min": first, "data_age_max": last,  # survey ages (adults)
        "child_years": list(train_neural.CHILD_YEARS) if train_neural.WITH_CHILDREN else None,
        "results": results,
    })


if __name__ == "__main__":
    main()
