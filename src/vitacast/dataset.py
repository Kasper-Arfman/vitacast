"""Build the tidy participant table: one row per adult, human-readable columns.

This is the table the website's pivot/SQL explorer queries. It is PUBLISHED (row-level),
so only include columns that are fine to make public: no SEQN, no survey design variables.
"""

import pandas as pd

from vitacast.data import mortality, nhanes

SEX = {1: "Male", 2: "Female"}
ETHNICITY = {  # RIDRETH3
    1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
    4: "Non-Hispanic Black", 6: "Non-Hispanic Asian", 7: "Other / multiracial",
}
EDUCATION = {  # DMDEDUC2, adults 20+
    1: "< 9th grade", 2: "9-11th grade", 3: "High school / GED",
    4: "Some college", 5: "College graduate",
}
AGE_BINS = [18, 30, 40, 50, 60, 70, 80, 81]
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]


def participants(cycle: str) -> pd.DataFrame:
    """Adults eligible for mortality linkage in one cycle, with decoded columns."""
    demo = nhanes.load("DEMO", cycle)
    mort = mortality.load(cycle)
    df = demo.merge(mort, on="SEQN", how="inner", validate="one_to_one")
    df = df[(df["ELIGSTAT"] == 1) & df["PERMTH_EXM"].notna()]

    out = pd.DataFrame({
        "cycle": cycle,
        "age": df["RIDAGEYR"].astype("int16"),
        "age_group": pd.cut(df["RIDAGEYR"], AGE_BINS, right=False, labels=AGE_LABELS).astype(str),
        "sex": df["RIAGENDR"].map(SEX),
        "ethnicity": df["RIDRETH3"].map(ETHNICITY),
        "education": df["DMDEDUC2"].map(EDUCATION),  # missing = under 20, refused or don't know
        "income_poverty_ratio": df["INDFMPIR"].round(2),
        "died": df["MORTSTAT"].eq(1),
        "followup_months": df["PERMTH_EXM"].astype("int16"),
        "cause_of_death": df["UCOD_LEADING"].map(mortality.CAUSES),
    })
    return out.reset_index(drop=True)
