"""Build the tidy participant table: one row per adult, human-readable columns.

This is the table the website's pivot/SQL explorer queries. It is PUBLISHED (row-level),
so only include columns that are fine to make public: no SEQN, no survey design variables.
"""

import pandas as pd

from vitacast import config
from vitacast.data import mortality, nhanes, nhanes3

SEX = {1: "Male", 2: "Female"}
# RIDRETH1 exists in every cycle (RIDRETH3, with a separate Asian group, only from 2011).
ETHNICITY = {
    1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
    4: "Non-Hispanic Black", 5: "Other / multiracial",
}
EDUCATION = {  # DMDEDUC2, adults 20+
    1: "< 9th grade", 2: "9-11th grade", 3: "High school / GED",
    4: "Some college", 5: "College graduate",
}
# NHANES top-codes age: everyone at or above the cap is recorded AS the cap. Their true age
# is unknown, so they are flagged (age_topcoded) and left out of survival modelling.
AGE_TOPCODE = {c: 85 if int(c[:4]) < 2007 else 80 for c in nhanes.CYCLES}  # 85 until 2005-2006
# Region of each source, spelled as in the UN WPP life tables so the sources can be matched.
REGION_NHANES = "United States of America"
AGE_BINS = [18, 30, 40, 50, 60, 70, 80, 200]
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]


def participants(cycle: str) -> pd.DataFrame:
    """Adults eligible for mortality linkage in one cycle, with decoded columns."""
    demo = nhanes.load("DEMO", cycle)
    mort = mortality.load(cycle)
    df = demo.merge(mort, on="SEQN", how="inner", validate="one_to_one")
    df = df[(df["ELIGSTAT"] == 1) & df["PERMTH_EXM"].notna()]
    age = df["RIDAGEYR"]

    out = pd.DataFrame({
        "cycle": cycle,
        "region": REGION_NHANES,
        "age": age.astype("int16"),
        "age_topcoded": age >= AGE_TOPCODE[cycle],  # True: real age is this value or older
        "age_group": pd.cut(age, AGE_BINS, right=False, labels=AGE_LABELS).astype(str),
        "sex": df["RIAGENDR"].map(SEX),
        "ethnicity": df["RIDRETH1"].map(ETHNICITY),
        "education": df["DMDEDUC2"].map(EDUCATION),  # missing = under 20, refused or don't know
        "income_poverty_ratio": df["INDFMPIR"].round(2),
        "died": df["MORTSTAT"].eq(1),
        "followup_months": df["PERMTH_EXM"].astype("int16"),
        "cause_of_death": df["UCOD_LEADING"].map(mortality.CAUSES),
    })
    return out.reset_index(drop=True)


# NHANES III codes. Its "other" group also holds Hispanics who are not Mexican American.
ETHNICITY_III = {1: "Non-Hispanic White", 2: "Non-Hispanic Black", 3: "Mexican American",
                 4: "Other / multiracial"}


def education_iii(years: pd.Series) -> pd.Series:
    """Years of school (HFA8R) -> the continuous-NHANES categories (12 years = high school)."""
    bins = [-1, 8, 11, 12, 15, 17]
    labels = ["< 9th grade", "9-11th grade", "High school / GED", "Some college", "College graduate"]
    return pd.cut(years.where(years <= 17), bins, labels=labels).astype(object)


def participants_nhanes3() -> pd.DataFrame:
    """NHANES III adults eligible for mortality linkage, same columns as participants()."""
    df = nhanes3.load().merge(mortality.load("III"), on="SEQN", how="inner", validate="one_to_one")
    df = df[(df["ELIGSTAT"] == 1) & df["PERMTH_EXM"].notna() & (df["HSAGEIR"] >= 18)]
    age = df["HSAGEIR"]
    out = pd.DataFrame({
        "cycle": df["SDPPHASE"].map(nhanes3.PHASES),
        "region": REGION_NHANES,
        "age": age.astype("int16"),
        "age_topcoded": age >= nhanes3.AGE_TOPCODE,
        "age_group": pd.cut(age, AGE_BINS, right=False, labels=AGE_LABELS).astype(str),
        "sex": df["HSSEX"].map(SEX),
        "ethnicity": df["DMARETHN"].map(ETHNICITY_III),
        "education": education_iii(df["HFA8R"]).where(age >= 20),  # as DMEDUC2: adults 20+
        "income_poverty_ratio": df["DMPPIR"].round(2),
        "died": df["MORTSTAT"].eq(1),
        "followup_months": df["PERMTH_EXM"].astype("int16"),
        "cause_of_death": df["UCOD_LEADING"].map(mortality.CAUSES),
    })
    return out.reset_index(drop=True)


TABLE_PATH = config.PROCESSED_DIR / "participants.parquet"


def build() -> pd.DataFrame:
    """Build THE participant table (all cycles) and save it. In TEST_MODE: one random
    sample of TEST_SAMPLE_SIZE adults across all cycles. Every other step reads this file,
    so all analyses and website tabs use exactly the same people."""
    df = pd.concat([participants_nhanes3()] + [participants(c) for c in nhanes.CYCLES], ignore_index=True)
    df = nhanes.test_sample(df).sort_values(["cycle", "age"]).reset_index(drop=True)
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(TABLE_PATH, index=False)
    print(f"[dataset] saved {TABLE_PATH.name}: {len(df):,} participants "
          f"({', '.join(f'{c}: {n:,}' for c, n in df['cycle'].value_counts().sort_index().items())})")
    return df


def load() -> pd.DataFrame:
    """Read the participant table written by build()."""
    if not TABLE_PATH.exists():
        raise FileNotFoundError(f"{TABLE_PATH} missing: run scripts/build_all.py first")
    return pd.read_parquet(TABLE_PATH)
