"""Export the row-level participant table as Parquet for the website's Explore tab.

Run:  .venv\\Scripts\\python scripts\\export_participants.py
"""

from vitacast import config, dataset
from vitacast.data import nhanes

CYCLES = ["2017-2018"]
OUT = config.WEB_DIR / "public" / "vitacast" / "files" / "participants.parquet"


def main() -> None:
    import pandas as pd

    df = pd.concat([dataset.participants(c) for c in CYCLES], ignore_index=True)
    df = nhanes.test_sample(df).sort_values(["cycle", "age"]).reset_index(drop=True)

    print(f"\nTEST_MODE={config.TEST_MODE}  rows: {len(df):,}  columns: {df.shape[1]}")
    print(df.head().to_string())
    print("\nMissing values per column:")
    print(df.isna().sum().to_string())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False, compression="zstd")
    print(f"\n[export] wrote {OUT.relative_to(config.PROJECT_ROOT)} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
