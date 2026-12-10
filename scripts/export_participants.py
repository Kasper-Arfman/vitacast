"""Publish the row-level participant tables (NHANES, NHIS, NHEFS) as Parquet for the website's Data tab.

Run:  .venv\\Scripts\\python scripts\\export_participants.py
"""

import shutil

from vitacast import config, dataset
from vitacast.data import nhefs, nhis

OUT = config.WEB_DIR / "public" / "vitacast" / "files" / "participants.parquet"
OUT_NHIS = config.WEB_DIR / "public" / "vitacast" / "files" / "nhis.parquet"
OUT_NHEFS = config.WEB_DIR / "public" / "vitacast" / "files" / "nhefs.parquet"


def main() -> None:
    df = dataset.load()  # the shared table: same people as every other step

    print(f"\nTEST_MODE={config.TEST_MODE}  rows: {len(df):,}  columns: {df.shape[1]}")
    print(df.head().to_string())
    print("\nMissing values per column:")
    print(df.isna().sum().to_string())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False, compression="zstd")
    print(f"\n[export] wrote {OUT.relative_to(config.PROJECT_ROOT)} ({OUT.stat().st_size / 1e3:.0f} kB)")

    # NHIS: one row per adult (written together with the NHIS cells, step 0b)
    if not nhis.PEOPLE_PATH.exists():
        nhis.build_cells()
    shutil.copyfile(nhis.PEOPLE_PATH, OUT_NHIS)
    print(f"[export] wrote {OUT_NHIS.relative_to(config.PROJECT_ROOT)} ({OUT_NHIS.stat().st_size / 1e6:.1f} MB)")

    # NHEFS: one row per person (all of them; unknown income as NULL)
    nhefs.people().to_parquet(OUT_NHEFS, index=False, compression="zstd")
    print(f"[export] wrote {OUT_NHEFS.relative_to(config.PROJECT_ROOT)} ({OUT_NHEFS.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
