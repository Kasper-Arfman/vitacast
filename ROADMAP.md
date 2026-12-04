# vitacast roadmap

Principle: small, verified steps. Start small (TEST_MODE), scale later.
Original draft: [TODO.md](TODO.md).

## Phase 0 — Project setup
- [x] venv, requirements, folder structure
- [x] config with TEST_MODE, data dir setting, 10 GB disk-budget check

## Phase 1 — NHANES, one cycle
- [ ] Download one NHANES cycle (demographics + a few questionnaires/exams)
- [ ] Download matching Linked Mortality File
- [ ] Merge, explore with a script (deaths, follow-up time, missingness)

## Phase 2 — Baseline survival model
- [ ] Cox model on ~5 features
- [ ] First metrics: C-index

## Phase 3 — Validation module
- [ ] C-index, integrated Brier score, calibration at 5/10-year horizons

## Phase 4 — Scale NHANES
- [ ] More cycles, more features, missing-data strategy

## Phase 5 — Stronger models
- [ ] Gradient-boosted / neural survival models vs. baseline

## Phase 6 — Second source (NHEFS)
- [ ] Harmonised schema, combined training

## Phase 7 — 10-question selection
- [ ] Self-reportable feature set, forward selection with CV, own validation

## Phase 8 — Website
- [ ] Tabs: questionnaire, validation, insights (in-browser model)

## Phase 9 — Extras
- [ ] PowerBI report (optional), HRS, polish

## Decisions log
- Storage: local Parquet + DuckDB in `data/` (git-ignored); budget 10 GB; skip NHANES minute-level accelerometer data.
- Problem framing: survival analysis (censored data), output a full survival distribution.
- Website: Astro app in `web/` (pages under `/vitacast/`), later merged into kasperarfman.com (`astro-website` repo). Python writes only aggregate JSON to `web/src/data/`; every step adds a visual. `scripts/build_all.py` refreshes everything.
- No Jupyter notebooks: plain Python code only (library in `src/vitacast/`, runnable entry points in `scripts/`).
- Data sources: NHANES first; UK Biobank / Lifelines excluded (paid/application).
