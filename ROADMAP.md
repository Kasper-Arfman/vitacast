# vitacast roadmap

Principle: small, verified steps. Start small (TEST_MODE), scale later.
Original draft: [TODO.md](TODO.md).

## Phase 0 — Project setup
- [x] venv, requirements, folder structure
- [x] config with TEST_MODE, data dir setting, 10 GB disk-budget check

## Phase 1 — NHANES, one cycle
- [x] Download one NHANES cycle (2017-2018 demographics)
- [x] Download matching Linked Mortality File, merge, explore (deaths, follow-up, causes)
- [x] Website: Data tab with demographics + mortality charts
- [x] Add an older cycle with long follow-up (1999-2000, ~20 years); harmonise age cap (80) and ethnicity (RIDRETH1)
- [x] Explore tab (pivot tables / SQL, DuckDB-WASM)
- [ ] Add a few features (questionnaires/exams) + missingness overview

## Phase 2 — Baseline survival model
- [x] Cox model on 3 features (age, sex, income-to-poverty ratio) + age-only benchmark
- [x] First metrics: C-index; Model tab (hazard-ratio forest plot, survival curves)
- [x] Neural survival network (PyTorch, yearly discrete-time hazards, cross-entropy loss) — the core model; Cox is the benchmark. Matches Cox on 3 features.
- [x] Age as time axis (left truncation), birth year as input (calendar-time trends); network = hazard(features, age) starting from Gompertz; life table as no-skill reference; top-coded ages excluded
- [ ] Later: maximum-entropy regularisation, loss = cross-entropy + T·KL(prediction ‖ population default), optionally with probe inputs (user's idea; deferred until the basics work)

## Phase 3 — Validation module
- [x] C-index, integrated Brier score (IPCW), calibration at 5/10-year horizons; no-skill reference; Validation tab

## Phase 4 — Scale NHANES
- [ ] More cycles, more features, missing-data strategy

## Phase 4a — World life tables (UN WPP 2024)
- [x] Download single-age life tables 1950-2023 by location & sex (~400 MB raw, 167 MB Parquet)
- [x] `region` column on participants (WPP spelling; NHANES = United States of America)
- [x] Explore: second table `life_expectancy` (553 locations), location filter
- [x] External check (see CONCERNS.md): NHANES-only network vs UN US period life tables 2000/2010/2019 + closest-country ranking. Finding: US-like (rank 2-25 of 237), good in 2010, but no time trend learned (too optimistic 2000, pessimistic 2019)
- [ ] Survey weights (NHANES over-samples groups): use in training + population averaging, re-run external check
- [x] Train the network on NHANES + UN US life tables 1950-2015 (cells: BCE vs qx; all cells weigh 1x NHANES person-years; `income_known` input). 2016-2023 held out as forecast test. In life-table mode the network matches UN e40 within ~0.5y incl. 2023 forecast (men -0.8y); NHANES-like people live ~0.5-1y longer (non-institutionalized sample)
- [ ] Decide what "not provided" means on Predict: average over NHANES participants (now) vs general US population (income_known = 0)
- [ ] Other countries: region as input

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
- Website: Astro app in `web/` (pages under `/vitacast/`), later merged into kasperarfman.com (`astro-website` repo). Python writes aggregate JSON to `web/src/data/`; every step adds a visual.
- Explore tab: row-level participant table published as Parquet (`web/public/vitacast/files/`), queried in-browser with DuckDB-WASM (pivot UI + editable SQL). Chosen deliberately (user decision). Only curated columns from `vitacast.dataset`: no SEQN, no survey design variables. `scripts/build_all.py` refreshes everything.
- One shared participant table (`data/processed/participants.parquet`, built by `dataset.build()` as step 0): every analysis and website tab reads it. TEST_MODE = one random sample of 10,000 adults across all cycles.
- Birth year is a model input and must be learned from data, never hard-coded (e.g. no assumed "younger generations live longer"). Predict page takes birth year; age = current year − birth year.
- Model age axis is 0-120 for training and prediction. Data covers ~18-104; outside that the curves are extrapolated (network: its own curve; life table/Cox: Gompertz) and shown shaded. Below 18 the extrapolation misses infant mortality until we add data on children.
- No Jupyter notebooks: plain Python code only (library in `src/vitacast/`, runnable entry points in `scripts/`).
- Data sources: NHANES first; UK Biobank / Lifelines excluded (paid/application).
