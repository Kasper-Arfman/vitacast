# vitacast

**How long will you live?** vitacast forecasts a person's age at death from their birth year, sex
and household income. It does this with neural survival models trained on public US health
surveys and national death records. Everything is explained and checked on an interactive
website, and the trained network runs in the browser.

**Try it: [vitacast.kasper-arf.workers.dev](https://vitacast.kasper-arf.workers.dev/vitacast/?model=both)**

![The Forecast tab: a 1985-born man with income 2.4× the poverty line. Median age at death 86, 80% range 65–103.](assets/forecast.png)

*The Forecast tab. The model returns a full probability distribution over the age at death, not
a single number.*

## What it does

- **Forecasts a life, not an average.** The model predicts the risk of dying in every year of
  age, from 0 to 119. Chaining those risks gives a survival curve and the distribution of the
  age at death. Birth year plus age gives the calendar year, so the model learns how mortality
  has changed over time and between generations.
- **Combines very different data.** It uses three US surveys that follow people until death
  (NHANES, NHIS, NHEFS), and counts of every US infant and child death from the CDC. The surveys
  hold a few thousand adults each; the CDC counts cover more than a billion person-years. Every
  data point is weighted by the share of the US population it represents, so the children
  don't drown out the adults.
- **Two training objectives, compared honestly:**
  - **CrossEnt** minimises cross-entropy: the classic maximum-likelihood fit.
  - **MaxEnt** minimises *cross-entropy − T × entropy*. Confidence has to be earned from the
    data, so where data are missing (very old ages, future years, combinations of inputs nobody
    has), the prediction stays wide instead of extrapolating with false certainty.
- **Validated against outside data.** The models never see the official UNWPP life tables, which
  are kept as an independent test. The site also checks the models against each other on a
  held-out test set (accuracy, calibration, entropy, overfitting). It also runs a
  self-consistency check: births × predicted survival should reproduce the deaths actually
  counted.

## The website

The site is live at [vitacast.kasper-arf.workers.dev](https://vitacast.kasper-arf.workers.dev/vitacast/?model=both).
It is built with Astro and hosted on Cloudflare, which redeploys it on every push to `main`. Each
tab answers one question:

| Tab | What it shows |
|---|---|
| **Data** | The raw survey data, queried in the browser with DuckDB-WASM |
| **Models** | How CrossEnt, MaxEnt and the two classical baselines (life table, Cox) work, and how they differ |
| **Training** | Learning curves, data weighting and how each model was selected |
| **Fit** | Interactive: does each model reproduce historical death rates? Choose the x-axis, the filters and the datasets |
| **Validation / Compare** | Test-set scores, calibration, entropy, and the check against the UNWPP life tables |
| **Forecast** | Your own forecast (above), and life expectancy by calendar year and birth year |

## How it's built

- **Python** (`src/vitacast`, `scripts/`): data download and cleaning, and the survival models.
  The networks are in PyTorch; the baselines use lifelines (Cox, Kaplan–Meier).
- **Neural network:** a small fully connected network that takes the inputs and age and
  returns one risk per year of age. No shape is imposed on the age curve (no Gompertz, no
  proportional hazards). It is first pre-trained on age alone, then fine-tuned with the other
  inputs.
- **Reproducible pipeline:** `scripts/build_all.py` runs every step, from raw data to the
  website. Trained models are stored in `models/` and reused. They are only retrained when
  asked (`--retrain`).
- **Tested:** the in-browser version of the network (TypeScript) is checked against Python's
  predictions in every build.

## Run it yourself

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -e .

python scripts/build_all.py     # download data, train or load the models, build the website
cd web && npm run dev           # open the site locally
```

The data are public and are downloaded on the first run, about 1 GB.

## Status

This is a research project in progress. The forecasts are statistical estimates for groups of
people, not medical advice. The surveys cover adults living at home (not in nursing homes),
followed up to 2019. Any forecast past 2019 extends the trends the model learned.

## License

MIT
