# VitaCast

![The Forecast tab: a 30-year-old man in 2026 with income 2.1× the poverty line. Median age at death 86, 80% range 59–105.](assets/forecast.png)
*The Forecast tab. The model returns a full probability distribution over the age at death. Try it at [vitacast.kasper-arf.workers.dev](https://vitacast.kasper-arf.workers.dev/vitacast/?model=both)*

**How long will you live?**
Vitacast forecasts a person's age at death from their birth year, sex and household income. It does this with neural survival models trained on public US health surveys, linked to national death records. Everything is explained and checked on an interactive website, and the trained networks run in the browser: nothing you enter is sent anywhere.

**Try it: [vitacast.kasper-arf.workers.dev](https://vitacast.kasper-arf.workers.dev/vitacast/?model=both)**


## What it does

- **Forecasts a life, not an average.** The model predicts the risk of dying in a year for all ages (0-120). Chaining those risks gives a survival curve and the distribution of the age at death. Birth year plus age gives the calendar year, so the model learns how mortality has changed over time and between generations.
- **Combines three surveys.** NHANES, NHIS and NHEFS interviewed US adults and followed them until death or the end of follow-up, together covering 1971–2019. The model uses 10,000 people from each, of which 20% are held out as a test set. Every data point is weighted by the share of the US population it represents.
- **Four models, compared honestly.** A good model fits the data it has seen, predicts data it has not seen, and assumes no more than the data justify. Three models each focus on one of these goals, and the fourth combines them:
  - **CrossEnt** (fit) minimises the *cross-entropy*: the classic maximum-likelihood fit. It describes the training data as closely as it can, including accidental patterns.
  - **Regularized** (prediction) minimises *cross-entropy + λ × curvature*. Bends in the risk are penalised and straight lines cost nothing, so the model follows trends rather than noise, and continues them where the data run out. It can still be more certain than the data support.
  - **MaxEnt** (assumption) minimises *cross-entropy − T × entropy*. Confidence has to be earned from the data, so where data are missing (very old ages, future years, combinations of inputs nobody has), the prediction stays wide instead of extrapolating with false certainty.
  - **Combined** (all-round, the default) minimises *cross-entropy + λ × curvature − T × entropy*, with λ = 0.1 and T = 0.01. It continues trends smoothly, without claiming more certainty than the data justify.
- **Validated against outside data.** The models never see the death rates in the official UNWPP life tables, which are kept as an independent test: do the models reproduce US life expectancy and the number of deaths per year, also in years without survey data? The site also scores every model on the held-out test set (accuracy, calibration) and measures how much it assumes (entropy).

## The website

The site is live at [vitacast.kasper-arf.workers.dev](https://vitacast.kasper-arf.workers.dev/vitacast/?model=both). It is built with Astro and hosted on Cloudflare, which redeploys it on every push to `main`.

| Tab | What it shows |
|---|---|
| **Forecast** | Your own forecast (above), and the life expectancy of the whole population over time |
| **How it Works** | A short guide to the project, the four models and the other tabs |
| **Data** | The surveys and the UNWPP life tables, queried in the browser with DuckDB-WASM |
| **Models** | How CrossEnt, Regularized, MaxEnt and Combined work, and what each is trained to do |
| **Training** | Pre-training, learning curves, training data, and the curves used to choose λ and T |
| **Validation** | One model in detail, on fit, prediction (test set and UNWPP) and assumption |
| **Compare models** | The four models side by side, scored on fit, prediction and assumption |

## How it's built

- **Python** (`src/vitacast`, `scripts/`): data download and cleaning, training and evaluation. The networks are in PyTorch.
- **Neural network:** a small fully connected network that takes the inputs and age and returns the risk of dying at that age. No shape is imposed on the age curve (no Gompertz, no proportional hazards). Regularized, MaxEnt and Combined start from a network pre-trained on age alone and are then fine-tuned with the other inputs; CrossEnt starts from scratch.
- **Reproducible pipeline:** `scripts/build_all.py` runs every step, from raw data to the website. Trained models are stored in `models/` and reused. They are only retrained when asked (`--retrain`).
- **Tested:** the in-browser version of the network (TypeScript) is checked against Python's predictions whenever the full pipeline runs.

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

This is a research project in progress. The forecasts are statistical estimates for groups of people, not medical advice. The surveys cover adults living at home (not in nursing homes), followed up to 2019. Forecasts past 2019, and risks below age 18, extend what the model learned from those adults.

## License

MIT
