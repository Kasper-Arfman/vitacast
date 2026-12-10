**Why a separate validation chart.** Official life tables (UNWPP's) assume that one year's death
rates stay fixed for the rest of life. That is a summary of the year, and it underestimates an
actual lifespan, because death rates keep falling. UNWPP does not publish the other kind for
recent years, so we check the model the official way: same model, same method as UNWPP. If this
line matches UNWPP, the death rates behind the prediction are right.

**How to read this.** The model was trained on the NHANES, NHIS and NHEFS surveys (adults), which
cover {{first_year}}–{{last_year}} (between the two markers). The UNWPP line was never trained on,
so the chart is a test: within those years, of whether the data reproduce the official averages;
before them a back-cast and after them a forecast of the trend the model learned. Children are
not in the training data, so their death rates are extrapolated. After {{un_last_year}} (shaded)
there is no UNWPP data to compare with; nothing about the future is assumed by hand. Without an
age, years after {{un_last_year}} use the {{un_last_year}} population. Unusual years (e.g.
COVID-19 in 2020–2021) appear in the UNWPP line but cannot be forecast. With income provided, the
lines describe people at that income level, so they will not match the UNWPP line for the whole
population.

The chosen network runs in your browser. Statistical estimates, not medical advice.
