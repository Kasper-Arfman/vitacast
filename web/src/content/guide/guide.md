## What is this?
This project aims to **predict how old someone will get** before they die. The approach: train a neural network on public data, namely three large health surveys which follow individuals over time and record when they die. From this data, the model learns to predict a person's life expectancy based on what's known about them. Rather than measuring life expectancy as a single number, we compute the full probability distribution for a person to die at any given age.


## What makes a model good?
We consider a model *good* if it does well in three areas:

- **Fit.** How well does it describe the data it has seen?
- **Prediction.** How well does it describe data it has *not* seen?
- **Assumption.** How strong are its assumptions? Does it apply Occam's razor, claiming no more
  than the data shows?

## Four models
Rather than simply presenting the best model, this project also explains how we got there, taking you through four model iterations:

1. **CrossEnt**. Strength: Fitting. It learns the data as closely as it can. Weakness: Prediction. The model fits any pattern it sees, even accidental ones.
2. **Regularized**. Strength: Prediction. It keeps the effect of each input (sex, income,
   birth year) smooth, so it does not chase noise patterns. Weakness: Assumption. The model may claim an output with more certainty than the data justifies.
3. **MaxEnt** (maximum entropy). Strength: Assumption. Where the data is silent, it stays uncertain rather than guessing. Weakness: Prediction. If you don't guess, you are never wrong but also never right. Similarly, this model leaves you maximally uncertain.
4. **MaxEnt+Regu**. A combination of the above. Strength: Good all-round. Weakness: Never the best at any single criterion.

## The tabs

- **[Data](/vitacast/explore/)**: the surveys and official tables, to browse and query yourself.
- **[Models](/vitacast/model/)**: how each model works and what it is trained to do.
- **[Training](/vitacast/training/)**: how training went, and how well each model matches the
  data it learned from.
- **[Validation](/vitacast/validation/)**: one model in detail, on fit, prediction and assumption.
- **[Compare models](/vitacast/compare/)**: the four models side by side, and why we chose their
  settings.
- **[Forecast](/vitacast/forecast/)**: your own prediction, or that of the whole population. The
  model runs in your browser: nothing you enter is sent anywhere.


That's all, thank you for having a look around!

Best,\
Kasper Arfman

<p class="note">Note: This model might not consider all information that is relevant for a person. Prediction accuracies can therefore vary. Do not use as medical advice.</p>