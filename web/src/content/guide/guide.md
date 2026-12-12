## About this project
This website aims to **predict how old someone will get** before they die. The approach: to train a neural network using large public health surveys which follow individuals over time and record when they die. Rather than predicting life expectancy as a single number, our model learns the full probability distribution for a person to die at any given age.

## What makes a model good?
We evaluate the quality of a model based on three key metrics:
- **Fit.** How well does it describe the data it has seen?
- **Prediction.** How well does it describe data it has *not* seen?
- **Assumption.** Does it follow Occam's razor by preferring fewer (and weaker) assumptions?

## Four models
To find the ideal model, we first trained models that optimize these metrics separately:

1. **Fit**: Cross-Entropy model. It learns the data as closely as it can. Downside: prediction, it fits any pattern it sees, even accidental ones.
2. **Prediction**: Regularized model. It enforces smoothness, so it can fit trends but not noise. Downside: assumption, it can claim a level of certainty that the data does not support.
3. **Assumption**: Maximum Entropy model. This model never suggests a pattern unless the data require it. Hence, one can be confident that anything the model says is correct. Downside: prediction, if the data leave any room for doubt, then doubt is all  this model will give you.
   
Lastly, we combine these concepts to build a fourth and final model that excells in all criteria:

4. **All-round**: Combined model. It fits the data well. It makes realistic predictions by assuming that trends dont suddenly change. Moreover, it penalizes models that claim more certainty than is justified by the data.

## The tabs
On the other pages of this website, you can inspect the models and the data on which they are trained.
You will be able to measure the performance of each model and compare their strengths and weaknesses.

- **[Data](/vitacast/explore/)**: the surveys and official tables, to browse and query yourself.
- **[Models](/vitacast/model/)**: how each model works and what it is trained to do.
- **[Training](/vitacast/training/)**: how training went, and how well each model matches the
  data it learned from.
- **[Validation](/vitacast/validation/)**: one model in detail, on fit, prediction and assumption.
- **[Compare models](/vitacast/compare/)**: the four models side by side, and why we chose their
  settings.
- **[Forecast](/vitacast/)**: your own prediction, or that of the whole population. The
  model runs in your browser: nothing you enter is sent anywhere.


That's all, thank you for having a look around!

Cheers,\
Kasper Arfman

<p class="note">Note: This model might not consider all information that is relevant for a person. Prediction accuracies can therefore vary. Do not use as medical advice.</p>