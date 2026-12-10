== User interface (Website)
 - The tabs should be ordered as follows
   - Data (previously called explore)
   - Models
     - The base model (pre-training). Explaining its goal, its architecture, etc.
     - The model variants (training), explaining their pro's and cons, and what makes them different.
   - Training
     - Pre-training
     - Training
   - Validation
   - Compare models
     - One table with individual scores for each KPI
       - Accuracy of predictions
       - Entropy of predictions
   - Predict
     - Individual Age
     - Population Age 
       - life expectancy versus calendar year (a copy also exists in validation)
       - life expectancy versus birth year

== Data collection
 - Gather as much as possible additional data, from varying sources
   - NHANES
   - UK Biobank
   - Lifelines
   - HRS
   - SHARE
   - NHEFS
 - For testing, let's artificiall remove sampling bias by taking the same number of samples from every database, and trying to get the most even sampling of the explored parameter space as possible.

== Data tab

== Explore

== Model
 - It implements the maximum-entropy principle
   - H: It measures how well it describes *the datapoints*.
   - S: It measures the overall uncertainty of *the model*.
   - The loss is a weighted average of the two: L = H - TS. We will eventually find a good T empirically.

 - Instead of calculating loss on average-age numbers, we should be fitting the chance of still being alive. That is the cumulalitve distribution and it generates the probability distribution. 

 - Many predictors: add a bunch of candidate inputs and measure which are strong and which are weak predictors (e.g. how much the test cross-entropy worsens without each one).

 - Period effects: year-specific shocks that hit everyone at once (the bumps in UNWPP's US deaths that the model can't see now).
   - Add calendar-year predictors, looked up by calendar year = birth year + age:
     - Epidemics: flu-season severity (e.g. CDC flu burden estimates, excess deaths), COVID-19 (2020-2023), HIV (1990s), opioid deaths.
     - Weather: heat waves and cold spells (e.g. NOAA temperature extremes per year, or per state if the surveys have location).
   - Caveat: to forecast, these must be known for the future too. So: use them to explain the past, and for scenarios ("a bad flu year"), not as known future inputs.
   - Uncertainty band for forecasts: measure how far UNWPP's yearly deaths scatter around a smooth trend (only our own data), and show that as the "typical good/bad year" range.



The number of deaths this year is equal to
  - the convolution of last year's demographic and their mortality rate.
  - the convolution of two-years-ago's demographic and their mortality rates.
  - etc.

So if we simulate the population using known birth rates, we should get 


So we can write a function: step_one_year, which inputs a demographic, birth numbers and mortality rates, and outputs a new demographic. We can then test if expected deaths match the real deaths.






Forecasting:   if you are x years old on calendar year y, then your chance of dying is p


Explaining historical data: ...









== Training and pre-training
  - It should give a timestamp of the latest training session, for debugging.
  - In fit fidelity, the model should consider all of the following.
    - individular data. Individuals tracked over time, have a certain probability of death.
    - the full survival curves. Average mortality rates

== Validation
 - We want to have an entire page for evaluating the model performance. Sub-tabs for differrent metrics.
   - Confidence calibration: is the model well calibrated? Is it confident when its often right, and is it unsure when it is often wrong?
   - Accuracy: how well are the predictions on average?
   - Entropy: how well did we adhere to occam's razor?
   - Overfitting: is the model overfitting?
   - Resemblance to UN data. Does is reproduce known average values
     - UN data. (only validation dataset for now)


  - Self consistency: if i combine the known birth rates with the model's individual life expectancy predictions, i should end up at the known death rates.
    - Birth rates
    - Population growth


== Visualization
  - ...

== Prediction
 - ...

== Testing
 - To speed up the process, we want to have a testing-mode that allows us to train on a smaller dataset.
