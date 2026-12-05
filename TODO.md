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

== Explore

== Model
 - It implements the maximum-entropy principle
   - H: It measures how well it describes *the datapoints*.
   - S: It measures the overall uncertainty of *the model*.
   - The loss is a weighted average of the two: L = H - TS. We will eventually find a good T empirically.

 - Instead of calculating loss on average-age numbers, we should be fitting the chance of still being alive. That is the cumulalitve distribution and it generates the probability distribution. 


== Training and pre-training
  - It should give a timestamp of the latest training session, for debugging.

== Validation
 - We want to have an entire page for evaluating the model performance. Sub-tabs for differrent metrics.
   - Confidence calibration: is the model well calibrated? Is it confident when its often right, and is it unsure when it is often wrong?
   - Accuracy: how well are the predictions on average?
   - Entropy: how well did we adhere to occam's razor?
   - Overfitting: is the model overfitting?
   - Resemblance to UN data. Does is reproduce known average values
     - UN data. (only validation dataset for now)


  - Self consistency: if i combine the known birth rates with the model's individual life expectancy predictions, i should end up at the known death rates.


== Visualization
  - ...

== Prediction
 - ...

== Testing
 - To speed up the process, we want to have a testing-mode that allows us to train on a smaller dataset.
