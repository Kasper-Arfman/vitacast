I'm building a large project to showcase my data-science skills (using Python).

you're going to help me build it step by step

== The goal ==
Model vitality (life expectancy) of individuals through other measurement parameters provided. To this end, we will combine multiple publicly-available datasets to train an AI model. We will visualize this data neatly, perhaps using PowerBI because every company seems to use it. Lastly, we will identify which 10 questions - when considered together - are the most predictive. Then we will use this to allow a user to calculate when they will likely die (and ideally the full distribution)

You are going to help me design it, but i will draft the key components

== User interface
 - The project will be a webpage, that I will ultimately be able to link into my website. There will be different tabs for different t asks.



== Data collection
 - We will need to request data from multiple sources. This data will not be the same, so we need to find a way how to handle that, yet still combine them.
 - Preferrably, this builds an ever-growing cloud-based database that I will query in the following steps
 - ChatGPT has suggested the following databases. We will begin only with free, public data that is continually growing.
   - NHANES
   - UK Biobank
   - Lifelines
   - HRS
   - SHARE
   - NHEFS
 - I have a Raspberry pi (not currently connected), which we could use if we need to continually harvest/scrape data

== Model
 - An AI model will be trained to predict mortality based on all of the other information available, correctly handling missing data.
 - It implements the maximum-entropy principle: it should only give high confidence scores when this is valid.

== Compute (training)
 - I would like to do the heavy-lifing on my personal computer, not pay for cloud-compute. I expect that only the training step will require much compute. The trained model will then be uploaded, i suppose, so the website can use it.

== Validation
 - We want to have an entire page for evaluating the model performance. Things to measure include
   - Confidence calibration: is the model well calibrated? Is it confident when its often right, and is it unsure when it is often wrong?
   - Accuracy: how well are the predictions on average?

== Visualization
  - Inspect what the model teaches us. Basically a bunch of interesting metrics on a dashboard. I suspect we want to use powerBI here. I'm not sure if that can be embedded in a website, or if we should switch to powerbi interely, or if we need some kind of hybrid approach.

== Prediction
 - We will need to run a statistical analysis to figure out which 10 questions we could ask that give the best predictions
 - This will need its own validation
 - This will need its own visualization
 - We need a user interface: the user can answer the 10 questions and discover his/her life expectancy.

== Testing
 - To speed up the process, we want to have a testing-mode that allows us to train on a smaller dataset.
