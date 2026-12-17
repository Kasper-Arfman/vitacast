---
label: 2. Prediction
order: 2
---

## 2. Prediction - Regularized model
The previous model (fit) is good at describing data it has seen, but it does not learn to interpolate or extrapolate. To make meaningful predictions, a model needs to identify and distinguish patterns (trends) from noise. The second model, presented here, therefore fits the data as before but in addition rewards **smoothness**: If the data show a linear trend, our model should assume that this line continues where the data runs out, rather than bending away immediately.


**Curvature**\
Say the risk of dying at 90 fell steadily for every decade of birth from 1900 to 1950. The Fit model is free to do anything after 1950: level off, drop sharply or rise again. Such bends are measured by the curvature: the second derivative of the risk, which is 0 for a straight line and grows the more sharply the line bends. We measure curvature across age, income and birth year, at {{maxent_points}} random points spread over all inputs, including regions where we have no data but would like to make predictions (*e.g.* the year 2050). Adding the curvature to the cross-entropy, weighed by a factor `λ`, gives the loss function

```
loss = −log P  +  λ × curvature
```

A larger `λ` gives straighter trends, at the cost of a slightly worse fit. An appropriate value should balance this tradeoff, which we test empirically using a `λ`-curve (see [Training](/vitacast/training/?model=regu#lcurve-box)). Adding a smoothness-term into the loss function is known as **regularization**.

If you would like to know how curvature is measured exactly, see the spoiler-box below.

<details>
<summary>How is the curvature computed?</summary>

Suppose we want to measure the curvature of a function `f(x)`. We can do this using three points a step `δ` apart: `f(x − δ)`, `f(x)` and `f(x + δ)`. If the middle one lies on the straight line through the outer two, then `f(x + δ) − 2·f(x) + f(x − δ) = 0`. The further the middle one sits off that line, the larger this value becomes. To measure curvature in a way that does not depend on the choice of `δ`, we further need to divide by `δ²`. Hence, we end up with the following expression for the curvature:

```
curvature = [ (f(x + δ) − 2·f(x) + f(x − δ)) / δ² ]²
```

Squaring makes bends upwards and downwards count alike, and makes sharp bends cost far more than gentle ones.

</details>
