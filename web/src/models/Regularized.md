---
label: 2. Prediction
order: 2
---

## 2. Prediction - Regularized model
The previous model (fit) is good at describing data it has seen, but it does not learn to extrapolate. To make meaningful predictions, a model needs to identify and distinguish patterns (trends) from noise. The second model, presented here, therefore fits the data as before but in addition rewards **smoothness**: If the data show a linear trend, our model should assume that this line continues where the data runs out, rather than bending away immediately.


**Curvature**\
Say the risk of dying at 90 fell steadily for every decade of birth from 1900 to 1950. The Fit model is free to do anything after 1950: level off, drop sharply or rise again. Such bends are measured by the curvature: the second derivative of the risk, which is 0 for a straight line and grows the more sharply the line bends. We measure curvature across age, income and birth year, at {{maxent_points}} random points spread over all inputs, including regions where we have no data but would like to make predictions (*e.g.* the year 2050). Adding the curvature to the cross-entropy, weighed by a factor `λ`, gives the loss function

```
loss = −log P  +  λ × curvature
```

A larger `λ` gives straighter trends, at the cost of a slightly worse fit. An appropriate value should balance this tradeoff, which we test empirically using a `λ`-curve (see [Training](/vitacast/training/?model=regu#lcurve-box)). Adding a smoothness-term into the loss function is known as **regularization**.

If you would like to know how curvature is measured exactly, see the spoiler-box below.

<details>
<summary>How is the curvature computed?</summary>

The curvature is computed on the log-odds of dying, `L = log(p / (1 − p))`, not on the risk `p` itself. Mortality roughly doubles every 8 years of age (Gompertz law). On the log-odds scale this is a straight line, so the normal rise of risk with age is not penalized.

Take three points a step `δ` apart: `L(x − δ)`, `L(x)` and `L(x + δ)`. If the middle one lies on the straight line through the outer two, then `L(x + δ) − 2·L(x) + L(x − δ) = 0`. The further the middle one sits off that line, the larger this value becomes; divided by `δ²`, it is the second derivative. For example, log-odds of −3, −2 and −1 lie on a line (curvature 0), but −3, −2 and −2 do not: the line levels off.

Squaring makes bends upwards and downwards count alike, and makes sharp bends cost far more than gentle ones. Averaged over the inputs `j` (age, income and birth year), the random points `x` and all ages:

```
curvature = mean over j, x, age of  [ (L(x + δⱼ) − 2·L(x) + L(x − δⱼ)) / δⱼ² ]²
```

The step `δⱼ` is 10 years for age and half a standard deviation for income and birth year. Such wide steps measure the overall shape of a curve, not the small kinks every network of this kind has. Sex has only two values, so it cannot bend and is left free.

</details>
