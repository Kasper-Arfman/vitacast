---
label: 3. Assumption
order: 3
---

## 3. Assumption - Maximum-Entropy model
One of the most fundamental principles in science is Occam's razor: it says one should prefer the explanation that makes the least assumptions. The previous models do not follow this principle. As a consequence, they can become superstitious, treating every pattern in the data as a real trend. Instead, we want our model to be skeptical, and only accept a pattern when the data allow no other explanation. But how do you count assumptions when your model is a neural network?

**Quantifying assumptions**\
Not only the *number* of assumptions matters, but also their *strength*, so it is the overall strength of the assumptions that we need to measure. Our model outputs probabilities, so let's take the example of rolling a die. The die has six possible outcomes, but we don't know whether they are equally likely. Without any other knowledge, what should you assume about these probabilities? If you expect equal probabilities, you have certainly made an assumption, namely that the die is fair. However, any other distribution counts as an even stronger assumption! You could, for instance, believe that the most likely outcome is six. But as far as you know, the die may just as well be loaded towards a five or a three. So even if you knew for a fact that the die is loaded, it would be unjustified to single out the six. The same logic goes for every face, so equal probabilities are the only reasonable assumption.

**Information entropy as the quantifier**\
The above example illustrates that the strength of a model's assumptions can be measured by the **uncertainty of its predictions**: a broad probability distribution (*e.g.* a fair die) is a weaker assumption than a narrow one (*e.g.* always a six). The uncertainty of a probability distribution is measured by its information entropy (see details below). The third model (shown here) therefore subtracts it from the loss of the Fit model:

```
loss = −log P  −  T × entropy
```

The factor `T` balances fit accuracy against prediction uncertainty: a larger `T` gives wider predictions. We settled on `T = 0.01`, chosen using a T-curve (see [Training](/vitacast/training/?model=maxent#lcurve-box)).

If you would like to know how the entropy is measured exactly, see the spoiler-box below.

<details>
<summary>How is the entropy computed?</summary>

The formula for information entropy is

```
entropy = −Σ P·log P
```

You can interpret this formula as the **average surprise** of the outcome. We already saw on the [Fit tab](/vitacast/model/#fit) that the surprise of an outcome with probability `P` is `−log P`. To help convince you of this fact, say the probability that a person dies this year is `P = 0.01`. Then you won't be surprised if they survive (`−log 0.99 ≈ 0.01`), but you will be if they die (`−log 0.01 ≈ 4.6`). Most of the time (99%) the surprise is almost zero; only rarely (1%) is it large. The average surprise is thus

```
entropy = 0.99·-log 0.99 + 0.01·-log 0.01 ≈ 0.056
```

A model with a large entropy is uncertain about what will happen: it expects to be surprised often. Preferring a model with a larger entropy is the mathematical equivalent of **skepticism**, as becomes clear from the following example. Say you roll a die a number of times, and every roll shows a six. The Fit model will believe `P(six) = 100%` already after a single roll. Maximum entropy alone would ignore the rolls and keep `P(six) = 1/6`. Our loss weighs the two. With `T = 1` (for illustration), the model believes:

| Sixes in a row | Model 1: P(six) | MaxEnt model (`T = ∞`): P(six) | MaxEnt model (`T = 1`): P(six) |
|---:|---:|---:|---:|
| 0 | any | 17% | 17% |
| 1 | 100% | 17% | 55% |
| 2 | 100% | 17% | 75% |
| 3 | 100% | 17% | 87% |
| 5 | 100% | 17% | 97% |
| 10 | 100% | 17% | ~100% |

The skeptical model only becomes confident as the evidence piles up.
</details>
