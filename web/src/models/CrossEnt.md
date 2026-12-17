---
label: 1. Fit
order: 1
---

## 1. Fit - Cross-Entropy model
The first model simply aims to describe the training data as accurately as possible. Of course, no model can predict with certainty when someone will die, so the best model is the one that is least 'surprised' by what happened. The best fit is thus obtained by maximizing the probability of observing the data, given the model (principle of maximum likelihood).


**Maximum likelihood**\
The network outputs `p`; the probability that a person dies within the year. Imagine the model estimates that `p = 10%` for a 90-year-old person, and that our survey includes two 90-year-old participants: one died, one survived. The likelihood of this outcome is `10% × (1 - 10%) = 0.09`. Generalizing this idea, the likelihood over *all* the data, `P`, is given by the product `P = P₁ × P₂ × …` (where `Pᵢ` is `p` if the person died, `1 − p` if they survived). A product of millions of numbers below 1 is impractically small, so we take its logarithm, which turns it into a sum: `log(P₁ × P₂ × …) = log P₁ + log P₂ + …`. Maximizing `log(P)` is the same as minimizing `-log(P)`, hence the loss function becomes:

```
loss = −log P
```

Which is known as the **Cross-Entropy**. In practice, the terms `-log Pᵢ` are added up over every year a person was followed, and then averaged over all people. Averaging rather than summing does not change which model fits best.