---
label: CrossEnt
order: 1
---

## Description
This approach maximizes the probability of observing the data, given the model (maximum likelihood). Hence, we obtain the model that is the least 'surprised' by the data. However, assumptions are not punished (Occam's Razor), so the model may become 'superstitious' (i.e. treat 'accidental data' as a true pattern).


## Minimizes
In neural networks, the likelihood is measured using cross-entropy,
`cross-entropy = − log P`,
where `P` is the probability assigned by the model to the outcome that actually happened.


## Remarks
- Sharpest where there are many data, and can be overconfident where there are few.
- Identical to MaxEnt with T = 0.