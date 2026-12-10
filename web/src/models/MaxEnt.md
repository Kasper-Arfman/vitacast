---
label: MaxEnt
order: 3
---

## Description
This approach fits the data, but stays as unsure as the data allow (maximum entropy). The model only becomes confident where the data pay for it; where the data say nothing, the predicted age at death stays wide instead of extrapolating a pattern with confidence. Assumptions are thus punished (Occam's Razor), which protects the model against 'superstition'.


## Minimizes
The cross-entropy (see CrossEnt), minus a reward for uncertainty,
`loss = cross-entropy − T × entropy`,
where
- `cross-entropy`: `float`\
  − log P, as in CrossEnt.
- `entropy`: `float`\
  Spread of the predicted age distribution. If the value is large, it means that the model does not make many strong assumptions. Entropy is measured at {{maxent_points}} random points spread uniformly over the input space (i.e. unaffected by sampling bias).
- `T`: `float` (≥ 0)\
  Weighing factor that balances model fidelity (CrossEnt) and model smoothness (entropy). Larger T gives wider predictions.

## Remarks
- Slightly worse cross-entropy on the training data, in exchange for wider, more honest predictions where data are lacking. The T-curve on the [Compare](/vitacast/compare/) tab weighs whether that is worth it; we use T = 0.01.
- Identical to CrossEnt when T = 0.
- Stopping and model selection use the same loss on the training data, with the entropy at one fixed set of random points.
