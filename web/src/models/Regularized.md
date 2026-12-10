---
label: Regularized
order: 2
---

## Description
This approach fits the data, but keeps the effect of each input small and smooth (regularization). An input (sex, income, birth year) only moves the predicted risk where the data pay for it; where the data say nothing, its effect fades instead of extrapolating a pattern. This protects the model against chasing noise, so it predicts better on people it has not seen. Age is left free: the age curve is learned from the data as it is.


## Minimizes
The cross-entropy (see CrossEnt), plus a penalty for input influence,
`loss = cross-entropy + λ × input influence`,
where
- `cross-entropy`: `float`\
  − log P, as in CrossEnt.
- `input influence`: `float`\
  How strongly the inputs move the risk: the squared change of the log-odds of the yearly risk when one input changes a little (sex: from female to male), averaged over all inputs and ages. Measured at {{maxent_points}} random points spread uniformly over the input space, including birth years up to 2050 that the forecasts need.
- `λ`: `float` (≥ 0)\
  Weighing factor that balances model fidelity (CrossEnt) and smoothness. Larger λ gives flatter effects of the inputs.


## Remarks
- Does not make the predictions wider by itself: it can still be confident about the age curve. MaxEnt+Regu adds the entropy reward on top.
- Identical to CrossEnt when λ = 0. The λ-curve on the [Compare](/vitacast/compare/) tab shows where flattening starts to cost; we use λ = 0.03.
