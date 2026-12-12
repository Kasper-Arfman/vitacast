---
label: 4. Combined
order: 4
---

## 4. Combined - Combined model
Prediction and Assumption each fix a different weakness of the Fit model: Regularization keeps trends straight, maximizing entropy keeps predictions wide where data are lacking. Neither does the other's job: a smooth model can still be overconfident, and a wide prediction may disregard trends in the data. The fourth model therefore applies both at once:

```
loss = − log P + λ × curvature − T × entropy
```

with `λ = 0.3` and `T = 0.01` chosen to match the (optimized) values of the earlier models.
