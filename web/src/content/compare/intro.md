## Which model is best?

Every network scored in the same three parts as the [Validation](/vitacast/validation/) tab
(click a row name for the details there). **Fit**: how well it matches the people it was trained
on. **Prediction**: data it has never seen: the {{n_test}} test people ({{deaths_test}} deaths)
and the official US numbers (UNWPP). **Assumption**: how wide its predictions are; wider =
assumes less. <b class="best-key">Bold green</b> = best in that row,
<b class="worst-key">bold red</b> = worst, if more than {{worst_gap}} off the best (↓ lower is
better, ↑ higher is better). One column per kind of network (see the [Models](/vitacast/model/)
tab): CrossEnt = trained on cross-entropy alone; MaxEnt = cross-entropy − T × entropy;
Regularized = cross-entropy + λ × input influence; MaxEnt+Regu = both terms. Each at its chosen
T and λ (hover a column name), motivated by the L-curves below.
