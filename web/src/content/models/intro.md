## One shared network structure...
All models share the same network architecture. It takes a person's age, birth year, sex and income, and estimates the probability that they die within the next year. Chaining these yearly risks across ages gives the full age-at-death distribution shown in [Forecast](/vitacast/).

{{diagram}}

<p class="note">{{inputs}} inputs → {{hidden}} → {{hidden}} → 1, fully connected, with ReLU between the layers and a sigmoid on the output; {{parameters}} parameters. Inputs are standardised; birth year + age = calendar year; income is household income as a multiple of the poverty line (0–5).</p>

When an input parameter is not known (or not provided), the network uses a range of possible values and the outcomes are averaged, weighted by how common each value is in the population.

## ... four different models
Our four models share their structure but behave differently, because each is trained for a different objective (loss function), as indicated below:
