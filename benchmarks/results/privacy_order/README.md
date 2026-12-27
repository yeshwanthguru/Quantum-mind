# Question-order models on a small real order experiment (privacy judgements)

Produced by `python benchmarks/privacy_order_benchmark.py`. Real data: Gotawat, A., & Bhansali, H. (2026). Data and analysis code for "Order Effects and Structural Symmetry in Privacy-Related Economic Judgments: An Experimental Test of a Quantum-Like Account" [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25315960 (CC BY 4.0). 96 people (48 per order).

A: trust technology companies with personal data. B: willing to pay for a privacy-guaranteeing platform.

| Order | yes-yes | yes-no | no-yes | no-no | first "yes" | second "yes" |
|---|---|---|---|---|---|---|
| AB | 2 | 9 | 15 | 22 | 0.229 | 0.354 |
| BA | 5 | 11 | 9 | 23 | 0.333 | 0.292 |

QQ equality (every projective model predicts 0): q = 0.083, z = 0.82, p = 0.411.

| Model | k | log-lik | AIC | BIC | leave-one-out log loss | vs Bayes: difference | p | Holm p |
|---|---|---|---|---|---|---|---|---|
| BayesOrderModel | 3 | -116.52 | 239.04 | 246.73 | 1.2464 | – | – | – |
| QuantumOrderModel | 3 | -120.83 | 247.66 | 255.35 | 1.3176 | +0.0713 | 0.061 | 0.246 |
| QuantumOrderModel4D | 4 | -116.40 | 240.79 | 251.05 | 1.2603 | +0.0140 | 0.266 | 0.447 |
| AnchoringOrderModel | 4 | -116.03 | 240.05 | 250.31 | 1.2635 | +0.0171 | 0.149 | 0.447 |
| SaturatedOrderModel | 6 | -115.53 | 243.07 | 258.46 | 1.2736 | +0.0272 | 0.190 | 0.447 |

Control (order labels shuffled, 200 times): fraction in which a model beats the Bayes model by AIC: QuantumOrderModel 0.095, QuantumOrderModel4D 0.285, AnchoringOrderModel 0.175.

## Reading

* No order effect is detectable in these 96 people. "Yes" to the trust question: 0.229 asked first, 0.292 asked second; to paying: 0.333 first, 0.354 second. The order-free Bayes model has the lowest AIC and BIC, and no order model predicts held-out people better than it. The QQ equality is not rejected, so the data do not rule out projective models either.
* The shuffled-order control shows how often a model with order effects beats the Bayes model by AIC through chance alone (up to 28.5% of shuffles for the 4D model): an AIC win on data of this size would be weak evidence.
* With 48 people per order this experiment can only detect large effects; it is a test of the tooling on real order data, not evidence for or against quantum-like accounts. The QuantumOrderModel4D with phi = 0 is the Bayes model exactly (the ablation).
