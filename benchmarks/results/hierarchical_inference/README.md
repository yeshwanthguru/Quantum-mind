# Hierarchical Bayesian inference against MAP partial pooling (simulated data)

Produced by `python benchmarks/hierarchical_inference_benchmark.py` (3 seeds × 12 simulated people per family; 4 chains × 1000 draws after 1000 warm-up). All data are simulated. Metric: expected log loss of one new answer under each true person model (lower is better). Paired sign-flip tests over people, Holm-corrected within each table.

## Task: 10 answers per condition (pooling should help)

| Family (model) | Per-person ML | MAP partial pooling | Hierarchical | ML − hier. (Holm p) | MAP − hier. (Holm p) | max R̂ params | max R̂ predictions | PPC p per seed |
|---|---|---|---|---|---|---|---|---|
| order effects (QuantumOrderModel) | 1.0516 | 0.9923 | 0.9596 | +0.0920 (0.010) | +0.0327 (0.051) | 11.44 | 1.19 | 0.67, 0.57, 0.67 |
| QLBN (one phase) | 0.6584 | 0.6554 | 0.6509 | +0.0074 (0.004) | +0.0045 (0.027) | 1.68 | 1.03 | 0.89, 0.76, 0.25 |
| dynamics (OpenSystemBelief) | 0.6395 | 0.6368 | 0.6255 | +0.0140 (0.487) | +0.0113 (0.487) | 2.71 | 1.22 | 0.59, 0.66, 0.48 |
| perception (QuantumZenoBistableModel) | 2.6527 | 2.6312 | 2.6227 | +0.0300 (0.051) | +0.0084 (0.487) | 1.02 | 1.03 | 0.42, 0.33, 0.36 |

## Control: 400 answers per condition (the data dominate)

| Family (model) | Per-person ML | MAP partial pooling | Hierarchical | ML − hier. (Holm p) | MAP − hier. (Holm p) | max R̂ params | max R̂ predictions | PPC p per seed |
|---|---|---|---|---|---|---|---|---|
| order effects (QuantumOrderModel) | 0.8295 | 0.8192 | 0.8220 | +0.0074 (1.000) | -0.0028 (0.034) | 101.75 | 15.58 | 0.32, 0.21, 0.00 |
| QLBN (one phase) | 0.6509 | 0.6509 | 0.6508 | +0.0000 (1.000) | +0.0000 (1.000) | 2.12 | 1.03 | 0.19, 0.77, 0.06 |
| dynamics (OpenSystemBelief) | 0.6015 | 0.6014 | 0.6015 | -0.0001 (1.000) | -0.0001 (1.000) | 3.89 | 1.09 | 0.49, 0.42, 0.53 |
| perception (QuantumZenoBistableModel) | 2.5099 | 2.5098 | 2.5099 | -0.0000 (1.000) | -0.0000 (1.000) | 109.07 | 1.01 | 0.09, 0.38, 0.85 |

## Reading

* With 10 answers per condition the hierarchical posterior has the lowest log loss in all four families. Against per-person maximum likelihood the gain is significant after correction for the order-effects model (0.092) and the QLBN (0.007); against MAP partial pooling only for the QLBN (0.0045; order effects 0.033, Holm p = 0.051).
* With 400 answers per condition the three methods agree to three decimals, as they should. The one difference (order effects, hierarchical 0.003 worse than MAP) comes with failed convergence.
* Convergence. Parameter R̂ is far above 1 for every family except the one-parameter perception model: the default designs do not identify all parameters (ridges), and angle parameters have periodic copies. Predictions are identified, and their R̂ is at most 1.22 in the task, but for the order-effects model with 400 answers it is 15.6 and one seed's posterior predictive p-value is 0.00: the chains sit in different modes. Use the hierarchical fit of `QuantumOrderModel` only with its diagnostics, and treat a large predictive R̂ as a failed fit.
* Posterior predictive p-values are otherwise between 0.06 and 0.89: no misfit is flagged when the fitted model is the generating model (which is the case here by construction).
