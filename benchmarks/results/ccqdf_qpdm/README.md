# CCQDF and QPDM against classical baselines (simulated data)

Produced by `python benchmarks/ccqdf_qpdm_benchmark.py` (seed 0). All data are simulated. Paired sign-flip tests, Holm-adjusted p within each table.

## CCQDF hand-over decisions

Expected cost per decision (lower is better), 2,000 simulated test people; the classical policy fits a logistic success model on 500 simulated outcomes.

### Task: success depends on the context

| Policy | Mean cost | Hand over | Slow | Ask | Wait | Difference vs classical | Holm p |
|---|---|---|---|---|---|---|---|
| oracle | 0.847 | 0.24 | 0.09 | 0.68 | 0.00 | | |
| classical expected cost | 0.854 | 0.19 | 0.09 | 0.72 | 0.00 | | |
| CCQDF | 1.572 | 0.00 | 0.00 | 0.43 | 0.57 | +0.718 | 0.0010 |
| CCQDF, no interference | 1.464 | 0.00 | 0.00 | 0.54 | 0.46 | +0.610 | 0.0010 |
| CCQDF, channels reversed | 1.581 | 0.00 | 0.00 | 0.42 | 0.58 | +0.727 | 0.0010 |
| always ask | 1.000 | 0.00 | 0.00 | 1.00 | 0.00 | +0.146 | 0.0010 |

### Control: constant success chance

| Policy | Mean cost | Hand over | Slow | Ask | Wait | Difference vs classical | Holm p |
|---|---|---|---|---|---|---|---|
| oracle | 1.000 | 0.00 | 0.00 | 1.00 | 0.00 | | |
| classical expected cost | 1.000 | 0.00 | 0.00 | 1.00 | 0.00 | | |
| CCQDF | 1.572 | 0.00 | 0.00 | 0.43 | 0.57 | +0.572 | 0.0010 |
| CCQDF, no interference | 1.464 | 0.00 | 0.00 | 0.54 | 0.46 | +0.464 | 0.0010 |
| CCQDF, channels reversed | 1.581 | 0.00 | 0.00 | 0.42 | 0.58 | +0.581 | 0.0010 |
| always ask | 1.000 | 0.00 | 0.00 | 1.00 | 0.00 | +0.000 | 1.0000 |

**Result.** As ported, CCQDF never hands over and waits on more than half the decisions, so it costs far more than the fitted expected-cost policy (and more than always asking) on both the task and the control. Removing the interference term lowers its cost a little; reversing the channel order changes little. Its weights are hand-set engineering priors, not fitted to outcomes; fitting them is the obvious next step before any further claim.

## QPDM perception features

Log loss on 300 simulated test frames (ring-shaped boundary in three readings). The quadratic logistic regression has its L2 penalty chosen on a validation split; QPDM keeps its default training settings.

### Task: ring boundary

| Model | Log loss | Accuracy | Difference vs quadratic logistic | Holm p |
|---|---|---|---|---|
| logistic regression (raw readings) | 0.701 | 0.580 | +0.644 | 0.0007 |
| logistic regression (quadratic features) | 0.057 | 0.980 | | |
| QPDM classical features | 0.169 | 0.917 | +0.112 | 0.0007 |
| QPDM qiskit features | 0.098 | 0.980 | +0.041 | 0.0302 |

### Control: labels independent of the readings

| Model | Log loss | Accuracy | Difference vs quadratic logistic | Holm p |
|---|---|---|---|---|
| logistic regression (raw readings) | 0.699 | 0.473 | -0.002 | 1.0000 |
| logistic regression (quadratic features) | 0.701 | 0.483 | | |
| QPDM classical features | 0.704 | 0.487 | +0.003 | 1.0000 |
| QPDM qiskit features | 0.713 | 0.467 | +0.011 | 0.5339 |

**Result.** Both QPDM feature maps beat logistic regression on the raw readings, which cannot draw a ring, but the tuned quadratic logistic regression beats both of them on log loss. The circuit features beat the trigonometric features. On the control nothing beats chance.
