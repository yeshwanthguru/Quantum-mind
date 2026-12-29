# Repeated judgements: whole answer sequences and better designs

Produced by `python benchmarks/repeated_judgement_paths_benchmark.py`. Real data: Yearsley, J. M., & Pothos, E. M. (2016). Zeno's paradox in decision-making. Proc. R. Soc. B, 283, 20160291. Data: https://doi.org/10.5061/dryad.n0k69 (CC0) (424 and 516 people). The analyses of the real data are exploratory: the test and the model set were settled after looking at them, and the two chains were added last.

## Does answering change people? (real data, no model)

People asked for the first time after piece *t* against people asked before; share answering "guilty".

| t | exp. 1: first / asked before | exp. 2: first / asked before | difference | p | Holm p |
|---|---|---|---|---|---|
| 2 | 0.070 (71) / 0.094 (64) | 0.062 (81) / 0.041 (73) | +0.000 | 0.8902 | 1.0000 |
| 3 | 0.043 (70) / 0.125 (64) | 0.105 (95) / 0.055 (73) | -0.008 | 0.8355 | 1.0000 |
| 4 | 0.164 (73) / 0.111 (135) | 0.148 (88) / 0.110 (154) | +0.045 | 0.1634 | 0.6538 |
| 6 | 0.254 (71) / 0.141 (205) | 0.258 (89) / 0.149 (249) | +0.111 | 0.0011 | 0.0057 |
| 12 | 0.480 (75) / 0.367 (349) | 0.344 (90) / 0.369 (426) | +0.038 | 0.3677 | 1.0000 |

## Fits to whole sequences (real data)

| model | kind | k | exp. 1 log-lik | exp. 1 AIC | exp. 2 log-lik | exp. 2 AIC | summed AIC |
|---|---|---|---|---|---|---|---|
| MarkovSwitching | classical | 2 | -549.78 | 1103.6 | -622.67 | 1249.3 | 2352.9 |
| UndisturbedAccumulator | classical | 3 | -563.52 | 1133.0 | -646.71 | 1299.4 | 2432.5 |
| CommitmentAccumulator | classical | 4 | -558.56 | 1125.1 | -636.50 | 1281.0 | 2406.1 |
| GainLossAccumulator | classical | 4 | -562.42 | 1132.8 | -642.60 | 1293.2 | 2426.1 |
| ResetChain | classical | 3 | -541.80 | 1089.6 | -618.93 | 1243.9 | 2333.5 (lowest) |
| WeakMeasurementQubit | quantum-like | 3 | -566.61 | 1139.2 | -653.15 | 1312.3 | 2451.5 |
| BoundedRotationQubit | collapse, not unitary | 3 | -557.07 | 1120.1 | -653.26 | 1312.5 | 2432.6 |

## The same with an evidence discount (one more parameter)

| model | kind | k | exp. 1 log-lik | exp. 1 AIC | exp. 2 log-lik | exp. 2 AIC | summed AIC |
|---|---|---|---|---|---|---|---|
| MarkovSwitching | classical | 3 | -549.82 | 1105.6 | -622.68 | 1251.4 | 2357.0 |
| UndisturbedAccumulator | classical | 4 | -563.55 | 1135.1 | -646.71 | 1301.4 | 2436.5 |
| CommitmentAccumulator | classical | 5 | -558.58 | 1127.2 | -634.88 | 1279.8 | 2406.9 |
| GainLossAccumulator | classical | 5 | -562.44 | 1134.9 | -641.97 | 1293.9 | 2428.8 |
| ResetChain | classical | 4 | -541.81 | 1091.6 | -615.95 | 1239.9 | 2331.5 (lowest) |
| WeakMeasurementQubit | quantum-like | 4 | -554.41 | 1116.8 | -625.01 | 1258.0 | 2374.8 |
| BoundedRotationQubit | collapse, not unitary | 4 | -554.32 | 1116.6 | -639.76 | 1287.5 | 2404.2 |

Without the people who failed a comprehension question, summed AIC: MarkovSwitching 2274.3, ResetChain 2254.6, WeakMeasurementQubit 2297.0.

## Do questions slow the switch? (real data)

Likelihood-ratio tests in the reset chain: shape = 1 is no slowing, and a projective qubit is close to shape = 2.

| experiment | discount | fitted shape | p, shape = 1 | p, shape = 2 |
|---|---|---|---|---|
| 1 | no | 1.11 | 0.250 | 1.4e-18 |
| 2 | no | 1.13 | 0.156 | 1.5e-20 |
| 1 | yes | 1.11 | 0.243 | 8.8e-08 |
| 2 | yes | 1.49 | 0.005 | 1.8e-02 |

## Absolute fit (real data)

Parametric bootstrap of G-squared, 400 samples, refitted. A small p means that the model misses structure.

| model | exp. 1 G2 | exp. 1 p | exp. 2 G2 | exp. 2 p |
|---|---|---|---|---|
| MarkovSwitching | 135.4 | 0.0050 | 84.3 | 0.2170 |
| ResetChain | 119.5 | 0.0150 | 70.9 | 0.6035 |
| WeakMeasurementQubit | 144.7 | 0.0025 | 89.0 | 0.2494 |

## Predicting the other experiment (real data)

Log loss per person of the whole sequence, each model in its better version; a negative difference favours the first model.

|  | MarkovSwitching | UndisturbedAccumulator | CommitmentAccumulator | GainLossAccumulator | ResetChain | WeakMeasurementQubit | BoundedRotationQubit |
|---|---|---|---|---|---|---|---|
| fit 1, predict 2 | 1.2081 | 1.2551 | 1.2364 | 1.2486 | 1.2008 | 1.2205 | 1.2458 |
| fit 2, predict 1 | 1.2981 | 1.3310 | 1.3206 | 1.3299 | 1.2914 | 1.3165 | 1.3121 |

|  | comparison | difference | p | Holm p |
|---|---|---|---|---|
| fit 1, predict 2 | WeakMeasurementQubit - MarkovSwitching | +0.0124 | 0.3966 | 1.0000 |
| fit 1, predict 2 | WeakMeasurementQubit - ResetChain | +0.0197 | 0.1056 | 0.7391 |
| fit 1, predict 2 | ResetChain - MarkovSwitching | -0.0073 | 0.1616 | 0.9659 |
| fit 1, predict 2 | CommitmentAccumulator - UndisturbedAccumulator | -0.0186 | 0.0031 | 0.0248 |
| fit 2, predict 1 | WeakMeasurementQubit - MarkovSwitching | +0.0184 | 0.3919 | 1.0000 |
| fit 2, predict 1 | WeakMeasurementQubit - ResetChain | +0.0251 | 0.1610 | 0.9659 |
| fit 2, predict 1 | ResetChain - MarkovSwitching | -0.0067 | 0.4555 | 1.0000 |
| fit 2, predict 1 | CommitmentAccumulator - UndisturbedAccumulator | -0.0103 | 0.3373 | 1.0000 |

## Person-level measurement strength (real data)

Letting the commitment strength differ between people adds one parameter.

| experiment | gain in log-likelihood | fitted sd of kappa |
|---|---|---|
| 1 | 1.63 | 0.131 |
| 2 | 0.31 | 0.086 |

## Can the original design tell the models apart? (simulated)

24 simulated repeats of experiment 2 (516 people) per true model; share in which each model has the lowest AIC. MarkovSwitching and UndisturbedAccumulator are the controls.

| true model | MarkovSwitching | UndisturbedAccumulator | CommitmentAccumulator | GainLossAccumulator | ResetChain | WeakMeasurementQubit | BoundedRotationQubit |
|---|---|---|---|---|---|---|---|
| MarkovSwitching | 92% | 0% | 0% | 0% | 8% | 0% | 0% |
| UndisturbedAccumulator | 0% | 75% | 17% | 8% | 0% | 0% | 0% |
| CommitmentAccumulator | 0% | 0% | 42% | 58% | 0% | 0% | 0% |
| GainLossAccumulator | 0% | 0% | 46% | 54% | 0% | 0% | 0% |
| ResetChain | 17% | 0% | 0% | 0% | 83% | 0% | 0% |
| WeakMeasurementQubit | 0% | 0% | 0% | 0% | 0% | 100% | 0% |
| BoundedRotationQubit | 0% | 0% | 0% | 0% | 0% | 0% | 100% |

## A design that separates the best classical and the best quantum-like model (simulated)

ResetChain against WeakMeasurementQubit. Smallest evidence 0.0434 nats per person; no design in the candidate set can exceed 0.0453.

| ask after piece | share of people |
|---|---|
| 6, 7, 12 | 68% |
| 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 | 19% |
| 10, 11, 12 | 13% |

| design | answers used | true model | parameters from exp. | nats per person | people for 90%, approx. |
|---|---|---|---|---|---|
| original | all | ResetChain | 2 | 0.0227 | 136 |
| original | last | ResetChain | 2 | 0.0000 | 331,238 |
| original | all | ResetChain | 1 | 0.0390 | 85 |
| original | last | ResetChain | 1 | 0.0000 | 2,977,098 |
| original | all | WeakMeasurementQubit | 2 | 0.0243 | 139 |
| original | last | WeakMeasurementQubit | 2 | 0.0000 | 450,738 |
| original | all | WeakMeasurementQubit | 1 | 0.0417 | 85 |
| original | last | WeakMeasurementQubit | 1 | 0.0000 | cannot be told apart |
| optimised | all | ResetChain | 2 | 0.0439 | 72 |
| optimised | last | ResetChain | 2 | 0.0000 | cannot be told apart |
| optimised | all | ResetChain | 1 | 0.0507 | 62 |
| optimised | last | ResetChain | 1 | 0.0000 | cannot be told apart |
| optimised | all | WeakMeasurementQubit | 2 | 0.0469 | 51 |
| optimised | last | WeakMeasurementQubit | 2 | 0.0000 | cannot be told apart |
| optimised | all | WeakMeasurementQubit | 1 | 0.0617 | 41 |
| optimised | last | WeakMeasurementQubit | 1 | 0.0000 | cannot be told apart |

Check by simulation with whole sequences: both models refitted to each simulated study, higher likelihood wins.

| design | true model | people | correct |
|---|---|---|---|
| original | ResetChain | 50 | 84 of 100 |
| original | ResetChain | 100 | 87 of 100 |
| original | ResetChain | 200 | 96 of 100 |
| original | ResetChain | 400 | 100 of 100 |
| original | WeakMeasurementQubit | 50 | 65 of 100 |
| original | WeakMeasurementQubit | 100 | 87 of 100 |
| original | WeakMeasurementQubit | 200 | 87 of 100 |
| original | WeakMeasurementQubit | 400 | 100 of 100 |
| optimised | ResetChain | 50 | 87 of 100 |
| optimised | ResetChain | 100 | 97 of 100 |
| optimised | ResetChain | 200 | 100 of 100 |
| optimised | ResetChain | 400 | 100 of 100 |
| optimised | WeakMeasurementQubit | 50 | 79 of 100 |
| optimised | WeakMeasurementQubit | 100 | 90 of 100 |
| optimised | WeakMeasurementQubit | 200 | 100 of 100 |
| optimised | WeakMeasurementQubit | 400 | 100 of 100 |

## When asking changes the person: should a robot ask? (simulated)

Mean cost over beliefs from 0.01 to 0.99. *Passive* ignores the change; *reactive* includes it. The first row is the control.

| up | down | never ask | always ask | passive | reactive | wrong sign | decisions changed |
|---|---|---|---|---|---|---|---|
| 0.00 | 0.00 | 0.947 | 0.655 | 0.583 | 0.583 | 0.583 | 0% |
| 0.00 | 0.10 | 0.947 | 0.816 | 0.688 | 0.680 | 0.691 | 7% |
| 0.00 | 0.30 | 0.947 | 1.107 | 0.898 | 0.810 | 1.023 | 16% |
| 0.10 | 0.00 | 0.947 | 0.816 | 0.688 | 0.680 | 0.691 | 7% |
| 0.30 | 0.00 | 0.947 | 1.107 | 0.898 | 0.810 | 1.023 | 16% |
| 0.15 | 0.15 | 0.947 | 1.142 | 0.898 | 0.840 | 0.840 | 24% |

With the effect estimated from a randomised ask / no-ask trial:

| up | down | people in trial | change in cost vs passive | trials where it is worse |
|---|---|---|---|---|
| 0.00 | 0.00 | 40 | +0.0176 | 66% |
| 0.00 | 0.00 | 100 | +0.0062 | 66% |
| 0.00 | 0.00 | 400 | +0.0014 | 63% |
| 0.00 | 0.00 | 1600 | +0.0004 | 60% |
| 0.00 | 0.10 | 40 | +0.0183 | 41% |
| 0.00 | 0.10 | 100 | +0.0009 | 23% |
| 0.00 | 0.10 | 400 | -0.0065 | 3% |
| 0.00 | 0.10 | 1600 | -0.0081 | 0% |
| 0.00 | 0.30 | 40 | -0.0580 | 6% |
| 0.00 | 0.30 | 100 | -0.0733 | 1% |
| 0.00 | 0.30 | 400 | -0.0830 | 0% |
| 0.00 | 0.30 | 1600 | -0.0862 | 0% |

## Contextuality of the bundled question-order data (real data, 96 people)

Delta C = 0.000, 95% bootstrap interval -0.583 to 0.333 (above 0 would be contextual); direct influence 0.167. No support for contextuality.
