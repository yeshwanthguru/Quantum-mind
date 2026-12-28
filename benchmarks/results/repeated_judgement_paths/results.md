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
| MarkovSwitching | classical | 2 | -550.54 | 1105.1 | -623.08 | 1250.2 | 2355.2 |
| UndisturbedAccumulator | classical | 3 | -567.55 | 1141.1 | -650.53 | 1307.1 | 2448.2 |
| CommitmentAccumulator | classical | 4 | -561.55 | 1131.1 | -638.88 | 1285.8 | 2416.9 |
| GainLossAccumulator | classical | 4 | -566.12 | 1140.2 | -645.75 | 1299.5 | 2439.7 |
| ResetChain | classical | 3 | -543.30 | 1092.6 | -619.79 | 1245.6 | 2338.2 (lowest) |
| WeakMeasurementQubit | quantum-like | 3 | -570.34 | 1146.7 | -657.91 | 1321.8 | 2468.5 |
| BoundedRotationQubit | collapse, not unitary | 3 | -557.67 | 1121.3 | -652.40 | 1310.8 | 2432.1 |

## The same with an evidence discount (one more parameter)

| model | kind | k | exp. 1 log-lik | exp. 1 AIC | exp. 2 log-lik | exp. 2 AIC | summed AIC |
|---|---|---|---|---|---|---|---|
| MarkovSwitching | classical | 3 | -550.58 | 1107.2 | -623.08 | 1252.2 | 2359.3 |
| UndisturbedAccumulator | classical | 4 | -567.57 | 1143.1 | -650.53 | 1309.1 | 2452.2 |
| CommitmentAccumulator | classical | 5 | -561.56 | 1133.1 | -637.15 | 1284.3 | 2417.4 |
| GainLossAccumulator | classical | 5 | -566.13 | 1142.3 | -645.07 | 1300.1 | 2442.4 |
| ResetChain | classical | 4 | -543.32 | 1094.6 | -617.59 | 1243.2 | 2337.8 (lowest) |
| WeakMeasurementQubit | quantum-like | 4 | -558.67 | 1125.3 | -631.08 | 1270.2 | 2395.5 |
| BoundedRotationQubit | collapse, not unitary | 4 | -556.05 | 1120.1 | -642.35 | 1292.7 | 2412.8 |

Without the people who failed a comprehension question, summed AIC: MarkovSwitching 2276.3, ResetChain 2260.2, WeakMeasurementQubit 2316.3.

## Do questions slow the switch? (real data)

Likelihood-ratio tests in the reset chain: shape = 1 is no slowing, and a projective qubit is close to shape = 2.

| experiment | discount | fitted shape | p, shape = 1 | p, shape = 2 |
|---|---|---|---|---|
| 1 | no | 1.09 | 0.369 | 8.8e-20 |
| 2 | no | 1.11 | 0.225 | 1.2e-21 |
| 1 | yes | 1.09 | 0.361 | 2.5e-09 |
| 2 | yes | 1.39 | 0.016 | 1.2e-03 |

## Absolute fit (real data)

Parametric bootstrap of G-squared, 400 samples, refitted. A small p means that the model misses structure.

| model | exp. 1 G2 | exp. 1 p | exp. 2 G2 | exp. 2 p |
|---|---|---|---|---|
| MarkovSwitching | 136.9 | 0.0025 | 85.1 | 0.1796 |
| ResetChain | 122.5 | 0.0100 | 74.1 | 0.5511 |
| WeakMeasurementQubit | 153.2 | 0.0025 | 101.1 | 0.0748 |

## Predicting the other experiment (real data)

Log loss per person of the whole sequence, each model in its better version; a negative difference favours the first model.

|  | MarkovSwitching | UndisturbedAccumulator | CommitmentAccumulator | GainLossAccumulator | ResetChain | WeakMeasurementQubit | BoundedRotationQubit |
|---|---|---|---|---|---|---|---|
| fit 1, predict 2 | 1.2089 | 1.2624 | 1.2411 | 1.2546 | 1.2024 | 1.2317 | 1.2515 |
| fit 2, predict 1 | 1.2999 | 1.3404 | 1.3277 | 1.3386 | 1.2936 | 1.3266 | 1.3173 |

|  | comparison | difference | p | Holm p |
|---|---|---|---|---|
| fit 1, predict 2 | WeakMeasurementQubit - MarkovSwitching | +0.0228 | 0.1358 | 0.6789 |
| fit 1, predict 2 | WeakMeasurementQubit - ResetChain | +0.0293 | 0.0280 | 0.1960 |
| fit 1, predict 2 | ResetChain - MarkovSwitching | -0.0065 | 0.1840 | 0.7359 |
| fit 1, predict 2 | CommitmentAccumulator - UndisturbedAccumulator | -0.0213 | 0.0019 | 0.0152 |
| fit 2, predict 1 | WeakMeasurementQubit - MarkovSwitching | +0.0267 | 0.2482 | 0.7445 |
| fit 2, predict 1 | WeakMeasurementQubit - ResetChain | +0.0330 | 0.0802 | 0.4812 |
| fit 2, predict 1 | ResetChain - MarkovSwitching | -0.0063 | 0.4469 | 0.7445 |
| fit 2, predict 1 | CommitmentAccumulator - UndisturbedAccumulator | -0.0127 | 0.2762 | 0.7445 |

## Person-level measurement strength (real data)

Letting the commitment strength differ between people adds one parameter.

| experiment | gain in log-likelihood | fitted sd of kappa |
|---|---|---|
| 1 | 1.54 | 0.126 |
| 2 | 0.31 | 0.090 |

## Can the original design tell the models apart? (simulated)

24 simulated repeats of experiment 2 (516 people) per true model; share in which each model has the lowest AIC. MarkovSwitching and UndisturbedAccumulator are the controls.

| true model | MarkovSwitching | UndisturbedAccumulator | CommitmentAccumulator | GainLossAccumulator | ResetChain | WeakMeasurementQubit | BoundedRotationQubit |
|---|---|---|---|---|---|---|---|
| MarkovSwitching | 96% | 0% | 0% | 0% | 4% | 0% | 0% |
| UndisturbedAccumulator | 0% | 88% | 12% | 0% | 0% | 0% | 0% |
| CommitmentAccumulator | 0% | 0% | 79% | 21% | 0% | 0% | 0% |
| GainLossAccumulator | 0% | 8% | 29% | 62% | 0% | 0% | 0% |
| ResetChain | 17% | 0% | 0% | 0% | 83% | 0% | 0% |
| WeakMeasurementQubit | 0% | 0% | 0% | 0% | 0% | 100% | 0% |
| BoundedRotationQubit | 0% | 0% | 0% | 0% | 0% | 0% | 100% |

## A design that separates the best classical and the best quantum-like model (simulated)

ResetChain against WeakMeasurementQubit. Smallest evidence 0.0490 nats per person; no design in the candidate set can exceed 0.0514.

| ask after piece | share of people |
|---|---|
| 5, 6, 12 | 56% |
| 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 | 24% |
| 10, 11, 12 | 20% |

| design | answers used | true model | parameters from exp. | nats per person | people for 90%, approx. |
|---|---|---|---|---|---|
| original | all | ResetChain | 2 | 0.0316 | 125 |
| original | last | ResetChain | 2 | 0.0000 | 2,056,100 |
| original | all | ResetChain | 1 | 0.0456 | 75 |
| original | last | ResetChain | 1 | 0.0000 | cannot be told apart |
| original | all | WeakMeasurementQubit | 2 | 0.0267 | 135 |
| original | last | WeakMeasurementQubit | 2 | 0.0000 | 557,978 |
| original | all | WeakMeasurementQubit | 1 | 0.0437 | 83 |
| original | last | WeakMeasurementQubit | 1 | 0.0000 | 325,165 |
| optimised | all | ResetChain | 2 | 0.0494 | 63 |
| optimised | last | ResetChain | 2 | 0.0000 | cannot be told apart |
| optimised | all | ResetChain | 1 | 0.0611 | 54 |
| optimised | last | ResetChain | 1 | 0.0000 | cannot be told apart |
| optimised | all | WeakMeasurementQubit | 2 | 0.0537 | 52 |
| optimised | last | WeakMeasurementQubit | 2 | 0.0000 | cannot be told apart |
| optimised | all | WeakMeasurementQubit | 1 | 0.0734 | 37 |
| optimised | last | WeakMeasurementQubit | 1 | 0.0000 | cannot be told apart |

Check by simulation with whole sequences: both models refitted to each simulated study, higher likelihood wins.

| design | true model | people | correct |
|---|---|---|---|
| original | ResetChain | 50 | 84 of 100 |
| original | ResetChain | 100 | 93 of 100 |
| original | ResetChain | 200 | 100 of 100 |
| original | ResetChain | 400 | 98 of 100 |
| original | WeakMeasurementQubit | 50 | 63 of 100 |
| original | WeakMeasurementQubit | 100 | 75 of 100 |
| original | WeakMeasurementQubit | 200 | 94 of 100 |
| original | WeakMeasurementQubit | 400 | 100 of 100 |
| optimised | ResetChain | 50 | 86 of 100 |
| optimised | ResetChain | 100 | 97 of 100 |
| optimised | ResetChain | 200 | 100 of 100 |
| optimised | ResetChain | 400 | 100 of 100 |
| optimised | WeakMeasurementQubit | 50 | 81 of 100 |
| optimised | WeakMeasurementQubit | 100 | 93 of 100 |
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
