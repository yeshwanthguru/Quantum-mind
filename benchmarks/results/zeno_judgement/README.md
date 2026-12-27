# Quantum Zeno versus classical models of repeated judgements (real data)

Produced by `python benchmarks/zeno_judgement_benchmark.py`. Real data: Yearsley, J. M., & Pothos, E. M. (2016). Zeno's paradox in decision-making. Proc. R. Soc. B, 283, 20160291. Data: https://doi.org/10.5061/dryad.n0k69 (CC0). 940 participants.

## Experiment 1 (424 people)

Model-free trend: correlation of log J with a final "guilty" r = -0.113, one-sided permutation p = 0.0104.

| | J=1 | J=2 | J=3 | J=4 | J=6 | J=12 | k | log-lik | AIC | BIC |
|---|---|---|---|---|---|---|---|---|---|---|
| observed (n) | 0.480 (75) | 0.423 (71) | 0.397 (73) | 0.357 (70) | 0.338 (71) | 0.312 (64) | | | | |
| ConstantJudgement | 0.387 | 0.387 | 0.387 | 0.387 | 0.387 | 0.387 | 1 | -282.93 | 567.86 | 571.91 |
| ZenoJudgement | 0.751 | 0.375 | 0.276 | 0.219 | 0.156 | 0.084 | 1 | -319.80 | 641.60 | 645.65 |
| PartialZenoJudgement | 0.455 | 0.424 | 0.404 | 0.386 | 0.355 | 0.284 | 2 | -280.52 | 565.03 (best) | 573.13 |
| CommitmentJudgement | 0.441 | 0.420 | 0.405 | 0.390 | 0.362 | 0.285 | 2 | -280.73 | 565.46 | 573.56 |

Fitted parameters: ConstantJudgement p=0.387; ZenoJudgement theta=1.048; PartialZenoJudgement theta=0.740, eta=0.134; CommitmentJudgement r=0.441, kappa=0.188.

## Experiment 2 (516 people)

Model-free trend: correlation of log J with a final "guilty" r = -0.094, one-sided permutation p = 0.0177.

| | J=1 | J=2 | J=3 | J=4 | J=6 | J=12 | k | log-lik | AIC | BIC |
|---|---|---|---|---|---|---|---|---|---|---|
| observed (n) | 0.344 (90) | 0.472 (89) | 0.420 (88) | 0.379 (95) | 0.309 (81) | 0.233 (73) | | | | |
| ConstantJudgement | 0.364 | 0.364 | 0.364 | 0.364 | 0.364 | 0.364 | 1 | -338.43 | 678.86 | 683.11 |
| ZenoJudgement | 0.696 | 0.348 | 0.252 | 0.199 | 0.141 | 0.075 | 1 | -388.78 | 779.56 | 783.81 |
| PartialZenoJudgement | 0.430 | 0.400 | 0.379 | 0.361 | 0.331 | 0.263 | 2 | -335.06 | 674.11 | 682.61 |
| CommitmentJudgement | 0.429 | 0.404 | 0.384 | 0.366 | 0.332 | 0.247 | 2 | -334.71 | 673.42 (best) | 681.92 |

Fitted parameters: ConstantJudgement p=0.364; ZenoJudgement theta=0.987; PartialZenoJudgement theta=0.715, eta=0.140; CommitmentJudgement r=0.429, kappa=0.220.

## Cross-experiment prediction (per-person log loss; lower is better)

| Fit → predict | ConstantJudgement | ZenoJudgement | PartialZenoJudgement | CommitmentJudgement |
|---|---|---|---|---|
| fit 1 -> predict 2 | 0.6569 | 0.7567 | 0.6506 | 0.6500 |
| fit 2 -> predict 1 | 0.6684 | 0.7573 | 0.6628 | 0.6635 |

| Fit → predict | Comparison | Difference | p | Holm p |
|---|---|---|---|---|
| fit 1 -> predict 2 | ZenoJudgement - ConstantJudgement | +0.0998 | 0.0004 | 0.0032 |
| fit 1 -> predict 2 | PartialZenoJudgement - ConstantJudgement | -0.0064 | 0.1670 | 0.8348 |
| fit 1 -> predict 2 | PartialZenoJudgement - CommitmentJudgement | +0.0005 | 0.3475 | 1.0000 |
| fit 1 -> predict 2 | CommitmentJudgement - ConstantJudgement | -0.0069 | 0.1064 | 0.6383 |
| fit 2 -> predict 1 | ZenoJudgement - ConstantJudgement | +0.0890 | 0.0012 | 0.0084 |
| fit 2 -> predict 1 | PartialZenoJudgement - ConstantJudgement | -0.0055 | 0.3125 | 1.0000 |
| fit 2 -> predict 1 | PartialZenoJudgement - CommitmentJudgement | -0.0006 | 0.4465 | 1.0000 |
| fit 2 -> predict 1 | CommitmentJudgement - ConstantJudgement | -0.0049 | 0.4225 | 1.0000 |

## Control: J labels shuffled within experiment (400 fits)

Fraction of shuffles in which a model beats the classical baseline by AIC: ZenoJudgement 0.000, PartialZenoJudgement 0.083, CommitmentJudgement 0.085.

## Reading

* The effect is real in these data: more judgements, fewer switches to "guilty" (one-sided p = 0.010 and 0.018), except that in experiment 2 the single-judgement group switched less often than the two-judgement group.
* The projective Zeno model, with the same single parameter as the classical baseline, fits far worse than the baseline (AIC 641.6 vs 567.9 and 779.6 vs 678.9) and predicts worse across experiments (Holm p = 0.003 and 0.008): it predicts a far steeper fall than people show.
* With partial collapse (judgement strength eta about 0.13) the quantum model captures the trend, but so does the classical commitment model with the same number of parameters: AIC within 0.7 in both experiments, and no difference in cross-experiment prediction. BIC, which penalises the extra parameter more, is close in both experiments (experiment 1: constant 571.9, partial Zeno 573.1, commitment 573.6; experiment 2: constant 683.1, partial Zeno 682.6, commitment 681.9). Setting eta = 0 (the ablation) gives the constant baseline exactly.
* These data therefore show an effect of asking, but do not distinguish a quantum account from a classical one. No quantum advantage is claimed.

---

Produced by `python benchmarks/zeno_judgement_benchmark.py`. Real data: Yearsley, J. M., & Pothos, E. M. (2016). Zeno's paradox in decision-making. Proc. R. Soc. B, 283, 20160291. Data: https://doi.org/10.5061/dryad.n0k69 (CC0). 915 participants (all comprehension answers correct).

## Experiment 1 (412 people)

Model-free trend: correlation of log J with a final "guilty" r = -0.113, one-sided permutation p = 0.0099.

| | J=1 | J=2 | J=3 | J=4 | J=6 | J=12 | k | log-lik | AIC | BIC |
|---|---|---|---|---|---|---|---|---|---|---|
| observed (n) | 0.479 (71) | 0.423 (71) | 0.389 (72) | 0.354 (65) | 0.333 (69) | 0.312 (64) | | | | |
| ConstantJudgement | 0.383 | 0.383 | 0.383 | 0.383 | 0.383 | 0.383 | 1 | -274.29 | 550.58 | 554.60 |
| ZenoJudgement | 0.751 | 0.375 | 0.276 | 0.219 | 0.156 | 0.084 | 1 | -309.35 | 620.71 | 624.73 |
| PartialZenoJudgement | 0.451 | 0.421 | 0.401 | 0.383 | 0.352 | 0.282 | 2 | -271.97 | 547.94 (best) | 555.99 |
| CommitmentJudgement | 0.438 | 0.417 | 0.402 | 0.388 | 0.359 | 0.284 | 2 | -272.19 | 548.38 | 556.42 |

Fitted parameters: ConstantJudgement p=0.383; ZenoJudgement theta=1.048; PartialZenoJudgement theta=0.737, eta=0.133; CommitmentJudgement r=0.438, kappa=0.183.

## Experiment 2 (503 people)

Model-free trend: correlation of log J with a final "guilty" r = -0.089, one-sided permutation p = 0.0226.

| | J=1 | J=2 | J=3 | J=4 | J=6 | J=12 | k | log-lik | AIC | BIC |
|---|---|---|---|---|---|---|---|---|---|---|
| observed (n) | 0.344 (90) | 0.459 (85) | 0.414 (87) | 0.376 (93) | 0.300 (80) | 0.235 (68) | | | | |
| ConstantJudgement | 0.360 | 0.360 | 0.360 | 0.360 | 0.360 | 0.360 | 1 | -328.62 | 659.25 | 663.47 |
| ZenoJudgement | 0.687 | 0.344 | 0.249 | 0.196 | 0.138 | 0.074 | 1 | -377.07 | 756.14 | 760.36 |
| PartialZenoJudgement | 0.422 | 0.393 | 0.373 | 0.357 | 0.327 | 0.261 | 2 | -325.66 | 655.33 | 663.77 |
| CommitmentJudgement | 0.421 | 0.396 | 0.378 | 0.361 | 0.328 | 0.247 | 2 | -325.38 | 654.77 (best) | 663.21 |

Fitted parameters: ConstantJudgement p=0.360; ZenoJudgement theta=0.977; PartialZenoJudgement theta=0.707, eta=0.136; CommitmentJudgement r=0.421, kappa=0.205.

## Cross-experiment prediction (per-person log loss; lower is better)

| Fit → predict | ConstantJudgement | ZenoJudgement | PartialZenoJudgement | CommitmentJudgement |
|---|---|---|---|---|
| fit 1 -> predict 2 | 0.6545 | 0.7542 | 0.6490 | 0.6484 |
| fit 2 -> predict 1 | 0.6670 | 0.7550 | 0.6616 | 0.6623 |

| Fit → predict | Comparison | Difference | p | Holm p |
|---|---|---|---|---|
| fit 1 -> predict 2 | ZenoJudgement - ConstantJudgement | +0.0996 | 0.0004 | 0.0032 |
| fit 1 -> predict 2 | PartialZenoJudgement - ConstantJudgement | -0.0056 | 0.2232 | 1.0000 |
| fit 1 -> predict 2 | PartialZenoJudgement - CommitmentJudgement | +0.0005 | 0.3973 | 1.0000 |
| fit 1 -> predict 2 | CommitmentJudgement - ConstantJudgement | -0.0061 | 0.1464 | 0.8782 |
| fit 2 -> predict 1 | ZenoJudgement - ConstantJudgement | +0.0881 | 0.0008 | 0.0056 |
| fit 2 -> predict 1 | PartialZenoJudgement - ConstantJudgement | -0.0053 | 0.3227 | 1.0000 |
| fit 2 -> predict 1 | PartialZenoJudgement - CommitmentJudgement | -0.0006 | 0.4115 | 1.0000 |
| fit 2 -> predict 1 | CommitmentJudgement - ConstantJudgement | -0.0047 | 0.4335 | 1.0000 |

## Control: J labels shuffled within experiment (400 fits)

Fraction of shuffles in which a model beats the classical baseline by AIC: ZenoJudgement 0.000, PartialZenoJudgement 0.050, CommitmentJudgement 0.050.
