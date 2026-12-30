# How much classical memory does it take to imitate a quantum-like mind?

Produced by `python benchmarks/classical_memory_benchmark.py`; protocol in `paper/protocols/classical_memory.md`. Real data: Yearsley, J. M., & Pothos, E. M. (2016). Zeno's paradox in decision-making. Proc. R. Soc. B, 283, 20160291. Data: https://doi.org/10.5061/dryad.n0k69 (CC0). Results on real data are exploratory.

## The qubit fitted to people, against the nearest classical machine (exact calculation, simulated people)

Equal evidence per step. Full collapse is the control: two classical states must imitate it. *Found by*: starts that reached the best machine; distances are upper bounds.

| exp. | judgement | questions | classical states | nats per person | total variation | people for 90% | found by |
|---|---|---|---|---|---|---|---|
| 1 | stated qubit | 12 | 3 | 0.00058 | 0.0029 | 3,590 | 5 |
| 2 | stated qubit | 12 | 3 | 0.00022 | 0.0013 | 13,130 | 6 |
| 1 | stated qubit | 12 | 2 | 0.0043 | 0.0065 | 357 | 33 |
| 1 | full collapse (control) | 12 | 2 | 0 | 7.4e-10 | cannot be told apart | 31 |
| 2 | stated qubit | 12 | 2 | 0.0025 | 0.0047 | 1,054 | 32 |
| 2 | full collapse (control) | 12 | 2 | 0 | 5.8e-09 | cannot be told apart | 33 |
| 1 | stated qubit | 12 | 1 | 2.2 | 0.57 | 8 | 4 |
| 2 | stated qubit | 12 | 1 | 2.4 | 0.62 | 7 | 4 |
| 1 | stated qubit | 6 | 3 | 0.00029 | 0.00096 | 10,574 | 8 |
| 2 | stated qubit | 6 | 3 | 0.00026 | 0.00085 | 18,944 | 2 |
| 1 | stated qubit | 6 | 2 | 0.0032 | 0.009 | 951 | 36 |
| 1 | full collapse (control) | 6 | 2 | 0 | 4.5e-09 | cannot be told apart | 35 |
| 2 | stated qubit | 6 | 2 | 0.0026 | 0.0069 | 1,098 | 26 |
| 2 | full collapse (control) | 6 | 2 | 6.4e-16 | 4.8e-10 | cannot be told apart | 35 |
| 1 | stated qubit | 6 | 1 | 1.3 | 0.56 | 4 | 4 |
| 2 | stated qubit | 6 | 1 | 1.4 | 0.59 | 3 | 4 |
| 1 | stated qubit | 4 | 3 | 0.00031 | 0.0017 | 7,517 | 9 |
| 2 | stated qubit | 4 | 3 | 0.00062 | 0.0061 | 4,334 | 1 |
| 1 | stated qubit | 4 | 2 | 0.0032 | 0.013 | 678 | 28 |
| 1 | full collapse (control) | 4 | 2 | 0 | 2.7e-09 | cannot be told apart | 36 |
| 2 | stated qubit | 4 | 2 | 0.0022 | 0.012 | 838 | 25 |
| 2 | full collapse (control) | 4 | 2 | 0 | 1.1e-08 | cannot be told apart | 34 |
| 1 | stated qubit | 4 | 1 | 0.85 | 0.49 | 3 | 4 |
| 2 | stated qubit | 4 | 1 | 0.87 | 0.5 | 3 | 4 |
| 1 | stated qubit | 3 | 3 | 0 | 3.9e-09 | cannot be told apart | 51 |
| 2 | stated qubit | 3 | 3 | 0 | 5.7e-09 | cannot be told apart | 14 |
| 1 | stated qubit | 3 | 2 | 0.00077 | 0.01 | 4,008 | 29 |
| 1 | full collapse (control) | 3 | 2 | 2.2e-16 | 2.5e-09 | cannot be told apart | 37 |
| 2 | stated qubit | 3 | 2 | 0.00062 | 0.007 | 4,699 | 29 |
| 2 | full collapse (control) | 3 | 2 | 0 | 1.6e-09 | cannot be told apart | 33 |
| 1 | stated qubit | 3 | 1 | 0.53 | 0.39 | 3 | 4 |
| 2 | stated qubit | 3 | 1 | 0.52 | 0.39 | 3 | 4 |

## Any qubit of this kind against two classical states, 6 questions (exact calculation)

People needed for 90%. Columns: error of a judgement.

| rotation per step | 0.01 | 0.03 | 0.1 | 0.2 | 0.3 | 0.4 |
|---|---|---|---|---|---|---|
| 0.05 | 26,865 | 13,362 | 7,714 | 10,559 | 28,030 | 152,594 |
| 0.1 | 4,040 | 1,665 | 1,084 | 1,221 | 2,470 | 10,741 |
| 0.2 | 1,338 | 466 | 152 | 235 | 376 | 1,351 |
| 0.4 | 108 | 41 | 19 | 19 | 41 | 196 |
| 0.8 | 44 | 13 | 5 | 7 | 16 | 64 |
| 1.2 | 57 | 16 | 11 | 11 | 20 | 77 |

## Any qubit of this kind against two classical states, 12 questions (exact calculation)

People needed for 90%. Columns: error of a judgement.

| rotation per step | 0.01 | 0.03 | 0.1 | 0.2 | 0.3 | 0.4 |
|---|---|---|---|---|---|---|
| 0.05 | 7,789 | 2,673 | 1,055 | 770 | 1,152 | 4,573 |
| 0.1 | 973 | 358 | 134 | 122 | 184 | 551 |
| 0.2 | 366 | 102 | 19 | 14 | 22 | 100 |
| 0.4 | 33 | 12 | 5 | 5 | 9 | 32 |
| 0.8 | 20 | 6 | 2 | 3 | 8 | 29 |
| 1.2 | 26 | 7 | 5 | 5 | 8 | 32 |

## Real people: the best machine of each class

| judgements | exp. | people | model | parameters | log-lik | AIC | found by |
|---|---|---|---|---|---|---|---|
| 12 | 1 | 64 | classical, 3 states | 11 | -141.85 | 305.7 | 1 of 120 |
| 12 | 1 | 64 | classical, 2 states | 5 | -148.82 | 307.6 | 28 of 40 |
| 12 | 1 | 64 | classical, 1 state | 1 | -386.24 | 774.5 | 4 of 4 |
| 12 | 1 | 64 | any qubit | 19 | -148.16 | 334.3 | 9 of 9 |
| 12 | 2 | 73 | classical, 3 states | 11 | -117.97 | 257.9 | 1 of 120 |
| 12 | 2 | 73 | classical, 2 states | 5 | -119.41 | 248.8 | 25 of 40 |
| 12 | 2 | 73 | classical, 1 state | 1 | -353.58 | 709.2 | 4 of 4 |
| 12 | 2 | 73 | any qubit | 19 | -119.03 | 276.1 | 9 of 9 |
| 6 | 1 | 71 | classical, 3 states | 11 | -94.98 | 212.0 | 10 of 120 |
| 6 | 1 | 71 | classical, 2 states | 5 | -97.66 | 205.3 | 31 of 40 |
| 6 | 1 | 71 | classical, 1 state | 1 | -191.94 | 385.9 | 4 of 4 |
| 6 | 1 | 71 | any qubit | 19 | -96.18 | 230.4 | 9 of 9 |
| 6 | 2 | 81 | classical, 3 states | 11 | -112.93 | 247.9 | 10 of 120 |
| 6 | 2 | 81 | classical, 2 states | 5 | -114.23 | 238.5 | 24 of 40 |
| 6 | 2 | 81 | classical, 1 state | 1 | -241.52 | 485.0 | 4 of 4 |
| 6 | 2 | 81 | any qubit | 19 | -113.55 | 265.1 | 9 of 9 |
| 4 | 1 | 70 | classical, 3 states | 11 | -77.62 | 177.2 | 15 of 120 |
| 4 | 1 | 70 | classical, 2 states | 5 | -79.99 | 170.0 | 34 of 40 |
| 4 | 1 | 70 | classical, 1 state | 1 | -129.84 | 261.7 | 4 of 4 |
| 4 | 1 | 70 | any qubit | 19 | -79.64 | 197.3 | 9 of 9 |
| 4 | 2 | 95 | classical, 3 states | 11 | -109.94 | 241.9 | 21 of 120 |
| 4 | 2 | 95 | classical, 2 states | 5 | -114.41 | 238.8 | 32 of 40 |
| 4 | 2 | 95 | classical, 1 state | 1 | -195.57 | 393.1 | 4 of 4 |
| 4 | 2 | 95 | any qubit | 19 | -112.55 | 263.1 | 9 of 9 |

Do two classical states suffice? Gain in log-likelihood of any qubit over any classical machine with two states; parametric bootstrap, 200 samples.

| judgements | exp. | people | gain | 95% point if two states are true | p | Holm p | log-lik, observed frequencies | different sequences |
|---|---|---|---|---|---|---|---|---|
| 12 | 1 | 64 | 0.66 | 2.07 | 0.731 | 1.000 | -117.32 | 18 |
| 12 | 2 | 73 | 0.38 | 1.39 | 0.552 | 1.000 | -102.45 | 16 |
| 6 | 1 | 71 | 1.47 | 1.48 | 0.065 | 0.323 | -89.87 | 9 |
| 6 | 2 | 81 | 0.69 | 2.02 | 0.507 | 1.000 | -108.45 | 10 |
| 4 | 1 | 70 | 0.35 | 0.74 | 0.239 | 0.955 | -75.41 | 5 |
| 4 | 2 | 95 | 1.86 | 1.01 | 0.010 | 0.060 | -108.36 | 5 |

## Could the test have noticed? (simulated, 12 judgements)

Share of 100 simulated studies that reject two classical states at 5%. The last truth is the control.

| people are | people in the study | rejected |
|---|---|---|
| fitted qubit, exp. 1 | 73 | 5% |
| fitted qubit, exp. 1 | 300 | 16% |
| fitted qubit, exp. 1 | 1000 | 34% |
| fitted qubit, exp. 2 | 73 | 11% |
| fitted qubit, exp. 2 | 300 | 14% |
| fitted qubit, exp. 2 | 1000 | 24% |
| qubit hardest to imitate | 73 | 100% |
| qubit hardest to imitate | 300 | 100% |
| qubit hardest to imitate | 1000 | 100% |
| two classical states (level) | 73 | 10% |
| two classical states (level) | 300 | 3% |
| two classical states (level) | 1000 | 1% |

## Predicting people in the other experiment (real, 137 people, 12 judgements)

| model | log loss per person | next answer wrong |
|---|---|---|
| classical, 1 state | 4.828 | 0.1798 |
| classical, 2 states | 2.008 | 0.0392 |
| classical, 3 states | 2.058 | 0.0392 |
| any qubit | 2.005 | 0.0392 |
| repeat the last answer | - | 0.0392 |

| comparison | difference (SE) | p | Holm p |
|---|---|---|---|
| any qubit - classical, 2 states | -0.003 (0.004) | 0.3930 | 1.0000 |
| classical, 3 states - classical, 2 states | +0.050 (0.054) | 0.4755 | 1.0000 |
| any qubit - classical, 3 states | -0.053 (0.054) | 0.4741 | 1.0000 |
