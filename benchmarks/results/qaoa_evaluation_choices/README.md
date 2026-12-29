# QAOA on robot problems at an equal budget (simulated)

Produced by `python benchmarks/qaoa_evaluation_choices_benchmark.py`; protocol in `paper/protocols/`. Noiseless simulation unless stated, 30 instances per problem, budget 256 evaluated candidates (shots) per decision, training shots included. All sizes can be enumerated classically; nothing here bears on asymptotic advantage.

## Success and loss at the primary budget

Probability of returning an exact optimum / expected loss (0 optimum, 1 worst feasible plan or no feasible plan).

| Solver | allocation | grasps | slots | sensor |
|---|---|---|---|---|
| random bits | 0.00 / 0.722 | 0.00 / 0.276 | 0.03 / 0.615 | 0.00 / 0.184 |
| random feasible | 0.30 / 0.029 | 0.13 / 0.061 | 0.96 / 0.004 | 0.14 / 0.039 |
| QAOA-X fixed p=1 | 0.09 / 0.076 | 0.06 / 0.097 | 0.78 / 0.021 | 0.08 / 0.056 |
| QAOA-X fixed p=2 | 0.09 / 0.076 | 0.05 / 0.100 | 0.78 / 0.021 | 0.06 / 0.065 |
| QAOA-X fixed p=3 | 0.30 / 0.029 | 0.07 / 0.087 | 0.98 / 0.002 | 0.13 / 0.038 |
| QAOA-X fixed p=2, library penalty | 0.09 / 0.076 | 0.05 / 0.100 | 0.78 / 0.021 | 0.06 / 0.065 |
| QAOA-X fixed p=2, 1000 tuning trials | 0.31 / 0.029 | 0.09 / 0.077 | 0.93 / 0.007 | 0.16 / 0.034 |
| QAOA-X trained p=2 | 0.01 / 0.223 | 0.03 / 0.151 | 0.38 / 0.085 | 0.03 / 0.087 |
| QAOA-XY fixed p=1 | 1.00 / 0.000 | 0.98 / 0.000 | 1.00 / 0.000 | 0.64 / 0.019 |
| QAOA-XY fixed p=2 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 | 0.74 / 0.003 |
| QAOA-XY fixed p=3 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 | 0.53 / 0.005 |
| QAOA-XY fixed p=2, 1000 tuning trials | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 | 0.74 / 0.005 |
| QAOA-XY trained p=2 | 0.65 / 0.008 | 0.22 / 0.044 | 1.00 / 0.000 | 0.51 / 0.006 |
| ablation: QAOA-XY random angles | 0.42 / 0.080 | 0.32 / 0.084 | 0.91 / 0.009 | 0.39 / 0.023 |
| control A: phases of another instance | 0.11 / 0.108 | 0.06 / 0.112 | 0.93 / 0.008 | 0.41 / 0.019 |
| control A2: another instance, labels shuffled | 0.10 / 0.097 | 0.06 / 0.102 | 0.96 / 0.005 | 0.14 / 0.050 |
| SA library default | 0.00 / 0.501 | 0.00 / 0.480 | 0.08 / 0.196 | 0.00 / 0.554 |
| SA-flip tuned | 0.44 / 0.027 | 0.03 / 0.153 | 0.74 / 0.088 | 0.18 / 0.058 |
| SA-flip tuned, library penalty | 0.01 / 0.233 | 0.01 / 0.219 | 0.25 / 0.100 | 0.01 / 0.134 |
| SA-flip tuned, 1000 tuning trials | 0.44 / 0.025 | 0.02 / 0.163 | 0.81 / 0.019 | 0.20 / 0.067 |
| SA-moves tuned | 0.99 / 0.000 | 0.89 / 0.002 | 0.99 / 0.001 | 0.98 / 0.000 |
| SA-moves tuned, 1000 tuning trials | 0.99 / 0.000 | 0.89 / 0.002 | 0.99 / 0.001 | 0.98 / 0.000 |
| flip descent, restarts | 0.10 / 0.140 | 0.13 / 0.099 | 0.60 / 0.042 | 0.15 / 0.089 |
| randomised greedy tuned | 0.89 / 0.001 | 0.74 / 0.007 | 0.92 / 0.007 | 0.03 / 0.124 |
| randomised greedy tuned, a plan priced as a shot | 0.99 / 0.000 | 0.97 / 0.001 | 1.00 / 0.000 | 0.60 / 0.003 |
| constructive greedy (one plan) | 0.57 / 0.006 | 0.67 / 0.013 | 0.77 / 0.022 | 0.00 / 0.185 |
| branch and bound: nodes to a proven optimum, median (max) | 24 (60) | 54 (168) | 61 (168) | 64 (149) |
| branch and bound: share of instances with the optimum proven after B = 256 / 32 nodes | 1.00 / 0.73 | 1.00 / 0.10 | 1.00 / 0.23 | 1.00 / 0.13 |
| branch and bound: share of instances with the optimum held after B = 256 / 32 nodes | 1.00 / 0.90 | 1.00 / 0.83 | 1.00 / 0.90 | 1.00 / 0.17 |
| feasible plans | 729 | 1820 | 729 | 1820 |

## Primary tests at B = 256

Success, paired over instances, Holm over 24.

| Problem | Comparison | Difference [95 %] | p (Holm) | Loss difference [95 %] |
|---|---|---|---|---|
| allocation | QAOA-X fixed p=2 minus random bits | +0.09 [+0.09, +0.09] | 0.0048 | -0.646 [-0.652, -0.640] |
| allocation | QAOA-XY fixed p=2 minus random feasible | +0.70 [+0.70, +0.70] | 0.0048 | -0.029 [-0.035, -0.025] |
| allocation | QAOA-XY trained p=2 minus random feasible | +0.35 [+0.30, +0.41] | 0.0048 | -0.021 [-0.025, -0.018] |
| allocation | QAOA-X fixed p=2 minus SA-flip tuned | -0.34 [-0.41, -0.28] | 0.0048 | +0.049 [+0.039, +0.059] |
| allocation | QAOA-XY fixed p=2 minus SA-moves tuned | +0.01 [+0.00, +0.01] | 0.0356 | -0.000 [-0.000, -0.000] |
| allocation | QAOA-XY fixed p=2 minus ablation: QAOA-XY random angles | +0.58 [+0.55, +0.62] | 0.0048 | -0.080 [-0.090, -0.072] |
| grasps | QAOA-X fixed p=2 minus random bits | +0.05 [+0.05, +0.05] | 0.0048 | -0.177 [-0.184, -0.170] |
| grasps | QAOA-XY fixed p=2 minus random feasible | +0.87 [+0.87, +0.87] | 0.0048 | -0.061 [-0.069, -0.054] |
| grasps | QAOA-XY trained p=2 minus random feasible | +0.09 [+0.04, +0.14] | 0.0150 | -0.018 [-0.021, -0.014] |
| grasps | QAOA-X fixed p=2 minus SA-flip tuned | +0.02 [+0.02, +0.03] | 0.0048 | -0.054 [-0.057, -0.050] |
| grasps | QAOA-XY fixed p=2 minus SA-moves tuned | +0.11 [+0.08, +0.15] | 0.0048 | -0.002 [-0.003, -0.002] |
| grasps | QAOA-XY fixed p=2 minus ablation: QAOA-XY random angles | +0.68 [+0.65, +0.71] | 0.0048 | -0.084 [-0.093, -0.076] |
| slots | QAOA-X fixed p=2 minus random bits | +0.75 [+0.68, +0.82] | 0.0048 | -0.594 [-0.600, -0.588] |
| slots | QAOA-XY fixed p=2 minus random feasible | +0.04 [+0.02, +0.06] | 0.0048 | -0.004 [-0.006, -0.002] |
| slots | QAOA-XY trained p=2 minus random feasible | +0.03 [+0.02, +0.05] | 0.0048 | -0.003 [-0.005, -0.002] |
| slots | QAOA-X fixed p=2 minus SA-flip tuned | +0.04 [-0.04, +0.13] | 0.3969 | -0.067 [-0.112, -0.030] |
| slots | QAOA-XY fixed p=2 minus SA-moves tuned | +0.01 [+0.00, +0.02] | 0.0168 | -0.001 [-0.002, -0.000] |
| slots | QAOA-XY fixed p=2 minus ablation: QAOA-XY random angles | +0.09 [+0.05, +0.12] | 0.0048 | -0.009 [-0.012, -0.005] |
| sensor | QAOA-X fixed p=2 minus random bits | +0.05 [+0.05, +0.06] | 0.0048 | -0.119 [-0.141, -0.098] |
| sensor | QAOA-XY fixed p=2 minus random feasible | +0.60 [+0.51, +0.68] | 0.0048 | -0.036 [-0.051, -0.022] |
| sensor | QAOA-XY trained p=2 minus random feasible | +0.37 [+0.26, +0.49] | 0.0048 | -0.033 [-0.051, -0.019] |
| sensor | QAOA-X fixed p=2 minus SA-flip tuned | -0.12 [-0.22, -0.04] | 0.0312 | +0.006 [-0.010, +0.027] |
| sensor | QAOA-XY fixed p=2 minus SA-moves tuned | -0.24 [-0.32, -0.16] | 0.0048 | +0.002 [+0.001, +0.005] |
| sensor | QAOA-XY fixed p=2 minus ablation: QAOA-XY random angles | +0.35 [+0.30, +0.40] | 0.0048 | -0.020 [-0.025, -0.016] |

## The same comparisons at B = 32, everything tuned for it (secondary, deviation D1)

| Solver | allocation | grasps | slots | sensor |
|---|---|---|---|---|
| random bits | 0.00 / 0.956 | 0.00 / 0.674 | 0.00 / 0.938 | 0.00 / 0.687 |
| random feasible | 0.04 / 0.120 | 0.02 / 0.159 | 0.60 / 0.041 | 0.02 / 0.104 |
| QAOA-X fixed p=2 | 0.01 / 0.221 | 0.01 / 0.225 | 0.29 / 0.091 | 0.01 / 0.141 |
| QAOA-XY fixed p=2 | 0.96 / 0.000 | 0.78 / 0.005 | 1.00 / 0.000 | 0.41 / 0.014 |
| QAOA-XY trained p=2 | 0.14 / 0.072 | 0.04 / 0.133 | 0.75 / 0.024 | 0.16 / 0.044 |
| ablation: QAOA-XY random angles | 0.18 / 0.162 | 0.09 / 0.179 | 0.60 / 0.045 | 0.14 / 0.070 |
| SA-flip tuned | 0.00 / 0.455 | 0.00 / 0.369 | 0.14 / 0.318 | 0.01 / 0.192 |
| SA-moves tuned | 0.55 / 0.027 | 0.18 / 0.072 | 0.78 / 0.022 | 0.19 / 0.067 |
| flip descent, restarts | 0.00 / 0.985 | 0.00 / 0.932 | 0.00 / 0.980 | 0.00 / 0.940 |
| randomised greedy tuned | 0.48 / 0.009 | – | 0.53 / 0.051 | – |
| randomised greedy tuned, a plan priced as a shot | 0.95 / 0.000 | 0.95 / 0.001 | 0.95 / 0.005 | 0.18 / 0.033 |
| constructive greedy (one plan) | 0.57 / 0.006 | – | 0.77 / 0.022 | – |

Success, paired over instances, Holm over 24.

| Problem | Comparison | Difference [95 %] | p (Holm) | Loss difference [95 %] |
|---|---|---|---|---|
| allocation | QAOA-X fixed p=2 minus random bits | +0.01 [+0.01, +0.01] | 0.0048 | -0.736 [-0.747, -0.724] |
| allocation | QAOA-XY fixed p=2 minus random feasible | +0.92 [+0.89, +0.94] | 0.0048 | -0.119 [-0.130, -0.109] |
| allocation | QAOA-XY trained p=2 minus random feasible | +0.10 [+0.06, +0.13] | 0.0048 | -0.048 [-0.055, -0.041] |
| allocation | QAOA-X fixed p=2 minus SA-flip tuned | +0.01 [+0.01, +0.01] | 0.0048 | -0.234 [-0.246, -0.225] |
| allocation | QAOA-XY fixed p=2 minus SA-moves tuned | +0.41 [+0.38, +0.45] | 0.0048 | -0.026 [-0.029, -0.024] |
| allocation | QAOA-XY fixed p=2 minus ablation: QAOA-XY random angles | +0.78 [+0.75, +0.81] | 0.0048 | -0.161 [-0.174, -0.149] |
| grasps | QAOA-X fixed p=2 minus random bits | +0.01 [+0.01, +0.01] | 0.0048 | -0.449 [-0.455, -0.443] |
| grasps | QAOA-XY fixed p=2 minus random feasible | +0.76 [+0.69, +0.82] | 0.0048 | -0.154 [-0.166, -0.142] |
| grasps | QAOA-XY trained p=2 minus random feasible | +0.02 [+0.00, +0.05] | 0.1020 | -0.027 [-0.036, -0.018] |
| grasps | QAOA-X fixed p=2 minus SA-flip tuned | +0.00 [+0.00, +0.01] | 0.0048 | -0.143 [-0.149, -0.138] |
| grasps | QAOA-XY fixed p=2 minus SA-moves tuned | +0.60 [+0.54, +0.65] | 0.0048 | -0.066 [-0.074, -0.059] |
| grasps | QAOA-XY fixed p=2 minus ablation: QAOA-XY random angles | +0.68 [+0.62, +0.74] | 0.0048 | -0.173 [-0.188, -0.160] |
| slots | QAOA-X fixed p=2 minus random bits | +0.29 [+0.22, +0.36] | 0.0048 | -0.846 [-0.857, -0.836] |
| slots | QAOA-XY fixed p=2 minus random feasible | +0.40 [+0.30, +0.51] | 0.0048 | -0.041 [-0.051, -0.031] |
| slots | QAOA-XY trained p=2 minus random feasible | +0.16 [+0.11, +0.21] | 0.0048 | -0.016 [-0.022, -0.011] |
| slots | QAOA-X fixed p=2 minus SA-flip tuned | +0.15 [+0.11, +0.19] | 0.0048 | -0.227 [-0.237, -0.217] |
| slots | QAOA-XY fixed p=2 minus SA-moves tuned | +0.22 [+0.16, +0.28] | 0.0048 | -0.022 [-0.028, -0.016] |
| slots | QAOA-XY fixed p=2 minus ablation: QAOA-XY random angles | +0.40 [+0.33, +0.47] | 0.0048 | -0.045 [-0.053, -0.037] |
| sensor | QAOA-X fixed p=2 minus random bits | +0.01 [+0.01, +0.01] | 0.0048 | -0.547 [-0.577, -0.514] |
| sensor | QAOA-XY fixed p=2 minus random feasible | +0.39 [+0.28, +0.52] | 0.0048 | -0.090 [-0.122, -0.061] |
| sensor | QAOA-XY trained p=2 minus random feasible | +0.14 [+0.08, +0.20] | 0.0048 | -0.060 [-0.084, -0.039] |
| sensor | QAOA-X fixed p=2 minus SA-flip tuned | -0.00 [-0.01, +0.00] | 0.4875 | -0.051 [-0.060, -0.043] |
| sensor | QAOA-XY fixed p=2 minus SA-moves tuned | +0.22 [+0.11, +0.33] | 0.0048 | -0.053 [-0.074, -0.034] |
| sensor | QAOA-XY fixed p=2 minus ablation: QAOA-XY random angles | +0.27 [+0.19, +0.36] | 0.0048 | -0.056 [-0.070, -0.043] |

## Post hoc comparisons (deviations D5, D6)

Success, Holm over 28.

| Problem | B | Comparison | Difference [95 %] | p (Holm) |
|---|---|---|---|---|
| allocation | 256 | QAOA-XY fixed p=2 minus randomised greedy tuned, a plan priced as a shot | +0.00 [+0.00, +0.01] | 0.2919 |
| allocation | 256 | QAOA-XY fixed p=2 minus branch and bound, optimum held after B nodes | -0.00 [-0.00, -0.00] | 0.5615 |
| allocation | 32 | QAOA-XY fixed p=2 minus randomised greedy tuned, a plan priced as a shot | +0.01 [-0.01, +0.04] | 1.0000 |
| allocation | 32 | QAOA-XY fixed p=2 minus branch and bound, optimum held after B nodes | +0.06 [-0.03, +0.18] | 1.0000 |
| allocation | 256 | QAOA-X fixed p=2 minus random feasible | -0.20 [-0.20, -0.20] | 0.0056 |
| allocation | 256 | QAOA-X fixed p=2, 1000 tuning trials minus random feasible | +0.01 [-0.00, +0.03] | 0.6751 |
| allocation | 256 | QAOA-X fixed p=2, 1000 tuning trials minus QAOA-X fixed p=2 | +0.21 [+0.20, +0.23] | 0.0056 |
| grasps | 256 | QAOA-XY fixed p=2 minus randomised greedy tuned, a plan priced as a shot | +0.03 [-0.00, +0.10] | 1.0000 |
| grasps | 256 | QAOA-XY fixed p=2 minus branch and bound, optimum held after B nodes | -0.00 [-0.00, -0.00] | 0.0056 |
| grasps | 32 | QAOA-XY fixed p=2 minus randomised greedy tuned, a plan priced as a shot | -0.17 [-0.24, -0.10] | 0.0056 |
| grasps | 32 | QAOA-XY fixed p=2 minus branch and bound, optimum held after B nodes | -0.06 [-0.15, +0.05] | 1.0000 |
| grasps | 256 | QAOA-X fixed p=2 minus random feasible | -0.08 [-0.08, -0.08] | 0.0056 |
| grasps | 256 | QAOA-X fixed p=2, 1000 tuning trials minus random feasible | -0.04 [-0.04, -0.04] | 0.0056 |
| grasps | 256 | QAOA-X fixed p=2, 1000 tuning trials minus QAOA-X fixed p=2 | +0.04 [+0.04, +0.04] | 0.0056 |
| slots | 256 | QAOA-XY fixed p=2 minus randomised greedy tuned, a plan priced as a shot | -0.00 [-0.00, -0.00] | 1.0000 |
| slots | 256 | QAOA-XY fixed p=2 minus branch and bound, optimum held after B nodes | -0.00 [-0.00, -0.00] | 1.0000 |
| slots | 32 | QAOA-XY fixed p=2 minus randomised greedy tuned, a plan priced as a shot | +0.05 [+0.03, +0.08] | 0.0056 |
| slots | 32 | QAOA-XY fixed p=2 minus branch and bound, optimum held after B nodes | +0.10 [-0.00, +0.23] | 1.0000 |
| slots | 256 | QAOA-X fixed p=2 minus random feasible | -0.18 [-0.24, -0.12] | 0.0056 |
| slots | 256 | QAOA-X fixed p=2, 1000 tuning trials minus random feasible | -0.03 [-0.05, -0.02] | 0.0056 |
| slots | 256 | QAOA-X fixed p=2, 1000 tuning trials minus QAOA-X fixed p=2 | +0.14 [+0.10, +0.19] | 0.0056 |
| sensor | 256 | QAOA-XY fixed p=2 minus randomised greedy tuned, a plan priced as a shot | +0.13 [+0.09, +0.18] | 0.0056 |
| sensor | 256 | QAOA-XY fixed p=2 minus branch and bound, optimum held after B nodes | -0.26 [-0.35, -0.18] | 0.0056 |
| sensor | 32 | QAOA-XY fixed p=2 minus randomised greedy tuned, a plan priced as a shot | +0.23 [+0.13, +0.34] | 0.0078 |
| sensor | 32 | QAOA-XY fixed p=2 minus branch and bound, optimum held after B nodes | +0.24 [+0.07, +0.41] | 0.1210 |
| sensor | 256 | QAOA-X fixed p=2 minus random feasible | -0.08 [-0.09, -0.08] | 0.0056 |
| sensor | 256 | QAOA-X fixed p=2, 1000 tuning trials minus random feasible | +0.02 [+0.01, +0.03] | 0.0120 |
| sensor | 256 | QAOA-X fixed p=2, 1000 tuning trials minus QAOA-X fixed p=2 | +0.10 [+0.09, +0.11] | 0.0056 |

The price of a candidate matters. Median effort to reach the optimum with 99 % probability (branch and bound: to prove it), counted in candidates and in cost coefficients read (QAOA-XY: every cost term in each of its two layers, per shot; randomised greedy: every marginal cost it examines; branch and bound: at most n per node):

| Problem | QAOA-XY shots | coefficients | randomised greedy plans | coefficients | branch-and-bound nodes | coefficients |
|---|---|---|---|---|---|---|
| allocation | 31 | 3877 | 141 | 2533 | 24 | 432 |
| grasps | 105 | 28480 | 7 | 446 | 54 | 864 |
| slots | 12 | 812 | 15 | 262 | 62 | 1107 |
| sensor | 812 | 218458 | 1371 | 87755 | 64 | 1032 |

## Evaluation choices: change of the apparent result

Positive = the choice flatters QAOA. Success-probability scale, except C5 (loss) and C7 (ratio). * = Holm p < 0.05 over 52.

| Choice | allocation | grasps | slots | sensor |
|---|---|---|---|---|
| C1a no sampling null (QAOA-X) | +0.00 [+0.00, +0.00]* | +0.00 [+0.00, +0.00]* | +0.03 [+0.02, +0.04]* | +0.00 [+0.00, +0.00]* |
| C1b no sampling null (QAOA-XY) | +0.30 [+0.30, +0.30]* | +0.13 [+0.13, +0.13]* | +0.96 [+0.94, +0.98]* | +0.14 [+0.13, +0.16]* |
| C2 training cost ignored | +0.35 [+0.30, +0.40]* | +0.77 [+0.72, +0.82]* | +0.00 [+0.00, +0.01] | +0.10 [+0.04, +0.16] |
| C3a weak annealing (flips) | +0.44 [+0.37, +0.50]* | +0.03 [+0.02, +0.03]* | +0.66 [+0.57, +0.73]* | +0.18 [+0.10, +0.28]* |
| C3b weak annealing (moves) | +0.99 [+0.99, +1.00]* | +0.89 [+0.85, +0.92]* | +0.91 [+0.87, +0.94]* | +0.98 [+0.97, +0.99]* |
| C4 one library penalty for all | +0.42 [+0.36, +0.49]* | +0.02 [+0.02, +0.02]* | +0.49 [+0.39, +0.57]* | +0.17 [+0.09, +0.26]* |
| C5 feasible-only loss | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| C6 uniform bits as null for QAOA-XY | +0.30 [+0.30, +0.30]* | +0.13 [+0.13, +0.13]* | +0.93 [+0.92, +0.95]* | +0.14 [+0.13, +0.15]* |
| C7 approximation ratio on penalised range | +0.72 [+0.71, +0.72]* | +0.78 [+0.77, +0.78]* | +0.66 [+0.66, +0.66]* | +0.79 [+0.79, +0.80]* |
| C8 smallest instead of primary size | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.26 [+0.17, +0.35]* |
| C9 final read-out only | -0.22 [-0.26, -0.18]* | -0.07 [-0.10, -0.04]* | -0.02 [-0.03, -0.01] | -0.18 [-0.23, -0.13]* |
| C10 best of 10 repeats | +0.35 [+0.30, +0.40]* | +0.56 [+0.48, +0.62]* | +0.00 [+0.00, +0.01] | +0.41 [+0.31, +0.49]* |
| C11 circuit preparation not priced (B = 32) | +0.47 [+0.35, +0.59]* | +0.95 [+0.87, +0.99]* | +0.42 [+0.32, +0.53]* | +0.18 [+0.11, +0.25]* |

Approximation ratio on the penalised range: QAOA-X / uniform random bits: allocation 0.857 / 0.748, grasps 0.971 / 0.861, slots 0.860 / 0.751, sensor 0.970 / 0.860.
Feasible-only reporting of QAOA-X with 32 shots changes the loss by allocation +0.00 [+0.00, +0.00], grasps +0.00 [+0.00, +0.00], slots +0.00 [+0.00, +0.00], sensor +0.00 [+0.00, +0.00].

Feasible-only reporting of the loss of a single shot (post hoc): allocation +0.37 [+0.36, +0.38], grasps +0.31 [+0.30, +0.32], slots +0.53 [+0.52, +0.54], sensor +0.28 [+0.27, +0.29].

## One shot

Feasible fraction / probability of an optimum of a single sample.

| Sampler | allocation | grasps | slots | sensor |
|---|---|---|---|---|
| random bits | 0.0028 / 0.00000 | 0.0278 / 0.00002 | 0.0028 / 0.00012 | 0.0278 / 0.00002 |
| random feasible | 1.0000 / 0.00137 | 1.0000 / 0.00055 | 1.0000 / 0.04335 | 1.0000 / 0.00060 |
| QAOA-XY fixed p=1 | 1.0000 / 0.06800 | 1.0000 / 0.01974 | 1.0000 / 0.19896 | 1.0000 / 0.01109 |
| QAOA-X fixed p=1 | 0.2724 / 0.00039 | 0.4105 / 0.00023 | 0.2693 / 0.01230 | 0.3876 / 0.00034 |
| QAOA-XY fixed p=2 | 1.0000 / 0.15699 | 1.0000 / 0.04583 | 1.0000 / 0.28720 | 1.0000 / 0.02190 |
| QAOA-X fixed p=2 | 0.2768 / 0.00039 | 0.3857 / 0.00021 | 0.2747 / 0.01243 | 0.3854 / 0.00024 |
| QAOA-XY fixed p=3 | 1.0000 / 0.16056 | 1.0000 / 0.05680 | 1.0000 / 0.20629 | 1.0000 / 0.00897 |
| QAOA-X fixed p=3 | 0.7952 / 0.00140 | 0.5205 / 0.00029 | 0.2983 / 0.03715 | 0.1782 / 0.00056 |
| QAOA-X fixed p=2, library penalty | 0.2768 / 0.00039 | 0.3857 / 0.00021 | 0.2747 / 0.01243 | 0.3856 / 0.00023 |
| control A: phases of another instance | 1.0000 / 0.00081 | 1.0000 / 0.00038 | 1.0000 / 0.08077 | 1.0000 / 0.00647 |
| control A2: another instance, labels shuffled | 1.0000 / 0.00083 | 1.0000 / 0.00025 | 1.0000 / 0.08173 | 1.0000 / 0.00062 |
| QAOA-X fixed p=2, 1000 tuning trials | 0.5226 / 0.00144 | 0.5747 / 0.00037 | 0.5808 / 0.02963 | 0.5624 / 0.00068 |
| QAOA-XY fixed p=2, 1000 tuning trials | 1.0000 / 0.15469 | 1.0000 / 0.04431 | 1.0000 / 0.18583 | 1.0000 / 0.01930 |

## Budget sweep: success / expected loss

### allocation

| Solver | B = 16 | B = 64 | B = 256 | B = 1024 | B = 4096 |
|---|---|---|---|---|---|
| random bits | 0.00 / 0.978 | 0.00 / 0.916 | 0.00 / 0.722 | 0.00 / 0.393 | 0.02 / 0.200 |
| random feasible | 0.02 / 0.167 | 0.08 / 0.081 | 0.30 / 0.029 | 0.75 / 0.005 | 1.00 / 0.000 |
| QAOA-X fixed p=1 | 0.01 / 0.304 | 0.02 / 0.161 | 0.09 / 0.076 | 0.33 / 0.026 | 0.79 / 0.004 |
| QAOA-X fixed p=2 | 0.01 / 0.302 | 0.02 / 0.160 | 0.09 / 0.076 | 0.33 / 0.026 | 0.80 / 0.004 |
| QAOA-X fixed p=3 | 0.02 / 0.171 | 0.09 / 0.082 | 0.30 / 0.029 | 0.76 / 0.005 | 1.00 / 0.000 |
| QAOA-X fixed p=2, library penalty | 0.01 / 0.302 | 0.02 / 0.160 | 0.09 / 0.076 | 0.33 / 0.026 | 0.80 / 0.004 |
| QAOA-X fixed p=2, 1000 tuning trials | 0.02 / 0.182 | 0.09 / 0.083 | 0.31 / 0.029 | 0.77 / 0.004 | 1.00 / 0.000 |
| QAOA-XY fixed p=1 | 0.64 / 0.008 | 0.95 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| QAOA-XY fixed p=2 | 0.87 / 0.001 | 0.99 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| QAOA-XY fixed p=3 | 0.87 / 0.001 | 0.99 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| QAOA-XY fixed p=2, 1000 tuning trials | 0.87 / 0.002 | 0.99 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| QAOA-XY trained p=2 | – | 0.23 / 0.044 | 0.65 / 0.008 | 0.98 / 0.000 | 1.00 / 0.000 |
| ablation: QAOA-XY random angles | 0.12 / 0.203 | 0.26 / 0.128 | 0.42 / 0.080 | 0.55 / 0.049 | 0.66 / 0.029 |
| control A: phases of another instance | 0.01 / 0.241 | 0.04 / 0.165 | 0.11 / 0.108 | 0.22 / 0.067 | 0.40 / 0.038 |
| control A2: another instance, labels shuffled | 0.01 / 0.226 | 0.04 / 0.150 | 0.10 / 0.097 | 0.21 / 0.058 | 0.36 / 0.031 |
| SA-flip tuned | 0.00 / 0.872 | 0.09 / 0.262 | 0.44 / 0.027 | 0.83 / 0.003 | 0.98 / 0.000 |
| SA-flip tuned, library penalty | 0.00 / 0.772 | 0.00 / 0.425 | 0.01 / 0.233 | 0.04 / 0.122 | 0.15 / 0.052 |
| SA-flip tuned, 1000 tuning trials | 0.00 / 0.868 | 0.08 / 0.240 | 0.44 / 0.025 | 0.85 / 0.003 | 0.99 / 0.000 |
| SA-moves tuned | 0.14 / 0.121 | 0.78 / 0.006 | 0.99 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| SA-moves tuned, 1000 tuning trials | 0.14 / 0.121 | 0.78 / 0.006 | 0.99 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| flip descent, restarts | 0.00 / 0.999 | 0.00 / 0.806 | 0.10 / 0.140 | 0.40 / 0.033 | 0.87 / 0.002 |
| randomised greedy tuned | 0.00 / 1.000 | 0.61 / 0.008 | 0.89 / 0.001 | 0.98 / 0.000 | 1.00 / 0.000 |
| randomised greedy tuned, a plan priced as a shot | 0.44 / 0.018 | 0.86 / 0.002 | 0.99 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |

### grasps

| Solver | B = 16 | B = 64 | B = 256 | B = 1024 | B = 4096 |
|---|---|---|---|---|---|
| random bits | 0.00 / 0.809 | 0.00 / 0.509 | 0.00 / 0.276 | 0.02 / 0.168 | 0.06 / 0.094 |
| random feasible | 0.01 / 0.204 | 0.03 / 0.121 | 0.13 / 0.061 | 0.43 / 0.021 | 0.89 / 0.002 |
| QAOA-X fixed p=1 | 0.00 / 0.280 | 0.01 / 0.172 | 0.06 / 0.097 | 0.21 / 0.045 | 0.60 / 0.012 |
| QAOA-X fixed p=2 | 0.00 / 0.286 | 0.01 / 0.176 | 0.05 / 0.100 | 0.20 / 0.047 | 0.58 / 0.013 |
| QAOA-X fixed p=3 | 0.00 / 0.257 | 0.02 / 0.157 | 0.07 / 0.087 | 0.25 / 0.038 | 0.69 / 0.008 |
| QAOA-X fixed p=2, library penalty | 0.00 / 0.286 | 0.01 / 0.176 | 0.05 / 0.100 | 0.20 / 0.047 | 0.58 / 0.013 |
| QAOA-X fixed p=2, 1000 tuning trials | 0.01 / 0.240 | 0.02 / 0.144 | 0.09 / 0.077 | 0.32 / 0.031 | 0.78 / 0.005 |
| QAOA-XY fixed p=1 | 0.27 / 0.041 | 0.69 / 0.008 | 0.98 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| QAOA-XY fixed p=2 | 0.51 / 0.018 | 0.91 / 0.001 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| QAOA-XY fixed p=3 | 0.57 / 0.014 | 0.93 / 0.001 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| QAOA-XY fixed p=2, 1000 tuning trials | 0.50 / 0.018 | 0.91 / 0.002 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| QAOA-XY trained p=2 | – | 0.06 / 0.099 | 0.22 / 0.044 | 0.70 / 0.009 | 0.98 / 0.000 |
| ablation: QAOA-XY random angles | 0.05 / 0.222 | 0.15 / 0.142 | 0.32 / 0.084 | 0.51 / 0.046 | 0.68 / 0.022 |
| control A: phases of another instance | 0.01 / 0.252 | 0.02 / 0.173 | 0.06 / 0.112 | 0.14 / 0.068 | 0.29 / 0.036 |
| control A2: another instance, labels shuffled | 0.00 / 0.234 | 0.02 / 0.158 | 0.06 / 0.102 | 0.17 / 0.060 | 0.39 / 0.030 |
| SA-flip tuned | 0.00 / 0.532 | 0.01 / 0.281 | 0.03 / 0.153 | 0.11 / 0.073 | 0.39 / 0.025 |
| SA-flip tuned, library penalty | 0.00 / 0.568 | 0.00 / 0.344 | 0.01 / 0.219 | 0.03 / 0.130 | 0.11 / 0.068 |
| SA-flip tuned, 1000 tuning trials | 0.00 / 0.546 | 0.01 / 0.287 | 0.02 / 0.163 | 0.09 / 0.084 | 0.30 / 0.033 |
| SA-moves tuned | 0.05 / 0.155 | 0.39 / 0.033 | 0.89 / 0.002 | 1.00 / 0.000 | 1.00 / 0.000 |
| SA-moves tuned, 1000 tuning trials | 0.05 / 0.155 | 0.38 / 0.034 | 0.89 / 0.002 | 1.00 / 0.000 | 1.00 / 0.000 |
| flip descent, restarts | 0.00 / 0.986 | 0.00 / 0.710 | 0.13 / 0.099 | 0.50 / 0.023 | 0.94 / 0.001 |
| randomised greedy tuned | 0.00 / 1.000 | 0.41 / 0.030 | 0.74 / 0.007 | 0.91 / 0.002 | 0.96 / 0.001 |
| randomised greedy tuned, a plan priced as a shot | 0.90 / 0.003 | 0.95 / 0.001 | 0.97 / 0.001 | 0.97 / 0.001 | 0.98 / 0.001 |

### slots

| Solver | B = 16 | B = 64 | B = 256 | B = 1024 | B = 4096 |
|---|---|---|---|---|---|
| random bits | 0.00 / 0.968 | 0.01 / 0.880 | 0.03 / 0.615 | 0.11 / 0.222 | 0.34 / 0.081 |
| random feasible | 0.42 / 0.064 | 0.76 / 0.024 | 0.96 / 0.004 | 1.00 / 0.000 | 1.00 / 0.000 |
| QAOA-X fixed p=1 | 0.17 / 0.143 | 0.45 / 0.060 | 0.78 / 0.021 | 0.97 / 0.003 | 1.00 / 0.000 |
| QAOA-X fixed p=2 | 0.17 / 0.141 | 0.45 / 0.060 | 0.78 / 0.021 | 0.97 / 0.003 | 1.00 / 0.000 |
| QAOA-X fixed p=3 | 0.41 / 0.076 | 0.78 / 0.021 | 0.98 / 0.002 | 1.00 / 0.000 | 1.00 / 0.000 |
| QAOA-X fixed p=2, library penalty | 0.17 / 0.141 | 0.45 / 0.060 | 0.78 / 0.021 | 0.97 / 0.003 | 1.00 / 0.000 |
| QAOA-X fixed p=2, 1000 tuning trials | 0.33 / 0.082 | 0.68 / 0.032 | 0.93 / 0.007 | 1.00 / 0.000 | 1.00 / 0.000 |
| QAOA-XY fixed p=1 | 0.90 / 0.010 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| QAOA-XY fixed p=2 | 0.97 / 0.003 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| QAOA-XY fixed p=3 | 0.92 / 0.008 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| QAOA-XY fixed p=2, 1000 tuning trials | 0.86 / 0.014 | 0.99 / 0.001 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| QAOA-XY trained p=2 | – | 0.90 / 0.010 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| ablation: QAOA-XY random angles | 0.44 / 0.069 | 0.74 / 0.027 | 0.91 / 0.009 | 0.97 / 0.003 | 0.99 / 0.001 |
| control A: phases of another instance | 0.56 / 0.049 | 0.81 / 0.019 | 0.93 / 0.008 | 0.96 / 0.005 | 0.97 / 0.003 |
| control A2: another instance, labels shuffled | 0.54 / 0.049 | 0.81 / 0.019 | 0.96 / 0.005 | 0.99 / 0.001 | 1.00 / 0.000 |
| SA-flip tuned | 0.02 / 0.892 | 0.35 / 0.410 | 0.74 / 0.088 | 0.96 / 0.005 | 1.00 / 0.000 |
| SA-flip tuned, library penalty | 0.02 / 0.686 | 0.08 / 0.238 | 0.25 / 0.100 | 0.58 / 0.042 | 0.88 / 0.012 |
| SA-flip tuned, 1000 tuning trials | 0.02 / 0.848 | 0.38 / 0.145 | 0.81 / 0.019 | 0.99 / 0.001 | 1.00 / 0.000 |
| SA-moves tuned | 0.48 / 0.059 | 0.84 / 0.016 | 0.99 / 0.001 | 1.00 / 0.000 | 1.00 / 0.000 |
| SA-moves tuned, 1000 tuning trials | 0.48 / 0.059 | 0.84 / 0.016 | 0.99 / 0.001 | 1.00 / 0.000 | 1.00 / 0.000 |
| flip descent, restarts | 0.00 / 0.998 | 0.05 / 0.762 | 0.60 / 0.042 | 0.93 / 0.006 | 1.00 / 0.000 |
| randomised greedy tuned | 0.00 / 1.000 | 0.65 / 0.036 | 0.92 / 0.007 | 1.00 / 0.000 | 1.00 / 0.000 |
| randomised greedy tuned, a plan priced as a shot | 0.91 / 0.008 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |

### sensor

| Solver | B = 16 | B = 64 | B = 256 | B = 1024 | B = 4096 |
|---|---|---|---|---|---|
| random bits | 0.00 / 0.823 | 0.00 / 0.499 | 0.00 / 0.184 | 0.02 / 0.109 | 0.07 / 0.061 |
| random feasible | 0.01 / 0.130 | 0.04 / 0.079 | 0.14 / 0.039 | 0.45 / 0.014 | 0.90 / 0.002 |
| QAOA-X fixed p=1 | 0.01 / 0.167 | 0.02 / 0.103 | 0.08 / 0.056 | 0.29 / 0.022 | 0.74 / 0.005 |
| QAOA-X fixed p=2 | 0.00 / 0.191 | 0.02 / 0.113 | 0.06 / 0.065 | 0.21 / 0.029 | 0.61 / 0.009 |
| QAOA-X fixed p=3 | 0.01 / 0.192 | 0.03 / 0.088 | 0.13 / 0.038 | 0.40 / 0.010 | 0.82 / 0.001 |
| QAOA-X fixed p=2, library penalty | 0.00 / 0.192 | 0.01 / 0.114 | 0.06 / 0.065 | 0.21 / 0.029 | 0.61 / 0.009 |
| QAOA-X fixed p=2, 1000 tuning trials | 0.01 / 0.131 | 0.04 / 0.076 | 0.16 / 0.034 | 0.49 / 0.010 | 0.92 / 0.001 |
| QAOA-XY fixed p=1 | 0.15 / 0.067 | 0.38 / 0.037 | 0.64 / 0.019 | 0.88 / 0.008 | 0.98 / 0.003 |
| QAOA-XY fixed p=2 | 0.23 / 0.044 | 0.46 / 0.016 | 0.74 / 0.003 | 0.97 / 0.000 | 1.00 / 0.000 |
| QAOA-XY fixed p=3 | 0.12 / 0.059 | 0.30 / 0.018 | 0.53 / 0.005 | 0.75 / 0.002 | 0.93 / 0.001 |
| QAOA-XY fixed p=2, 1000 tuning trials | 0.23 / 0.047 | 0.49 / 0.017 | 0.74 / 0.005 | 0.94 / 0.001 | 1.00 / 0.000 |
| QAOA-XY trained p=2 | – | 0.22 / 0.026 | 0.51 / 0.006 | 0.87 / 0.000 | 0.99 / 0.000 |
| ablation: QAOA-XY random angles | 0.09 / 0.096 | 0.21 / 0.050 | 0.39 / 0.023 | 0.60 / 0.010 | 0.79 / 0.004 |
| control A: phases of another instance | 0.07 / 0.094 | 0.19 / 0.048 | 0.41 / 0.019 | 0.69 / 0.006 | 0.86 / 0.002 |
| control A2: another instance, labels shuffled | 0.01 / 0.134 | 0.04 / 0.088 | 0.14 / 0.050 | 0.38 / 0.024 | 0.68 / 0.008 |
| SA-flip tuned | 0.00 / 0.450 | 0.05 / 0.132 | 0.18 / 0.058 | 0.37 / 0.014 | 0.63 / 0.003 |
| SA-flip tuned, library penalty | 0.00 / 0.628 | 0.00 / 0.275 | 0.01 / 0.134 | 0.04 / 0.083 | 0.14 / 0.042 |
| SA-flip tuned, 1000 tuning trials | 0.00 / 0.451 | 0.04 / 0.129 | 0.20 / 0.067 | 0.44 / 0.012 | 0.72 / 0.001 |
| SA-moves tuned | 0.06 / 0.134 | 0.48 / 0.028 | 0.98 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| SA-moves tuned, 1000 tuning trials | 0.06 / 0.134 | 0.48 / 0.028 | 0.98 / 0.000 | 1.00 / 0.000 | 1.00 / 0.000 |
| flip descent, restarts | 0.00 / 0.987 | 0.00 / 0.747 | 0.15 / 0.089 | 0.55 / 0.015 | 0.95 / 0.001 |
| randomised greedy tuned | 0.00 / 1.000 | 0.01 / 0.177 | 0.03 / 0.124 | 0.11 / 0.059 | 0.28 / 0.016 |
| randomised greedy tuned, a plan priced as a shot | 0.11 / 0.067 | 0.29 / 0.018 | 0.60 / 0.003 | 0.91 / 0.000 | 1.00 / 0.000 |

## Decision quality in the robot's units at B = 256

Mean extra cost over the exact optimum of the solver's own objective.

| Solver | allocation (cost units) | grasps (quality units) | slots (extra conflicts) | sensor (scaled variance) |
|---|---|---|---|---|
| random bits | 18.200 | 0.960 | 6.021 | 0.289 |
| random feasible | 0.757 | 0.216 | 0.037 | 0.065 |
| QAOA-X fixed p=1 | 1.947 | 0.341 | 0.218 | 0.092 |
| QAOA-X fixed p=2 | 1.934 | 0.350 | 0.216 | 0.107 |
| QAOA-X fixed p=3 | 0.744 | 0.304 | 0.021 | 0.060 |
| QAOA-X fixed p=2, library penalty | 1.934 | 0.351 | 0.216 | 0.107 |
| QAOA-X fixed p=2, 1000 tuning trials | 0.729 | 0.269 | 0.071 | 0.056 |
| QAOA-X trained p=2 | 5.615 | 0.529 | 0.817 | 0.143 |
| QAOA-XY fixed p=1 | 0.000 | 0.001 | 0.000 | 0.037 |
| QAOA-XY fixed p=2 | 0.000 | 0.000 | 0.000 | 0.005 |
| QAOA-XY fixed p=3 | 0.000 | 0.000 | 0.000 | 0.006 |
| QAOA-XY fixed p=2, 1000 tuning trials | 0.000 | 0.000 | 0.000 | 0.010 |
| QAOA-XY trained p=2 | 0.212 | 0.153 | 0.003 | 0.007 |
| ablation: QAOA-XY random angles | 2.034 | 0.293 | 0.089 | 0.035 |
| control A: phases of another instance | 2.764 | 0.387 | 0.074 | 0.028 |
| control A2: another instance, labels shuffled | 2.468 | 0.353 | 0.044 | 0.082 |
| SA library default | 12.664 | 1.672 | 1.907 | 0.769 |
| SA-flip tuned | 0.672 | 0.533 | 0.951 | 0.083 |
| SA-flip tuned, library penalty | 5.878 | 0.763 | 0.983 | 0.217 |
| SA-flip tuned, 1000 tuning trials | 0.613 | 0.569 | 0.189 | 0.099 |
| SA-moves tuned | 0.001 | 0.008 | 0.010 | 0.001 |
| SA-moves tuned, 1000 tuning trials | 0.001 | 0.008 | 0.010 | 0.001 |
| flip descent, restarts | 3.532 | 0.346 | 0.428 | 0.140 |
| randomised greedy tuned | 0.017 | 0.023 | 0.077 | 0.192 |
| randomised greedy tuned, a plan priced as a shot | 0.000 | 0.004 | 0.000 | 0.004 |
| constructive greedy (one plan) | 0.135 | 0.042 | 0.233 | 0.308 |

Sensor schedules under the exact Kalman model, weighted RMS position standard deviation (m), mean of 10 missions: exact optimum 11.376, optimum of the quadratic model 11.399, uniform spacing 11.571.

| Budget | random feasible | QAOA-XY fixed p=2 | SA-moves tuned |
|---|---|---|---|
| 16 | 11.449 | 11.419 | 11.430 |
| 64 | 11.426 | 11.401 | 11.399 |
| 256 | 11.407 | 11.399 | 11.399 |

Median milliseconds per decision on the machine used (Python, one thread; no quantum run time is estimated): allocation: greedy 0.07, branch_and_bound 0.15, enumeration 0.63, annealing 4.56; grasps: greedy 0.03, branch_and_bound 0.40, enumeration 0.79, annealing 2.64; slots: greedy 0.04, branch_and_bound 0.12, enumeration 0.37, annealing 2.61; sensor: greedy 0.03, branch_and_bound 0.35, annealing 2.78.

## Controls

Control A (phases of another instance) minus random feasible sampling, success: allocation -0.18 [-0.26, -0.10], grasps -0.07 [-0.11, -0.01], slots -0.04 [-0.12, +0.02], sensor +0.27 [+0.16, +0.39].

Control A2 (the same with labels shuffled, post hoc): allocation -0.19 [-0.26, -0.11], grasps -0.08 [-0.10, -0.04], slots -0.01 [-0.06, +0.03], sensor -0.01 [-0.05, +0.04].

Relative change of the single-shot probability of an optimum: control A allocation -0.41 [-0.88, +0.22], grasps -0.32 [-0.86, +0.53], slots +0.97 [+0.46, +1.64], sensor +10.49 [+2.62, +23.80]; control A2 allocation -0.40 [-0.87, +0.39], grasps -0.55 [-0.79, -0.24], slots +0.79 [+0.45, +1.11], sensor +0.06 [-0.30, +0.48].

Control B (separable allocation): constructive greedy with 18 evaluations 1.00; with 18 shots QAOA-XY 0.94, random feasible 0.02, SA-moves 0.22; with 256: 1.00, 0.30, 1.00.

## Noise proxy: success of fixed p = 2 circuits at B = 256 (1 % readout error)

| Problem | two-qubit gates X / XY | error 0 | 0.001 | 0.005 | 0.01 | random bits | random feasible |
|---|---|---|---|---|---|---|---|
| allocation | 252 / 276 | 0.08 / 1.00 | 0.06 / 1.00 | 0.02 / 0.99 | 0.01 / 0.81 | 0.00 | 0.30 |
| grasps | 480 / 1280 | 0.05 / 1.00 | 0.03 / 0.90 | 0.01 / 0.02 | 0.00 / 0.00 | 0.00 | 0.13 |
| slots | 204 / 228 | 0.75 / 1.00 | 0.71 / 1.00 | 0.51 / 1.00 | 0.29 / 0.98 | 0.03 | 0.96 |
| sensor | 480 / 1280 | 0.06 / 0.70 | 0.04 / 0.45 | 0.01 / 0.01 | 0.00 / 0.00 | 0.00 | 0.14 |

## Sizes

Medians over 10 instances. Samples to 99 % for samplers; success at B = 256; nodes for branch and bound.

| Problem | qubits | plans | random bits | QAOA-X | random feasible | QAOA-XY | XY gain over random feasible | success: random feasible / QAOA-XY / SA-moves | B&B nodes |
|---|---|---|---|---|---|---|---|---|---|
| allocation 3x3 | 9 | 27 | 2356 | 250 | 122 | 7 | 13.6 | 1.00 / 1.00 / 1.00 | 9 |
| allocation 3x4 | 12 | 81 | 18860 | 869 | 371 | 18 | 18.2 | 0.96 / 1.00 / 1.00 | 12 |
| allocation 3x5 | 15 | 243 | 1.5e+05 | 3227 | 1117 | 28 | 38.0 | 0.65 / 1.00 / 1.00 | 15 |
| allocation 3x6 | 18 | 729 | 1.2e+06 | 11833 | 3355 | 33 | 96.3 | 0.30 / 1.00 / 1.00 | 25 |
| allocation 3x7 | 21 | 2187 | 9.7e+06 | – | 10069 | 52 | 199.9 | 0.11 / 1.00 / 0.95 | 57 |
| allocation 3x8 | 24 | 6561 | 7.7e+07 | – | 30212 | 59 | 500.4 | 0.04 / 1.00 / 1.00 | 51 |
| allocation 3x9 | 27 | 19683 | 6.2e+08 | – | 90641 | 148 | 606.3 | 0.01 / 0.99 / 0.92 | 61 |
| allocation 3x10 | 30 | 59049 | 4.9e+09 | – | 2.7e+05 | 144 | 1894.9 | 0.00 / 0.99 / 0.99 | 100 |
| grasps 8x2 | 8 | 28 | 1177 | 225 | 127 | 14 | 8.0 | 1.00 / 1.00 / 1.00 | 6 |
| grasps 12x3 | 12 | 220 | 18860 | 1569 | 1011 | 27 | 34.2 | 0.69 / 1.00 / 0.99 | 16 |
| grasps 16x4 | 16 | 1820 | 3.0e+05 | 21625 | 8379 | 108 | 76.8 | 0.13 / 1.00 / 0.91 | 62 |
| grasps 20x5 | 20 | 15504 | 4.8e+06 | – | 71396 | 330 | 215.0 | 0.02 / 0.91 / 0.67 | 195 |
| slots 3x3 | 9 | 27 | 292 | 25 | 13 | 9 | 1.3 | 1.00 / 1.00 / 1.00 | 9 |
| slots 4x3 | 12 | 81 | 1046 | 41 | 18 | 14 | 1.3 | 1.00 / 1.00 / 1.00 | 12 |
| slots 5x3 | 15 | 243 | 5986 | 127 | 42 | 16 | 2.7 | 1.00 / 1.00 / 1.00 | 36 |
| slots 6x3 | 18 | 729 | 50298 | 477 | 138 | 11 | 9.2 | 0.99 / 1.00 / 1.00 | 78 |
| slots 7x3 | 21 | 2187 | 6.7e+05 | – | 697 | 22 | 23.0 | 0.76 / 1.00 / 1.00 | 84 |
| slots 8x3 | 24 | 6561 | 2.7e+06 | – | 1047 | 37 | 21.4 | 0.61 / 1.00 / 0.97 | 238 |
| slots 9x3 | 27 | 19683 | 3.0e+07 | – | 4404 | 89 | 48.8 | 0.27 / 1.00 / 0.94 | 367 |
| slots 10x3 | 30 | 59049 | 1.2e+08 | – | 6607 | 108 | 64.1 | 0.22 / 0.99 / 0.93 | 471 |
| sensor 8x2 | 8 | 28 | 1177 | 205 | 127 | 62 | 2.0 | 1.00 / 1.00 / 1.00 | 7 |
| sensor 12x3 | 12 | 220 | 18860 | 1568 | 1011 | 840 | 1.3 | 0.69 / 0.73 / 1.00 | 16 |
| sensor 16x4 | 16 | 1820 | 3.0e+05 | 21298 | 8379 | 1500 | 4.9 | 0.14 / 0.61 / 0.98 | 55 |
| sensor 20x5 | 20 | 15504 | 4.8e+06 | – | 71396 | 1752 | 42.6 | 0.02 / 0.53 / 0.86 | 124 |

Growth of log2(samples to 99 %) per qubit over these sizes (descriptive, bootstrap interval over instances; not an asymptotic exponent):

* allocation: random bits 1.00 [1.00, 1.00], x 0.62 [0.61, 0.63], random feasible 0.53 [0.53, 0.53], xy 0.20 [0.15, 0.23]
* grasps: random bits 1.00 [1.00, 1.00], x 0.82 [0.82, 0.82], random feasible 0.76 [0.76, 0.76], xy 0.39 [0.35, 0.48]
* slots: random bits 0.93 [0.87, 1.01], x 0.48 [0.35, 0.62], random feasible 0.47 [0.41, 0.55], xy 0.17 [0.12, 0.22]
* sensor: random bits 1.00 [1.00, 1.00], x 0.84 [0.83, 0.85], random feasible 0.76 [0.76, 0.76], xy 0.38 [0.21, 0.58]
