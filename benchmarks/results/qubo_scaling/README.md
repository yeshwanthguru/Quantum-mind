# QUBO scaling beyond enumeration (simulated instances)

Produced by `python benchmarks/qubo_scaling_benchmark.py`. Random robot-problem instances (simulated). Feasible = share of instances where the answer is a valid plan; gap = mean extra objective over the exact optimum (up to 20 variables) or the best plan any solver found (above 20 variables, so an upper bound on the true gap), over feasible answers only. QAOA is simulated exactly and only run up to 12 variables.

## allocation 3x4 (12 variables, exact optimum)

| Solver | Feasible | Mean gap | At optimum / best known | Seconds |
|---|---|---|---|---|
| greedy descent | 1.00 | 0.000 | 1.00 | 0.00 |
| simulated annealing | 1.00 | 1.548 | 0.40 | 0.45 |
| tabu search | 1.00 | 0.000 | 1.00 | 0.13 |
| parallel tempering | 1.00 | 0.000 | 1.00 | 0.25 |
| random sampling | 1.00 | 1.900 | 0.40 | 0.00 |
| QAOA (depth 2) | 1.00 | 0.949 | 0.60 | 2.34 |

Tabu search vs parallel tempering, paired sign-flip test on gaps: p = 1.0000 (Holm 1.0000).

## allocation 4x10 (40 variables, best known)

| Solver | Feasible | Mean gap | At optimum / best known | Seconds |
|---|---|---|---|---|
| greedy descent | 1.00 | 1.022 | 0.30 | 0.01 |
| simulated annealing | 1.00 | 15.173 | 0.00 | 1.34 |
| tabu search | 1.00 | 0.000 | 1.00 | 0.25 |
| parallel tempering | 1.00 | 7.805 | 0.00 | 0.67 |
| random sampling | 0.00 | – | 0.00 | 0.00 |

Tabu search vs parallel tempering, paired sign-flip test on gaps: p = 0.0025 (Holm 0.0300).

## allocation 6x15 (90 variables, best known)

| Solver | Feasible | Mean gap | At optimum / best known | Seconds |
|---|---|---|---|---|
| greedy descent | 1.00 | 4.561 | 0.00 | 0.03 |
| simulated annealing | 1.00 | 40.202 | 0.00 | 2.46 |
| tabu search | 1.00 | 0.000 | 1.00 | 0.49 |
| parallel tempering | 1.00 | 26.468 | 0.00 | 1.16 |
| random sampling | 0.00 | – | 0.00 | 0.01 |

Tabu search vs parallel tempering, paired sign-flip test on gaps: p = 0.0025 (Holm 0.0300).

## allocation 8x20 (160 variables, best known)

| Solver | Feasible | Mean gap | At optimum / best known | Seconds |
|---|---|---|---|---|
| greedy descent | 1.00 | 7.996 | 0.00 | 0.07 |
| simulated annealing | 1.00 | 63.028 | 0.00 | 4.59 |
| tabu search | 1.00 | 0.000 | 1.00 | 0.97 |
| parallel tempering | 1.00 | 51.188 | 0.00 | 2.17 |
| random sampling | 0.00 | – | 0.00 | 0.04 |

Tabu search vs parallel tempering, paired sign-flip test on gaps: p = 0.0025 (Holm 0.0300).

## scheduling 3 (12 variables, exact optimum)

| Solver | Feasible | Mean gap | At optimum / best known | Seconds |
|---|---|---|---|---|
| greedy descent | 1.00 | 0.000 | 1.00 | 0.01 |
| simulated annealing | 1.00 | 0.000 | 1.00 | 0.42 |
| tabu search | 1.00 | 0.000 | 1.00 | 0.12 |
| parallel tempering | 1.00 | 0.000 | 1.00 | 0.25 |
| random sampling | 1.00 | 0.000 | 1.00 | 0.00 |
| QAOA (depth 2) | 1.00 | 0.000 | 1.00 | 4.97 |

Tabu search vs parallel tempering, paired sign-flip test on gaps: p = 1.0000 (Holm 1.0000).

## scheduling 10 (40 variables, best known)

| Solver | Feasible | Mean gap | At optimum / best known | Seconds |
|---|---|---|---|---|
| greedy descent | 1.00 | 0.000 | 1.00 | 0.01 |
| simulated annealing | 1.00 | 1.200 | 0.30 | 1.31 |
| tabu search | 1.00 | 0.000 | 1.00 | 0.22 |
| parallel tempering | 1.00 | 0.000 | 1.00 | 0.66 |
| random sampling | 0.00 | – | 0.00 | 0.00 |

Tabu search vs parallel tempering, paired sign-flip test on gaps: p = 1.0000 (Holm 1.0000).

## scheduling 25 (100 variables, best known)

| Solver | Feasible | Mean gap | At optimum / best known | Seconds |
|---|---|---|---|---|
| greedy descent | 1.00 | 0.000 | 1.00 | 0.03 |
| simulated annealing | 1.00 | 5.800 | 0.00 | 3.22 |
| tabu search | 1.00 | 0.000 | 1.00 | 0.60 |
| parallel tempering | 1.00 | 3.300 | 0.00 | 1.55 |
| random sampling | 0.00 | – | 0.00 | 0.02 |

Tabu search vs parallel tempering, paired sign-flip test on gaps: p = 0.0025 (Holm 0.0300).

## scheduling 40 (160 variables, best known)

| Solver | Feasible | Mean gap | At optimum / best known | Seconds |
|---|---|---|---|---|
| greedy descent | 1.00 | 0.200 | 0.80 | 0.06 |
| simulated annealing | 1.00 | 9.600 | 0.00 | 4.34 |
| tabu search | 1.00 | 0.000 | 1.00 | 0.86 |
| parallel tempering | 1.00 | 7.200 | 0.00 | 2.18 |
| random sampling | 0.00 | – | 0.00 | 0.04 |

Tabu search vs parallel tempering, paired sign-flip test on gaps: p = 0.0025 (Holm 0.0300).

## grasps 12 (12 variables, exact optimum)

| Solver | Feasible | Mean gap | At optimum / best known | Seconds |
|---|---|---|---|---|
| greedy descent | 1.00 | 0.000 | 1.00 | 0.01 |
| simulated annealing | 1.00 | 0.342 | 0.20 | 0.48 |
| tabu search | 1.00 | 0.000 | 1.00 | 0.13 |
| parallel tempering | 1.00 | 0.000 | 1.00 | 0.27 |
| random sampling | 1.00 | 0.305 | 0.20 | 0.00 |
| QAOA (depth 2) | 1.00 | 0.062 | 0.50 | 3.75 |

Tabu search vs parallel tempering, paired sign-flip test on gaps: p = 1.0000 (Holm 1.0000).

## grasps 40 (40 variables, best known)

| Solver | Feasible | Mean gap | At optimum / best known | Seconds |
|---|---|---|---|---|
| greedy descent | 1.00 | 0.432 | 0.00 | 0.01 |
| simulated annealing | 1.00 | 4.827 | 0.00 | 1.78 |
| tabu search | 1.00 | 0.000 | 1.00 | 0.38 |
| parallel tempering | 1.00 | 2.229 | 0.00 | 0.96 |
| random sampling | 1.00 | 6.110 | 0.00 | 0.00 |

Tabu search vs parallel tempering, paired sign-flip test on gaps: p = 0.0025 (Holm 0.0300).

## grasps 100 (100 variables, best known)

| Solver | Feasible | Mean gap | At optimum / best known | Seconds |
|---|---|---|---|---|
| greedy descent | 1.00 | 3.983 | 0.00 | 0.03 |
| simulated annealing | 1.00 | 22.938 | 0.00 | 3.39 |
| tabu search | 1.00 | 0.000 | 1.00 | 0.69 |
| parallel tempering | 1.00 | 17.046 | 0.00 | 1.67 |
| random sampling | 0.00 | – | 0.00 | 0.02 |

Tabu search vs parallel tempering, paired sign-flip test on gaps: p = 0.0025 (Holm 0.0300).

## grasps 160 (160 variables, best known)

| Solver | Feasible | Mean gap | At optimum / best known | Seconds |
|---|---|---|---|---|
| greedy descent | 1.00 | 11.970 | 0.00 | 0.06 |
| simulated annealing | 1.00 | 51.795 | 0.00 | 5.02 |
| tabu search | 1.00 | 0.000 | 1.00 | 1.04 |
| parallel tempering | 1.00 | 43.708 | 0.00 | 2.43 |
| random sampling | 0.00 | – | 0.00 | 0.04 |

Tabu search vs parallel tempering, paired sign-flip test on gaps: p = 0.0025 (Holm 0.0300).

## Reading

* **Tabu search** found the best known plan on every instance at every size (up to 160 variables) in about a second. Above 20
  variables the reference is the best plan any of these solvers found, so tabu's zero gap is partly by construction: it says
  that none of the others beat it, not that its plans are optimal.
* **Parallel tempering and simulated annealing** stay feasible but fall far behind as the problems grow (allocation 8x20: extra
  cost 51 and 63 against tabu's best; grasps 160: 44 and 52). Both move by single flips, and on penalty encodings the objective
  only matters at temperatures where the penalty barrier is frozen. Greedy descent with restarts beats both.
* **Random sampling** stops finding any valid plan from 40 variables on.
* **QAOA** (depth 2, exact simulation, only up to 12 variables) found the optimum in 60% of allocation instances and 50% of grasp
  instances, where greedy descent and tabu search found it in all of them; on the small scheduling instances every solver,
  including random sampling, was optimal. Nothing here suggests a quantum advantage; the problems that matter for a robot team
  are far beyond what can be simulated exactly.
