# Protocol: QAOA on robot problems against matched classical solvers, and evaluation choices that change the verdict

Written before any outcome was computed (only run-time checks of the simulator and of the sensor model had been made).
Changes made afterwards are listed under "Deviations" at the end, with the reason. Everything is **simulated**.

## Question

At an equal budget, what do QAOA variants achieve on four robot problems, and how much do common evaluation choices change the
apparent result? No direction is assumed. Constraint-preserving QAOA for allocation is known work; no new algorithm is proposed.

## Problems and instances

| Family | Generator (library builder) | Primary size | Qubits | Feasible plans D |
|---|---|---|---|---|
| allocation | costs U(1, 9), balance 0.3, 3 robots (`multi_robot_allocation`) | 6 tasks | 18 | 729 |
| grasps | quality U(0, 1), conflicts U(0, 0.6) symmetrised (`grasp_selection`) | 4 of 16 | 16 | 1820 |
| slots | conflict probability 0.7, 3 slots (`slot_scheduling`); graphs without a conflict, or for which every plan is equal, are redrawn | 6 robots | 18 | 729 |
| sensor | `random_mission`, all slots usable, dt 0.5 s, local quadratic model around uniform spacing | 4 of 16 | 16 | 1820 |

30 test instances per family at the primary size (seeds 1000 to 1029), 8 separate tuning instances (seeds 0 to 7). The instance is the
statistical unit. Scaling: 10 test instances per size (seeds 2000+): allocation 3 to 10 tasks, slots 3 to 10 robots, grasps and sensor
(8,2) (12,3) (16,4) (20,5). The penalty form is simulated up to 18 qubits; the constraint-preserving form in its feasible subspace.

## Budget

One unit = one evaluated candidate = one circuit shot = one proposed classical move = one neighbour examined by descent = one marginal cost
examined by a constructive method = one branch-and-bound node. Primary budget **B = 256** (smaller than D in every family, so feasible enumeration does not fit);
sweep B = 16, 64, 256, 1024, 4096. For per-instance training, B includes the training shots. Wall-clock time of quantum hardware is not
estimated. Offline tuning on the tuning instances is free for everyone but equal: 200 configurations per tuned solver, one search
routine (60 random, then 140 Gaussian steps from the incumbent), one criterion (mean success at B = 256 minus mean loss).

## Solvers

Every solver returns the best *feasible* candidate among all it evaluated (feasibility is cheap to check on a robot).

* Exact: feasible enumeration (ground truth, D evaluations) and depth-first branch and bound (nodes counted).
* Constructive greedy (one plan); best-improvement single-flip descent with restarts at the library's penalty.
* SA-flip: single-flip annealing on the penalty QUBO; tuned (start and end temperature, restarts, penalty), and the library's
  `simulated_annealing` with its default schedule and penalty, cut to B // n sweeps and one restart.
* SA-move: annealing on feasible moves (reassign one task, swap one item); tuned (temperatures, restarts).
* Randomised greedy: sequential softmax construction with one tuned temperature, n marginal evaluations charged per one-hot plan and k n per subset.
* Random: uniform bit strings; uniform feasible plans. Both with B samples.
* QAOA-X: penalty QUBO, transverse-field mixer, start in the uniform state. Penalty multiplier (of the library default) is tuned in [1/64, 1].
* QAOA-XY: cost on the true objective, complete-graph XY mixer (ideal exponential) within each one-hot block or over all items, start
  in the uniform feasible state.
* Angle modes: *fixed* (tuned offline once per family and size, all B shots used for sampling) at depth 1, 2, 3; *trained* (COBYLA, 16
  evaluations with B/32 shots each from a generic linear ramp, the rest for sampling, best over **all** shots counted) at depth 2.
* The cost angle is divided by the root-mean-square size of the instance's cost terms (known without solving it).

## Ablation and controls

* Ablation: zero angles (identical to random sampling by construction) and random angles (mean of 20 draws), same shots.
* Control A: the phase uses *another* instance's cost. The circuit is as deep, but carries no information on the instance. Expected: equal to random feasible sampling.
* Control B: allocation with balance 0, which separates over tasks; constructive greedy is exact with n evaluations.

## Metrics

Per instance: probability of returning an exact optimum within B (**success, primary**); expected loss (gap to the optimum over the gap of the worst
feasible plan; no feasible plan = 1); single-shot feasible fraction; single-shot probability of an optimum; samples to 99 % =
ln 0.01 / ln(1 - p), training shots added where they apply. Exact formulae for independent samplers; 200 runs (annealing, descent, randomised greedy) or 10
runs (trained QAOA, library annealing) otherwise.

## Tests

Paired over instances with `quantum_mind.evaluation` (`paired_permutation_test`, 5000 permutations; `paired_bootstrap_difference`, 2000
resamples, 95 %). Primary family, 6 x 4 = 24 tests at B = 256 on success, Holm-corrected:

1. QAOA-X fixed p=2 against uniform random. 2. QAOA-XY fixed p=2 against random feasible. 3. QAOA-XY trained p=2 against random feasible.
4. QAOA-X fixed p=2 against tuned SA-flip. 5. QAOA-XY fixed p=2 against tuned SA-move. 6. QAOA-XY fixed p=2 against random angles.

A "no difference" statement needs the 95 % interval inside +/- 0.05. All else is secondary.

## Evaluation choices (second Holm family)

Effect = apparent result under the choice minus the result under the sound alternative; positive = flatters QAOA. Success scale unless stated.

| Choice | Effect |
|---|---|
| C1 best-of-B reported without a sampling null | success of random sampling with the same B (a: QAOA-X, uniform; b: QAOA-XY, feasible) |
| C2 training cost ignored | XY p=2 trained on exact expectations (COBYLA, 3 starts, at most 100 evaluations each) with B free sampling shots, minus trained with cost charged |
| C3 weak annealing | tuned minus library-default annealing (a: SA-flip; b: SA-move) |
| C4 one penalty for all | (QAOA-X minus SA-flip) at the library penalty, each tuned there, minus the same with each solver's own penalty |
| C5 feasible-only reporting | loss of QAOA-X with infeasible runs counted minus loss over feasible runs only |
| C6 wrong null | success of random feasible minus uniform random: advantage gained by comparing QAOA-XY with uniform bit strings |
| C7 approximation ratio on the penalised energy range | library ratio of QAOA-X's mean energy minus (1 - expected single-shot loss) |
| C8 small sizes | success of QAOA-XY p=2 at the smallest scaling size minus the primary size (unpaired test) |
| C9 only the final read-out scored | trained XY scored on the final read-out minus on all shots (expected <= 0: penalises QAOA) |
| C10 best of 10 repeats reported | 1 - (1 - s)^10 minus s for trained XY |

## Noise

Global depolarising proxy: with probability (1 - e)^G the ideal output, else a uniform bit string; e = 0.001, 0.005, 0.01 per two-qubit gate; G counts two
CX per ZZ term and per XY pair, 2(d - 1) per W block and 5nk for a k-subset start state, all-to-all connectivity. Readout: independent 1 % bit flips.
Applied to fixed p=2 circuits. Checked against Pauli-trajectory simulation on a small circuit.

## Validation

Brute force over all bit strings against the feasible table; an independent Qiskit simulation of QAOA-X; matrix exponentials in the full space
for QAOA-XY; norm and feasible-subspace invariants; exact sampling formulae against Monte Carlo; branch and bound against enumeration.

## Limits fixed in advance

Sizes here can be enumerated classically in milliseconds: nothing about asymptotic behaviour or quantum advantage can be concluded, and
trends over size are descriptive.

## Deviations

The text above is unchanged since it was hashed (SHA-256 of the file before any deviation was added, with "(none at the time of writing)" here:
`631ec8c7fe9efaf63525d2fb5c2254260c0729c9a03097690f7bc45c10b908e2`).

D1 (added after the first tuning scores on the tuning instances, before any test instance was solved). On allocation several tuned solvers, quantum and
classical, reach the maximum tuning score at B = 256, so the primary comparison may be decided by a ceiling. A second, tighter budget
**B = 32** is added, for which the solvers are tuned again with the same effort; the same six comparisons are reported there with their own Holm correction, as
secondary results. The primary family at B = 256 is unchanged. (Randomised greedy cannot build one subset plan with 32 evaluations.)

D2 (before any test instance was solved, for run time only). Trained QAOA-X uses 4 runs per instance instead of 10, and only at B = 256.

D3 (before any test instance was solved). The tuned cost angle of QAOA-XY sat at the upper end of its search range (4) on the tuning
instances. The range was doubled to 8, for the random-angle ablation too, and QAOA-XY was tuned again so that it is not held back by the search box.

D4 (before any test instance was solved). The tuning scores show that the price of a sample matters: a QAOA shot is charged one unit although its circuit applies all cost
coefficients p times, while a plan built by randomised greedy is charged every coefficient it reads. A variant of randomised greedy priced
like a shot (one unit per plan) is added, tuned with the same effort, and choice C11 = its success minus that of the fully charged variant at B = 32
(a method that cannot afford one plan counts as 0).

D5 (post hoc: added after a trial run on the first four test instances of each problem had been seen; nothing above was changed or removed).
(a) Control A failed for the sensor problem, because missions share structure (early and late slots play the same role in all of them), so another
instance's phases do carry information. Control A2 also renames the items at random. Both controls are also compared on the single-shot probability of an
optimum, because best-of-B success is concave in it. (b) Tuning effort: the depth-2 QAOA-X result was not better than depth 1, which points to the
search; the four main solvers are tuned again with 1000 configurations each. (c) Two further rivals for QAOA-XY, reported as a separate
Holm family: randomised greedy with a plan priced as a shot, and branch and bound (optimum proven within B nodes). (d) Feasible-only
reporting is also evaluated for a single shot. The interrupted first full run was stopped without looking at it and repeated with these additions.

D6 (post hoc, after the full run). "Optimum proven within B nodes" judges branch and bound more strictly than the samplers, which never prove anything.
It is replaced in the comparison by "optimal plan held after B nodes", and both are tabulated. Because C11 shows that the price of a candidate can
decide the comparison, the effort to the optimum is also given in cost coefficients read.
QAOA-X is also compared with random feasible plans, and with itself after the larger tuning effort of D5b.

D7 (wording only, found in a review after the run). The text above says that the cost angle is divided by the root-mean-square size of the cost terms. The code, in
tuning and in every reported run, divides by the root of their summed squares, as its documentation says. No result changes.
