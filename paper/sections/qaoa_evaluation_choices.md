# QAOA on robot problems at an equal budget (section draft)

*All results are simulated. Protocol, hash and six deviations: `paper/protocols/qaoa_evaluation_choices_protocol.md`. Data: `benchmarks/results/qaoa_evaluation_choices/`.*

**Question.** What does QAOA achieve on four robot decisions when every method may evaluate the same number of candidate plans, and which reporting
habits would make it look better than it is?

**Related work.** Unequal tuning effort ([Bucher et al. 2024](https://arxiv.org/abs/2405.07624)), matched random controls
([Sharma and Lau 2026](https://arxiv.org/abs/2607.11637)) and per-shot reporting ([Dolzhkov et al. 2026](https://arxiv.org/abs/2604.08367)) have been
studied, mostly on other problems. In robotics, constraint-preserving QAOA for drone assignment was set against brute force
([Bang et al. 2026](https://arxiv.org/abs/2606.14252)). We add effect sizes for several choices on the same robot instances.

**Set-up.** Task allocation (3 robots, 6 tasks), grasp selection (4 of 16), slot scheduling (6 robots, 3 slots) and scheduling of a quantum
accelerometer (4 of 16 slots) need 16 to 18 qubits and have 729 to 1,820 feasible plans. Each decision has 256 evaluations: one shot, one annealing move
or one branch-and-bound node counts as one, and training shots are charged. QAOA-X uses a penalty; QAOA-XY keeps to feasible plans. *Fixed* angles
were tuned offline on 8 separate instances, with 200 trials for every tuned solver; *trained* angles are optimised on the instance itself. We
report the probability of returning an exact optimum over 30 instances.

| Solver, 256 evaluations | allocation | grasps | slots | sensor |
|---|---|---|---|---|
| random feasible plans | 0.30 | 0.13 | 0.96 | 0.14 |
| QAOA-X, fixed, p = 2 | 0.09 | 0.05 | 0.78 | 0.06 |
| QAOA-X, fixed, five times the tuning | 0.31 | 0.09 | 0.93 | 0.16 |
| QAOA-XY, fixed, p = 2 | 1.00 | 1.00 | 1.00 | 0.74 |
| QAOA-XY, trained, p = 2 | 0.65 | 0.22 | 1.00 | 0.51 |
| annealing on feasible moves | 0.99 | 0.89 | 0.99 | 0.98 |
| branch and bound (nodes to proof, median) | 1.00 (24) | 1.00 (54) | 1.00 (61) | 1.00 (64) |

**Results.** Penalty QAOA did worse than drawing random feasible plans (by 0.08 to 0.20), and about the same after more tuning (-0.04 to +0.02). QAOA-XY with
fixed angles was far better than random feasible plans, and its random-angle ablation was worse in every problem, so the effect is real. Against tuned annealing the
result is mixed: +0.11 [0.08, 0.15] on grasps, -0.24 [-0.32, -0.16] on the sensor, and within 0.02 on the other two. With only 32 evaluations
QAOA-XY beat annealing by 0.22 to 0.60. That lead depends on the price of a sample. A shot is charged as one evaluation although its circuit
applies every cost term twice. A randomised greedy method charged in the same way was level on allocation (+0.01 [-0.01, 0.04]), ahead on grasps
(-0.17 [-0.24, -0.10]) and behind on slots (+0.05) and the sensor (+0.23). Branch and bound proved every optimum in at most 168 nodes.

**Evaluation choices.** Change in the apparent success of QAOA (positive = flattering), with 95 % intervals:

| Choice | allocation | grasps | slots | sensor |
|---|---|---|---|---|
| training shots not counted | +0.35 [0.30, 0.40] | +0.77 [0.72, 0.82] | +0.00 [0.00, 0.01] | +0.10 [0.04, 0.16] |
| rival: library-default bit-flip annealing, not tuned annealing on feasible moves | +0.99 [0.99, 1.00] | +0.89 [0.85, 0.92] | +0.91 [0.87, 0.94] | +0.98 [0.97, 0.99] |
| one default penalty for all solvers | +0.42 [0.36, 0.49] | +0.02 [0.02, 0.02] | +0.49 [0.39, 0.57] | +0.17 [0.09, 0.26] |
| random bit strings, not feasible plans, as the null | +0.30 [0.30, 0.30] | +0.13 [0.13, 0.13] | +0.93 [0.92, 0.95] | +0.14 [0.13, 0.15] |
| best of ten repeats | +0.35 [0.30, 0.40] | +0.56 [0.48, 0.62] | +0.00 [0.00, 0.01] | +0.41 [0.31, 0.49] |
| circuit cost not priced (32 evaluations) | +0.47 [0.35, 0.59] | +0.95 [0.87, 0.99] | +0.42 [0.32, 0.53] | +0.18 [0.11, 0.25] |
| only the final read-out scored | -0.22 [-0.26, -0.18] | -0.07 [-0.10, -0.04] | -0.02 [-0.03, -0.01] (not significant after Holm correction, p = 0.61) | -0.18 [-0.23, -0.13] |

An approximation ratio measured on the penalised energy range gave QAOA-X 0.86 to 0.97, but uniformly random bits scored 0.75 to 0.86. On slot scheduling, random feasible
plans alone reached 0.96, so a high success rate there shows nothing. Reporting only feasible runs, which we expected to matter, changed nothing for
the best of 256 shots; for a single shot it hid 0.28 to 0.53 of the loss. The last row of the table goes against QAOA: biases run both ways.

**For a robot.** Problems of this size need no sampler: our Python branch and bound took 0.1 to 0.4 ms (median). On the sensor problem, 256
random feasible plans gave a position error of 11.407 m against 11.399 m for QAOA-XY and annealing, a difference with no practical meaning. A simple
noise model also removed QAOA-XY's lead on grasps and the sensor at a two-qubit error of 0.5 % (success 0.02 and 0.01, below random feasible plans).

**Limits.** These sizes can be enumerated and say nothing about asymptotic advantage. The mixer is ideal, angles were tuned on exact simulations,
and hardware run time was not estimated. Instances are synthetic and one sensor control failed because missions resemble each other.
