# Protocol: what does a robot lose by planning with the wrong human model?

Fixed before any decision result was computed. Known beforehand: the published fits and AIC values of the path models (manuscript 3.3), the
group sizes, and the run time of the fits. The data had therefore been seen; only the decision analysis is new. Changes made after the first run are listed at the end.

## Question

If people follow model A and the robot plans with model B, both fitted to the same real answers, how much decision quality is lost, and when?

## Decision problem

A person starts at "no" and receives 12 pieces of evidence. Their answer after piece 12 is the outcome. The robot must commit to preparing for
"yes" or for "no" before that. At pieces 2, 4, 6, 8, 10 it may ask, see the answer, and then commit or wait; it may also commit at the start.

- Costs: `ask` per question in {0, 0.01, 0.03, 0.1}; `delay` for waiting through all the evidence, in proportion to the time of commitment, in
  {0, 0.05, 0.15, 0.4}; wrong commitment (false yes, false no) in {(1, 0.25), (1, 1), (0.25, 1)}. The largest error costs 1. All 48 cells are used and reported.
- Policies are exact: dynamic programming over all histories of (not asked, "no", "yes").

## Human models

Qubit with discount, reset chain with discount, Markov switching, commitment accumulator: the better version of each in the published fits. Truth:
each of the four, fitted to a bootstrap sample of the people of one experiment (60 samples per experiment, 120 in all).

## Planners

The four models; qubit without coherence (off-diagonal terms removed after each answer) and chain without reset (shape = 1), both refitted; equal-weight average and
Akaike-weight average of the four models; a model-free rule chosen by lowest training cost from a small fixed class (never ask; ask on an equally spaced schedule, stop at question m and
commit to the last answer; or commit "yes" at the first "yes", otherwise "no" at question m); a fixed schedule (ask once at piece 6, commit to the answer); never ask (commit to the
better constant action); and an oracle that knows the truth. Planners are fitted to a different bootstrap sample from the truth, so a planner of the right family also pays for estimation.

## Outcomes and decision rules

1. **Primary (simulated people, parameters from real data).** Regret = expected cost minus the oracle's, averaged over the 48 cells: matrix of planner by truth. Also over the
   *active* cells, where the oracle asks at least once, because regret elsewhere is close to 0 by construction; the largest cell; and the share of cells above the threshold.
   Practical threshold: **0.02**, two costly errors per 100 people. "No practical loss" if the 95th percentile over the 120 samples is below 0.02; "practical loss" if the 5th is above; otherwise "unclear".
   The two key cells are planner = reset chain with truth = qubit, and the reverse. Their excess over the right family with estimated parameters is given with percentile intervals and
   two-sided bootstrap p values, Holm-corrected over all wrong-family pairs. These p values are about parameter uncertainty, not about new people.
2. **Real people, commitment.** For held-out people (models fitted to the other experiment) asked 2 or more times on their own schedule, the robot sees each real answer in turn and commits before the
   last; cost is scored against the real last answer. The robot does not choose the schedule here. Per-person cost averaged over the 48 cells. Ten paired permutation tests against the reset chain, Holm-corrected; equivalence if the 90% paired bootstrap interval lies within ±0.02.
   A second interval also resamples the fitting data.
3. **Real people, prediction.** Log loss and Brier score of the next and of the last answer from each real prefix, averaged within person; same tests.
4. **Real people, choice of schedule (secondary).** People were randomised to 1, 2, 3, 4, 6 or 12 judgements, so the cost of a planner that also chooses the number of questions is estimated from the people in the arm it chooses. Low power is expected.
5. **Learning curve (simulated, secondary).** Truth = qubit or reset chain fitted to experiment 2; planners fitted to 30, 100, 300 or 1000 simulated people; 20 repeats.
6. **Stress test (hand-set, secondary).** Reset chain with shape 1, 1.5, 2, 3, 4, and a projective qubit; planners refitted without sampling noise. Not a claim about people.
7. **Bound.** Regret is at most R (TV under the planner's policy + TV under the oracle's policy), with R the cost range. This is a standard argument; it is checked in every cell.

## Controls

- Qubit and qubit without coherence at eps = 0 give identical predictions, so regret must be 0 up to rounding.
- Right family, parameters from another sample: regret from estimation alone.

Seeds are fixed. No parameter, threshold or cost is changed after seeing results.

## Changes after the first run

1. **Optimiser.** The stress test showed a planner of the right family that did not recover its own noise-free data: some fits had stopped at local optima. All fits now use more
   starting points (three for the chain, four for the qubit, plus the full-data fit) and twice the iterations. Everything was run again.
2. **Two exploratory rows**, marked with an asterisk: a rule that asks once at piece 10 and commits to the answer, because the learnt rule could only copy schedules present in the data; and the lowest cost that
   the class of the learnt rule can reach when the person is known. They are not part of the planned comparisons.
3. A table of regret by error and delay cost was added to answer "in which situations".
4. **Evidence order.** The evidence strengths had followed the spreadsheet's alphabetical columns instead of the reading order. All stages were run again with the corrected order.
5. **One more optimiser fault, found in a review.** The full-data fits had not used the added starting points of item 1. One of the twelve was at a local optimum: the qubit without
   coherence in experiment 2 (AIC 1274.3, now 1270.2). That model has the qubit's starting points now, the full-data fits use all of them, and every stage was run again.

The model set, costs, threshold, seeds, tests and decision rules did not change.

Correction to the plan: it says that regret is close to 0 "by construction" where the oracle does not ask. That was wrong. The largest regrets for the model-based planners lie in situations with equal error costs and expensive delay, where the oracle often commits at the start.
