### What does a robot lose by planning with the wrong human model?

A better fit matters to a robot only if it leads to better actions. That predictive accuracy and decision quality can part ways is known,
for robots learning from people (Milli and Dragan, 2019) and for model-based control (Lambert et al., 2020).

**Task.** A person starts at "no" and reads 12 pieces of evidence. The robot may ask after pieces 2, 4, 6, 8 and 10, and must commit to "yes" or "no" before
the last answer, which decides whether it was right. Questions, delay and wrong commitments cost something; we use all 48 combinations of a cost grid fixed in advance.
The worst error costs 1. We call a loss practical if it exceeds 0.02, also fixed in advance. Policies are exact. The regret of a planner is its expected cost minus that of a robot that knows the person.

**Simulated people, parameters fitted to real people.** Regret averaged over the grid, with the 5th to 95th percentile over 120 bootstrap samples of the real data. The planner never sees the sample that defines the person.

| Planner | People follow the qubit | People follow the reset chain |
|---|---|---|
| Qubit | 0.0030 (0.0001 to 0.0136) | 0.0031 (0.0006 to 0.0089) |
| Reset chain | 0.0045 (0.0013 to 0.0126) | 0.0017 (0.0000 to 0.0067) |
| Markov switching | 0.0042 (0.0007 to 0.0130) | 0.0026 (0.0005 to 0.0072) |
| Rule learnt without a model | 0.059 (0.031 to 0.094) | 0.041 (0.026 to 0.064) |
| Never ask | 0.080 (0.040 to 0.137) | 0.084 (0.048 to 0.139) |

Planning with the wrong family costs only 0.0014 (95% interval -0.0058 to 0.0071) or 0.0015 (-0.0023 to 0.0073) more than planning with the right family and estimated parameters. This is about 4 to 6% of
what asking is worth, although the two planners choose a different action at some point for about 27% of people. Some 45% of the regret comes
from 4 of the 48 situations: both errors equally bad and waiting expensive, so that the robot must decide early about an open question. There the wrong
model costs up to 0.027, above the threshold, but the right one with estimated parameters also costs up to 0.024.

**Real people.** Each model was fitted to one experiment and used to commit, answer by answer, for 775 people of the other. Costs were laid over their recorded answers.

| Planner | Cost | Difference from reset chain (95% interval) | Holm p | Within ±0.02 |
|---|---|---|---|---|
| Reset chain | 0.1779 | | | |
| Qubit | 0.1826 | +0.0046 (-0.0003 to 0.0097) | 0.34 | yes |
| Qubit without coherence | 0.1882 | +0.0103 (0.0044 to 0.0164) | 0.006 | yes |
| Markov switching | 0.1797 | +0.0017 (0.0006 to 0.0030) | 0.044 | yes |
| Rule learnt without a model | 0.1780 | +0.0001 (-0.0022 to 0.0025) | 1.00 | yes |
| Never ask | 0.2059 | +0.0280 (0.0209 to 0.0352) | 0.001 | no |

The qubit predicts the next answer worse than the chain (log loss 0.329 against 0.319, Holm p = 0.024), yet its commitments are equivalent within the threshold.

**When is modelling worth it?** On a recorded schedule the learnt rule is as good as any model. When the robot chooses its questions, the rule loses 0.04 to 0.06: about 0.02 because it can only copy schedules
that were tried, the rest from small samples. A model carries over to new schedules; which model matters little. With 100 simulated people to learn from, Markov switching had lower regret than the true family
(0.0024 against 0.0067 for qubit people, 0.0013 against 0.0163 for chain people; 20 repeats). If asking changed people far more than these data suggest, a model that ignores it could lose up to 0.09 in single situations (hand-set stress test).

**A bound.** Regret is at most the cost range times the total variation distance between person and model under the planner's policy, plus the same under the best policy. This is the standard argument of the
simulation lemma (see Lobel and Parr, 2024). It held in all 184,320 checks but was about 40 to 50 times too large, so closeness of fit alone does not certify good decisions.

**Limits.** The people judged guilt in a story; no robot was present, and the costs are ours. The models share a task and a data set that had been analysed before. Equivalence holds for a
threshold of 0.02 and would not hold for 0.005.
