# Roadmap from 3.3.0

What to build next, in order, and how to tell when each item is finished. Work happens on `develop`; `main` holds the
state to be released next. 3.2.0 was never published; its work is part of 3.3.0. Every item follows the rules of the repository: a classical baseline, an ablation,
a control where the method should not help, a paired test, and results reported as measured, losses included.

**The aim:** one result that others can check. The repeated-judgement study is the closest to that, so it comes first.

## 3.3: finish the paper and prepare the decisive study (software only)

| # | Item | Finished when |
|---|---|---|
| 1 | **Match the original analysis.** Fit the model, error terms, exclusions and outcome measure of Yearsley & Pothos (2016) next to ours. | Their published fits are reproduced, or each difference is explained. The manuscript says whether our conclusion still holds. |
| 2 | **Differences between people in the two chains.** Reset chain and Markov switching with partial pooling. | Compared with the pooled chains on held-out people; parameter recovery on simulated data is reported. |
| 3 | **Robustness of the ranking.** Other priors, response-error models and leave-one-condition-out prediction. | One table shows where the ranking of chain and qubit changes, if it does. |
| 4 | **Adaptive study design.** Choose the next person's question schedule from the answers so far, against the fixed optimised design. | People needed for a 90% correct choice, for both designs, including a case where neither model is true. |
| 5 | **Preregistration package.** Hypotheses, stopping rule, analysis script and simulated dry run for the replication. | The analysis runs from raw answers to the final table with one command, on data marked as simulated. |
| 6 | **Figures and submission format.** | All figures come from one script; the manuscript builds in the format of the chosen journal. |

Item 1 can change the conclusion of the paper, so nothing is submitted before it is finished.

## 3.4: a robot that is ready for the bench (software only)

| # | Item | Finished when |
|---|---|---|
| 7 | **Fault injection for the motor runtime.** Random packet loss, delays, noise, bad numbers and stops at any time. | Thousands of random runs end with torque off or a latched stop; every failure found becomes a test. |
| 8 | **Bench commissioning tool.** A step-by-step command: check the servo model and firmware, limits, stop, watchdog, then a first slow move. | It runs against the simulated servo, refuses to go on after a failed step and writes a report. |
| 9 | **Two or more joints.** Synchronised reads and writes, and one safety layer for the whole arm. | One failed joint stops all joints within one control period, in simulation. |
| 10 | **Hand-over in simulation, end to end.** Ask gate, trust model, motor runtime and ROS 2 logic in one scenario. | Success, questions and unsafe events are compared with a rule-based robot, including a control in which the person is never ambiguous. |

## Needs people or equipment

| Item | Needs |
|---|---|
| Replication with the optimised question schedule. Simulation suggests about 40-70 people to separate the two best models; plan for more. | Ethics approval, participants, items 1 and 5 |
| First servo test, using item 8 | X-series servo, IMU on the horn, hardware emergency stop |
| ROS 2 nodes on a real system | ROS 2 machine and an arm controller |
| Sensor validation | Raw static IMU recording and a trajectory with position fixes |

## Not planned

- **Claims of quantum advantage, or more QAOA variants for task allocation.** The field is crowded, and classical solvers win on the problems here.
- **More model families.** The library has enough; stronger tests of the existing ones are worth more.
- **Larger language or vision models.** They do not serve the aim above.

## When to stop

- If item 1 shows that the chains do not beat the original model, the paper becomes a comparison without a winner, and says so.
- If item 4 saves less than 10% of the people, the fixed design is kept and the adaptive one is not added to the library.
- If item 2 does not improve prediction for new people, the pooled chains stay the default.
