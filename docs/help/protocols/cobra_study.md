# Protocol: does COBRA read real people's intents better than a classical filter? (issue 14)

*Status: protocol, not yet run. Sample sizes come from simulation and from one real-data benchmark; replace them
with pilot estimates before pre-registering.*

## Question

When the meaning of a cue depends on what came just before it, does COBRA (`quantum_mind.belief.COBRA`) predict a
person's intent better than the Gaussian Bayes filter, and does it lose nothing when context does not matter?

## Task and cues

* **Task.** A robot assistant at a workbench must infer which of three intents a person has in each episode:
  *hand over* (the person wants the tool the robot holds), *retrieve* (the person reaches for their own tool) or
  *withdraw*. Each episode lasts four frames of about 0.5 s.
* **Context manipulation.** In the *context* condition, whether the person looked at the robot just before the
  hand movement changes what the movement means (a reach after a look at the robot is a request; the same reach
  after a look away is a retrieval). The instruction card asks people to act naturally in a scenario that creates
  this dependency (the robot holds the only screwdriver; the person's own tray holds the pliers).
* **Control condition.** The robot holds no tool; gaze and hand movements are then unrelated in meaning. COBRA
  should not beat the Bayes filter here.
* **Cues per frame (3 numbers).** Gaze toward the robot (signed angle from a head-pose tracker, standardised), hand
  velocity toward the robot (from a wrist marker or a depth camera), and grip force or hand opening. Cues are mapped
  to the three features of `benchmarks/context_intent_benchmark.py`; the same features go to every model.
* **Labels.** The intent is fixed by the scenario card of each episode and checked against the person's action
  after the episode (episodes where the action contradicts the card are excluded and reported).

## Models and analysis

COBRA (16 starts, 4 trained fully, exact gradients), its incoherent ablation (dephasing pinned to 1), the Gaussian
Bayes filter, logistic regression and a small MLP, all trained on the same episodes with leave-participants-out
cross-validation (5 folds by participant). Primary outcome: per-episode expected decision cost under the cost
matrix of the benchmark; secondary: log loss. Paired sign-flip tests on per-episode cost (COBRA minus Bayes filter;
COBRA minus the incoherent ablation), Holm-corrected.

## Sample size

From `benchmarks/study_power.py` (simulated context task, 6 seeds per size, paired test at α = 0.05):

| Episodes | COBRA cheaper than the Bayes filter | ... and significantly so | Mean cost difference |
|---|---|---|---|
| 250 | 4 of 6 | 3 of 6 | −0.021 |
| 500 | 5 of 6 | 2 of 6 | −0.022 |
| 1000 | 5 of 6 | 4 of 6 | −0.032 |
| 1000, control task | 2 of 6 | 0 of 6 | +0.002 |

The simulated effect gives about 65% power at 1,000 episodes. With 25 episodes per participant per condition that is
**40 participants per condition**, and a larger study (80 per condition, 2,000 episodes) is needed for 80% power if
real effects are as large as the simulated one. Real effects may be smaller: on real dialogues
(`benchmarks/results/dialogue_intent/`) COBRA beat the Bayes filter but not logistic regression or an MLP on the whole
sequence, and on a shuffled-context control it was worse than a last-turn model.

## Pre-registered hypotheses

* **H1.** In the context condition, COBRA's expected cost is lower than the Bayes filter's.
* **H2.** In the context condition, COBRA's cost is lower than its incoherent ablation's (a test of coherence itself;
  the simulated benchmark found no difference, so a null result is expected).
* **H3 (control).** In the control condition, COBRA is not worse than the Bayes filter by more than 0.02 in cost
  (equivalence margin, two one-sided tests).

**What counts against COBRA:** H1 not supported with adequate power; or COBRA worse than the Bayes filter in the
control condition; or logistic regression or the MLP on the same features doing better than COBRA (reported as a
secondary comparison).

## Procedure, ethics and data

Recruitment, consent, risk management and data handling follow `consent_template.md` and
`ethics_application_template.md`. Record only coded participant IDs and the feature streams (no video unless consent
is given separately). Report all pre-registered results, including null results.
