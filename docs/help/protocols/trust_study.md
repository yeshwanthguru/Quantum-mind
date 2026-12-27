# Protocol: does asking about trust change trust? (issue 15)

*Status: protocol, not yet run. Every number below comes from simulation with the library's illustrative
models; replace them with your own pilot estimates before pre-registering.*

## Questions

1. **Question effect.** Does asking "Do you trust the robot?" half-way through a series of hand-overs change the
   answer at the end?
2. **Model comparison.** Do people's answers fit the open-system (quantum-like) trust model better than the
   classical Markov model?
3. **Order effect.** Does the order of two clarification questions change the answers (per `HRI_DOMAINS` domain),
   and does the QQ equality hold?

## Design

* **Task.** A robot arm (or a video of one) hands over six objects with the fixed outcome sequence of
  `TRUST_PROTOCOL`: success, success, failure, success, failure, success. Failures are staged and harmless (a
  delayed release, a soft object dropped short of the hand).
* **Trust factor (between subjects).** `end_only`: the trust question is asked once, after the sixth hand-over.
  `also_midway`: it is also asked after the third.
* **Order block.** After the hand-overs, the two questions of one domain are asked in order `AB` or `BA`.
* **Assignment.** Balanced rotation over trust condition × domain × order (`quantum_mind.study.console.assign`).
* **Running a session.** `quantum-mind-pilot console` shows the operator each step, logs every event and writes
  the answers in the pilot-study schema.

## Control conditions

* The `end_only` group is the control for the question effect.
* The classical models (`MarkovBelief`; Bayesian and anchoring order models) are fitted to the same answers.
* A simulated control (people who follow the closest Markov model, which has no question effect) checks the false
  positive rate of the analysis: 5% by construction of the test (measured 4–6% in the simulation).

## Sample size

Simulated with `benchmarks/study_power.py` (two-sided two-proportion test, α = 0.05, 4000 simulated studies per
size; model recovery by BIC, 40 simulated studies per size). Participants are split evenly between conditions.

| Participants | Power, question effect | BIC picks the open-system model when it generated the data | BIC picks Markov when Markov generated the data |
|---|---|---|---|
| 40 | 0.08 | 0.00 | 0.98 |
| 120 | 0.14 | 0.03 | 0.98 |
| 300 | 0.29 | 0.08 | 1.00 |
| 1000 | 0.72 | 0.40 | 1.00 |
| 3000 | 0.99 | 0.95 | 1.00 |

The illustrative open-system model predicts a final "yes" rate of 0.725 with the question at the end only and
0.649 when also asked half-way: an effect of −0.076. Detecting it with 80% power needs about **590 participants
per condition (about 1,200 in total)**. The 40 participants suggested earlier on the validation page give 8% power
and should be treated as a feasibility pilot only, whose purpose is to estimate the effect for the main study.
Recovering the open-system model reliably needs a few thousand participants with this design, because the two
models make similar predictions for six hand-overs; asking the trust question at more points would separate them
with fewer people.

Order block, per domain (illustrative populations of `HRI_DOMAINS`, half the participants in each order):

| Participants | object_clarification: power (effect −0.074) | trust_handover: power (effect −0.052) | preference_elicitation: power (effect +0.076) |
|---|---|---|---|
| 40 | 0.07 | 0.06 | 0.06 |
| 300 | 0.28 | 0.16 | 0.28 |
| 1000 | 0.68 | 0.41 | 0.68 |
| 3000 | 0.98 | 0.85 | 0.99 |

A warning for model comparison: with 300 participants or fewer, BIC picks the quantum-like order model in 57–95% of
the simulated studies **even when the Bayesian model generated the answers**, because its rank structures fit small
samples well. A small study in which the quantum-like model "wins" is therefore not evidence for it; with 3,000
participants the generating model is picked in 93–100% of studies. Study one domain at a time.

## Pre-registered hypotheses

* **H1** (question effect): the final "yes" rate differs between `also_midway` and `end_only` (two-sided).
* **H2** (model comparison): the cross-validated log loss of the final answer is lower for `OpenSystemBelief` than
  for `MarkovBelief` (paired permutation test).
* **H3** (order effect): for the studied domain, the "yes" rate of question A differs between asked first and
  asked second.
* **H4** (QQ equality): the QQ statistic does not differ from zero. A rejection counts against every projective
  quantum-like order model.

All tests are reported with Holm correction. **What counts against the quantum-like account:** no question effect
with adequate power (confidence interval excluding the predicted −0.076), a lower or equal log loss for the Markov
model, or a rejected QQ equality.

## Analysis

```bash
quantum-mind-pilot report pilot_runs/answers.csv -o report.md
```

The report contains model fits with BIC, the question and order effects with 95% confidence intervals and
permutation tests, cross-validated paired permutation tests of the quantum-like against the classical predictions,
the QQ test, and Holm-adjusted p-values. The same command runs in CI on simulated data.

## Ethics, consent and data

Use `consent_template.md` and `ethics_application_template.md`. Store only coded answers; publish anonymised
answers only with consent. Every pre-registered result is reported, including null results.
