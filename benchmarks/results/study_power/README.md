# Sample sizes for the real-person studies (simulated data)

Produced by `python benchmarks/study_power.py`. Simulated data under the library's illustrative models; the protocols in `docs/help/protocols/` use these numbers.

## Trust study

| Participants | Power, question effect | False positives (Markov people) | BIC picks open-system when it generated | BIC picks Markov when it generated |
|---|---|---|---|---|
| 40 | 0.078 | 0.055 | 0.000 | 0.975 |
| 120 | 0.142 | 0.056 | 0.025 | 0.975 |
| 300 | 0.294 | 0.045 | 0.075 | 1.000 |
| 1000 | 0.719 | 0.044 | 0.400 | 1.000 |
| 3000 | 0.994 | 0.042 | 0.950 | 1.000 |

Question effect under the open-system model: -0.076 (final yes rate, also asked half-way minus end only).

## Order block

| Domain | Participants | Order effect on A | Power | BIC picks quantum-like when it generated | BIC picks Bayes when it generated |
|---|---|---|---|---|---|
| object_clarification | 40 | -0.074 | 0.066 | 0.90 | 0.00 |
| object_clarification | 120 | -0.074 | 0.149 | 0.88 | 0.12 |
| object_clarification | 300 | -0.074 | 0.282 | 0.72 | 0.42 |
| object_clarification | 1000 | -0.074 | 0.676 | 0.85 | 0.78 |
| object_clarification | 3000 | -0.074 | 0.979 | 0.97 | 0.93 |
| trust_handover | 40 | -0.052 | 0.063 | 0.97 | 0.03 |
| trust_handover | 120 | -0.052 | 0.096 | 0.95 | 0.33 |
| trust_handover | 300 | -0.052 | 0.156 | 0.85 | 0.35 |
| trust_handover | 1000 | -0.052 | 0.409 | 0.85 | 0.75 |
| trust_handover | 3000 | -0.052 | 0.850 | 0.95 | 0.95 |
| preference_elicitation | 40 | +0.076 | 0.064 | 0.93 | 0.12 |
| preference_elicitation | 120 | +0.076 | 0.142 | 0.85 | 0.25 |
| preference_elicitation | 300 | +0.076 | 0.278 | 0.78 | 0.30 |
| preference_elicitation | 1000 | +0.076 | 0.683 | 0.88 | 0.78 |
| preference_elicitation | 3000 | +0.076 | 0.989 | 1.00 | 1.00 |

## COBRA study

| Generator | Sequences | COBRA cheaper (share of seeds) | Significantly cheaper | Mean cost difference |
|---|---|---|---|---|
| context | 250 | 0.67 | 0.50 | -0.0210 |
| context | 500 | 0.83 | 0.33 | -0.0218 |
| context | 1000 | 0.83 | 0.67 | -0.0321 |
| control | 1000 | 0.33 | 0.00 | +0.0022 |
