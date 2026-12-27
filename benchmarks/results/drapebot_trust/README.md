# Trust ratings from a real human-robot collaboration study (Drapebot)

Produced by `python benchmarks/drapebot_trust_benchmark.py`. Real data: Rehm, M., & Hald, K. (2023). Benchmark movement data set for trust assessment in human robot collaboration [Data set]. Zenodo. https://doi.org/10.5281/zenodo.8224067 (CC BY 4.0). 20 people, 40 ratings.

The file records neither task order nor repeated ratings nor binary answers, so the question-order, QQ-equality and trust-dynamics models of this library cannot be tested on it. Only classical comparisons are reported.

| Scoring | Fast | Slow | Fast − slow | p (exact) | Holm p | Transport | Draping | Draping − transport | p (exact) | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| file's score (plain item mean) | 0.515 | 0.592 | -0.077 | 0.048 | 0.193 | 0.556 | 0.551 | -0.005 | 0.645 | 0.645 |
| reverse-scored (Schaefer, 2016) | 0.591 | 0.648 | -0.057 | 0.187 | 0.427 | 0.628 | 0.611 | -0.017 | 0.142 | 0.427 |

Scale check: Cronbach's alpha 0.52 on the raw items and 0.60 after reversing the three negative items. The file's score differs from the reverse-scored total by up to 0.21.

| Item (reverse-scored where negative) | Item-rest correlation |
|---|---|
| Function successfully | 0.23 |
| Act consistently | 0.07 |
| Communicate with people | 0.56 |
| Provide feedback | 0.71 |
| Malfunction (reversed) | 0.06 |
| Follow directions | 0.22 |
| Meet the needs of the mission | -0.21 |
| Perform exactly as instructed | 0.31 |
| Have errors (reversed) | 0.18 |
| Provide appropriate information | 0.59 |
| Unresponsive (reversed) | 0.06 |
| Dependable | 0.27 |
| Reliable | -0.49 |
| Predictable | 0.21 |

## Reading

* No effect survives the Holm correction. Before correction, people paired with the slow robot rated trust higher on the file's score; with Schaefer's reverse scoring the difference is smaller and not significant either way.
* The scale behaves poorly in this file: alpha is low, and some positive items (for example "Reliable") correlate negatively with the rest. That may be a data-entry or coding issue; it should be checked with the authors before the ratings are used as a trust label. Correlations pool the two ratings of each person, which are not independent.
* The file's TrustScore is the plain mean of the 14 items; reversing the negative items, as the scale's author specifies, changes individual scores by up to the amount shown above.
