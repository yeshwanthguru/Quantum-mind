# Task-phase timing in a real human-robot collaboration study (Drapebot)

Produced by `python benchmarks/drapebot_phases_benchmark.py`. Real data: Rehm, M., & Hald, K. (2023). Benchmark movement data set for trust assessment in human robot collaboration [Data set]. Zenodo. https://doi.org/10.5281/zenodo.8224067 (CC BY 4.0). 20 workers, phase labels for every motion-capture frame (60 Hz).

| Task | Phase | Median duration, fast robot (s) | Median duration, slow robot (s) | Median within-person CV |
|---|---|---|---|---|
| Transport | pick | 6.33 | 8.30 | 0.001 |
| Transport | transport | 4.53 | 9.07 | 0.001 |
| Transport | drop | 3.50 | 3.35 | 0.002 |
| Transport | return | 6.28 | 11.32 | 0.060 |
| Draping | approach | 4.99 | 5.00 | 0.002 |
| Draping | draping | 16.93 | 18.18 | 0.193 |
| Draping | return | 1.98 | 1.98 | 0.004 |

Trials: Transport 479 (20 incomplete), Draping 459 (38 incomplete).

Manipulation check: median transport trial 20.6 s with the fast robot and 32.0 s with the slow one; the groups do not overlap; exact p = 1.1e-05.

| Draping phase (human-paced) | Estimate | p (exact or permutation) | Holm p |
|---|---|---|---|
| fast vs slow robot (median per person) | 16.9 s vs 18.2 s | 0.926 | 1.000 |
| draping time vs draping trust (Spearman) | +0.06 | 0.793 | 1.000 |
| learning: slope over trials (median per person) | -0.205 s per trial; 16 of 20 got faster | 0.00028 | 0.00085 |

## Reading

* In the transport task every phase is paced by the robot (within-person variation near zero apart from the return), so these logs only confirm the speed manipulation; they carry no information about the worker.
* In draping, approach and return are robot-paced and the draping itself is done by the worker. Workers got faster at it over the session (16 of 20; Holm p = 0.00085), while draping time showed no relation to robot speed (Holm p = 1.00) or to the worker's draping trust rating (Holm p = 1.00). With 20 people only large between-person effects are detectable.
* There is one trust rating per task, so trust cannot be followed over trials and no trust-dynamics model (quantum-like or classical) can be fitted. The motion-capture recordings themselves (about 19 GB) are not loaded.
