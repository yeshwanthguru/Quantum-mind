# 3D strapdown INS with an error-state Kalman filter (simulated data)

Produced by `python benchmarks/ins_eskf_benchmark.py`. 10 simulated 60 s trajectories; RMS position error in metres (mean ± std over trajectories). The low-drift accelerometer is an illustrative stand-in for a cold-atom device.

| Sensor | Filter | Fix gap (s) | RMS error (m) |
|---|---|---|---|
| MEMS | free strapdown | – | 345.834 ± 123.651 |
| MEMS | ESKF | 1 | 0.579 ± 0.053 |
| MEMS | ESKF without bias states | 1 | 11.391 ± 4.287 |
| MEMS | ESKF | 5 | 1.485 ± 0.259 |
| MEMS | ESKF without bias states | 5 | 24.891 ± 9.285 |
| MEMS | ESKF | 20 | 19.362 ± 6.495 |
| MEMS | ESKF without bias states | 20 | 85.309 ± 32.060 |
| low-drift (simulated cold-atom stand-in) | free strapdown | – | 322.164 ± 129.550 |
| low-drift (simulated cold-atom stand-in) | ESKF | 1 | 0.514 ± 0.046 |
| low-drift (simulated cold-atom stand-in) | ESKF without bias states | 1 | 10.030 ± 3.915 |
| low-drift (simulated cold-atom stand-in) | ESKF | 5 | 1.386 ± 0.261 |
| low-drift (simulated cold-atom stand-in) | ESKF without bias states | 5 | 22.861 ± 8.833 |
| low-drift (simulated cold-atom stand-in) | ESKF | 20 | 20.056 ± 8.422 |
| low-drift (simulated cold-atom stand-in) | ESKF without bias states | 20 | 82.824 ± 32.178 |

| Comparison | Fix gap (s) | Mean difference (m) | Holm p |
|---|---|---|---|
| ESKF: low-drift minus MEMS | 1 | -0.065 | 0.0150 |
| MEMS: ESKF minus no-bias ablation | 1 | -10.812 | 0.0150 |
| ESKF: low-drift minus MEMS | 5 | -0.098 | 0.0150 |
| MEMS: ESKF minus no-bias ablation | 5 | -23.406 | 0.0150 |
| ESKF: low-drift minus MEMS | 20 | +0.694 | 0.7108 |
| MEMS: ESKF minus no-bias ablation | 20 | -65.947 | 0.0150 |
