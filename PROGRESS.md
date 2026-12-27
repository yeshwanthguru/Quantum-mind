# Progress log

Autonomous work queue on `develop`. Each item: status (done / partial / blocked), what changed, test results, and
what a person still has to do.

## 1. Sync `develop` and port the `quantum-cognition` branch — done

- `develop` fast-forwarded to `main` (bfb0c29) and pushed.
- The branch has no common history with `main` (standalone scripts). Ported all three models into the package:
  - `quantum_mind.applications.ccqdf` — `CCQDFModel`, `HandoverProfile`, `DecisionResult`.
  - `quantum_mind.applications.perception_dexterity` — `QuantumPerceptionDexterityModel` (QPDM).
  - `quantum_mind.embodied.pid_supervisor` — `QuantumCognitivePIDSupervisor` and its dataclasses.
- Not ported: the branch's own `cobra.py`, `baselines.py`, `benchmark.py`, `visualize.py`, figures and results. `main`
  already has a newer COBRA (`quantum_mind.belief`) with its own benchmark, so these are superseded.
- Benchmark `benchmarks/ccqdf_qpdm_benchmark.py` (simulated): classical baselines, ablations (no interference, reversed
  channel order), control tasks, paired sign-flip tests with Holm correction. Results in `benchmarks/results/ccqdf_qpdm/`.
  - CCQDF costs 1.57 per decision vs 0.85 for a fitted expected-cost policy; it never hands over (hand-set weights).
  - A tuned quadratic logistic regression beats both QPDM feature maps on log loss (0.057 vs 0.098 circuit, 0.169 trig).
- Tests: `tests/test_ccqdf_qpdm_pid.py` (11 tests). Atlas entries, math sections, API reference updated.
- For a person: decide whether CCQDF's weights should be fitted to outcome data before it is used anywhere.
