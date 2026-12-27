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

## 2. Reliable COBRA training — done

- Exact gradients for `COBRA` (`_loss_grad`): reverse mode through every frame, the normalisation, the dephasing and
  the scaling-and-squaring matrix exponential. Agrees with central differences to about 1e-10; about 40 times faster.
- Multi-start training: `restarts` starts screened for a quarter of the steps, `finalists` trained fully, best kept.
  `select='all'` ranks on the loss over all training sequences (default); `select='validation'` on the validation
  split. Measured: a 41-sequence validation split ranked starts against their test loss on one seed, so `all` is the
  default; in the full benchmark the two give the same results within noise.
- Benchmark re-run (5 seeds): at 1000 training sequences COBRA beats the Bayes filter's log loss on 5/5 seeds (single
  start 0/5); at 250 on 4/5 (one sample's training data favours the non-context solution under every in-sample
  criterion I tried); at 60 on 0/5. The incoherent ablation now matches COBRA, so the README no longer suggests coherence helps.
- Tests: gradient check (3 shapes), exact vs finite-difference training, multi-start bookkeeping.
- README, docs index, user guide, site rows, math page, figures and CHANGELOG updated.
- For a person: nothing.
