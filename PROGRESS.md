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

## 3. Full hierarchical Bayesian inference — done (with a documented convergence limit)

- `quantum_mind.applications.hierarchical`: `fit_hierarchical`, `HierarchicalPosterior` (draws, predictions,
  credible intervals, diagnostics), `posterior_predictive_check`, `split_rhat`, `effective_sample_size`.
- Deviation from the queue text: no NumPyro/PyMC extra. The family likelihoods are NumPy code; a NumPyro model would
  need every family rewritten in JAX. The sampler here works for every multinomial model unchanged and needs no new
  dependency.
- Study `benchmarks/hierarchical_inference_benchmark.py` (results in `benchmarks/results/hierarchical_inference/`):
  hierarchical best in all four families with sparse data (significant vs per-person ML for order effects and
  QLBN, vs MAP for QLBN); no difference with dense data; order-effects chains fail to converge with dense data
  (predictive R-hat 15.6), parameters of most models are not identified by their default designs (parameter R-hat
  well above 1, predictive R-hat fine).
- Tests: `tests/test_hierarchical.py` (diagnostics on known chains, recovery, shrinkage, validation, quick study).
- Docs: atlas entry, math section (robotics page), API reference, CHANGELOG.
- For a person: decide whether a JAX/NumPyro back end (NUTS) is worth adding for the order-effects model, whose
  posterior is multimodal; better designs (more conditions) would also identify more parameters.

## 4. Pilot-study tooling (issue #16) — done

- `quantum_mind.study`: `COLUMNS` (schema), `load_pilot_csv` (all problems with line numbers, rejects identifying
  codes), `simulate_pilot`, `write_pilot_csv`, `analyse`, `report_markdown`, CLI `quantum-mind-pilot` /
  `python -m quantum_mind.study` with `simulate` and `report`.
- CI step in `.github/workflows/tests.yml`: simulate 48 participants, write the report, check it is labelled simulated.
- Tests: `tests/test_study.py` (round trip, count conventions, every validation error, analysis, CLI, a large
  simulated question effect is detected).
- Docs: `docs/help/pilot_study.md`, linked from the help index and the validation page.
- For a person: nothing for the tooling; the study itself needs ethics approval and participants (see item 6).

## 5. Wizard-of-Oz operator console (issue #17) — done

- `quantum_mind.study.console`: `WizardSession` (protocol steps, answers, notes, abort, JSONL log, export),
  `assign` (balanced conditions), `make_server` / `serve` (stdlib HTTP server, loopback only), CLI
  `quantum-mind-pilot console --log-dir pilot_runs`.
- Tests: `tests/test_console.py` (step order and outcomes, logging, export loads with the pilot loader, abort and
  validation, balanced assignment, a full session over HTTP, refusal of non-local addresses). Checked in headless
  Chromium: no script errors, buttons advance the session.
- Docs: operator-console section in `docs/help/pilot_study.md`.
- For a person: try it with the real robot or video and adjust the wording of the instructions.

## 6. Study protocols (issues #14, #15) — done (protocols); the studies themselves need people

- `docs/help/protocols/`: `trust_study.md`, `cobra_study.md`, `consent_template.md`,
  `ethics_application_template.md`, index; linked from the help index and the validation page.
- `benchmarks/study_power.py` (results in `benchmarks/results/study_power/`): power and model recovery by
  simulation. Trust question effect −0.076 → about 1,200 participants for 80% power; 40 participants give 8%.
  Open-system vs Markov recovery reaches 95% only at 3,000 participants. Order effects need 1,000–3,000 per
  domain, and small samples are biased toward the quantum-like order model under BIC. COBRA: about 65% power at
  1,000 episodes; no gain on the control.
- For a person: ethics approval, recruitment, a robot or video set-up, and pilot estimates of the real effect sizes
  before pre-registration.

## 9. Motor agent push recovery — done

- Diagnosis: push episodes were labelled friction (25%) or gain loss (18%) and then healed with the wrong single-fault
  plant, leaving a steady-state error. A change-point push fit did not help (reverted).
- Change: `MotorAgent.control` heals with the joint ridge fit of gain, friction and push (`joint_heal=True`, default).
  Ablation policy "agent, single-fault heal (earlier version)" added to `benchmarks/motor_agent_benchmark.py`.
- Re-run (5 seeds x 80 episodes, simulation): push 0.515 → 0.772; gain loss 0.853 → 0.910; friction 0.993 (lower
  error); encoder faults unchanged; healthy motor 0.998, false alarms 0.003 (unchanged). Paired sign-flip p = 0.0002
  against the earlier version on push and gain loss.
- Final diagnosis = plant fault with the most votes (keeps `test_embodied` friction-diagnosis check above 0.8):
  friction 0.938 (was 0.865), gain loss 0.542 (0.512), push 0.463 (0.500).
- Still open: the push diagnosis is right in under half the episodes; all simulated, no hardware.

## 7. Data loaders (issues #18, #19, #20, #23) — partial (second pass after the data hosts were opened)

- Done: `quantum_mind.data.multiwoz` (MultiWOZ 2.2, MIT). Data cards in `docs/help/data_sources.md`.
- Done (#19): `quantum_mind.data.drapebot` (Zenodo 8224067, CC BY 4.0, checksum pinned, stdlib xlsx reader).
  `benchmarks/drapebot_trust_benchmark.py`: fast − slow robot −0.077 (file score, exact p = 0.048, Holm 0.19) and
  −0.057 (reverse-scored, p = 0.19); task difference −0.005 / −0.017 (n.s.). Finding: the file's TrustScore is the plain
  item mean with no reverse scoring (differences up to 0.21); Cronbach's alpha 0.52 / 0.60; "Reliable" item-rest
  r = −0.49. No order record, one rating per task, no binary answers: the quantum-like models cannot be tested here.
- Done (#23): `quantum_mind.data.uci_har` (UCI 240, CC BY 4.0, checksum pinned) with overlap-checked window stitching
  (95% of same-activity neighbours stitch). `benchmarks/uci_har_imu_benchmark.py`: 120 resting recordings, 2,642 s;
  Allan deviation rises with tau (slope +0.22 acc, +0.34 gyro), 7–288× the MEMS white-noise line: unusable for noise
  calibration (filtered data, body motion).
- Partial (#18): a small open order experiment, `quantum_mind.data.privacy_order` (Zenodo 25315960, CC BY 4.0, 96
  people, bundled unchanged with checksum test). `benchmarks/privacy_order_benchmark.py`: QQ q = 0.083, p = 0.41
  (reproduces the authors' value); Bayes AIC 239.0 / BIC 246.7 lowest; leave-one-out log loss Bayes 1.246, quantum 4D
  1.260, anchoring 1.264, quantum 3D 1.318 (all Holm p ≥ 0.25); shuffled-order control: 4D beats Bayes by AIC in
  28.5% of shuffles by chance. Reading: no detectable order effect at this sample size.
- Done (#20, logs): `load_drapebot_phases` / `trials` read the Drapebot phase annotations (checksums pinned; 479
  transport and 459 draping trials). `benchmarks/drapebot_phases_benchmark.py`: transport phases robot-paced
  (within-person CV ≤ 0.002 except return 0.06; fast 20.6 s vs slow 32.0 s per trial, no overlap, exact p = 1.1e-5);
  draping (worker-paced): 16 of 20 got faster, median −0.21 s per trial (Holm p = 0.00085); no relation to speed
  (Holm p = 1.0) or trust (Spearman +0.06, Holm p = 1.0).
- Still open: #18 large-survey aggregates (publisher supplements not reachable; OSF returns 403), the Drapebot
  motion capture itself (about 19 GB; no loader), repeated-rating trust data for the dynamics models.
- Tests: `tests/test_multiwoz.py`, `tests/test_real_data_loaders.py` (offline fixtures in the published formats).
- For a person: obtain the order-effect supplements with redistribution permission; ask the Drapebot authors about the
  scoring and the negative item correlations; record a raw static IMU log for Allan calibration.

## 8. Real-data benchmarks (issues #21, #22) — partial

- #21 done: `benchmarks/dialogue_intent_benchmark.py` on MultiWOZ 2.2 (2,000 training sequences x 3 seeds, 3,000 test
  sequences). Log loss: MLP 0.989, logistic (flattened, 68 params) 1.047, COBRA (105 params) 1.076, Bayes filter
  1.158, last-turn logistic 1.201. Control (shuffled context): COBRA 1.370 vs last-turn 1.201. All Holm p ≤ 0.001.
  Reading: COBRA uses context but does not beat matched-capacity classical models on real dialogues.
- #22 partial (second pass): real repeated-judgement data found and bundled (Yearsley & Pothos, 2016, CC0, 940
  people; `quantum_mind.data.zeno_judgements`) with new models `ZenoJudgement`, `PartialZenoJudgement` and classical
  `ConstantJudgement`, `CommitmentJudgement` (dynamics family; atlas entry, math section, README, tests
  `tests/test_zeno_judgement.py`). `benchmarks/zeno_judgement_benchmark.py`: trend p = 0.010 / 0.018 (one-sided);
  projective Zeno AIC 641.6 vs constant 567.9 (exp. 1) and 779.6 vs 678.9 (exp. 2), worse in cross-experiment
  prediction (Holm p = 0.003, 0.008); partial Zeno (eta 0.13) and classical commitment within 0.7 AIC, no
  cross-experiment difference (Holm p = 1.0); shuffled-J control: projective Zeno never beats the baseline, the
  two-parameter models in 8% of shuffles. Still open: an open data set with a question-order manipulation.

## 10. Real motor driver, watchdog and emergency stop — done (software); hardware validation needs a person

- `src/quantum_mind/embodied/dynamixel.py`: Protocol 2.0 packets (CRC checked against the e-manual's ping example),
  byte stuffing, `DynamixelMotor` (PWM mode, position read, idempotent torque-off stop, lost replies counted) and
  `SerialStandIn` (simulated servo on a fake serial port, can go silent or corrupt replies).
- `SafetyLayer(estop=..., watchdog=...)` with `check()`, `kick()`; `ControlRuntime` polls it every period, stops the
  motor on a trip and keeps torque off while latched.
- Tests: `tests/test_dynamixel.py` (7): protocol reference packet, stand-in drive, closed loop to target through the
  protocol, refusal without accelerometer, corrupt replies, watchdog on a silent servo, e-stop latch and refused release.
- For a person: run on a real X-series servo with an IMU on the horn, check control-table addresses for the model,
  wire a physical e-stop (power cut) and a GPIO input for `estop`.

## 11. QAOA beyond enumeration — done (simulated instances)

- `quantum_mind.computing.tabu_search` and `parallel_tempering` (classical baselines), tests in `tests/test_computing.py`.
- `benchmarks/qubo_scaling_benchmark.py` → `benchmarks/results/qubo_scaling/`: allocation, scheduling and grasp
  instances from 12 to 160 variables, 10 instances per size, reported as valid-plan rate, extra cost and seconds.
  Tabu reached the best known plan on all instances; PT and SA well behind (allocation 8x20: +51 and +63); random
  sampling finds no valid plan from 40 variables; QAOA (≤12 variables) optimal in 60% (allocation) and 50% (grasps)
  vs 100% for greedy and tabu. Tabu vs PT paired test Holm p = 0.03 at every size above 12 variables except scheduling 10.
- Caveat: above 20 variables the reference is the best plan any solver found (no exact optimum).
- PT finding: single-flip PT cannot swap selections across exactly-k penalty barriers (documented in its docstring).

## 12. Sensing: 3D strapdown INS, error-state Kalman filter, Allan variance — done (simulated)

- `quantum_mind.sensing.ins`: quaternion strapdown, `simulate_imu` (simulated trajectories with biases, bias walks,
  noise), 15-state `ErrorStateKF` (Joseph-form position updates, error injection), `navigate`.
- `quantum_mind.sensing.allan`: overlapping Allan deviation and NNLS fit of Q, N, B, K; `simulate_imu_noise`.
- `benchmarks/ins_eskf_benchmark.py` (10 simulated 60 s trajectories): free strapdown 346 m RMS; ESKF with 1 s fixes
  0.58 m, 5 s 1.49 m, 20 s 19.4 m; no-bias-state ablation 11.4 / 24.9 / 85.3 m (Holm p = 0.015 each). Low-drift
  accelerometer stand-in: −0.07 m (1 s) and −0.10 m (5 s), Holm p = 0.015; +0.69 m at 20 s, p = 0.71 (gyro errors
  dominate). Atlas entry, math sections in `docs/math/sensing.md`, tests `tests/test_ins_allan.py` (4).
- For a person: validate on a real IMU log (for example a public data set once its host is reachable).

## 13. Engineering — partial

- Done: mypy in CI (`typecheck` job; 23 errors fixed in 8 modules; 0 errors on 94 files with
  `ignore_missing_imports`), `tools/check_release.py` (tag vs `v`+version and agreement of pyproject, `__version__`,
  CITATION.cff) used by `release.yml` and CI, tests `tests/test_release_check.py`.
- Done: ROS 2 action servers for hand-over and ask (`integrations/ros2/quantum_mind_interfaces`,
  `interaction_actions_node.py`, ROS-free `interaction_logic.py` with tests `tests/test_ros_interaction.py`).
- Second pass: mypy now also checks the bodies of unannotated functions (`check_untyped_defs = true`): 123 errors
  fixed in 33 files, none of them a behaviour bug (model parameters declared to type checkers on `Model`, base-class
  stubs for mixin methods, container annotations, asserts where a value is always set by then). 0 errors on 98 files.
- Partial: "complete type hints" — only about 40 of 867 functions carry annotations; `disallow_untyped_defs` would
  need annotations across about 90 modules.
- For a person: build and run the ROS 2 packages on a ROS 2 (Humble or later) machine with an arm controller.
