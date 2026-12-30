# Changelog

## 3.4.0 (unreleased)

### Added

- `benchmarks/classical_memory_benchmark.py`: could any classical mind with few internal states give the same answers as a quantum-like one? Over 12 questions two states come so close to the fitted qubit that 357 (experiment 1)
  or 1,054 people (experiment 2) would be needed to tell them apart; the real groups have 64 and 73. In those people no gain of any qubit over two classical states is significant after correction, but the test has little power
  for the fitted qubit (5% to 11%). Stronger evidence between questions would make the question decidable with few people. Paper, Section 3.6.

## 3.3.0 (2026-12-30)

Includes everything listed under 3.2.0, which was never published: 3.1.0 was the last release on PyPI.

### Added

- `quantum_mind.families.dynamics.memory_cost`: the nearest classical machine with `d` internal states, or the nearest qubit, to a set of repeated answers, and
  how many people it takes to tell a quantum-like model from its best classical imitation. Checked against published bounds (Vieira & Budroni, 2022) for 1 to 4 states. The search is local
  from many starts, so a distance is an upper bound; the fit reports how many starts found it. The study
  on human data is planned in `paper/protocols/classical_memory.md` and has not been run yet.
- `quantum_mind.computing.fair_benchmark` and `benchmarks/qaoa_evaluation_choices_benchmark.py`: QAOA and classical solvers on four robot problems with the same
  number of evaluated candidates (simulated, 16 to 18 qubits), and how eleven common evaluation choices change the verdict. Penalty QAOA of depth 2 does worse than
  random feasible plans with the planned 200 tuning trials; after 1000 it is within 0.03 of them, except on grasps. Constraint-preserving QAOA beats them, but annealing, randomised greedy or branch and bound match or beat it on each problem at 256 evaluations.
- `quantum_mind.families.dynamics.zeno_reanalysis` and `benchmarks/zeno_reanalysis_benchmark.py`: the model of Yearsley & Pothos (2016)
  next to classical chains with the same options (misreport, discount, differences between people). On whole answer sequences the chains
  lead (by 43 AIC points over the better qubit, like for like, and in all 20 robustness cells). **On survival and up to the first "guilty" answer they do not:** the original model ties with a
  classical chain of equal size when misreports and a discount are allowed (without either, the chain leads there too). The planned primary test, prediction of new
  people, is not significant (Holm p = 0.21). Whether a projective-strength slowing is rejected depends on the outcome and on allowing misreports, so the
  earlier statement in the 3.2.0 notes and manuscript was too general. The formulas follow the accepted manuscript, whose Bayes factors are reproduced from
  the published parameters. Its eq. 3 leaves out an interference term of order sqrt(eps), so what was tested is close to a classical hidden Markov chain.
- `quantum_mind.applications.ask_planning`: when to ask and when to act, planned exactly with any model of repeated judgements, and the cost of
  planning with the wrong one; `benchmarks/wrong_human_model_benchmark.py` with its protocol. With models fitted to 940 real people, planning with the
  qubit when people follow the reset chain, or the reverse, loses 0.003 to 0.004 of a worst error (simulated people). On 775 held-out real people the
  qubit's decisions cost 0.0043 more than the chain's (95% interval -0.0005 to 0.0093), equivalent within the threshold of 0.02. The protocols of these studies were
  written before their results but committed together with them, so the repository cannot prove the order.
  No robot was present and the costs are ours.

### Fixed

- **`EVIDENCE_STRENGTH` had the evidence of Yearsley & Pothos (2016) in the wrong order.** The columns of their spreadsheet are alphabetical, not in
  reading order. It now holds block means in reading order, which agree with the published Table S1; the ratings by column are in `EVIDENCE_RATING`.
  The three analyses that use these weights were run again: the rankings on whole sequences are unchanged, the lead of the chains is smaller
  (43 instead of 57 AIC points), and a projective strength of slowing is rejected less clearly in experiment 2 (p = 0.018 instead of 0.001).
- **`DynamixelMotor.stop()` could report `stop_confirmed = True` with the torque still on.** If it interrupted another command and its own packet was lost,
  the late reply to the other command passed for the acknowledgement. The torque is now read back, with a different length each time so that an old reply cannot pass. Found and tested in simulation: `stop()` at every line of the
  first and later commands, `read` and `enable`, on a simulated shared wire that loses colliding packets. **No real servo has been tested.**
- `DynamixelMotor.stop()` could wait forever with a NaN or infinite `timeout`, or a serial port opened without one (the default of pyserial). Both are refused now,
  and so is a `dxl_id` outside 0 to 252. A second Ctrl-C during `stop()`, or a port that fails for a moment during `enable()`, no longer leaves the torque on, and a
  `stop()` during `enable()` makes it return False, as documented, instead of raising an error.
- `SerialStandIn` (the simulated servo) could raise an `IndexError` when a signal handler called `stop()` in the middle of a packet.
- `trained_qaoa` and `make_instance` refuse budgets and shapes that cannot work instead of failing inside; `rule_policy` accepts its times in any order.

## 3.2.0 (2026-12-28, never published)

Version 3.2 adds the trainable quantum-cognition core, a monitoring and self-healing agent for the motor, a state-machine supervisor with an
optional local-LLM decision layer, a hardware interface with an independent safety layer, and a complete API reference.

### Review before the release: defects fixed

The whole library was reviewed for physics and statistics, quantum computing, and robotics. Every fix below has a regression test
(`tests/test_safety_review.py`, `tests/test_computing_review.py`, `tests/test_physics_review.py`, `tests/test_qa_release.py`). Seven benchmarks that use the changed code were rerun and
none of their conclusions changed. The one-motor ask gate improved from 0.819 to 0.830 success (it now asks when no answer is credible) and its
results are updated; the context-intent accuracies of `COBRA` moved by at most 0.001 and the QAOA results are identical.

*Motor runtime and servo driver (still not run on real hardware):*

- `ControlRuntime.run` ends with the motor stopped (before, the last command stayed active); `hold=True` opts out.
- `DynamixelMotor.stop` switches torque off first, retries, and reports `stop_confirmed`; after a stop, commands are ignored until
  `enable()`. The servo's own bus watchdog (register 98) is armed by default. Late or short replies, a noisy line, a refused command
  and the servo's hardware-error status are detected.
- Values that are not finite (command, target, reading) latch the safety layer. The watchdog and heartbeat keep working after a release with
  dead telemetry. The layer latches before it calls the driver, a safe stop acts in the same period, and the soft limit
  also looks at the raw encoder.
- A local language model runs in the background (`BackgroundBrain`) and cannot hold up the loop; no brain can resume motion while the
  instruction is ambiguous. The runtime keeps real time on real hardware.

*Found by the release check (`tests/test_qa_release.py`):*

- `DynamixelMotor.stop` called from another thread or a signal handler while the servo was being enabled could be undone, so that the motor
  was driven after `stop` had reported success. A stop now cancels an `enable` in progress, and the runtime latches when the motor
  is stopped from outside: only `safety.release()` allows motion again. Bus transactions are locked.
- A second `ControlRuntime` on the same hardware moves the motor (it stayed still). `run` and `step` return `SAFE_STOP` after an emergency stop.
- Safety limits, watchdog, `dt`, `pwm_limit` (1 to 885) and `half_range` are validated: NaN could switch a guard off.
- NaN or infinite beliefs, costs, priors and sensor frames raise `ValueError` in `min_cost_action`, `COBRA`, `GaussianBayesFilter`, `QuestionPlanner`,
  `IndependentAnswerModel`, `ReactiveQuestion`, `AdaptiveConformalSets` and the intent resolver; several of them meant "act" before.
- Questions to a language model on this computer no longer go through the HTTP proxy of the environment. `ollama_generate` refuses a remote host unless
  `allow_remote=True`.
- Study console: a double click cannot answer the next question, simultaneous clicks cannot damage `answers.csv`, and a saved session cannot be
  aborted. Its default port is now 8766, because the chat page uses 8765.
- Broken or stalled model replies, a bad `/save` path, a busy port and a missing CSV give a message instead of a traceback; missing viewer packages
  name the extra to install. `qq_test` and `fit` refuse impossible counts.
- `qiskit-ibm-runtime>=0.50` (older versions made `uv` fail to install `[all]`); Python 3.13 is tested; the source archive no longer contains the
  tests, which need the repository.

*Decisions that failed towards acting:*

- NaN or negative costs, hazards, bounds, trust or risk limits raise `ValueError` in `ask_or_act`, `risk_aware_ask_or_act`,
  `TrustAwareHandover`, `ConfidenceGate` and `CCQDFModel`; before, they could mean "act".
- An empty conformal set now means "ask". `LLMBridge` asks when the LLM's reply is unusable or the request is empty or too long.
- ROS 2 hand-over: a grasp reported before the offer no longer releases the object, a goal cannot lower the readiness threshold, and
  malformed messages no longer stop the nodes.
- The study console and chat page refuse requests from other web sites; participant codes cannot carry spreadsheet formulas.

*Wrong results without a warning:*

- Braket counts were assigned to the wrong classical bits when measurements were not in qubit order or a qubit had no gate.
- `bloch_tomography` misread circuits with a mid-circuit measurement; `belief_circuit` returned 1.0 for repeated or missing queries.
- `RobotLanguageModel` reused another instance's non-zero `lm_weight`. QAOA `p_optimal` counted near-ties when costs were large.
- `projector` returned the wrong subspace for linearly dependent vectors. `paired_permutation_test` missed ties and gave p-values that were
  too small. `qq_test` returned p = 1 for the strongest possible violation.
- `dwell_counts` put times that fall on a bin edge in the wrong bin (and the last one twice), which biased fits of the Zeno model.
- `IsotonicCalibration` depended on the order of equal confidences. `split_rhat` reported 1.0 for chains stuck at different values.
- `COBRA` gave NaN after opposite extreme evidence and used an inaccurate matrix exponential for large generators.
- Parameter counts: the Bayes core has 15 parameters, not 37, and `AnchoringOrderModel(tied=True)` has 3, not 4 (this affects its AIC and BIC).
  `min_ess_predictive` was overstated tenfold in the hierarchical benchmark; the stored values are corrected.

*Checks added:* non-finite or non-square QUBOs (they made solvers hang), negative balance or workload, invalid qubits and non-unitary
matrices in `Circuit`, cycles in `BayesNet`, invalid environment actions, and contradictory cues in fusion.

### Added

- Path-level models of repeated judgements (`quantum_mind.families.dynamics.paths`): the likelihood of a person's whole answer
  sequence on any question schedule, for a weak-measurement qubit and six rivals, with a model-free test of whether answering
  changes people. On the real data of Yearsley & Pothos (2016) two classical chains of answers fit better than the qubit
  in both experiments (AIC lead 25 and 18 at equal size; corrected in 3.3.0, first given as 31 and 27); person-level prediction tests are not significant after correction.
- Study designs that tell such models apart (`quantum_mind.study.discrimination`), with a bound on what any other design could
  reach. Simulated: last answers alone cannot separate the best classical and quantum-like models at any feasible sample; whole
  sequences need about 85-140 people and the optimised schedule about 40-70 (corrected in 3.3.0, first given as 75-135 and 40-65).
- `quantum_mind.applications.reactive_asking`: value of a question split into information and change of the person, with
  the change estimated from a randomised ask / no-ask trial. Simulated: with a small effect it only pays from about 400 people.
- `quantum_mind.evaluation.order_contextuality`: the Contextuality-by-Default diagnostic for two questions in two orders, with a
  bootstrap interval. No support for contextuality in the bundled 96-person data.
- The bundled Zeno data now include every answer (`answers`) and the mean evidence ratings. Results:
  `benchmarks/repeated_judgement_paths_benchmark.py`; manuscript draft: `paper/manuscript.md`.
- Drapebot task-phase logs (`quantum_mind.data.drapebot.load_drapebot_phases`, `trials`; issue 20) and
  `benchmarks/drapebot_phases_benchmark.py`: transport phases are paced by the robot and only confirm the speed
  manipulation; in the worker-paced draping phase people got faster over trials (16 of 20, Holm p < 0.001), with no
  relation to robot speed or to their trust rating.
- A small real question-order experiment bundled as `quantum_mind.data.privacy_order` (Gotawat & Bhansali, 2026,
  CC BY 4.0, 96 people) and `benchmarks/privacy_order_benchmark.py` (issue 18, partial): no order effect is
  detectable; the order-free Bayes model has the lowest AIC and BIC and no order model predicts held-out people
  better; the QQ equality is not rejected (q = 0.083, p = 0.41).
- Quantum Zeno models of repeated judgements (`ZenoJudgement`, `PartialZenoJudgement`) with classical baselines
  (`ConstantJudgement`, `CommitmentJudgement`) in the dynamics family, the real data of Yearsley & Pothos (2016)
  bundled as `quantum_mind.data.zeno_judgements` (CC0, 940 people), and `benchmarks/zeno_judgement_benchmark.py`
  (issue 22). More judgements did mean fewer switches; the projective Zeno model fits far worse than the classical
  baseline, and the partial-collapse model ties a classical commitment model of equal size.
- Real trust ratings from a human-robot collaboration study (`quantum_mind.data.drapebot`, Zenodo 8224067, CC BY 4.0,
  issue 19) and `benchmarks/drapebot_trust_benchmark.py`: no effect of robot speed or task survives correction; the
  file's trust score omits the scale's reverse scoring, and the scale's internal consistency is low. The data have no
  order manipulation or repeated ratings, so the quantum-like models are not fitted to them.
- UCI HAR smartphone IMU loader with window stitching (`quantum_mind.data.uci_har`, CC BY 4.0, issue 23) and
  `benchmarks/uci_har_imu_benchmark.py`: resting recordings are dominated by body motion and the data set's filters,
  so they cannot calibrate the sensor models.
- Engineering: mypy runs in CI on the whole package (`[tool.mypy]` in pyproject, with `check_untyped_defs` so the
  bodies of unannotated functions are checked too; 0 errors after fixing 146 type errors); `tools/check_release.py` fails a release whose tag is not `v` + the pyproject version or whose
  version strings (pyproject, `__version__`, CITATION.cff) disagree, used by the release workflow and in CI.
- ROS 2 hand-over and ask action servers (`integrations/ros2`): interface package `quantum_mind_interfaces` with
  `HandOver.action` and `Ask.action`, node `interaction_actions_node`, and ROS-free logic tested in
  `tests/test_ros_interaction.py`. Decisions are classical (readiness threshold, expected cost under the human
  models). Not yet built or run on a ROS 2 system.
- 3D strapdown inertial navigation with a 15-state error-state Kalman filter (`quantum_mind.sensing.ins`) and
  Allan-variance tools (`quantum_mind.sensing.allan`: overlapping Allan deviation and a non-negative least-squares fit
  of quantisation, white noise, bias instability and rate random walk). `benchmarks/ins_eskf_benchmark.py`
  (simulated): with fixes every 1 s the ESKF keeps RMS error at 0.58 m against 346 m free-running; dropping the
  bias states costs 11-66 m; a low-drift accelerometer standing in for a cold-atom device helps by 0.07-0.10 m with
  1-5 s fix gaps and not significantly at 20 s, because gyroscope errors dominate.
- Tabu search and parallel tempering QUBO solvers (`quantum_mind.computing.tabu_search`, `parallel_tempering`) and a
  scaling study beyond enumeration (`benchmarks/qubo_scaling_benchmark.py`, simulated instances up to 160 variables).
  Tabu search found the best known plan on every instance; parallel tempering and simulated annealing fell far behind
  on the penalty encodings (single-flip moves), and QAOA (exact simulation, 12 variables at most) was optimal in 50-60%
  of allocation and grasp instances against 100% for greedy descent and tabu search.
- Dynamixel driver (`quantum_mind.embodied.DynamixelMotor`): one X-series servo over Protocol 2.0 behind
  `MotorHardware`, with `SerialStandIn`, a simulated servo on a fake serial port, for hardware-in-the-loop tests
  without hardware. Not yet run on a real servo.
- `SafetyLayer` watchdog and emergency-stop input: `SafetyLayer(estop=callable, watchdog=seconds)` latches the motor
  off when the stop is pressed or telemetry goes stale, and refuses release while the stop is still pressed.
  `ControlRuntime` keeps torque off while the layer is latched.
- MultiWOZ 2.2 loader (`quantum_mind.data.multiwoz`, issue 18-20 groundwork and issue 21): reads a local clone or
  downloads one split from GitHub at a pinned commit (MIT licence, not bundled), turns user turns into 4-number
  features (hashed TF-IDF + principal axes fitted on training turns) and builds intent sequences with an optional
  shuffled-context control. Data cards for this and the requested but unavailable data sets are in
  `docs/help/data_sources.md`.
- Real-data COBRA benchmark (`benchmarks/dialogue_intent_benchmark.py`, issue 21): on MultiWOZ 2.2 intent
  sequences COBRA beats the Bayes filter and a last-turn model but loses to logistic regression on the whole
  sequence and to a small MLP, and on the shuffled-context control it is worse than the last-turn model.
- Study protocols (issues 14 and 15) in `docs/help/protocols/`: a trust study and a COBRA study with pre-registered
  hypotheses, control conditions, analysis plans, and consent and ethics-application templates. Sample sizes come from
  `benchmarks/study_power.py` (simulated): the illustrative trust question effect (−0.076) needs about 1,200
  participants for 80% power (40 give 8%), and with 300 participants or fewer BIC picks the quantum-like order model
  in most simulated studies even when the Bayesian model generated the answers. The validation page now says that 40
  participants are a feasibility pilot only.
- Wizard-of-Oz operator console for the pilot study (`quantum_mind.study.console`, issue 17):
  `quantum-mind-pilot console` serves a local page (127.0.0.1 only) that suggests balanced conditions, steps the
  operator through the six hand-overs of `TRUST_PROTOCOL` (with the outcome to stage), the trust questions and the
  two clarification questions in the assigned order, logs every click with a UTC timestamp to `events.jsonl`, and
  appends finished sessions to `answers.csv` in the pilot-study schema. Session logic is `WizardSession`.
- Pilot-study tooling (`quantum_mind.study`, issue 16): a CSV schema for the trust and order blocks, a loader that
  reports every invalid row with its line number, a simulator that writes the same schema (rows marked simulated), and
  `analyse` / `report_markdown`: trust-model and order-model fits with BIC, `qq_test`, question and order effects with
  confidence intervals and permutation tests, cross-validated paired permutation tests of quantum-like against
  classical predictions, and Holm correction over all tests. One command: `quantum-mind-pilot report answers.csv`
  (or `python -m quantum_mind.study`). CI runs it on simulated data. Documentation: `docs/help/pilot_study.md`.
- Full hierarchical Bayesian inference for per-person models (`quantum_mind.applications.hierarchical`):
  `fit_hierarchical` samples the joint posterior of person parameters and the population mean and covariance
  (Metropolis-within-Gibbs with exact normal-inverse-Wishart draws, adaptive proposals, angles kept on the copy
  nearest the population mean), with split-R-hat and effective sample size for parameters and predictions and
  `posterior_predictive_check`. NumPy only. The study `benchmarks/hierarchical_inference_benchmark.py` (simulated)
  compares it with MAP partial pooling and per-person fits for one quantum-like model of each family: lowest log loss
  in all four families with 10 answers per condition (significant against per-person fits for order effects and the
  QLBN, against MAP only for the QLBN), no difference with 400 answers, and failed convergence for the order-effects
  model with 400 answers, which the diagnostics flag.
- COBRA training is now reliable on the simulated context task: exact gradients (reverse mode through every frame
  and through the matrix exponential, checked against finite differences, about 40 times faster) and multi-start
  training (16 starts screened, 4 trained fully, the best kept). New options `grad`, `finalists` and `select`; new
  attributes `val_loss_`, `start_losses_` and `final_losses_`; defaults are now `steps=200`, `restarts=8`. Re-run of
  `benchmarks/context_intent_benchmark.py`: with 1000 training sequences COBRA beats the Bayes filter's log loss on
  5 of 5 seeds (cost 0.202 against 0.239; a single start: 0 of 5). It still loses with 60 sequences and on the control
  task, and the incoherent ablation now does as well as full COBRA, so the earlier hint that coherence helps was a
  training artefact. Ranking starts on the validation split alone was measured as an ablation and is no better.
- Ported from the `quantum-cognition` branch, with tests, atlas entries, mathematics and a benchmark
  (`benchmarks/ccqdf_qpdm_benchmark.py`, results in `benchmarks/results/ccqdf_qpdm/`, simulated data only):
  `quantum_mind.applications.ccqdf.CCQDFModel` (hand-over decisions from ordered context channels with counterfactual
  rotations and a risk gate), `quantum_mind.applications.perception_dexterity.QuantumPerceptionDexterityModel` (QPDM:
  sensor-frame classifier with trigonometric or circuit features) and `quantum_mind.embodied.QuantumCognitivePIDSupervisor`
  (recommends one of several pre-tuned PID profiles; never commands the motor). Measured: CCQDF, whose weights are hand-set,
  costs 1.57 per decision against 0.85 for a fitted expected-cost policy (oracle 0.85) and never hands over; a tuned quadratic
  logistic regression beats both QPDM feature maps on log loss (0.057 against 0.098 and 0.169). Nothing helps on the controls.
- `quantum_mind.cognition` (optional extra `cognition`: JAX and Optax): `QuantumCognitionCore`, a density-matrix belief updated by
  context-dependent generalised measurements and trained by gradients, with its classical competitors on the same interface (`BayesCore`,
  `ContextWeightedCore`, `MarkovContextCore`, `GRUCore`). With zero rotations it is exactly a Bayes filter (tested), projective measurements
  obey the QQ equality (tested), and the rotations are penalised toward zero. `benchmarks/cognition_core_benchmark.py`: it never beats a classical
  model that matches the data exactly, beats Bayes wherever context matters, and beats a 237-parameter GRU (gap 0.013 against 0.064) only on
  non-commuting context generated from its own form.
- `quantum_mind.chat` and the `quantum-mind-chat` command: type a question, press Enter, read the streamed answer from a local LLM (Ollama, or a GGUF file
  through llama.cpp) in the terminal or in a browser tab on this machine (`--web`, 127.0.0.1 only). Conversation memory, `/commands`, an optional
  self-consistency check (`--check`) that notes when repeated answers disagree, a refusal to send questions to a non-local host unless `--allow-remote`,
  and the same backend as a `generate` function for the robot supervisor and LLM bridge. The library ships and trains no general language model; the tests use a
  fake Ollama server speaking the streaming protocol because no model could be downloaded in the development environment.
- `quantum_mind.cognition.language`, `corpus`, `bridge`, `dialogue`: a small robot-instruction language model trained from scratch (`RobotLanguageModel`, a
  causal transformer of about 29,000 parameters trained on the next word and on grounding the sentence in a camera strip; a bag-of-words encoder with the
  same head is the controlled baseline), a rule-based instruction corpus with corrections, synonyms, conjunctions and held-out combinations, `LLMBridge`
  (a local general LLM, for example through Ollama, rewrites free language into the robot's 32-word vocabulary and gives its own reading; every reply is
  validated and a disagreement or an unusable reply becomes a question to the person), `DialogueBelief` (language-model beliefs for each turn fused by the
  quantum-cognition core or its classical competitors) and `language_plan` (drive the one-motor VLA to the believed cell). Tutorial 19 and
  `benchmarks/language_model_benchmark.py`. The sentences are generated by rules; no language model was run (the LLM is scripted in the tests).
- `quantum_mind.sensing.scheduling` (thread 1 applied to thread 2): `InterrogationProblem`, `schedule_interrogations`, `random_mission`. Which interrogation
  slots of a slow quantum accelerometer to use under a budget: the exact objective is the Kalman covariance (checked against a 400-run Monte Carlo of
  the filter, within 1%), a local quadratic model of it around a schedule is a QUBO that the computing solvers search, and the loop is iterated
  while the exact objective improves. Example 21, atlas entry, math page and `benchmarks/sensor_scheduling_benchmark.py` (results in `benchmarks/results/sensor_scheduling/`).
  Result: on 14 slots (choose 4, 20 missions) the iterated and local QUBO with an exact solver reach the optimum within 0.2%, but so do greedy and swap local search on the exact objective; annealing +5.4%, QAOA depth 2 +0.8%. At 24 slots the QUBO methods are 0 to 6% worse than greedy, and one round from the empty schedule is worse than uniform spacing. The QUBO does not beat strong classical baselines.
- `MotorAgent`: a monitoring and self-healing agent for the motor (encoder redundancy checks, single-fault diagnosis, online self-calibration,
  estimator fallback, command re-linearisation, safe stop) with fault injection in `SensedMotor` and `benchmarks/motor_agent_benchmark.py`;
  it helps on encoder faults and friction and is still weak on external pushes (0.52 success). Fixed: the state estimator's
  transition matrix lacked the accelerometer-bias coupling; the state results were re-run (conclusions unchanged), and the workspace end stop is
  now a hard stop with a consistent accelerometer reading.
- `Supervisor` (the main brain): sub-agents for the motor, sensors, perception and a heartbeat report to a state machine (boot, calibrating,
  nominal, degraded, hold, safe stop) with an explicit transition table; `RuleBrain` and `LocalLLMBrain` choose an action from the set allowed in
  the current mode, hard rules and the safe stop cannot be overridden, and an invalid LLM reply falls back to the rules. `ollama_generate`
  connects to a local Ollama server; no language model was run during development (tests use scripted replies).
- `ControlRuntime`, `SafetyLayer`, `MotorHardware`, `SimulatedHardware`: a fixed-rate loop behind an independent safety filter (amplitude, slew
  and soft-limit clamps, a latched stop, torque cut on any exception). Nothing has run on real hardware.
- `docs/API.md` and the Sphinx API pages cover every subpackage, including `embodied` and `evaluation`; the README has an API section.

### Changed

- The motor agent's self-healing now compensates with a joint ridge fit of gain, Coulomb friction and push whenever a
  plant fault is flagged, instead of the plant of the single diagnosed fault. External-push success rose from 0.52 to
  0.77 and actuator-gain-loss success from 0.85 to 0.91 (simulation, 5 seeds x 80 episodes, p = 0.0002 against the
  earlier version); false alarms on a healthy motor are unchanged at 0.3%. The final diagnosis is now the plant fault that explained
  the most steps (healing changes the motion, so the latest fit can drift): right for friction in 0.94 of episodes
  (was 0.87), gain loss 0.54 (0.51), push 0.46 (0.50). `MotorAgent(joint_heal=False)` keeps the earlier behaviour, and the benchmark
  reports it as an ablation.

### Fixed

- The motor agent's false alarms on a healthy motor fell from 4.3% to 0.3% and push success rose from 0.35 to 0.52 (three consecutive jumps with an
  acceleration-dependent threshold, encoder recovery, a joint fit to separate friction from a push, a longer persistence before a safe stop).

## 3.1.0 (2026-10-12)

Version 3.1 completes the three threads of quantum robotics (computing and sensing join cognition) and adds QR-VLA, a one-motor
vision-language-action prototype that uses all three. Nothing from 3.0 is removed.

### Added

- `quantum_mind.embodied`: a one-motor vision-language-action prototype in NumPy (`TinyVLA`, 817 parameters: attention grounding plus an
  action head with hand-written, finite-difference-checked gradients; `OneMotor` simulated joint; a one-dimensional tabletop with
  instructions; a split-conformal ask gate with Bayes fusion of the answer; an end-to-end `BCBaseline`). Example 20 and
  `benchmarks/one_motor_vla_benchmark.py`. Simulated data only; not a new VLA architecture (see the module README for prior art
  and for what remains to be tested). Belief slots (`BayesSlot`, `TemperedSlot`, `QuantumSlot`), a Qiskit circuit that reproduces the
  quantum slot exactly on a simulator, and `benchmarks/belief_slot_benchmark.py` (the quantum slot wins only on a person built to be
  non-commuting; it loses to classical context weights on a classical context-noise person). A state slot (`JointEstimator`,
  `SensedMotor`: Kalman fusion of the MEMS and quantum accelerometer models when the encoder drops out), an assignment slot
  (`assign_targets` on the computing QUBO solvers) and `QuantumRobotVLA`, which composes the three. `benchmarks/vla_state_benchmark.py`:
  the classical motor-model filter wins when the plant is as modelled; the quantum-accelerometer fusion wins under an unmodelled push.
- `quantum_mind.computing` (thread 1, quantum computing for robot algorithms): `multi_robot_allocation`, `grasp_selection` and
  `slot_scheduling` as QUBOs with true objectives, feasibility checks and decoders; classical baselines (`exhaustive`,
  `greedy_descent`, `simulated_annealing`, `random_sampling`); `qaoa`, a thin adapter to Qiskit's `QAOAAnsatz` on an exact simulator
  (it does not re-implement QAOA); and `compare_solvers`. `benchmarks/robot_quantum_computing_benchmark.py`: on 30 random instances
  greedy descent solves 29, random sampling with the same shots 24 and QAOA at depths 1 to 3 24, 26 and 26.
- `quantum_mind.sensing` (thread 2, quantum sensing for robots): the standard quantum limit and the atom-interferometer acceleration
  sensitivity, MEMS and atom-interferometer accelerometer models (illustrative values), and a multi-rate Kalman dead-reckoning study.
  `benchmarks/quantum_sensing_benchmark.py`: fusing the quantum sensor cuts the position error about 34 times without fixes, the
  benefit shrinks with a position fix and vanishes when the quantum sensor is as unstable as the MEMS one.
- Tutorials 15 and 16, examples 18 and 19, math pages and atlas entries for both threads.

## 3.0.0 (2026-10-11)

Version 3.0 narrows the library to AI, ML, vision, robotics and embodied AI and adds its first original model, COBRA.

### Added

- `quantum_mind.belief`: **COBRA**, a context-rotated density-matrix belief filter. Each sensor frame updates the
  belief with a generalised measurement `M = U(x_prev) diag(w(x)) U(x_prev)^dagger`, followed by partial
  dephasing, so what a reading means depends on the previous frame. With no rotation it is a Bayes filter, and
  with full dephasing it is a classical incoherent context filter; the tests check both limits exactly. Also
  `OnlineBelief` (one frame at a time, as on a robot), `GaussianBayesFilter` (the classical reference) and
  `min_cost_action` (belief and cost matrix to action, with an "ask" row to hedge).
- `benchmarks/context_intent_benchmark.py`: a synthetic intent task with a context effect and a control task
  without one, an oracle, logistic-regression and MLP baselines, an ablation without coherence, stress tests
  (noise, dropout) and a paired sign-flip test; the results are in `benchmarks/results/context_intent/`.
- Tutorial 10 and example 17 for COBRA, a COBRA math page, atlas entries and figures
  (`docs/make_cobra_figures.py`).

### Removed (breaking)

General-purpose algorithms that Qiskit, PennyLane and optimisation libraries already provide were removed so
that the library contains only quantum cognition for robotics:

- `quantum_mind.quantum` (the algorithms; thread 1 now connects to Qiskit's QAOA instead): the variational classifier and regressor, quantum kernels, QAOA, VQE, Grover, the
  quantum Fourier transform, amplitude estimation, quantum walks, the variational policy, the quanvolutional
  filter and the ansatz helpers. The state-vector simulator (`Circuit`) stays, because the viewer and the circuit
  exports use it.
- `quantum_mind.inspired` (QIEA, QPSO, simulated quantum annealing, the MPS classifier, tensor-train layers,
  quantum-inspired reinforcement learning and exploration, the quantum language model).
- `quantum_mind.problems`: the max-cut, knapsack, portfolio and generic task-allocation builders and
  `from_ising`. The `Qubo` container stays for trust-aware task allocation.
- `quantum_mind.families.game_theory` (quantum games) and `quantum_mind.envs.GridWorldEnv`.
- Examples 13 to 18, 23, 26 to 31, 35, 37, the finance and consumer-choice examples, tutorials 10 to 14, the
  Foundations pages on general robotics, AI, machine learning, deep learning, reinforcement learning,
  perception, embodied AI, quantum computing and quantum-inspired algorithms, and the matching atlas entries,
  math pages and website results. - Scope narrowed to AI, machine learning, vision, robotics and embodied AI. The quantum-like families on
  conjunction, interference, decision, similarity, memory, concepts and contextuality (cognitive-psychology and
  economics topics) were removed with their circuits (`conjunction_circuit`, `similarity_circuit`,
  `interference_circuit`, `chsh_circuit`), data (`PRISONERS_DILEMMA`, `TWO_STAGE_GAMBLE`, `LINDA`), examples,
  the judgement-families tutorial and atlas and math entries. Four families remain: order effects, quantum-like
  Bayesian networks, trust and belief dynamics, and bistable perception.
- Examples and tutorials were renumbered, then extended (20 examples, 16 tutorials).

### Changed

- The package description, README, website and documentation are rewritten around three layers: quantum-like
  human models, the COBRA belief filter and the robot decision layer.

### Also in this release (previously unreleased)

- Every people model gains three tools that the source papers do not provide:
  `quantum_mind.core.bootstrap` (parameter and predictive intervals),
  `quantum_mind.core.OnlinePersonModel` (a per-person posterior updated after every answer, by
  sequential Monte Carlo from the population fit) and `quantum_mind.core.rank_conditions` /
  `model_posterior` (the question or order that best tells competing models apart, after Myung and
  Pitt, 2009). `fit` accepts a starting point `x0`.
- Model atlas: every entry is labelled by origin (unique to Quantum Mind, published model extended
  here, published method, software tool), with counts on the atlas index and a new page, "What
  Quantum Mind adds to published models".
- Model atlas: every entry also carries a category label (quantum-like, quantum computing,
  quantum-inspired, classical or mixed), with counts on the atlas index and in the README; of the 37
  robotics entries, 10 are quantum-like, 4 quantum computing, 4 quantum-inspired, 15 classical and 4
  mixed.
- Citing: a "References by model" page in the atlas (model, category, origin, original paper), and the
  "references" workflow now checks the atlas references as well as the Foundations pages (91 unique
  references after merging duplicates and resolving short citations), judges each Crossref match by
  first author and year, and builds `references.bib` from confirmed matches, marking the rest as
  unverified.
- `tutorials/trust_handover_package` (`quantum-handover` 0.1.0) and tutorial 15: the trust-aware
  hand-over as an installable package, with populations of simulated people, a benchmark (each trust
  model wins on the people who behave like it; the quantum-like policy loses 5.7 when wrong against
  17.1 for the Markov policy), a PyBullet simulation of a KUKA arm recorded as a GIF, a ROS 2 node over
  a plain-Python controller, six tests (run in CI; the simulation test needs pybullet) and a
  `requirements.txt`. Tested against quantum-mind 2.0.1 from PyPI in a clean environment. The tutorial
  documents a property of the trust model: right after a "yes" makes trust certain, a success lowers it
  and a following failure can raise it.
- `references.bib`: all 91 references, 55 from Crossref records that match author, year and title, 36
  marked unverified.
- Citations added: Roeder et al. (2023) for the trust model and Rosenthal, Dey and Veloso (2009) as
  related work for the question planner.
- Robotics extensions of published methods:
  `applications.calibration.AdaptiveConformalSets` (prediction sets for a person's next answer that keep
  their long-run coverage while the person changes; Gibbs and Candès, 2021);
  `PersonalisedHumanModel(method='online')` and `PopulationPrior.online()` (a full per-person posterior
  with credible intervals); `applications.allocation.trust_aware_allocation` (task allocation QUBO with
  expected failures from each person's trust in the robot, and a workload term); `envs.sample_people`
  and the `people=` option of `ClarificationEnv` and `TrustHandoverEnv` (a new simulated person every
  episode, drawn from a fitted model's uncertainty).
- `OnlinePersonModel` moves particles by Metropolis-Hastings after resampling (resample-move); the first
  version used a kernel jitter whose 95% intervals covered the truth in only about a third of
  simulated people. It accepts a full prior covariance (`prior_cov`).

## 2.0.1 (7 October 2026)

Documentation:

- **Foundations**: ten pages that introduce robotics, AI, machine learning, deep learning,
  reinforcement learning, perception and computer vision, embodied AI, quantum computing,
  quantum-like cognition and quantum-inspired algorithms from the basics, each with a diagram, a
  runnable example and references. The documentation home has a tab per topic.
- **Tutorials**: eighteen step-by-step tutorials (`tutorials/*.md`, converted to notebooks and executed
  when the documentation is built), from an introduction to every model group, each with figures and
  a classical baseline. They report where the classical method wins (quantum policy against a linear
  policy, quanvolution against a random filter, TT compression without retraining).
- **Model atlas**: a block diagram for every model (64 diagrams), with its baselines, API, tutorial and
  a reference.
- **Mathematics**: the equations of every model as the code computes them (core, quantum-like
  families, decision layer, perception and fusion, learning, quantum, quantum-inspired), with the
  implementing class or function named next to each equation; linked from every atlas page.
- `quantum_mind.viz.use_mpl_style()` applies the documentation's colour theme to Matplotlib figures.
- CI executes the tutorials.
- **Help**: a glossary, a "which model do I need?" decision tree, an FAQ and a validation page that
  states what has and has not been validated with real people, with a pilot-study protocol.
- New tutorials: an end-to-end robot (calibration, fusion, question planning and trust-aware
  hand-over against a naive robot), the judgement families, and the ROS 2 service.
- Tutorials check their stated results with `assert` statements every time the documentation is
  built; numbers that varied between runs were replaced by qualitative statements.
- Tests keep the documentation in step with the code: the mathematics against the implementations,
  atlas coverage of every public model, tutorial listing and claim checks, the family and example
  counts on the home page, the Foundations examples, and the website's results table.
- Accessibility: every diagram has a title and description for screen readers, and tutorial figures
  have alt text. Diagrams and tables scroll on narrow screens.
- Per-example gallery thumbnails; page descriptions and social-card tags for link previews.
- `docs/_ext/check_refs.py` and a manually triggered workflow check the Foundations references
  against Crossref and report title, year and DOI for review.

Fixes:

- Website and documentation links use the repository's exact name, `Quantum-mind`: GitHub Pages
  addresses are case-sensitive, so the lowercase links in 2.0.0 (including those on the PyPI page)
  returned 404.
- `SplitConformalClassifier` used one order statistic above the conformal quantile
  ceil((n+1)(1-alpha)), giving slightly larger sets than needed; it now uses the exact rank.
- The package docstring's model table was malformed; it now lists all twelve families.
- README and documentation counts (twelve families, 36 examples) are consistent.

Examples:

- 32 calibration and conformal sets, 33 multimodal fusion, 34 bistable perception with the Zeno
  model, 35 reinforcement learning with simulated people (CartPole), 36 trust-aware hand-over.

Website:

- Robot-first landing page with a "New in 2.0" section, results for the 2.0 modules (including the
  cases where a classical method wins), badges and audience cards; the Plotly bundle is served once
  instead of twice.
- PyPI download counts (per month and in total) are shown on the website, the documentation home and
  the README.

## 2.0.0 (6 October 2026)

First release on PyPI.

**New name: Quantum Mind.** The package is now installed with `pip install quantum-mind` and imported
as `import quantum_mind` (previously `qlcog`); the repository is `quantum-mind`. Replace `qlcog` by
`quantum_mind` in imports. The ROS 2 package is now `quantum_mind_ros`.

- **Robot decision layer** (`quantum_mind.applications`): calibration toolkit (`calibration`),
  orchestration gate with meta-learned calibration (`orchestration`), value-of-information question
  planner with order-dependent answer models (`questioning`), personalised human models with partial
  pooling (`personalisation`), trust-aware hand-over policy (`handover`), hazard-aware ask-or-act
  (`robotics.risk_aware_ask_or_act`).
- **Perception**: bistable-perception family (`families.perception`: quantum Zeno, Markov, gamma
  renewal) and multimodal fusion (`applications.fusion`: detector, speech and gaze adapters; Bayesian,
  Dempster-Shafer and quantum-like fusion).
- **Learning**: Gymnasium environments with simulated people (`envs`), exploration strategies for
  tabular reinforcement learning (`inspired.exploration`), a variational quantum policy trained with
  REINFORCE (`quantum.policy`), tensor-train compression of network layers (`inspired.tensor_layers`)
  and a quanvolutional image filter with a classical baseline (`quantum.quanvolution`; on 8 x 8 digits
  it is less accurate than both the random classical filter and the raw pixels).
- New optional extras: `rl` (Gymnasium) and `robotics` (Gymnasium and py_trees).
- New logo and website/documentation branding.

## 1.5.0 (6 October 2026)

Prepared for PyPI as `qlcog`; never uploaded. Superseded by 2.0.0 under the new name.

- **Documentation site (Sphinx).** User guide, an example gallery with the output of every example,
  the executed notebooks and an API reference generated from the docstrings, with the
  pydata-sphinx-theme in the project colours. Built into the GitHub Pages site under `/docs/` and
  ready for Read the Docs (`.readthedocs.yaml`); CI builds it with warnings as errors.
- **Docstrings.** Every public class, function and method now has a NumPy-style docstring with
  parameters, returns and errors; doctests in the docstrings run in CI.
- **Examples** are split into explained steps (`# %%` blocks) and locate the package through
  `sys.argv[0]`, so they run both as scripts and in the gallery.
- README and website: emoji removed, wording made plainer, stale counts updated.
- **Packaging.** SPDX licence metadata (PEP 639), Python-version classifiers, project URLs for the
  website and documentation; README links are absolute so they work on PyPI; install instructions use
  `pip install qlcog`. The release workflow checks that the tag matches the package version.

## 1.4.0 (6 October 2026)

New model families and algorithms (examples 23–31, `tests/test_v14.py`).

- **Quantum-like families.** `families.game_theory`: Eisert–Wilkens–Lewenstein quantum games
  (entangler with D = iσ_y), best responses and Nash checks, including the Benjamin–Hayden result that
  (Q, Q) stops being an equilibrium once all SU(2) strategies are allowed. `families.memory`: quantum
  episodic overdistribution model (Brainerd) against an additive baseline. `families.concepts`: Aerts'
  Fock-space model of concept combination against product, minimum and weighted-average baselines.
- **Applications.** `applications.intent`: Bayesian and quantum-like intent resolvers for robot
  commands; the quantum-like one has order effects controlled by an incompatibility angle and
  reduces to Bayes when the angle is zero.
- **Quantum.** Quantum Fourier transform and period finding; maximum-likelihood amplitude estimation
  with a Qiskit export; continuous-time quantum walks and walk centrality; `VariationalRegressor`;
  quantum-kernel anomaly detection and spectral clustering (with RBF baselines); controlled-phase gate
  `cp` in the simulator, with adjoint gradients.
- **Quantum-inspired.** Quantum reinforcement learning (Dong et al. 2008, with a bounded TD-error
  rotation) against Q-learning on a grid world; quantum language model (Sordoni et al. 2013) against
  query likelihood with Dirichlet smoothing.
- Results are reported as measured, including where the classical baseline wins (forecasting, anomaly
  detection, clustering).
- Project website (`site/`, deployed to GitHub Pages by `.github/workflows/pages.yml`): landing page, an
  in-browser two-qubit playground (exact state-vector simulation; checked against the package's
  simulator in `tests/test_site.py`), interactive animations, documentation pages, executed notebooks,
  social preview card, sitemap. plotly.js is self-hosted.

## 1.3.0 (6 October 2026)

Closes the gaps listed as "not yet" in 1.2.0.

- **IBM Quantum.** Jobs use the client-side Qiskit Runtime Sampler (`executor_sampler.Sampler`), with a
  fallback to `SamplerV2` on releases before 0.50; the deprecation warning is gone.
- **QIEA.** Han and Kim's rotation lookup table (Table I, adapted to minimisation) is now the default;
  the simplified fixed-step rule remains as `rotation='simple'` (exact optimum on 27/30 vs 26/30 random
  8–14-variable problems).
- **MPS classifier.** `method='sweep'`: DMRG-style two-site sweeps with SVD truncation that adapt the
  bond dimensions and move the label index (Stoudenmire and Schwab); `bond_dimensions` property. Adam
  training stays the default.
- **Viewer.** `concurrence`, `reduced_density_pair`, `entanglement_summary`, `Trajectory.concurrence`,
  `plot_entanglement` (Bloch lengths and concurrence along a circuit) and `plot_qsphere`; concurrence
  is checked against Qiskit. `seaborn` added to `[viz]` (needed by Qiskit's Q-sphere).
- **Individual differences.** `fit_individuals`, `compare_individuals` and `IndividualFits`; example 22
  shows a pooled fit selecting the quantum-like model for a half-anchoring population, and per-person
  fits recovering every person's model at about 3,000 answers each.
- **Robotics and ROS 2.** `HumanModelService` (answers in, prediction + uncertainty + ask/act out, JSON
  messages) and the `qlcog_ros` ROS 2 package in `integrations/ros2` (node, launch file); the node's
  callbacks are tested with stand-in `rclpy` / `std_msgs` modules, not yet in a ROS 2 installation.
- 7 new tests (51 in total), about 90% line coverage.

## 1.2.0 (5 October 2026)

Fixes from a critical audit of 1.1.0. Backward compatible, except that QAOA results now carry
`p_optimal` and `weights` as regular fields.

- **Scaling.** Exact adjoint-method gradients (`Circuit.value_and_grad`): one forward and one backward
  pass whatever the number of weights, samples simulated in chunks. The variational classifier on
  8 features × 400 samples now trains in about 80 s (151 steps, 85 MB); 1.1.0 did not finish three
  steps in five minutes. VQE and QAOA use the same gradients. Size limit of 22 qubits with a clear
  error.
- **QAOA.** L-BFGS with exact gradients plus a COBYLA polish (optimum found on 16/16 random
  8-variable instances, 14/16 without the polish).
- **Grover.** `to_qiskit()` exports a gate-level oracle and diffuser (X and multi-controlled Z);
  measured CNOT counts per iteration documented against the diagonal export.
- **Hardware paths.** IBM and Braket submission code split into `run_on_ibm_backend` and
  `run_on_braket_device` and tested against a fake IBM device and the Braket local simulator. The
  "ready" badges were replaced by a status table; no hardware results are claimed.
- **Fairer comparisons.** Example 13 runs 10 seeds (mean ± sd) and adds a quadratic-feature logistic
  regression, which is the most accurate model on that task. QIEA and the MPS classifier are
  documented as simplified variants of the cited algorithms.
- **Robotics.** `ask_or_act` decision rule and example 21 (when to ask for help); README states what
  the robotics part does and does not include (no ROS 2 package, no human-subject data).
- **Notebooks.** `notebooks/01_bloch_sphere_live.ipynb` and `02_robot_questioning_and_trust.ipynb`,
  executed in CI. Running them found that Plotly 6 widgets need `anywidget`, now in `[viz]`.
- **Robustness.** Input validation with clear errors (shapes, NaN, one class, sizes); missing optional
  dependencies name the pip extra to install; 9 new tests (44 in total), about 90% line coverage,
  80% enforced in CI.
- **Documentation.** `docs/API.md` generated from docstrings (every public item documented; CI checks
  it is current); status and limits section in the README.
- **Project.** Author and maintainer email yeshwanth445@gmail.com; SECURITY.md; .zenodo.json for a DOI;
  release workflow for PyPI trusted publishing; CI builds and checks the wheel and installs it in a
  clean environment; README media reduced from 6.5 MB to 2.9 MB (interactive HTML is generated by the
  examples instead of committed); static test-count badge removed.
- Known issue: Qiskit Runtime `SamplerV2` is deprecated as of qiskit-ibm-runtime 0.50.

## 1.1.0 (5 October 2026)

Three pillars in one package: quantum-like, quantum and quantum-inspired, plus a 3D Bloch-sphere
viewer. Backward compatible with 1.0.0.

- **Quantum (`qlcog.quantum`)**: batched NumPy state-vector simulator for parameterised circuits
  (checked gate by gate against Qiskit), `to_qiskit()` export; angle encoding, ZZ feature map,
  hardware-efficient ansatz (CZ or CX entanglers); exact parameter-shift gradients evaluated in one
  batch; `VariationalClassifier` (data re-uploading, multi-class), `QuantumKernel` and
  `QuantumKernelClassifier`, `QAOA` for any QUBO (schedule search: depth-1 grid, INTERP layer interpolation
  of Zhou et al. 2020, random restarts), `VQE` with `Hamiltonian` (Pauli strings or a QUBO),
  `grover`.
- **Quantum-inspired (`qlcog.inspired`)**: `QIEA`, `QPSO`, `SQA` (path-integral Monte Carlo),
  `simulated_annealing` baseline, `MPSClassifier` (matrix product state with polynomial local feature
  maps and exact gradients).
- **Problems (`qlcog.problems`)**: `Qubo` with energies, brute force and Ising conversion; builders for
  MaxCut, knapsack, multi-robot task allocation, portfolio selection and Ising models.
- **Viewer (`qlcog.viz`)**: Bloch vectors of every qubit (reduced states), `circuit_trajectory` for any
  Qiskit circuit, `belief_trajectory` for the trust model, `bloch_tomography` on any backend;
  Matplotlib spheres and GIF/MP4 animation; Plotly interactive figures and HTML animations;
  `LiveBloch` for real-time updates in Jupyter or a window; dark and light themes.
- Eight new examples (13–20) in medicine, robotics, finance, physics, scheduling, control and
  visualisation; 16 new tests (35 in total); concepts page; README with banner, animations and
  catalogue; `docs/make_assets.py` regenerates every figure from the package.
- Extras: `[viz]`; `[dev]` adds ruff. CI installs the viewer, runs the tests, lints and smoke-tests
  the examples.

## 1.0.0 (5 October 2026)

First release.

- Core: projectors, Lüders rule, answer sequences, density matrices and Lindblad dynamics; `Model`
  base class with typed parameters; multi-start fitting over continuous parameters and discrete
  structures; BIC/AIC comparison; model-recovery studies.
- Families: order effects (3D and 4D quantum-like models, Bayes, anchoring, saturated, QQ test);
  conjunction and disjunction judgements (quantum-like, classical, averaging, probability theory plus
  noise); interference in decisions (normalised and unnormalised quantum-like law, classical mixture);
  quantum-like Bayesian networks; belief dynamics (Markov, quantum and open-system walks; Markov and
  open-system belief updating); quantum decision theory (with expected utility and prospect theory);
  contextuality (CHSH, Contextuality-by-Default for cyclic systems); similarity (quantum, biased and
  symmetric geometric).
- Circuits for every family except decision, in dynamic and deferred-measurement forms; `run()` for
  Aer, IBM fake-backend noise models, Braket local simulators, IBM Quantum and Amazon Braket hardware.
- Robotics application: human-robot question domains, questioning designs, trust protocol and an
  evidence-weighted human-model ensemble with uncertainty output.
- Published aggregate data sets, twelve domain examples and 19 tests; continuous integration on
  Python 3.10-3.12.
- Licence: Apache-2.0.
