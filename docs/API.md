# API reference

Generated from the docstrings by `docs/make_api.py`; each entry shows the signature and the first
paragraph of the docstring. Full docstrings: `help(quantum_mind.<module>.<name>)`.

## `quantum_mind.core`

Core layer: linear algebra of quantum-like models, the Model base class, fitting and comparison.

- `angles_to_unit(angles)`: Unit vector from hyperspherical angles.
- `bootstrap(result, data, design=None, n_boot=200, restarts=2, rng=None)`: Parametric bootstrap of a fitted model.
- **class `BootstrapResult(fit: 'FitResult', samples: 'dict', predictions: 'dict') -> None`**: Refits of a model to data simulated from its own fit, returned by :func:`bootstrap`.
  - `ci(self, level=0.95)`: Percentile intervals of the parameters.
  - `predictive_interval(self, level=0.95)`: Percentile intervals of the predicted probabilities (or values) per condition.
  - `se(self)`: Bootstrap standard errors of the parameters.
- `compare(candidates, data, design=None, restarts=8, rng=None, criterion='bic')`: Fit several model classes to the same data and rank them.
- `compare_individuals(candidates, data_by_person, design=None, restarts=4, rng=None, criterion='bic')`: Fit every candidate to every person and compare them.
- `complement(P)`: Projector onto the orthogonal complement, :math:`I - P`.
- `density(psi)`: Density matrix of a pure state.
- `dephase(rho, strength, basis_projectors=None)`: Partial dephasing channel.
- `evolve_density(rho, superop, t)`: Evolve a density matrix under a Lindblad generator.
- `fit(model_cls, data, design=None, restarts=8, rng=None, structures=None, method='Nelder-Mead', x0=None, **options)`: Fit a model class to data by multi-start optimisation.
- `fit_individuals(model_cls, data_by_person, design=None, restarts=4, rng=None, **fit_kwargs)`: Fit a model class separately to each person's data.
- **class `FitResult(model: 'Any', loss: 'float', loglik: 'float', k: 'int', n: 'int', options: 'dict' = <factory>) -> None`**: Result of :func:`fit`.
  - `summary(self)`: Summary of the fit.
- `givens_frame(angles, d)`: Orthonormal frame built from Givens rotations.
- **class `IndividualFits(model_name: 'str', results: 'dict') -> None`**: Per-person fits of one model class, returned by :func:`fit_individuals`.
  - `parameters(self)`: Fitted parameter values across people.
- `information_gain(models, condition, design=None, weights=None)`: Expected information about the model identity from one observation in a condition.
- `is_projector(P, tol=1e-09)`: Test whether a matrix is an orthogonal projector.
- `kl(p, q)`: Kullback-Leibler divergence.
- `lindblad_superoperator(H, jumps, rates)`: Lindblad generator as a matrix acting on the row-stacked density matrix.
- `luders(psi, P)`: Apply the Lüders rule for one projective measurement outcome.
- **class `Model(**params)`**: Base class of every quantum-like and classical model.
  - `loglik(self, data, design)`: Multinomial log-likelihood of outcome counts.
  - `predict(self, design)`: Predictions for every condition of a design.
  - `sample(self, design, n, rng=None)`: Simulate outcome counts from the model.
  - `sse(self, data, design)`: Sum of squared errors between predicted and observed values.
  - `to_vector(self)`: Unconstrained vector of the fitted parameters.
- `model_posterior(models, data, design=None, prior=None)`: Posterior probabilities of the models after observing outcome counts.
- `normalize(v)`: Scale a vector to unit length.
- **class `OnlinePersonModel(model_cls, prior=None, prior_scale=1.0, n_particles=500, design=None, resample_below=0.5, move_steps=3, rng=None, prior_cov=None, **options)`**: Posterior over one person's parameters, updated one observed outcome at a time.
  - `credible_interval(self, name, level=0.9)`: Weighted quantile interval of one parameter.
  - `observe(self, data)`: Condition on a batch of outcome counts.
  - `posterior_mean(self)`: Posterior mean of the parameters on their natural scale.
  - `predict(self, design=None)`: Posterior predictive distribution for every condition.
  - `update(self, condition, outcome, count=1)`: Condition on an observed outcome.
- **class `Param(name: 'str', kind: 'str' = 'real', default: 'float' = 0.0, lo: 'float' = 0.0, hi: 'float' = 1.0) -> None`**: Declaration of one model parameter.
  - `from_free(self, x)`: Inverse of :meth:`to_free`.
  - `random_free(self, rng)`: Random unconstrained starting value for multi-start fitting.
  - `to_free(self, v)`: Map a parameter value to the unconstrained real line used by the optimiser.
- `projector(basis)`: Orthogonal projector onto the span of a set of vectors.
- `rank_conditions(models, conditions, design=None, weights=None)`: Rank candidate conditions by :func:`information_gain`.
- `recovery(generators, candidates, design, n, reps=20, rng=None, criterion='bic', restarts=8)`: Model-recovery study.
- `sequence_probabilities(psi, projectors, order)`: Probabilities of every yes/no answer sequence to a sequence of questions.
- `tvd(p, q)`: Total variation distance.
- `unitary(H, t)`: Time-evolution operator :math:`e^{-iHt}`.

## `quantum_mind.evaluation`

Evaluation and reproducibility utilities for model comparisons.

- `bootstrap_ci(values, statistic=<function mean>, confidence=0.95, n_boot=2000, rng=None)`: Percentile bootstrap confidence interval for a statistic.
- `brier_score(y_true, y_prob)`: Binary Brier score; lower is better.
- `classification_report(y_true, y_prob, bins=10)`: Return a JSON-friendly probabilistic evaluation summary.
- `compare_models(y_true, predictions, metric, n_boot=2000, n_permutations=5000, seed=0)`: Compare every pair of named probability predictions with paired tests.
- `create_manifest(experiment, dataset, models, metrics, seed, split=None, dataset_version=None, dataset_hash=None, data_source=None, model_provenance=None, parameters=None, notes=None)`: Create a JSON-serialisable reproducibility manifest.
- `expected_calibration_error(y_true, y_prob, bins=10)`: Equal-width expected calibration error; lower is better.
- `holm_bonferroni(p_values, alpha=0.05)`: Apply Holm's step-down correction and return adjusted p-values.
- `log_loss(y_true, y_prob)`: Mean binary log loss; lower is better.
- **class `ModelProvenance(model_id: 'str', category: 'str', original_reference: 'Optional[str]' = None, doi: 'Optional[str]' = None, original_algorithm: 'Optional[str]' = None, quantum_mind_extension: 'Optional[str]' = None, classical_baseline: 'Optional[str]' = None, validated_against: 'Optional[str]' = None, simulation_only: 'bool' = True, hardware_validated: 'bool' = False, human_data_validated: 'bool' = False) -> None`**: Evidence and implementation metadata for one benchmark model.
  - `to_dict(self)`: Convert provenance metadata to a dictionary.
- `order_contextuality(counts, n_boot=5000, confidence=0.95, rng=None)`: Degree of contextuality of question-order counts.
- `paired_bootstrap_difference(y_true, p_a, p_b, metric, n_boot=2000, confidence=0.95, rng=None, chunk_size=256)`: Estimate a paired bootstrap CI for metric(A) - metric(B).
- `paired_effect_size(y_true, p_a, p_b, metric)`: Return standardised paired loss difference for log loss or Brier score (None if every observation differs by the same amount).
- `paired_permutation_test(y_true, p_a, p_b, metric, n_permutations=5000, rng=None)`: Run a paired randomisation test by swapping model labels per observation.
- `sha256_file(path)`: Return the SHA-256 digest of a dataset or result file.
- `validate_provenance(record)`: Validate a provenance mapping and return a normalised dictionary.
- `write_manifest(manifest, path)`: Write a manifest as formatted JSON and return its path.

## `quantum_mind.families.order_effects`

Question-order effects (see README.md in this folder).

- **class `AnchoringOrderModel(**params)`**: Classical baseline: the second answer is anchored on the first.
  - `predict(self, design=None)`: Answer distribution ``[yy, yn, ny, nn]`` for each order.
- **class `BayesOrderModel(**params)`**: Classical baseline: one order-free joint distribution.
  - `joint(self)`: Joint distribution with A first.
  - `predict(self, design=None)`: Answer distribution for each order; the BA order swaps the ``yn`` and ``ny`` cells.
- `ORDERS` (constant)
- **class `ProjectiveQuestionModel(psi, projectors)`**: General projective model of two questions.
  - `answer_probs(self, order)`: Probabilities of all answer sequences.
  - `predict(self, design=None)`: Answer distribution for each question order.
- `qq_statistic(cells_ab, cells_ba)`: QQ statistic.
- `qq_test(counts)`: Two-sided z test of the QQ equality.
- **class `QuantumOrderModel(**params)`**: Three-dimensional real quantum-like model of two questions.
  - `as_projective(self)`: The same model as a :class:`ProjectiveQuestionModel`.
  - `predict(self, design=None)`: Answer distribution ``[yy, yn, ny, nn]`` for each order (default ``'AB'``, ``'BA'``).
  - `projectors(self)`: Projectors of the "yes" answers.
  - `vectors(self)`: Unit vectors that define the two questions.
- **class `QuantumOrderModel4D(**params)`**: Four-dimensional real model in which the questions can be compatible or incompatible.
  - `as_projective(self)`: The same model as a :class:`ProjectiveQuestionModel`.
  - `predict(self, design=None)`: Answer distribution ``[yy, yn, ny, nn]`` for each order (default ``'AB'``, ``'BA'``).
  - `projectors(self)`: Projectors of the "yes" answers.
- `RANK_STRUCTURES` (constant)
- `rates(pred)`: First- and second-position "yes" rates.
- **class `SaturatedOrderModel(**params)`**: Reference model with a free answer distribution per order.
  - `predict(self, design=None)`: Answer distribution for each order (softmax of the logits).

## `quantum_mind.families.qlbn`

Quantum-like Bayesian networks (see README.md in this folder).

- **class `BayesNet(variables, parents, cpt)`**: Discrete Bayesian network.
  - `configurations(self, names)`: Iterate over all assignments of some variables.
  - `joint(self, assignment)`: Joint probability of a full assignment.
  - `prob(self, var, value, assignment)`: Conditional probability of one variable.
- `classical_marginal(net, query, evidence=None)`: Classical posterior of one variable by enumeration.
- **class `ClassicalBNModel(**params)`**: Classical baseline for :class:`QLBNModel`: the same network without interference.
  - `predict(self, design=None)`: Distribution of the query variable in each condition.
- `for_network(net, query, conditions)`: :class:`QLBNModel` subclass with exactly the phases a network needs.
- `n_hidden_configurations(net, query, evidence=None)`: Number of hidden configurations, i.e. of interference phases.
- **class `QLBNModel(**params)`**: Fittable quantum-like Bayesian network.
  - `predict(self, design=None)`: Distribution of the query variable in each condition.
- `quantum_like_marginal(net, query, evidence=None, phases=None)`: Quantum-like posterior of one variable (amplitudes summed over hidden configurations).

## `quantum_mind.families.dynamics`

Belief dynamics: Markov, quantum and open-system models (see README.md in this folder).

- `all_paths(schedule)`: Every answer sequence of a schedule as keys ``(schedule, answers)``.
- **class `BoundedRotationQubit(discount=False, nodes=None, grid=100, **params)`**: :class:`WeakMeasurementQubit` whose rotation stops at "yes". Not a unitary evolution (see the module notes).
- **class `CommitmentAccumulator(*args, **kw)`**: Evidence accumulation in which each stated answer pushes the belief by ``kappa`` toward that answer.
- **class `CommitmentJudgement(**params)`**: Classical rival: each stated answer makes the person less responsive to the evidence that follows.
  - `p_switch(self, J)`: Probability that the final answer differs from the initial one after ``J`` judgements.
- **class `ConstantJudgement(**params)`**: Classical baseline: the final answer does not depend on how often the person was asked.
  - `p_switch(self, J)`: Probability that the final answer differs from the initial one after ``J`` judgements.
- `disturbance_test(groups, pieces=12, permutations=10000, rng=None)`: Does having been asked before change the answer? A permutation test that assumes no model of the belief.
- `final_yes(model, events, queries)`: P(yes) at the last query, marginalised over the earlier answers.
- `fit_paths(cls, counts, weights, discount=False, starts=None, maxiter=600, nodes=None, grid=100, fixed=None)`: Maximum-likelihood fit of a path model.
- **class `GainLossAccumulator(*args, **kw)`**: Evidence accumulation in which each stated answer multiplies the weight of later evidence by ``1 - lam``.
- **class `MarkovBelief(**params)`**: Classical baseline: a yes-probability updated by each event.
  - `answer_probs(self, events, queries)`: Probabilities of the answer sequences.
  - `predict(self, design=None)`: Distribution over answer sequences for each condition.
  - `step(self, p, e)`: Update the yes-probability after one event.
- **class `MarkovSwitching(discount=False, nodes=None, grid=100, **params)`**: Two-state Markov process read without disturbance: the simplest classical account of a sequence of answers.
- **class `MarkovWalk(**kw)`**: Classical baseline: Markov random walk over N belief states.
  - `joint(self, t1, t2)`: Joint distribution of judgements at two times.
  - `state_probs(self, t)`: Distribution over belief states.
- **class `OpenSystemBelief(**params)`**: Belief (for example trust) as a qubit.
  - `answer_probs(self, events, queries)`: Probabilities of the answer sequences (rotation, dephasing, collapse).
- **class `OpenSystemWalk(**kw)`**: Quantum walk with Lindblad dephasing.
  - `joint(self, t1, t2)`: Joint distribution of judgements at ``t1`` and ``t2``, with collapse at ``t1``.
  - `state_probs(self, t)`: Distribution over belief states at time ``t`` under Lindblad dynamics.
- **class `PartialZenoJudgement(**params)`**: Zeno model with partial collapse: each intermediate judgement keeps a fraction ``1 - eta`` of the coherence.
  - `p_switch(self, J)`: Probability that the final answer differs from the initial one after ``J`` judgements.
- `PATH_MODELS` (constant)
- **class `PathFit(model: 'Any', loglik: 'float', k: 'int', n: 'int') -> None`**: Result of :func:`fit_paths`.
- **class `QuantumWalk(**kw)`**: Quantum walk over N belief states (Busemeyer, Kvam and Pleskac).
  - `U(self, t)`: Unitary :math:`e^{-iHt}`.
  - `joint(self, t1, t2)`: Joint distribution of judgements at ``t1`` and ``t2``, with collapse at ``t1`` (Lüders rule).
  - `state_probs(self, t)`: Distribution over belief states at time ``t`` (Born rule).
- `question_effect(model, events, last, intermediate)`: Effect of an intermediate question on a later answer.
- **class `ResetChain(discount=False, nodes=None, grid=100, **params)`**: Two-state chain of stated answers: each answer resets the evidence, and only what is read after it counts.
- `simulate_paths(model, people, weights, rng=None)`: Simulated path counts. ``people`` is ``{schedule: number of people}``.
- **class `UndisturbedAccumulator(*args, **kw)`**: Evidence accumulation; answering reads the belief without changing it.
- **class `VariableCommitmentAccumulator(*args, **kw)`**: :class:`CommitmentAccumulator` in which ``kappa`` also differs between people (normal, standard deviation ``kappa_sd``).
  - `path_probs(self, paths, weights)`: Probability of each path.
- **class `WeakMeasurementQubit(discount=False, nodes=None, grid=100, **params)`**: Qubit rotated by the evidence and measured unsharply by each judgement.
- **class `ZenoJudgement(**params)`**: Quantum Zeno model of repeated judgements during evidence accumulation.
  - `p_switch(self, J)`: Probability that the final answer differs from the initial one after ``J`` judgements.
  - `predict(self, design=None)`: ``[P(other answer), P(initial answer)]`` at the end for each condition ``{name: J}``.

## `quantum_mind.families.dynamics.paths`

Path-level models of repeated yes/no judgements: the likelihood of a person's whole sequence of answers.

- `all_paths(schedule)`: Every answer sequence of a schedule as keys ``(schedule, answers)``.
- **class `BoundedRotationQubit(discount=False, nodes=None, grid=100, **params)`**: :class:`WeakMeasurementQubit` whose rotation stops at "yes". Not a unitary evolution (see the module notes).
- **class `CommitmentAccumulator(*args, **kw)`**: Evidence accumulation in which each stated answer pushes the belief by ``kappa`` toward that answer.
- `disturbance_test(groups, pieces=12, permutations=10000, rng=None)`: Does having been asked before change the answer? A permutation test that assumes no model of the belief.
- `fit_paths(cls, counts, weights, discount=False, starts=None, maxiter=600, nodes=None, grid=100, fixed=None)`: Maximum-likelihood fit of a path model.
- **class `GainLossAccumulator(*args, **kw)`**: Evidence accumulation in which each stated answer multiplies the weight of later evidence by ``1 - lam``.
- **class `MarkovSwitching(discount=False, nodes=None, grid=100, **params)`**: Two-state Markov process read without disturbance: the simplest classical account of a sequence of answers.
- `PATH_MODELS` (constant)
- **class `PathFit(model: 'Any', loglik: 'float', k: 'int', n: 'int') -> None`**: Result of :func:`fit_paths`.
- **class `PathModel(discount=False, nodes=None, grid=100, **params)`**: Base class. Parameters are given by name; :attr:`PARAMS` maps names to ``(kind, default, lower, upper)``.
  - `loglik(self, counts, weights)`: Log-likelihood of ``{path: count}``.
  - `path_probs(self, paths, weights)`: Probability of each path.
- **class `ResetChain(discount=False, nodes=None, grid=100, **params)`**: Two-state chain of stated answers: each answer resets the evidence, and only what is read after it counts.
- `simulate_paths(model, people, weights, rng=None)`: Simulated path counts. ``people`` is ``{schedule: number of people}``.
- **class `UndisturbedAccumulator(*args, **kw)`**: Evidence accumulation; answering reads the belief without changing it.
- **class `VariableCommitmentAccumulator(*args, **kw)`**: :class:`CommitmentAccumulator` in which ``kappa`` also differs between people (normal, standard deviation ``kappa_sd``).
  - `path_probs(self, paths, weights)`: Probability of each path.
- **class `WeakMeasurementQubit(discount=False, nodes=None, grid=100, **params)`**: Qubit rotated by the evidence and measured unsharply by each judgement.

## `quantum_mind.families.dynamics.zeno_reanalysis`

Re-analysis of repeated judgements: the original quantum Zeno model next to classical chains, with differences between people.

- **class `BayesianSwitch(discount=False, nodes=None, grid=100, **params)`**: The original classical rival: belief follows the evidence whether or not it is asked for; answers are misreported with ``eps``.
- `first_judgement_counts(counts, pieces=12)`: Each person's first judgement only, as one-question schedules: nothing can have been disturbed by an earlier judgement.
- `first_switch_counts(counts, pieces=12)`: Answers up to and including the first "yes", as shorter schedules; what follows a switch is dropped.
- `fit_published(rates, weights, classical=False, order=2.0)`: Least-squares fit of :func:`published_survival`, as in the original study.
- `fit_zeno(cls, counts, weights, discount=False, fixed=None, free=(), starts=None, nodes=None, polish=True)`: Maximum likelihood with quasi-Newton steps from several starts and a simplex polish.
- `last_answer_counts(counts)`: Counts of the last answer only, as ``(J, 'last', answer)``.
- `next_answer_probs(model, answers, weights, pieces=12)`: Probability of "yes" at each question given the person's earlier answers.
- `OFF` (constant)
- `ORIGINAL` (constant)
- **class `PooledMarkov(discount=False, nodes=None, grid=100, **params)`**: :class:`~quantum_mind.families.dynamics.paths.MarkovSwitching` with misreport and differences between people.
- **class `PooledResetChain(discount=False, nodes=None, grid=100, **params)`**: :class:`~quantum_mind.families.dynamics.paths.ResetChain` with misreport and differences between people.
- `published_survival(blocks, theta, beta, eps, weights, classical=False, order=2.0)`: The published two-term formulas for "every judgement so far said innocent" (Yearsley & Pothos, 2016, eqs. 3 and 4).
- `STARTS` (constant)
- `survival_counts(counts)`: The outcome of the original study from path counts: all judgements "no" (kept as a path) or anything else (``(J, 'other')``).
- **class `ZenoQubit(discount=False, nodes=None, grid=100, **params)`**: The original two-state quantum model, for whole sequences, with differences between people.

## `quantum_mind.families.dynamics.memory_cost`

How much classical memory does it take to imitate a quantum-like mind?

- `all_answers(L)`: All ``2**L`` answer sequences as rows of 0 and 1.
- **class `ClassicalMachine(start, T)`**: Any classical machine with ``d`` states.
  - `next_yes(self, seqs)`: Probability that the next answer is 1 after each of the given sequences.
  - `probs(self, seqs)`: Probability of each answer sequence (rows of 0 and 1).
  - `simulate(self, n, L, rng=None)`: Answers of ``n`` simulated people to ``L`` questions.
- `fit_machine(seqs, weights=None, states=2, quantum=False, starts=None, init=(), seed=0, maxiter=2000)`: The machine that makes the given sequences most likely, as far as a local search from many starts can find it.
- `imitation(target, L, states=2, starts=None, seed=0, power=0.9)`: How well can a classical machine with ``states`` states imitate ``target`` over ``L`` questions?
- **class `MachineFit(machine: 'Any', loglik: 'float', starts: 'int', spread: 'float' = nan, hits: 'int' = 1) -> None`**: Result of :func:`fit_machine`.
- `one_tick(L)`: The sequence ``0...01`` as a one-row array.
- **class `QubitMachine(rho, K)`**: Any two-level quantum system asked the same yes/no question repeatedly.
- `zeno_instrument(angle, eps, coherence=1.0)`: The quantum Zeno model of judgement as a machine: rotate by ``angle``, then an unsharp judgement with error ``eps``.

## `quantum_mind.families.perception`

Bistable perception: quantum Zeno model versus Markov switching and gamma renewal (see README.md).

- `dwell_counts(dwell_times, edges)`: Histogram of dwell times, with a final bin for times beyond the last edge.
- `dwell_time_design(dts, max_time=20.0, n_bins=20)`: Design with equal-width dwell-time bins for several observation intervals.
- **class `GammaRenewalModel(**params)`**: Classical baseline: gamma-distributed dwell times (the usual empirical description).
  - `mean_dwell(self, dt=None)`: Mean dwell time :math:`k\theta` (independent of the observation interval).
  - `predict(self, design=None)`: Dwell-time bin probabilities (gamma distribution) for each condition.
- **class `MarkovSwitchingModel(**params)`**: Classical baseline: switches at a constant rate (exponential dwell times, no Zeno effect).
  - `mean_dwell(self, dt=None)`: Mean dwell time ``1 / rate`` (independent of the observation interval).
  - `predict(self, design=None)`: Dwell-time bin probabilities (exponential distribution) for each condition.
- `mean_dwell_time(model, dt)`: Mean dwell time predicted by a bistable-perception model.
- **class `QuantumZenoBistableModel(**params)`**: Quantum Zeno model of bistable perception.
  - `mean_dwell(self, dt)`: Mean dwell time :math:`\Delta t / \sin^2(g \Delta t)`.
  - `predict(self, design=None)`: Dwell-time bin probabilities for each condition (geometric in units of ``dt``).
  - `switch_probability(self, dt)`: Probability of a switch at one observation.

## `quantum_mind.applications.robotics`

Human-robot interaction: order-aware human models for robots that ask questions and track trust.

- **class `AnchoringOrderModel(**params)`**: Classical baseline: the second answer is anchored on the first.
  - `predict(self, design=None)`: Answer distribution ``[yy, yn, ny, nn]`` for each order.
- `ask_or_act(p_success, uncertainty=None, ask_cost=1.0, error_cost=5.0, max_disagreement_bits=0.05)`: Decision rule for a robot that may ask a person before acting.
- **class `BayesOrderModel(**params)`**: Classical baseline: one order-free joint distribution.
  - `joint(self)`: Joint distribution with A first.
  - `predict(self, design=None)`: Answer distribution for each order; the BA order swaps the ``yn`` and ``ny`` cells.
- `compare(candidates, data, design=None, restarts=8, rng=None, criterion='bic')`: Fit several model classes to the same data and rank them.
- `domain_models(domain)`: Simulated populations for one domain.
- `estimate_unprimed_rates(design, generator, n, rng=None, model=None, probe=0.1)`: Estimate the unprimed "yes" rates from people who answer both questions.
- `fit(model_cls, data, design=None, restarts=8, rng=None, structures=None, method='Nelder-Mead', x0=None, **options)`: Fit a model class to data by multi-start optimisation.
- `HAZARD_COSTS` (constant)
- `HRI_DOMAINS` (constant)
- **class `HumanModelEnsemble(candidates=None, design=None)`**: Competing human models weighted by evidence.
  - `predict(self, condition)`: Mixture prediction and its uncertainty.
  - `summary(self)`: Ensemble weights.
  - `update(self, data, restarts=8, rng=None)`: Fit every candidate model and compute BIC weights.
- **class `HumanModelService(candidates=None, refit_every=20, min_answers=20, restarts=4, seed=0)`**: Middleware-independent human-model service a robot can run next to its planner.
  - `add_answer(self, msg)`: Record one person's answers.
  - `query(self, msg=None)`: Predict answers and decide whether to ask.
- **class `MarkovBelief(**params)`**: Classical baseline: a yes-probability updated by each event.
  - `answer_probs(self, events, queries)`: Probabilities of the answer sequences.
  - `predict(self, design=None)`: Distribution over answer sequences for each condition.
  - `step(self, p, e)`: Update the yes-probability after one event.
- **class `OpenSystemBelief(**params)`**: Belief (for example trust) as a qubit.
  - `answer_probs(self, events, queries)`: Probabilities of the answer sequences (rotation, dephasing, collapse).
- **class `QuantumOrderModel(**params)`**: Three-dimensional real quantum-like model of two questions.
  - `as_projective(self)`: The same model as a :class:`ProjectiveQuestionModel`.
  - `predict(self, design=None)`: Answer distribution ``[yy, yn, ny, nn]`` for each order (default ``'AB'``, ``'BA'``).
  - `projectors(self)`: Projectors of the "yes" answers.
  - `vectors(self)`: Unit vectors that define the two questions.
- **class `QuantumOrderModel4D(**params)`**: Four-dimensional real model in which the questions can be compatible or incompatible.
  - `as_projective(self)`: The same model as a :class:`ProjectiveQuestionModel`.
  - `predict(self, design=None)`: Answer distribution ``[yy, yn, ny, nn]`` for each order (default ``'AB'``, ``'BA'``).
  - `projectors(self)`: Projectors of the "yes" answers.
- `RANK_STRUCTURES` (constant)
- `risk_aware_ask_or_act(p_success, hazard='medium', ask_cost=1.0, p_lower=None, uncertainty=None, max_disagreement_bits=0.05, max_risk=None)`: Ask-or-act rule that scales with the hazard of the action and uses a lower confidence bound.
- `TRUST_EVENTS` (constant)
- `TRUST_MODELS` (constant)
- `TRUST_PROTOCOL` (constant)

## `quantum_mind.applications.intent`

Intent resolution from ambiguous commands and context cues (robots, assistants, interfaces).

- **class `BayesIntentResolver(intents, prior=None)`**: Classical baseline: posterior proportional to the prior times the cue likelihoods.
  - `add_cue(self, name, likelihood, theta=0.0)`: Register a cue.
  - `order_effect(self, a, b)`: Size of the order effect between two cues.
  - `posterior(self, cues)`: Intent probabilities after a sequence of cues.
- **class `QuantumIntentResolver(intents, prior=None)`**: Quantum-like intent resolver; it reduces to :class:`BayesIntentResolver` when every angle is 0.
  - `add_cue(self, name, likelihood, theta=0.0)`: Register a cue as a Kraus operator.
  - `posterior(self, cues)`: Intent probabilities :math:`|\psi|^2` after applying the cues in order.
  - `resolve(self, cues)`: Most likely intent after the cues.

## `quantum_mind.applications.calibration`

Calibration of confidence signals: measure it, correct it, and bound it.

- **class `AdaptiveConformalSets(alpha=0.1, gamma=0.01, calibration_scores=None)`**: Prediction sets for a person's next answer that keep their coverage while the person changes.
  - `bound(self)`: float: the guaranteed bound on ``|miscoverage - alpha|`` after the answers so far.
  - `predict_set(self, prob)`: Answers in the prediction set.
  - `should_ask(self, prob)`: bool: True unless exactly one answer is in the set (an empty set means that no answer is credible).
  - `update(self, prob, answer)`: Record the observed answer and correct the working level.
- `brier_score(prob, outcome)`: Brier score (mean squared error of probabilities).
- **class `CalibrationMonitor(bins=10, alpha=0.05, min_count=10)`**: Online calibration check of one module, with a guaranteed lower bound on its success rate.
  - `ece(self)`: Expected calibration error of the outcomes recorded so far (bin centres as confidences).
  - `estimate(self, conf)`: Recalibrated success estimate and lower bound for a reported confidence.
  - `update(self, conf, success)`: Record one outcome.
- `clopper_pearson(successes, trials, alpha=0.05)`: Exact (Clopper-Pearson) confidence interval for a success probability.
- `expected_calibration_error(conf, outcome, bins=10)`: Expected calibration error (ECE).
- **class `IsotonicCalibration(x_: 'np.ndarray | None' = None, y_: 'np.ndarray | None' = None) -> None`**: Monotone, non-parametric recalibration by the pool-adjacent-violators algorithm.
  - `fit(self, conf, outcome)`: Fit the monotone map from confidence to success rate.
  - `transform(self, conf)`: Recalibrated confidences.
- `max_calibration_error(conf, outcome, bins=10)`: Largest calibration gap over the non-empty bins.
- **class `PlattScaling(a: 'float' = 1.0, b: 'float' = 0.0) -> None`**: Logistic recalibration of a binary confidence: :math:`\sigma(a\,\mathrm{logit}(c) + b)`.
  - `fit(self, conf, outcome)`: Fit the slope and intercept.
  - `transform(self, conf)`: Recalibrated confidences.
- `reliability_curve(conf, outcome, bins=10)`: Data of a reliability diagram.
- **class `SplitConformalClassifier(alpha: 'float' = 0.1, qhat: 'float | None' = None) -> None`**: Split conformal prediction sets for any probabilistic classifier.
  - `fit(self, prob, labels)`: Compute the conformal threshold from calibration data.
  - `predict_sets(self, prob)`: Prediction sets.
- **class `TemperatureScaling(T: 'float' = 1.0) -> None`**: Multi-class recalibration by one temperature: :math:`\mathrm{softmax}(\log p / T)`.
  - `fit(self, prob, labels)`: Fit the temperature by minimising the negative log-likelihood.
  - `transform(self, prob)`: Recalibrated class probabilities.

## `quantum_mind.applications.orchestration`

Orchestration: choose which module a robot relies on, from calibrated confidence and cost.

- **class `ConfidenceGate(modules, lam=0.05, calibrators=None, budget=None, window=50)`**: Cost-penalised confidence gate.
  - `calibrated(self, conf)`: Apply the per-module recalibration.
  - `scores(self, conf)`: Gate scores :math:`\hat c_k - \lambda\,\text{cost}_k`.
  - `select(self, conf)`: Choose a module for one situation and record the choice.
  - `select_batch(self, conf)`: Choose modules for many situations at once (no budget, no history).
- `meta_fit_offsets(logs, residual_var=0.25)`: Meta-learn the prior of :class:`MetaCalibratedGate` from earlier tasks (empirical Bayes).
- **class `MetaCalibratedGate(modules, prior_mean=None, prior_n=1.0, lam=0.05, explore=0.05, seed=0)`**: Gate that learns each module's confidence offset online, from a meta-learned prior.
  - `select(self, conf)`: Choose a module (with a small exploration probability).
  - `update(self, k, conf_k, success)`: Learn from the outcome of a call.
- **class `Module(name: 'str', cost: 'float' = 1.0) -> None`**: One module the gate can call.
- **class `RoutingTask(offsets: 'np.ndarray', mix: 'np.ndarray', noise: 'float' = 0.08, p_good: 'float' = 0.85, p_bad: 'float' = 0.35, names: 'tuple' = ('Vision', 'RL', 'Imitation', 'Fault-recovery')) -> None`**: A synthetic orchestration task with four modules and four situation types.
  - `modules(self)`: The four modules with their default costs.
  - `step(self, rng)`: One situation.
- `simulate_routing(gate, task, steps, rng, learn=True)`: Run a gate on a synthetic task.

## `quantum_mind.applications.questioning`

Adaptive questioning: which question a robot should ask next, and when to stop asking.

- **class `IndependentAnswerModel(hypotheses, questions, table)`**: Order-free answers: a fixed yes-probability per hypothesis and question.
  - `likelihood(self, h, history)`: Probability of the answer history under one hypothesis (answers independent).
  - `p_yes(self, h, history, q)`: Probability of "yes" to a question (independent of the history).
- **class `ProjectiveAnswerModel(states, projectors)`**: Order-dependent answers: Lüders rule on a belief state per hypothesis.
  - `likelihood(self, h, history)`: Probability of the whole answer history under one hypothesis.
  - `order_free(self)`: The order-blind approximation of this model.
  - `p_yes(self, h, history, q)`: Probability of "yes" to the next question, given the history.
- **class `QuestionPlanner(answer_model, prior=None, ask_cost=1.0, error_cost=5.0, repeat=False)`**: Value-of-information question planner.
  - `decide(self, history)`: Ask or act.
  - `information_gain(self, q, history)`: Expected entropy reduction (bits) of the belief from asking a question.
  - `posterior(self, history)`: Belief over hypotheses after an answer history.
  - `run(self, respond, max_questions=10)`: Interactive loop: ask until acting is better.
  - `simulate(self, truth_model, true_h, rng, max_questions=10)`: Run the planner against a simulated person.
  - `value_of_information(self, q, history)`: Expected reduction of the error cost from asking one more question.

## `quantum_mind.applications.reactive_asking`

Value of a question when asking also changes the person.

- **class `AskValue(information: 'float', change: 'float', cost: 'float') -> None`**: Expected reduction in cost from asking, split into its parts (``total = information + change - cost``).
- `estimate_shift(asked, not_asked, hit=0.9, false_yes=0.1, prior=0.5)`: Estimate how asking changes people from a randomised ask / no-ask trial.
- **class `ReactiveQuestion(costs, hit=0.9, false_yes=0.1, up=0.0, down=0.0, ask_cost=0.0)`**: A yes/no question that may change the state it asks about.
  - `act(self, p_yes)`: Best action and its expected cost for a belief.
  - `after(self, p_yes, answer, up=None, down=None)`: ``(probability of the answer, belief that the state is now "yes")``.
  - `realised_cost(self, p_yes, ask, planner=None)`: True expected cost at a belief if the robot asks or not, acting on the beliefs of ``planner``.
  - `should_ask(self, p_yes)`: Whether asking lowers the expected cost.
  - `value(self, p_yes)`: :class:`AskValue` at a belief.

## `quantum_mind.applications.ask_planning`

When to ask and when to act, planned with a model of the person that may be wrong.

- `ASK` (constant)
- `COMMIT_NO` (constant)
- `COMMIT_YES` (constant)
- **class `Costs(false_yes: 'np.ndarray', false_no: 'np.ndarray', ask: 'np.ndarray', delay: 'np.ndarray') -> None`**: Costs of several situations at once; every field is an array of the same length.
- **class `DephasedQubit(discount=False, nodes=None, grid=100, **params)`**: :class:`~quantum_mind.families.dynamics.paths.WeakMeasurementQubit` that loses its coherence after each answer (ablation).
- `disagreement(tree, policy, other, joint)`: Probability that two policies choose a different action at some point.
- `expected_cost(tree, policy, joint, costs)`: Expected cost of a policy when ``joint`` describes the person.
- **class `HistoryTree(times, horizon=12, forced=False)`**: All histories of a robot that may ask at given times.
  - `joint(self, model, weights)`: ``[array (histories, 2)]`` by level: probability of the history's answers and of each last answer.
  - `walk(self, policy)`: Yield ``(level, reached, code)`` for a policy (boolean and integer arrays, histories by situations).
- `largest_tv(tree, joint, other)`: Largest :func:`policy_tv` over all policies: how different two people can be made to look by asking.
- `plan(tree, joint, costs)`: Best policy under a model, by dynamic programming.
- `policy_tv(tree, policy, joint, other)`: Total variation distance between two people under the same policy, over what the robot sees and the last answer.
- `regret_bound(tree, policy, best, joint, model, costs)`: Upper bound on the regret of ``policy`` against ``best`` (see the module notes).
- `rule_policy(tree, asks=(), kind='last', default=0)`: Policy of a simple rule that uses no model.
- `WAIT` (constant)

## `quantum_mind.applications.personalisation`

Personalised human models: start from the population, adapt to each person.

- `fit_map(model_cls, data, prior, design=None, restarts=4, rng=None, **options)`: Maximum a posteriori fit of one person's data under a population prior.
- **class `PersonalisedHumanModel(model_cls, prior, design=None, outcomes=4, method='map', n_particles=300)`**: Per-person human models with partial pooling.
  - `add(self, person, condition, answers)`: Record one answer pair and refit that person.
  - `credible_interval(self, person, name, level=0.9)`: Posterior interval of one of a person's parameters (``method='online'`` only).
  - `model(self, person)`: The person's model (the population mean model for a new person).
  - `predict(self, person, design=None)`: Predicted answer distribution for one person.
- `population_prior(model_cls, data_by_person, design=None, restarts=4, rng=None)`: Convenience: fit every person by maximum likelihood and build the empirical-Bayes prior.
- **class `PopulationPrior(model_cls, mean, cov)`**: Gaussian prior on a model's free (unconstrained) parameters.
  - `neg_log_prior(self, x)`: Negative log prior density, up to a constant.
  - `online(self, n_particles=500, design=None, rng=None, **options)`: A per-person posterior that starts from this prior.

## `quantum_mind.applications.hierarchical`

Full hierarchical Bayesian inference for per-person quantum-like (and classical) models.

- `effective_sample_size(chains)`: Effective sample size of draws shaped (chains, draws), from Geyer's initial positive sequence.
- `fit_hierarchical(model_cls, data_by_person, design=None, *, draws=1000, warmup=1000, chains=4, seed=0, prior_scale=2.0, kappa0=0.1, init='pooled', **options)`: Sample the joint posterior of person parameters and the population distribution.
- **class `HierarchicalPosterior(model_cls: 'Any', people: 'list', x: 'np.ndarray', mu: 'np.ndarray', sigma: 'np.ndarray', acceptance: 'np.ndarray', design: 'object' = None, options: 'dict' = <factory>) -> None`**: Posterior draws of a hierarchical fit.
  - `credible_interval(self, person, name, level=0.9)`: Equal-tailed credible interval of a parameter on its natural (constrained) scale.
  - `diagnostics(self)`: Convergence summary.
  - `model(self, person)`: Model at the posterior mean of the person's free parameters.
  - `person_draws(self, person)`: All kept draws of one person's free parameters, shape (chains * draws, k).
  - `person_mean(self, person)`: Posterior mean of one person's free parameters.
  - `predict(self, person, design=None)`: Posterior predictive outcome probabilities for one person (averaged over draws).
- `posterior_predictive_check(post, data_by_person, n_rep=200, seed=0)`: Posterior predictive check with the chi-square discrepancy (Gelman, Meng & Stern, 1996).
- `split_rhat(chains)`: Split-:math:`\hat R` (Gelman et al., 2013) of draws shaped (chains, draws).

## `quantum_mind.study`

Pilot-study tooling: from a CSV of answers to a Markdown report in one command.

- `analyse(data, restarts=6, seed=0)`: Fit the models, run the tests and correct for multiplicity.
- `COLUMNS` (constant)
- `load_pilot_csv(path)`: Read and validate a pilot-study CSV.
- **class `PilotData(trust: 'list' = <factory>, order: 'list' = <factory>, simulated: 'bool' = False) -> None`**: Validated pilot-study answers.
  - `domains(self)`: Domains with order-block answers.
  - `order_counts(self, domain)`: ``{'AB': [yy, yn, ny, nn], 'BA': [...]}`` for one domain (answers in the order asked).
  - `trust_counts(self)`: Counts in the design format of the trust models: ``{'end_only': [yes, no], 'also_midway': [yy, yn, ny, nn]}``.
- **class `PilotDataError(problems)`**: Raised when a pilot-study CSV does not follow the schema; ``problems`` lists every issue.
- `report_markdown(res, source='answers')`: Markdown report of :func:`analyse` results.
- `simulate_pilot(n_participants=48, seed=0, trust_model=None, domains=None)`: Simulated answers in the pilot-study schema (every row is marked ``simulated=true``).
- `write_pilot_csv(rows, path)`: Write rows (dicts with the :data:`COLUMNS` keys) as a pilot-study CSV.

## `quantum_mind.study.discrimination`

Study designs that tell judgement models apart: when to ask, and how many people to give each schedule.

- `candidate_schedules(pieces=12, max_questions=3, regular=(4, 6, 12))`: Schedules that end after all the evidence: every one with up to ``max_questions``, and equally spaced ones (each ``J`` in ``regular`` that divides ``pieces``).
- **class `DesignResult(allocation: 'dict', value: 'float', bound: 'float', per_comparison: 'list' = <factory>, iterations: 'int' = 0) -> None`**: Result of :func:`optimal_design`: ``value`` is reached by ``allocation``, ``bound`` is an upper bound on any design.
- `discrimination(true, rival, weights, allocation, answers='all', starts=None, maxiter=400)`: Evidence per person against the best-fitting member of a rival family.
- `kl_by_schedule(true, rival, schedules, weights, answers='all')`: Kullback-Leibler divergence of two fully specified models for each schedule.
- `optimal_design(comparisons, weights, schedules=None, answers='all', tol=0.05, max_iter=25, maxiter=250)`: Allocation of people to schedules that maximises the smallest :func:`discrimination` over the comparisons.
- `people_needed(true, rival, weights, allocation, probability=0.9, answers='all')`: People needed for the true model to have the higher likelihood with the given probability.
- `round_allocation(allocation, people, smallest=0.02)`: Whole numbers of people per schedule (largest remainder), dropping shares below ``smallest``.
- `schedule_probs(model, schedules, weights, answers='all')`: ``{schedule: array of outcome probabilities}``; ``answers='last'`` keeps only the last answer.

## `quantum_mind.study.console`

Wizard-of-Oz operator console for the pilot study (local only).

- `assign(index, domains=None)`: Balanced assignment for the participant with zero-based ``index``: trust condition, domain and order.
- `make_server(log_dir, host='127.0.0.1', port=8766)`: Create (but do not start) the console's HTTP server; see :func:`serve`.
- `serve(log_dir='pilot_runs', host='127.0.0.1', port=8766)`: Run the console until interrupted. Events go to ``log_dir/events.jsonl``, answers to ``log_dir/answers.csv``.
- **class `WizardSession(participant_id, condition, domain, order, log_path=None, clock=<built-in function time>)`**: One participant's session.
  - `abort(self, reason)`: Stop the session; it is not exported.
  - `current(self)`: The current step (a dict with ``kind`` and ``prompt``), or None when finished.
  - `export(self, csv_path)`: Append this session's rows to a pilot-study CSV (header written for a new file).
  - `note(self, text)`: Log a free-text operator note (for example a deviation from the protocol).
  - `record(self, answer=None, position=None)`: Complete the current step. Hand-overs take no answer; questions take 1 (yes) or 0 (no).
  - `state(self)`: Serializable summary for the console.
  - `to_rows(self)`: The two pilot-study CSV rows (trust and order block) of a finished session.

## `quantum_mind.applications.handover`

Trust-aware hand-over: a robot policy built on the trust qubit.

- `simulate_handover_session(policy, person, events_rng, n_steps=20)`: Run a policy against a simulated person whose trust follows a model.
- **class `TrustAwareHandover(model, fail_cost=10.0, slow_cost=1.0, ask_cost=0.5, wait_cost=0.3, slow_factor=0.5)`**: Hand-over policy on a trust belief.
  - `answer(self, yes)`: Update the belief after the person answers the trust question.
  - `decide(self)`: Expected cost of each action and the best one.
  - `observe(self, event)`: Update the belief after a hand-over outcome.
  - `wait(self)`: Let one step pass without a hand-over (dephasing only, open-system model).

## `quantum_mind.applications.fusion`

Multimodal fusion for robots: from detector scores, speech and gaze to one belief over intents.

- `asr_likelihood(nbest, keywords, hypotheses, floor=0.02)`: Likelihood over hypotheses from a speech recogniser's n-best list.
- `bayes_fusion(likelihoods, prior=None)`: Posterior of independent cues: prior times the product of the likelihoods.
- `compare_fusion(intents, cue_likelihoods, train, test, prior=None)`: Compare Bayesian, Dempster-Shafer and fitted quantum-like fusion on held-out trials.
- `dempster_shafer_fusion(likelihoods, reliabilities=None)`: Dempster's rule for singleton masses with discounting.
- `detector_likelihood(scores, hypotheses, temperature=1.0, floor=0.001)`: Likelihood over hypotheses from an object detector's scores.
- `direction_likelihood(direction, targets, hypotheses, kappa=5.0, floor=0.001)`: Likelihood over hypotheses from a gaze or pointing direction (von Mises-Fisher).
- `fit_incompatibility(resolver_cls, intents, cue_likelihoods, trials, prior=None, bounds=(0.0, 1.5707963267948966))`: Fit the incompatibility angle of each cue of a quantum-like resolver from logged choices.

## `quantum_mind.applications.ccqdf`

Contextual Counterfactual Quantum Decision Field (CCQDF).

- **class `CCQDFModel(actions: 'Sequence[str] | None' = None, decay: 'float' = 0.75, temperature: 'float' = 0.18, interference: 'float' = 0.35, risk_weight: 'float' = 1.0, inertia: 'float' = 0.12, seed: 'int' = 7)`**: Contextual Counterfactual Quantum Decision Field.
  - `decide(self, context: 'Mapping[str, Sequence[float]] | Sequence[Sequence[float]]', utilities: 'Sequence[float] | None' = None, risk_limits: 'Sequence[float] | None' = None) -> 'DecisionResult'`: Make one context-sensitive, counterfactual robot decision.
  - `reset(self) -> 'None'`: Reset the temporal cognitive field.
- **class `DecisionResult(action: 'str', probabilities: 'dict[str, float]', scores: 'dict[str, float]', risk: 'dict[str, float]', uncertainty: 'float', counterfactual_gain: 'dict[str, float]', safety_margin: 'dict[str, float]', reason: 'str') -> None`**: Result of one CCQDF decision.
- **class `HandoverProfile(actions: 'tuple[str, ...]' = ('handover', 'slow_handover', 'ask', 'wait'), utility: 'tuple[float, ...]' = (1.0, 0.82, 0.42, 0.1), risk_limit: 'tuple[float, ...]' = (0.3, 0.42, 0.8, 0.95)) -> None`**: Engineering-prior profile for the first robot use case.

## `quantum_mind.applications.perception_dexterity`

Quantum Perception–Dexterity Model (QPDM) research prototype.

- **class `Prediction(label: 'str', probabilities: 'dict[str, float]') -> None`**: Prediction(label: 'str', probabilities: 'dict[str, float]')
- **class `QuantumPerceptionDexterityModel(labels: 'Sequence[str]', *, mode: 'str', backend: 'str' = 'classical', n_qubits: 'int' = 4, input_scales: 'Mapping[str, float] | None' = None, learning_rate: 'float' = 0.05, epochs: 'int' = 250, seed: 'int' = 7) -> 'None'`**: Trainable sensor-sequence classifier with classical or Qiskit features.
  - `fit(self, examples: 'Sequence[SensorFrame | SensorSequence]', targets: 'Sequence[str]') -> "'QuantumPerceptionDexterityModel'"`: Fit the common supervised readout from application-labeled examples.
  - `predict(self, value: 'SensorFrame | SensorSequence') -> 'Prediction'`:
  - `predict_proba(self, value: 'SensorFrame | SensorSequence') -> 'dict[str, float]'`: Return a normalized probability for each configured application label.

## `quantum_mind.belief`

Belief filters that keep a robot's belief about a person as a density matrix.

- **class `BeliefTrace(probs: 'np.ndarray', coherence: 'np.ndarray', rho: 'np.ndarray') -> None`**: Per-frame outputs of a COBRA forward pass.
- **class `COBRA(n_hyp=3, n_features=3, *, beta=2.0, steps=200, batch=160, lr=0.1, l2=0.0001, restarts=8, seed=0, grad='exact', finalists=3, select='all')`**: Context-rotated density-matrix belief filter (see the module docstring for the equations).
  - `coherence(self, x)`: l1 coherence of the final belief (0 for a classical belief), shape (N,).
  - `fit(self, x, y)`: Train on sequences ``x`` of shape (N, T, n_features) and integer labels ``y`` of shape (N,).
  - `predict_proba(self, x)`: Hypothesis probabilities after the last frame, shape (N, d).
  - `start(self)`: Begin an :class:`OnlineBelief` for streaming use.
  - `trace(self, x)`: Probabilities, coherence and density matrix after every frame (a :class:`BeliefTrace`).
- **class `GaussianBayesFilter(n_hyp=3)`**: Commutative naive-Bayes filter with independent Gaussian features per hypothesis.
  - `fit(self, x, y)`:
  - `predict_proba(self, x)`:
- `min_cost_action(probs, cost)`: Action with minimum expected cost under a belief.
- **class `OnlineBelief(model, rho, prev)`**: A COBRA belief updated one frame at a time, as a robot would run it.
  - `update(self, frame)`: Fold one sensor frame into the belief and return the new probabilities.

## `quantum_mind.cognition`

Quantum cognition as a trainable model: a density-matrix belief with context-dependent measurements, and its classical competitors.

- **class `BayesCore(*a, **kw)`**: The same evidence map without rotations or dephasing: a Bayes filter with a learned likelihood.
- `belief_from_parse(reference, cells, colors)`: Belief over the 16 cells implied by a parsed reference (uniform over the matching objects), or ``None`` for ``'none'``/invalid.
- **class `BridgeResult(belief: 'np.ndarray', lm_belief: 'np.ndarray | None', llm_belief: 'np.ndarray | None', sentence: 'str | None', ask: 'bool', reason: 'str') -> None`**: What the bridge decided.
- **class `ContextWeightedCore(n_hyp=3, n_features=3, n_context=2, *, steps=500, lr=0.03, batch=256, restarts=3, seed=0, val_fraction=0.15)`**: Classical context effect: each context scales how much its evidence counts, ``log p = a + sum_t lambda(c_t) (W x_t + b)``.
  - `init(self, key)`:
  - `probs(self, params, X, C, mask)`:
- **class `DialogueBelief(lm, fusion='quantum core', **kw)`**: Fuse the turns of a dialogue into a belief over the objects on the table.
  - `accuracy(self, dialogues)`:
  - `features(self, dialogues)`: Evidence ``X`` (log belief of each object slot, per turn) and context ``Cx`` (instruction or follow-up) for the dialogues.
  - `fit(self, dialogues)`:
  - `labels(dialogues)`:
  - `log_loss(self, dialogues)`:
  - `predict_proba(self, dialogues)`: Probabilities over the object slots (left to right), padded slots get probability near 0.
- **class `GRUCore(*a, hidden=6, **kw)`**: A small GRU over the concatenated evidence and context, the generic recurrent baseline.
  - `init(self, key)`:
  - `probs(self, params, X, C, mask)`:
- `hermitian(A)`: Hermitian matrix from a real square matrix: symmetric part plus ``i`` times the antisymmetric part.
- `language_plan(lm, act)`: A closed-loop plan for :func:`quantum_mind.embodied.run_episode`: ground the sentence, drive to the most likely cell.
- `llm_parse(text, generate)`: The LLM's reading of the final referent: ``'red'``, ``'green'``, ``'blue'``, ``'leftmost'``, ``'rightmost'`` or ``'none'``.
- **class `LLMBridge(lm, generate=None, disagreement=0.5)`**: Ground free-form language with the small model, checked by a local LLM.
  - `ground(self, text, image, cells, colors)`: Ground ``text`` for a scene given its image strip and the object cells and colours (left to right).
- `make_dialogues(n, seed, e_after_clear=0.25, e_after_unclear=0.05)`: Two-turn dialogues about one scene: an instruction, then a follow-up that sometimes misspeaks.
- **class `MarkovContextCore(n_hyp=3, n_features=3, n_context=2, *, steps=500, lr=0.03, batch=256, restarts=3, seed=0, val_fraction=0.15)`**: Classical analogue of a rotation: a context-dependent stochastic transition between hypotheses, then the evidence.
  - `init(self, key)`:
  - `probs(self, params, X, C, mask)`:
- `measurement(w, U)`: The generalised measurement operator ``U diag(w) U^dagger``.
- `normalise(text, generate)`: Rewrite ``text`` into the robot vocabulary with the LLM; ``None`` if the reply uses any other word.
- **class `QuantumCognitionCore(n_hyp=3, n_features=3, n_context=2, *, coherent=True, dephasing=True, rotation_penalty=0.01, **kw)`**: The quantum-cognition core (see the module docstring).
  - `coherence(self, X, C, mask=None)`: l1 norm of the off-diagonal part of the final state: how much interference the model uses (0 for a Bayes filter).
  - `init(self, key)`:
  - `penalty(self, params)`:
  - `probs(self, params, X, C, mask)`:
  - `state(self, params, X, C, mask)`: Final density matrix of one sequence (``X`` of shape ``(T, F)``).
- **class `RobotLanguageModel(d=32, n_layers=2, n_heads=2, encoder='transformer', lm_weight=1.0, steps=1500, lr=0.003, batch=128, seed=0, d_img=16)`**: A tiny language model with a grounding head.
  - `complete(self, prefix='', max_words=12)`: Greedy completion of an instruction from a prefix (for example ``'please go to the'``).
  - `fit(self, utterances)`: Train on a list of :class:`~quantum_mind.cognition.corpus.Utterance` by minibatch Adam with cosine decay.
  - `ground(self, utterances)`: Belief over the 16 cells for each utterance (a list, or one utterance), shape ``(N, 16)``.
  - `ground_text(self, text, image)`: Belief over cells for a sentence (a string of vocabulary words) and an image strip ``(16, 3)``.
  - `perplexity(self, utterances)`: Per-word perplexity of the sentences under the language model (``<eos>`` included).
- `update_state(rho, w, U)`: Unnormalised post-measurement state ``M rho M^dagger`` (its trace is the probability of the outcome).

## `quantum_mind.chat`

Chat with a local LLM: type a question, press Enter, read the streamed answer; in a terminal or in a browser tab on this machine.

- `agreement(a, b)`: Word-overlap agreement (F1 of the content words, stop words dropped) between two answers, in [0, 1].
- **class `ChatError`**: A problem the user can fix (no server, no model, no package), with the fix in the message.
- **class `ChatSession(backend, system="You are a helpful, honest assistant running on the user's own computer. Answer clearly and briefly. If you are not sure, or the question needs information you do not have, say so instead of guessing.", max_turns=20, check=None, max_tokens=None)`**: A conversation with a backend.
  - `answer(self, question)`: The whole answer to ``question`` as a string.
  - `ask(self, question)`: Stream the answer to ``question`` piece by piece. The turn is added to the history when the stream ends or is closed.
  - `generate(self, prompt, **options)`: One-off answer with no history, so a session can be used as the ``generate`` function of the library's LLM bridges.
  - `messages(self, question=None)`:
  - `reset(self)`: Forget the conversation.
- **class `ConsistencyCheck(n: 'int' = 3, temperature: 'float' = 0.8, threshold: 'float' = 0.5) -> None`**: Ask again ``n - 1`` times at a higher temperature and compare the answers with the first one.
  - `score(self, backend, messages, first, max_tokens=None)`: Mean agreement of ``first`` with ``n - 1`` fresh samples (``None`` when ``n < 2``).
- `list_ollama_models(host='http://localhost:11434', timeout=5.0, allow_remote=False)`: Names of the models an Ollama server has pulled.
- **class `LlamaCppBackend(model_path, n_ctx=4096, **kw)`**: A local GGUF model file run in-process by llama.cpp (``pip install llama-cpp-python``).
  - `stream(self, messages, temperature=None, max_tokens=None, **_)`: Yield the answer in pieces; every backend defines it.
- `main(argv=None, stdin=None, stdout=None)`:
- `make_server(session, port=8765)`: A threading HTTP server bound to 127.0.0.1 for ``session`` (port 0 picks a free port).
- **class `OllamaBackend(model='llama3.2', host='http://localhost:11434', timeout=300.0, allow_remote=False)`**: A model served by Ollama on this machine (``/api/chat`` with streaming).
  - `stream(self, messages, temperature=None, max_tokens=None, **_)`: Yield the answer in pieces; every backend defines it.
- **class `ScriptedBackend(replies=('(demo backend) I am a stand-in, not a language model. Install Ollama and a model to get real answers.',))`**: Canned replies, for tests and for trying the program with no model: ``ScriptedBackend(['first reply', 'second reply'])``.
  - `stream(self, messages, temperature=None, max_tokens=None, **_)`: Yield the answer in pieces; every backend defines it.
- `serve(session, port=8765)`: Serve the chat page until Ctrl-C.

## `quantum_mind.embodied`

Embodied AI: a tiny vision-language-action (VLA) prototype for one motor, as a framework of replaceable slots.

- `ALLOWED` (constant)
- `assign_targets(motor_positions, target_positions, solver='exact', balance=0.5, **kw)`: Assign each target to a motor. Returns ``(mapping, total_travel, problem)``; ``mapping[target] = motor``.
- **class `BackgroundBrain(brain, fallback=None)`**: Run a slow brain (a language model) without holding up the control loop.
  - `decide(self, mode, statuses, history=())`:
  - `poll(self, mode, statuses)`: The slow brain's decision if it has arrived and still applies, else None.
- **class `BayesSlot()`**:
  - `fit(self, batch)`:
  - `posterior(self, g0, L, ctx, mask)`:
- `bc_plan(model)`:
- **class `BCBaseline(n_cells=16, hidden=64, seed=0)`**: The usual end-to-end behaviour-cloning policy: image, instruction and state in, command out (one hidden layer).
  - `command(self, image, text, theta, omega)`:
  - `fit(self, scenes, steps=3000, batch=128, lr=0.01, seed=0)`:
- `calibrate_gate(model, scenes, alpha=0.1)`: Split-conformal gate fitted on held-out scenes: ask when the prediction set over cells has more than one cell.
- `cell_centres(n_cells)`:
- `clarification(scene, rng=None, n_cells=16, pixel_noise=0.1)`: The person's answer to "which one?": a word that singles out the intended target.
- `COLORS` (constant)
- **class `ControlRuntime(hardware, act, brain=None, safety=None, heal=True, dt=0.05, realtime=None)`**: Control loop: read, estimate, control, supervise, filter for safety, write. One :meth:`step` is one control period.
  - `run(self, steps, schedule=None, hold=False)`: Run ``steps`` periods; ``schedule`` maps a step index to a new target.
  - `start(self)`:
  - `step(self, target=None)`:
- **class `Decision(action: 'str', reason: 'str' = '', source: 'str' = 'rules') -> None`**: Decision(action: 'str', reason: 'str' = '', source: 'str' = 'rules')
- **class `DynamixelMotor(port, dxl_id=1, accel=None, center=2048, half_range=1024, pwm_limit=300, clock=<built-in function monotonic>, timeout=0.05, bus_watchdog=0.5)`**: One Dynamixel servo in PWM mode as :class:`~quantum_mind.embodied.runtime.MotorHardware`.
  - `enable(self, since=None)`: Put the servo in PWM mode with a goal of 0 and enable torque. Needed after :meth:`stop` before it moves again.
  - `ping(self)`: True if the servo answers.
  - `read(self)`: Latest telemetry. If the servo does not answer, the previous reading is returned with its old time stamp, so the runtime sees stale telemetry and the safety watchdog can trip. A hardware fault reported by the servo raises :class:`DynamixelHardwareFault`, which makes the runtime stop.
  - `read_register(self, name)`:
  - `stop(self)`: Torque off, then goal 0, each tried up to three times. Communication failures are counted, not raised. :attr:`stop_confirmed` says whether the torque was read back as off, and a hardware e-stop must cover the case that it was not. An interrupt (a second Ctrl-C) in the middle starts the stop once more and is then passed on.
  - `write(self, u)`: Send the command as goal PWM. A lost or corrupt reply is counted, not raised: one bad packet must not end the loop, and persistent loss shows up as stale telemetry, which the safety watchdog catches. A command that the servo refuses is raised. Ignored after :meth:`stop` until :meth:`enable`.
  - `write_register(self, name, value)`:
- `expert_command(target, theta, omega, kp=3.0, kd=1.0)`: Saturated PD command toward ``target`` (used as the demonstrator; it sees the true target).
- `fuse(g_first, g_answer, eps=1e-06)`: Classical belief update after an answer: product of the two groundings, renormalised (Bayes with independent evidence).
- **class `Health`**: Health level a sub-agent reports, from fine (``OK``) to out of service (``FAILED``).
- **class `Heartbeat(timeout=0.5)`**: Watchdog: FAILED if no telemetry arrived within ``timeout`` seconds.
  - `reset(self)`:
  - `update(self, ctx)`:
- **class `JointEstimator(mode, dt=0.05, stroke=0.2, mems=None, quantum=None, enc_std=0.005, vel_process=3.0)`**: Kalman filter for (position, velocity, MEMS bias) in workspace units; ``mode`` is one of :data:`MODES`.
  - `reset(self, z0)`:
  - `step(self, meas, u=0.0)`:
  - `uses_accel(self)`:
- **class `LocalLLMBrain(generate, fallback=None)`**: Ask a local language model to choose the action. ``generate(prompt) -> str`` is any local text generator.
  - `decide(self, mode, statuses, history=())`:
  - `prompt(self, mode, statuses, history)`:
- `make_dataset(n_scenes, seed, n_cells=16)`: Scenes plus, for each, one random motor state and the demonstrator's command.
- **class `Mode`**: Operating mode of the robot, the states of the supervisor's state machine.
- `MODES` (constant)
- **class `MotorAgent(heal=True, quantum=True, dt=0.05, stroke=0.2, window=16, persist=3, joint_heal=True)`**: Monitor, diagnose and heal one motor. ``heal=False`` only monitors; ``quantum=False`` leaves the quantum accelerometer out.
  - `control(self, u_pd)`: Turn the controller's command into the one sent to the motor (identity unless healing and a plant fault is diagnosed).
  - `reset(self, z0)`:
  - `step(self, meas, u)`: Feed one set of measurements (and the command that produced them). Returns the state estimate ``(theta, omega)``.
- **class `MotorContext(error: 'float', error_rate: 'float', speed: 'float', load: 'float', current: 'float', temperature: 'float') -> None`**: Measured state in consistent, caller-defined units.
- **class `MotorHardware`**: What a dev-kit driver must provide.
  - `read(self) -> 'dict'`: ``{'t': seconds, 'enc': position in -1..1 or None, 'a_mems': m/s^2 or None, 'a_q': m/s^2 or None}`` (latest values).
  - `stop(self) -> 'None'`: Cut torque / apply the brake. Must be safe to call at any time, repeatedly.
  - `write(self, u: 'float') -> 'None'`: Send a normalised command in [-1, 1] (the driver maps it to voltage, PWM or current).
- **class `MotorSafetyLimits(max_abs_speed: 'float', max_current: 'float', max_temperature: 'float') -> None`**: Hard limits; exceeding any one requests an emergency stop.
  - `exceeded_by(self, context: 'MotorContext') -> 'bool'`:
- **class `MotorSubAgent()`**: Reports the motor agent's view: healing a fault, failed (safe stop) or fine.
  - `update(self, ctx)`:
- `ollama_generate(model='llama3.2', host='http://localhost:11434', timeout=30.0, allow_remote=False)`: A ``generate`` function for a local Ollama server (needs Ollama running on this machine). A host that is not this machine is refused unless ``allow_remote=True``.
- **class `OneMotor(gain: 'float' = 8.0, damping: 'float' = 2.0, coulomb: 'float' = 0.3, dt: 'float' = 0.05, encoder_noise: 'float' = 0.005, velocity_filter: 'float' = 0.4, randomise: 'bool' = True) -> None`**: One position-controlled motor joint (simulated).
  - `measure(self, first=False)`: Noisy ``(theta, omega)`` as the controller sees them.
  - `reset(self, theta0, rng)`:
  - `step(self, u)`:
- **class `OperatingEnvelope(max_abs_speed: 'float', max_current: 'float', max_temperature: 'float', max_abs_load: 'float') -> None`**: Validated state region in which a PID profile may be recommended.
  - `contains(self, context: 'MotorContext') -> 'bool'`:
- `oracle_plan(scene, rng)`:
- **class `PerceptionSubAgent()`**: Grounding confidence: WARN while the instruction is ambiguous (the gate would ask).
  - `update(self, ctx)`:
- `person_answers(scene, rng, e_first=0.05, e_same=0.1, e_switch=0.35, n_answers=2)`: Simulated person who answers ``n_answers`` clarifying questions about the intended object.
- **class `PIDGains(kp: 'float', ki: 'float', kd: 'float') -> None`**: PIDGains(kp: 'float', ki: 'float', kd: 'float')
- **class `PIDProfile(name: 'str', gains: 'PIDGains', envelope: 'OperatingEnvelope', preference: 'float' = 0.5) -> None`**: Engineer-supplied gains, operating envelope, and relative preference.
- **class `PIDRecommendation(profile_name: 'str', gains: 'PIDGains', emergency_stop: 'bool', eligible_profiles: 'tuple[str, ...]', uncertainty: 'float | None', reason: 'str') -> None`**: A recommendation for one instant. ``emergency_stop`` does not latch: the caller must stop the motor and keep it stopped (:class:`~quantum_mind.embodied.runtime.SafetyLayer` latches).
- **class `QuantumCognitivePIDSupervisor(profiles: 'Sequence[PIDProfile]', *, safe_profile: 'str', hard_limits: 'MotorSafetyLimits', feature_scales: 'Mapping[str, float]', minimum_dwell_s: 'float' = 0.0, interference: 'float' = 0.15, risk_weight: 'float' = 0.5, temperature: 'float' = 0.25, seed: 'int' = 7) -> 'None'`**: Recommend among pre-tuned PID profiles using CCQDF context scoring.
  - `recommend(self, context: 'MotorContext', *, now_s: 'float') -> 'PIDRecommendation'`: Return a profile recommendation only; never send a motor command.
- **class `QuantumRobotVLA(vla: 'TinyVLA', gate: 'object' = None, slot: 'object' = <factory>, state_mode: 'str' = 'kalman + MEMS + quantum', solver: 'str' = 'exact') -> None`**: Quantum-robotics VLA (QR-VLA): one grounding model and three slots.
  - `assign(self, motor_positions, target_positions, **kw)`: Which motor goes to which target (computing strand).
  - `plan(self, person=<function person_answers>, n_questions=2)`: Closed-loop plan: ground, ask through the conformal gate when ambiguous, fuse the answers with the belief slot.
  - `run(self, scene, rng, **kw)`: One episode with the state slot between the sensors and the controller.
- **class `QuantumSlot()`**:
  - `init(self, rng)`:
- **class `RuleBrain()`**: Deterministic policy; also the fallback when the LLM misbehaves.
  - `decide(self, mode, statuses, history=())`:
- `run_episode(scene, rng, plan, motor=None, steps=60, tol=0.0625, n_cells=16)`: Roll one episode out. ``plan(scene, rng)`` returns ``(controller, n_questions)``; ``controller(theta, omega)`` is called every control step with the noisy measurement.
- `run_fault_episode(act, rng, faults=(), policy='agent', steps=80, switch_at=30, tol=0.0625)`: Two-leg move with faults injected: go to target A, then (at ``switch_at``) to target B, which is where the score is taken.
- `run_sensed_episode(scene, rng, plan, mode, outage_at=1.0, disturbance=0.0, steps=60, tol=0.0625, n_cells=16)`: Like :func:`run_episode`, but the controller sees a state *estimate* (see :mod:`quantum_mind.embodied.state`).
- `run_supervised_episode(act, rng, faults=(), brain=None, steps=100, switch_at=30, tol=0.0625, heal=True, dropped_telemetry_at=None)`: Two-leg move under the main brain. Returns the final error, the mode trace and the supervisor.
- **class `SafetyLayer(limits=None, estop=None, watchdog=None, clock=<built-in function monotonic>)`**: Last line of defence between any command and the motor; independent of the AI.
  - `check(self)`: Poll the emergency stop and the watchdog; latch if either trips. Returns True if the layer is latched.
  - `filter(self, u, *positions)`: Safe version of command ``u``. ``positions`` are readings or estimates of the position (None if unknown); an outward command is refused if any of them is past the soft limit.
  - `kick(self)`: Fresh telemetry arrived: reset the watchdog.
  - `latch(self, reason)`:
  - `release(self)`: Human action only. Refused (returns False) while the emergency stop is pressed.
- **class `SafetyLimits(u_max: 'float' = 0.8, slew: 'float' = 0.25, soft_limit: 'float' = 0.95) -> None`**: SafetyLimits(u_max: 'float' = 0.8, slew: 'float' = 0.25, soft_limit: 'float' = 0.95)
- `sample_scene(rng, n_cells=16, pixel_noise=0.1, kinds=('color', 'leftmost', 'rightmost', 'block'))`: Draw a scene with 2-3 objects, an instruction, and the intended target.
- **class `Scene(image: 'np.ndarray', text: 'np.ndarray', cells: 'list', colors: 'list', valid: 'list', target: 'int', words: 'tuple') -> None`**: One episode: an image strip, an instruction, and the ground truth behind them.
- **class `SensedMotor(motor=None, stroke=0.2, mems=None, quantum=None, enc_std=0.005, outage_at=None, disturbance=0.0, faults=())`**: A :class:`OneMotor` plus an encoder (which can drop out) and the MEMS and quantum accelerometers, all simulated.
  - `reset(self, theta0, rng)`:
  - `step(self, u)`: Advance one control step. Faults fire when time passes their ``t``: ``encoder_dropout`` (no reading), ``encoder_offset`` (reading shifted by ``mag``), ``gain_loss`` (motor gain times ``mag``), ``friction`` (Coulomb friction times ``mag``), ``push`` (extra constant external acceleration ``mag``).
  - `theta0_reading(self, theta0)`:
- **class `SensorSubAgent(quantum_timeout=3.0, bias_limit=0.15)`**: Encoder, MEMS and quantum accelerometer health.
  - `reset(self)`:
  - `update(self, ctx)`:
- `sequence_batch(model, scenes, rng, person=<function person_answers>, **kw)`: Turn scenes into the arrays the slots use: instruction belief, answer likelihoods, contexts, mask, target index.
- **class `SerialStandIn(dxl_id=1, pwm_limit=300, center=2048, half_range=1024, seed=0, theta0=0.0, drop_after=None, corrupt_every=None, **motor_kw)`**: A simulated X-series servo on a fake serial port (for tests without hardware; simulated physics).
  - `accel(self)`:
  - `read(self, n=1)`:
  - `reset_input_buffer(self)`:
  - `write(self, data)`:
- **class `SimulatedHardware(faults=(), seed=0, theta0=0.0, drop_telemetry_at=None, **kw)`**: The simulator behind the :class:`MotorHardware` interface.
  - `enable(self, since=None)`:
  - `read(self)`:
  - `stop(self)`:
  - `write(self, u)`:
- `SOLVERS` (constant)
- **class `StateMachine()`**:
  - `fire(self, event, t=0.0)`:
- **class `Status(name: 'str', health: 'Health', message: 'str' = '', data: 'dict' = <factory>) -> None`**: Status(name: 'str', health: 'Health', message: 'str' = '', data: 'dict' = <factory>)
- **class `Supervisor(subagents=None, brain=None, calibrate_steps=20, recover_steps=40, dt=0.05, slow_factor=0.5)`**: The main brain's loop: sub-agent statuses -> state-machine events -> brain decision -> command limits.
  - `human_reset(self)`: The only way out of SAFE_STOP (an operator has inspected the machine).
  - `limit(self, u)`: Apply the current action to a motor command.
  - `observe(self, ctx)`: Run one supervision step with the telemetry context; returns the current mode.
  - `report(self)`:
  - `reset(self)`:
- **class `TemperedSlot(shared=False)`**: Product rule with learned exponents. ``shared=True`` learns a single exponent (calibrated Bayes, no context).
  - `init(self, rng)`:
- **class `TinyVLA(n_cells=16, d=16, hidden=24, seed=0)`**: Grounding by attention plus a small action head (about 1.3k parameters at the defaults).
  - `act(self, target, theta, omega)`: Motor command in [-1, 1] for a target position and the measured state.
  - `expected_target(self, g)`:
  - `fit(self, scenes, steps=3000, batch=128, lr=0.01, seed=0, lam_g=1.0, lam_a=1.0)`:
  - `ground(self, image, text)`: Distribution over cells for the instruction in the image. Accepts one scene or a batch.
  - `loss_and_grads(self, img, txt, tgt, theta, omega, u_star, lam_g=1.0, lam_a=1.0, l2=0.0001)`:
- `TRANSITIONS` (constant)
- `vla_plan(model, gate=None, always_ask=False, slot=None, person=<function person_answers>, n_questions=2)`: Plan factory. No gate: act on the model's expected target. With a gate: ask when the set is not a single cell.
- `WORDS` (constant)

## `quantum_mind.computing`

Quantum computing for robot algorithms: robot problems as QUBOs, classical baselines and a Qiskit QAOA adapter.

- `compare_solvers(problem, solvers=None, seed=0)`: Solve a :class:`~quantum_mind.computing.RobotProblem` with several solvers.
- `exhaustive(qubo)`: Exact optimum by enumeration (at most 22 variables).
- `grasp_selection(quality, conflict, k, penalty=None)`: Choose exactly ``k`` grasps of high total quality that do not conflict.
- `greedy_descent(qubo, restarts=20, seed=0)`: Best-improvement single-bit descent from random starts (the simplest classical baseline).
- `multi_robot_allocation(costs, balance=0.0, penalty=None)`: Assign every task to exactly one robot.
- `parallel_tempering(qubo, sweeps=500, n_replicas=16, t_min=None, t_max=None, seed=0)`: Parallel tempering (replica-exchange Monte Carlo) with single-flip Metropolis sweeps (classical baseline).
- `qaoa(qubo, depth=2, restarts=3, shots=1000, maxiter=150, seed=0)`: QAOA through Qiskit's ``QAOAAnsatz``, simulated exactly (at most 16 qubits).
- `random_sampling(qubo, shots=1000, seed=0)`: Best of ``shots`` uniformly random bit strings: the null baseline for any sampling-based solver.
- **class `RobotProblem(name: 'str', qubo: 'Qubo', objective: 'Callable', feasible: 'Callable', decode: 'Callable') -> None`**: A robot problem with its QUBO encoding.
  - `optimum(self)`: Exhaustive optimum of the true objective over feasible bit strings (n at most 22).
- `simulated_annealing(qubo, sweeps=1000, restarts=10, t_start=None, t_end=None, seed=0)`: Single-bit-flip simulated annealing with a geometric schedule (classical baseline).
- `slot_scheduling(conflicts, n_slots, penalty=None)`: Give every robot a time slot so that conflicting robots never share one.
- **class `SolverResult(x: 'np.ndarray', energy: 'float', method: 'str', info: 'dict' = <factory>) -> None`**: What a solver returns.
- `tabu_search(qubo, iters=None, tenure=None, restarts=5, seed=0)`: Single-flip tabu search (classical baseline for problems too large to enumerate).

## `quantum_mind.computing.fair_benchmark`

Equal-budget comparison of QAOA variants and classical solvers on robot problems (simulation).

- `annealing_flip(inst, budget, t0, t1, length, multiplier=1.0, runs=200, seed=0)`: Single-flip annealing on the penalty QUBO; a new chain starts every ``length`` evaluations.
- `annealing_moves(inst, budget, t0, t1, length, runs=200, seed=0)`: Annealing on feasible plans (reassign one block or swap one item): the classical counterpart of the XY mixer.
- `best_of(p, inst, shots, feasible_only=False)`: Exact success probability and expected loss of the best of ``shots`` independent samples.
- `branch_and_bound(inst)`: Exact optimum by depth-first branch and bound with a simple additive bound.
- `constructive_greedy(inst)`: Loss of the plan built by always taking the cheapest next choice, and the number of marginal costs examined.
- `depolarise(inst, p_full, gates, error, readout=0.0)`: Feasible-plan probabilities after a global depolarising channel and independent readout flips.
- `descent_flip(inst, budget, multiplier=1.0, runs=200, seed=0)`: Best-improvement single-flip descent with restarts on the penalty QUBO; each step examines (and is charged for) ``n`` flips.
- **class `Instance(family: 'str', shape: 'tuple', n: 'int', codes: 'np.ndarray', cost: 'np.ndarray', linear: 'np.ndarray', pair: 'np.ndarray', penalty_q: 'np.ndarray', penalty_offset: 'float', default_penalty: 'float', blocks: 'np.ndarray | None' = None, extra: 'object' = None, _cache: 'dict' = <factory>) -> None`**: A robot problem with the complete table of its feasible plans.
  - `cost_table(self)`: Cost QUBO of all ``2**n`` bit strings.
  - `loss_table(self)`: Loss of all ``2**n`` bit strings, 1 for infeasible ones.
  - `neighbours(self)`: Feasible plans one move away (reassign one block, or swap one item), as an index table ``(size, moves)``.
  - `uniform_bits(self)`: Probability of every feasible plan under uniformly random bit strings (sums to the feasible fraction).
  - `uniform_feasible(self)`: Uniform distribution over the feasible plans.
  - `violation_table(self)`: Violation term of all ``2**n`` bit strings (0 exactly on the feasible ones).
- `make_instance(family, shape, seed, balance=0.3, _redraws=20)`: Random instance of a robot problem (simulated data).
- `qaoa_x_probabilities(inst, gammas, betas, multiplier=1.0, phase_from=None, dtype=<class 'numpy.complex128'>, full=False)`: Probability of every feasible plan (or of all bit strings with ``full``) after penalty QAOA; see :func:`qaoa_x_state`.
- `qaoa_xy_probabilities(inst, gammas, betas, phase_from=None)`: Probability of every feasible plan after constraint-preserving QAOA; see :func:`qaoa_xy_state`.
- `randomised_greedy(inst, budget, temperature, runs=200, seed=0, price=None)`: Best of repeated constructions with softmax choices at ``temperature`` (units of ``inst.scale``); loss of every run.
- `samples_to_99(p_success, unit=1)`: Evaluations until an optimum has been seen with probability 0.99, given the success probability of ``unit`` evaluations.
- `trained_qaoa(inst, mixer, shots, depth=2, multiplier=1.0, evaluations=16, seed=0, free=False, start=None)`: QAOA trained on one instance with the training shots charged to the budget.
- `tune(score, low, high, trials=200, explore=60, step=0.12, seed=0)`: Maximise ``score(parameters)`` by random search followed by Gaussian steps from the incumbent.
- `two_qubit_gates(inst, mixer, depth, multiplier=1.0)`: Two-qubit gates with all-to-all connectivity: two CX per ZZ term and per XY pair, plus the start state for ``mixer='xy'``.

## `quantum_mind.sensing`

Quantum sensing for robots: sensor models with their quantum limits, and fusion with classical sensors.

- `allan_deviation(x, rate_hz, taus=None, n_taus=30)`: Overlapping Allan deviation.
- `atom_interferometer_accelerometer(n_atoms=1000000.0, interrogation_time=0.1, cycle_time=1.0, contrast=0.5, bias_walk=1e-08, bias_std0=1e-06)`: A cold-atom interferometer accelerometer: slow, very sensitive, almost drift-free (illustrative values).
- `atom_interferometer_sensitivity(n_atoms, interrogation_time, contrast=0.5, wavelength=7.8024e-07, scaling='sql')`: Single-shot acceleration sensitivity of a light-pulse atom interferometer.
- `compare_sensor_suites(sensors, suites, duration=300.0, dt=0.01, accel_std=0.5, accel_tau=2.0, fix_period=None, fix_std=0.1, seeds=range(0, 10))`: Run the same simulated trajectories through several sensor suites.
- **class `DeadReckoningData(dt: 'float', pos: 'np.ndarray', accel: 'np.ndarray', readings: 'dict', fixes: 'np.ndarray', sensors: 'list', accel_std: 'float', accel_tau: 'float', fix_period: 'float', fix_std: 'float') -> None`**: A simulated trajectory with the measurements of every sensor.
- **class `ErrorStateKF(dt, accel_noise=0.02, gyro_noise=0.001, accel_walk=0.001, gyro_walk=1e-05, accel_bias=0.05, gyro_bias=0.002, estimate_biases=True, p0=None, v0=None, q0=None)`**: 15-state error-state Kalman filter for strapdown navigation with position fixes.
  - `propagate(self, gyro, accel)`: Strapdown with bias-corrected samples, and covariance propagation.
  - `update_position(self, z, std)`: Correct with a position fix ``z`` (navigation frame) of standard deviation ``std``.
- `fit_allan(taus, adev, terms=('Q', 'N', 'B', 'K'), weights=None)`: Fit the noise terms to an Allan deviation curve (non-negative least squares on the variance).
- **class `IMUData(t: 'np.ndarray', dt: 'float', gyro: 'np.ndarray', accel: 'np.ndarray', p: 'np.ndarray', v: 'np.ndarray', q: 'np.ndarray', ba: 'np.ndarray', bg: 'np.ndarray') -> None`**: Simulated IMU record. ``t`` (T,), ``gyro`` and ``accel`` (T, 3) measurements, truth ``p``, ``v`` (T+1, 3) and ``q`` (T+1, 4), and the true biases ``ba``, ``bg`` (T, 3).
- **class `InterrogationProblem(slot_times, contrast, weights, k, duration=120.0, dt=0.1, accel_std=0.5, accel_tau=2.0, mems=None, quantum=None, min_contrast=0.3)`**: Choose ``k`` interrogation slots of a quantum accelerometer on a mission, to minimise weighted position error.
  - `greedy(self)`: Forward selection on the exact objective: add the slot that lowers it most, k times.
  - `local_quadratic(self, base)`: Quadratic model of the weighted variance around the schedule ``base``, exact within two flips of it.
  - `monte_carlo(self, slots, seeds=range(0, 20))`: Weighted RMS position error of the actual filter on simulated trajectories (an independent check of :meth:`objective`).
  - `objective(self, slots)`: Weighted RMS position standard deviation (m) over the mission for a set of slot indices (lower is better).
  - `optimum(self)`: The exact optimum by enumerating every k-subset of the usable slots (small problems only).
  - `qubo(self, base)`: The slot-selection QUBO around ``base`` (a :class:`~quantum_mind.computing.RobotProblem` over the usable slots).
  - `random(self, seed=0)`:
  - `uniform(self)`: Evenly spaced usable slots (the strong, simple baseline).
  - `variance(self, slots)`: Weighted position variance (m^2) for a set of slot indices: the quantity the QUBO model expands (``objective`` is its root).
- `mems_accelerometer(rate_hz=100.0, noise_density_ug=100.0, bias_walk=0.0002, bias_std0=0.02)`: A MEMS accelerometer: fast, noisy, with a drifting bias (illustrative values).
- `navigate(data, fix_period=None, fix_std=0.5, filter_kw=None, seed=0)`: Run strapdown navigation (``fix_period=None``) or the error-state filter with position fixes on ``data``.
- `phase_sensitivity(n_probes, repeats=1, scaling='sql')`: Smallest phase resolvable with ``n_probes`` probes repeated ``repeats`` times.
- `random_mission(seed, n_slots=14, k=4, duration=120.0, dt=0.1, unusable=0.25, **kw)`: A random mission: slots spread over the window, some with too little contrast, and two phases where accuracy matters most.
- `RB87_WAVELENGTH_M` (constant)
- `run_filter(data, use=None, use_fixes=False)`: Run the multi-rate Kalman filter on a simulated trajectory.
- **class `Schedule(slots: 'list', objective: 'float', method: 'str', info: 'dict' = <factory>) -> None`**: A chosen set of slots.
- `schedule_interrogations(problem, method='exact', start='uniform', rounds=3, polish=False, seed=0, **solver_kw)`: Schedule the quantum sensor: iterate a local quadratic QUBO solved by a thread 1 solver.
- **class `Sensor(name: 'str', rate_hz: 'float', noise_std: 'float', bias_walk: 'float', bias_std0: 'float') -> None`**: One accelerometer.
- `simulate_dead_reckoning(sensors, duration=300.0, dt=0.01, accel_std=0.5, accel_tau=2.0, fix_period=None, fix_std=0.1, seed=0)`: Simulate a trajectory and the readings of every sensor.
- `simulate_imu(duration=60.0, rate_hz=100.0, accel_noise=0.02, gyro_noise=0.001, accel_bias=0.05, gyro_bias=0.002, accel_walk=0.001, gyro_walk=1e-05, perfect=False, seed=0)`: A smooth 3D trajectory (a vehicle or arm moving through space) and its IMU samples (simulated data).
- `simulate_imu_noise(n, rate_hz, N=0.0, K=0.0, bias=0.0, rng=None)`: Rate samples with white noise of density ``N`` and a bias random walk of density ``K`` (simulated).
- `strapdown_step(p, v, q, gyro, accel, dt)`: One strapdown update. Returns the new ``(p, v, q)``.

## `quantum_mind.sensing.ins`

Three-dimensional strapdown inertial navigation with an error-state Kalman filter (classical; simulated data).

- **class `ErrorStateKF(dt, accel_noise=0.02, gyro_noise=0.001, accel_walk=0.001, gyro_walk=1e-05, accel_bias=0.05, gyro_bias=0.002, estimate_biases=True, p0=None, v0=None, q0=None)`**: 15-state error-state Kalman filter for strapdown navigation with position fixes.
  - `propagate(self, gyro, accel)`: Strapdown with bias-corrected samples, and covariance propagation.
  - `update_position(self, z, std)`: Correct with a position fix ``z`` (navigation frame) of standard deviation ``std``.
- **class `IMUData(t: 'np.ndarray', dt: 'float', gyro: 'np.ndarray', accel: 'np.ndarray', p: 'np.ndarray', v: 'np.ndarray', q: 'np.ndarray', ba: 'np.ndarray', bg: 'np.ndarray') -> None`**: Simulated IMU record. ``t`` (T,), ``gyro`` and ``accel`` (T, 3) measurements, truth ``p``, ``v`` (T+1, 3) and ``q`` (T+1, 4), and the true biases ``ba``, ``bg`` (T, 3).
- `navigate(data, fix_period=None, fix_std=0.5, filter_kw=None, seed=0)`: Run strapdown navigation (``fix_period=None``) or the error-state filter with position fixes on ``data``.
- `quat_exp(phi)`: Quaternion of the rotation vector ``phi`` (radians).
- `quat_mul(p, q)`: Hamilton product of quaternions ``(w, x, y, z)``.
- `quat_to_rot(q)`: Rotation matrix of a unit quaternion.
- `simulate_imu(duration=60.0, rate_hz=100.0, accel_noise=0.02, gyro_noise=0.001, accel_bias=0.05, gyro_bias=0.002, accel_walk=0.001, gyro_walk=1e-05, perfect=False, seed=0)`: A smooth 3D trajectory (a vehicle or arm moving through space) and its IMU samples (simulated data).
- `strapdown_step(p, v, q, gyro, accel, dt)`: One strapdown update. Returns the new ``(p, v, q)``.

## `quantum_mind.sensing.allan`

Allan variance and fitting of the standard inertial noise terms.

- `allan_deviation(x, rate_hz, taus=None, n_taus=30)`: Overlapping Allan deviation.
- `fit_allan(taus, adev, terms=('Q', 'N', 'B', 'K'), weights=None)`: Fit the noise terms to an Allan deviation curve (non-negative least squares on the variance).
- `simulate_imu_noise(n, rate_hz, N=0.0, K=0.0, bias=0.0, rng=None)`: Rate samples with white noise of density ``N`` and a bias random walk of density ``K`` (simulated).

## `quantum_mind.quantum`

Quantum state-vector simulator used by the Bloch-sphere viewer and the circuit exports.

- `apply_matrix(state, M, qubits, n)`: Apply a k-qubit matrix to a batch of states.
- **class `Circuit(n)`**: Parameterised quantum circuit with a batched simulator.
  - `compose(self, other)`: Append the gates of another circuit.
  - `cp(self, p, c, t)`: Controlled phase diag(1, 1, 1, e^{ip}) on qubits ``c`` and ``t`` (symmetric).
  - `cx(self, c, t)`: CNOT with control ``c`` and target ``t``.
  - `cz(self, a, b)`: Controlled Z on qubits ``a`` and ``b``.
  - `diagonal(self, phases, label='D')`: Diagonal unitary diag(exp(i phases)) on all qubits (for example a cost or oracle layer).
  - `h(self, q)`: Hadamard on qubit ``q``.
  - `p(self, p, q)`: Phase gate diag(1, e^{ip}) on qubit ``q``.
  - `probabilities(self, w=None, X_=None)`: Born-rule probabilities of the final states.
  - `rx(self, p, q)`: RX rotation on qubit ``q``; ``p`` is a number, :class:`W`, :class:`X` or :class:`XX`.
  - `ry(self, p, q)`: RY rotation on qubit ``q``; ``p`` is a number or an angle expression.
  - `rz(self, p, q)`: RZ rotation on qubit ``q``; ``p`` is a number or an angle expression.
  - `rzz(self, p, a, b)`: RZZ(p) = exp(-i p Z_a Z_b / 2) on qubits ``a`` and ``b``.
  - `s(self, q)`: S gate (phase pi/2) on qubit ``q``.
  - `sdg(self, q)`: S-dagger gate on qubit ``q``.
  - `state(self, w=None, X_=None, init=None)`: Simulate the circuit.
  - `swap(self, a, b)`: Swap qubits ``a`` and ``b``.
  - `to_qiskit(self, w=None, x=None, measure=True)`: Export to Qiskit with every angle bound.
  - `unitary(self, M, qubits, label='U')`: Fixed unitary on some qubits.
  - `value_and_grad(self, w, X_, loss, chunk=None)`: Loss and its exact gradient with respect to the weights (adjoint method).
  - `x(self, q)`: Pauli X on qubit ``q``.
  - `y(self, q)`: Pauli Y on qubit ``q``.
  - `z(self, q)`: Pauli Z on qubit ``q``.
- `expectation_z(psi, q, n)`: Expectation of Pauli Z on one qubit.
- **class `W(k: 'int', scale: 'float' = 1.0) -> None`**: Trainable weight as a gate angle.
- **class `X(j: 'int', scale: 'float' = 1.0, shift: 'float' = 0.0) -> None`**: Input feature as a gate angle.
- **class `XX(i: 'int', j: 'int', a: 'float' = 3.141592653589793, scale: 'float' = 1.0) -> None`**: Product feature used by ZZ feature maps.

## `quantum_mind.envs`

Reinforcement-learning environments with simulated people (Gymnasium API).

- **class `ClarificationEnv(model=None, ask_cost=0.3, success_reward=1.0, error_cost=5.0, max_questions=6, people=None)`**: Resolve an ambiguous request by asking questions, then act.
  - `reset(self, seed=None, options=None)`: Start an episode with a new hidden intent.
  - `step(self, action)`: Ask a question or act.
- `register_envs()`: Register the environments with Gymnasium.
- `sample_people(source, n, rng=None)`: Draw simulated people whose parameters reflect what is known, and not known, about real people.
- **class `TrustHandoverEnv(model=None, n_steps=20, fail_cost=10.0, slow_cost=1.0, ask_cost=0.5, wait_cost=0.3, slow_factor=0.5, people=None)`**: The main Gymnasium class for implementing Reinforcement Learning Agents environments.
  - `reset(self, seed=None, options=None)`: Start an episode at the model's initial trust.
  - `step(self, action)`: Take one action.

## `quantum_mind.problems`

The binary optimisation container used by trust-aware task allocation.

- **class `Qubo(Q: 'np.ndarray', offset: 'float' = 0.0, labels: 'list' = <factory>, name: 'str' = 'QUBO') -> None`**: Quadratic unconstrained binary optimisation problem.
  - `all_energies(self)`: Energies of all :math:`2^n` bit strings.
  - `brute_force(self)`: Exact minimum by enumeration (small n).
  - `energy(self, x)`: Energy of bit strings.
  - `normalised(self)`: Upper-triangular form with the same energies.
  - `to_ising(self)`: Equivalent Ising model with spins :math:`s = 1 - 2x \in \{+1, -1\}`.

## `quantum_mind.circuits`

Qiskit circuits for the model families, and a single :func:`run` for simulators and cloud hardware (see README.md in this folder). Needs the ``qiskit`` extra.

- `belief_circuit(model, events, queries, form='dynamic')`: Circuit for an :class:`~quantum_mind.families.dynamics.OpenSystemBelief` over a sequence of events.
- `n_qubits(d)`: Number of qubits needed for a dimension.
- `order_effects_circuit(model, order='AB', form='dynamic')`: Circuit for a question-order model.
- `projective_sequence_circuit(psi, projectors, order, form='dynamic')`: Circuit for a sequence of yes/no questions.
- `qlbn_circuit(net, query, evidence=None, phases=None)`: Quantum-like Bayesian network inference as a circuit.
- `run(qc, backend='aer', shots=10000, seed=7)`: Run a circuit and return counts.
- `subspace_unitary(P, n)`: Unitary that maps the range of a projector onto the first basis states.
- `to_qasm3(qc)`: Export a circuit as OpenQASM 3 in Braket's gate names.
- `walk_circuit(model, t)`: Quantum-walk circuit at time t.

## `quantum_mind.viz`

Bloch-sphere visualisation: watch qubits evolve in 3D.

- `animate_bloch(traj, theme='dark', fps=30, trail=True, title=None, height=500, max_frames=400)`: Animated interactive figure with play and pause buttons and a slider labelled with the frame labels.
- `animate_trajectory(traj, theme='dark', interval=40, trail=True, save=None, fps=25, size=3.6, rotate=0.0, title=None, dpi=90)`: Animate a trajectory, one sphere per qubit.
- `belief_trajectory(model, events, steps=12)`: Trajectory of the belief qubit of the trust model over a sequence of events.
- `bloch_figure(vectors, names=None, theme='dark', title=None, height=460)`: Interactive figure with one sphere per qubit.
- `bloch_tomography(qc, backend='aer', shots=4000, seed=7)`: Bloch vectors estimated from measurements on a simulator or quantum hardware.
- `bloch_vector(state)`: Bloch vector of one qubit.
- `bloch_vectors(state, n=None)`: Bloch vectors of every qubit.
- **class `BlochSphere(ax=None, title='', theme='dark', figsize=(5, 5), elev=20, azim=35)`**: One Bloch sphere on a Matplotlib 3D axis.
  - `add_points(self, points, color=None, size=12, alpha=0.9)`: Scatter points on or inside the sphere.
  - `add_state(self, state, **kw)`: Arrow for a qubit state.
  - `add_trajectory(self, points, color=None, lw=1.8, alpha=0.8)`: Draw a path of Bloch vectors.
  - `add_vector(self, r, color=None, label=None, lw=3)`: Arrow from the origin to a Bloch vector.
  - `save(self, path, dpi=150)`: Save the figure.
  - `show(self)`: Show the figure.
- `circuit_trajectory(qc, steps=12, initial=None)`: Smooth Bloch-sphere trajectory of every qubit of a Qiskit circuit, gate by gate.
- `concurrence(rho)`: Wootters concurrence of a two-qubit state.
- `entanglement_summary(state, n=None)`: Entanglement overview of a pure multi-qubit state.
- **class `LiveBloch(n_qubits=1, names=None, theme='dark', backend='auto', trail=True, title=None)`**: Real-time Bloch spheres.
  - `play(self, traj, fps=30)`: Replay a trajectory in real time.
  - `reset(self)`: Clear the trails.
  - `show(self)`: Display the spheres (a widget in Jupyter, a window elsewhere).
  - `update(self, state, label='')`: Move the vectors to a new state.
- `plot_bloch(vectors, names=None, theme='dark', title=None, size=3.6)`: Static figure with one sphere per qubit.
- `plot_entanglement(traj, pairs=None, theme='dark', size=(8, 3.2))`: Entanglement timeline of a circuit trajectory.
- `plot_qsphere(state, **kw)`: Q-sphere of a multi-qubit state, drawn by Qiskit's ``plot_state_qsphere``.
- `reduced_density(state, q, n)`: Reduced density matrix of one qubit.
- `reduced_density_pair(state, a, b, n)`: Reduced density matrix of two qubits.
- `rotation_trajectory(axis, angle, start=(0, 0, 1), steps=60)`: Rotation of a Bloch vector about an axis (for demonstrations).
- `save_html(fig, path, auto_open=False)`: Write a standalone HTML file (Plotly JavaScript loaded from its CDN).
- `state_from_bloch(r)`: Density matrix of a Bloch vector.
- `THEMES` (constant)
- `tomography_circuits(qc)`: Circuits for single-qubit state tomography.
- **class `Trajectory(vectors: 'np.ndarray', labels: 'list' = <factory>, names: 'list' = <factory>, title: 'str' = '', states: 'list' = <factory>) -> None`**: Bloch vectors over time.
  - `concurrence(self, a=0, b=1)`: Concurrence of two qubits in every frame.
  - `purity(self)`: Bloch-vector length per frame and qubit.
- `use_mpl_style(name='dark')`: Apply a theme to every Matplotlib figure that follows (used by the tutorials).

## `quantum_mind.data`

Published human data used in the examples and tests.

- `CLINTON_GORE` (constant)
- `proportions_to_counts(props, n)`: Turn proportions into binary counts.

## `quantum_mind.data.multiwoz`

MultiWOZ 2.2 task-oriented dialogues as intent sequences for belief filters (real data, not bundled).

- `intent_sequences(dialogues, featurizer, services=('restaurant', 'hotel', 'train', 'attraction'), T=4, shuffle_context=False, rng=None)`: Sequences of the last ``T`` user turns and the service of the last turn's active intent.
- `load_multiwoz(split='train', path=None, cache_dir=None, download=True)`: User turns of one MultiWOZ 2.2 split.
- `MULTIWOZ_CITATION` (constant)
- `MULTIWOZ_COMMIT` (constant)
- **class `TurnFeaturizer(n_features=4, n_hash=2048, seed=0)`**: Hashed bag of words with TF-IDF weights, reduced to ``n_features`` dimensions by an SVD.
  - `fit(self, texts)`:
  - `transform(self, texts)`:

## `quantum_mind.data.drapebot`

Trust ratings from the Drapebot human-robot collaboration study (real data, CC BY 4.0, not bundled).

- `DRAPEBOT_CITATION` (constant)
- `DRAPEBOT_SHA256` (constant)
- `DRAPEBOT_URL` (constant)
- `load_drapebot_phases(task, path=None, cache_dir=None, download=True, verify=True)`: Phase segments of every participant from the frame-by-frame annotation of the motion-capture recordings.
- `load_drapebot_trust(path=None, cache_dir=None, download=True, verify=True)`: Per-person, per-task trust ratings.
- `PHASE_FILES` (constant)
- `PHASES` (constant)
- `read_xlsx(path, sheet=1)`: Rows of one worksheet of an .xlsx file as lists of strings (``None`` for empty cells), standard library only.
- `reverse_scored(items)`: Scale total with :data:`REVERSED_ITEMS` reversed (``1 - x``), the scoring of Schaefer (2016).
- `REVERSED_ITEMS` (constant)
- `TPS_ITEMS` (constant)
- `trials(segments, task)`: Group one participant's phase segments into trials.

## `quantum_mind.data.uci_har`

Smartphone IMU recordings from the UCI Human Activity Recognition data set (real data, CC BY 4.0, not bundled).

- `ACTIVITIES` (constant)
- `continuous_segments(data, activity, signal='body_gyro', min_windows=2, atol=1e-06)`: Stitch 50%-overlapping windows of one person and activity into continuous recordings.
- `HAR_CITATION` (constant)
- `HAR_SHA256` (constant)
- `HAR_URL` (constant)
- `load_uci_har(split='train', path=None, cache_dir=None, download=True, verify=True, signals=('total_acc', 'body_acc', 'body_gyro'))`: Raw inertial windows of one split.
- `SIGNALS` (constant)

## `quantum_mind.data.zeno_judgements`

Repeated guilt judgements from Yearsley and Pothos (2016), "Zeno's paradox in decision making" (real data, CC0).

- `COMPREHENSION_KEY` (constant)
- `derive_from_xlsx(path, experiment)`: One record per participant from an original spreadsheet.
- `download_zeno_judgements(cache_dir=None, verify=True)`: Download the two original spreadsheets into the cache and return their paths ``{experiment: path}``.
- `EVIDENCE_BLOCKS` (constant)
- `EVIDENCE_RATING` (constant)
- `EVIDENCE_STRENGTH` (constant)
- `evidence_strength(path)`: Mean rating of each of the 12 pieces of evidence in an original spreadsheet, by column (see :data:`EVIDENCE_RATING`).
- `load_zeno_judgements(paths=None, comprehension_only=False, verify=True)`: Participant records, from the bundled table or from the original spreadsheets.
- `path_counts(records, experiment=None)`: ``{(J, answers): number of people}``, the data format of :mod:`quantum_mind.families.dynamics.paths`.
- `switch_counts(records, experiment=None)`: ``{'J=<n>': [guilty, innocent]}`` counts, the data format of the judgement models in the dynamics family.
- `ZENO_CITATION` (constant)
- `ZENO_FILES` (constant)

## `quantum_mind.data.privacy_order`

Question order in two privacy judgements (Gotawat & Bhansali, 2026; real data, CC BY 4.0, bundled).

- `load_privacy_order(path=None)`: Participant records: ``id``, ``order`` ('AB' = trust question first, 'BA'), ``A`` and ``B`` answers (1 = yes), ``age_band``, ``gender``.
- `order_counts(records)`: ``{'AB': [yy, yn, ny, nn], 'BA': [...]}``, the first letter being the answer to the question asked first (the data format of :mod:`quantum_mind.families.order_effects`).
- `PRIVACY_ORDER_CITATION` (constant)
- `PRIVACY_ORDER_SHA256` (constant)
- `QUESTIONS` (constant)
