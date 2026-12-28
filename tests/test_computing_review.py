"""Quantum circuits, solvers and learned models: each test reproduces a defect found in the review before the 3.2.0 release."""
import numpy as np
import pytest

from quantum_mind.applications.allocation import trust_aware_allocation
from quantum_mind.computing import grasp_selection, multi_robot_allocation
from quantum_mind.families.dynamics import OpenSystemBelief
from quantum_mind.problems import Qubo
from quantum_mind.quantum.statevector import Circuit, W


# ------------------------------------------------------------------------------------------------ circuits on Braket and Qiskit
def _cases():
    from qiskit import QuantumCircuit
    a = QuantumCircuit(3, 3)
    a.x(1)
    a.measure([0, 1, 2], [2, 0, 1])                              # permuted classical bits
    b = QuantumCircuit(2, 2)
    b.x(0)
    b.measure(1, 0)
    b.measure(0, 1)                                              # measured in descending order
    c = QuantumCircuit(3, 1)
    c.rx(0.02, 1)
    c.x(2)
    c.measure(1, 0)                                              # qubit 0 has no gate
    d = QuantumCircuit(3, 1)
    d.x(2)
    d.measure(2, 0)
    e = QuantumCircuit(3, 2)
    e.x(2)
    e.measure([0, 2], [0, 1])                                    # an untouched qubit is measured
    return [a, b, c, d, e]


@pytest.mark.parametrize('backend', ['braket_local', 'braket_dm:0.0'])
@pytest.mark.parametrize('k', range(5))
def test_braket_counts_agree_with_qiskit_for_any_measurement_order(backend, k):
    pytest.importorskip('braket')
    pytest.importorskip('qiskit_aer')
    from quantum_mind.circuits import run
    qc = _cases()[k]
    top = [max(c, key=c.get) for c in (run(qc, 'aer', 200), run(qc, backend, 200))]
    assert top[0] == top[1]


def test_tomography_ignores_earlier_classical_registers():
    pytest.importorskip('qiskit_aer')
    from qiskit import QuantumCircuit

    from quantum_mind.viz.states import bloch_tomography
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    qc.x(0)
    assert np.allclose(bloch_tomography(qc)[0], [0, 0, -1], atol=0.08)


def test_belief_circuit_handles_repeated_queries_and_rejects_missing_events():
    pytest.importorskip('qiskit_aer')
    from quantum_mind.circuits import run
    from quantum_mind.circuits.builders import belief_circuit
    m = OpenSystemBelief(phi0=0.6, a_pos=0.8, a_neg=1.2, gamma=0.3)
    p = []
    for queries in ((2,), (2, 2)):
        qc, decode = belief_circuit(m, (1, 0, 0), queries)
        p.append(decode(run(qc, 'aer', 4000)))
    assert abs(p[0] - p[1]) < 0.05 and p[1] < 0.9
    for bad in ((0, 9), (-1,), ()):
        with pytest.raises(ValueError):
            belief_circuit(m, (1, 0, 0), bad)


def test_the_simulator_rejects_invalid_qubits_and_matrices():
    for build in (lambda: Circuit(1).cz(0, 0), lambda: Circuit(2).cz(0, 5), lambda: Circuit(2).rzz(1.0, 0, 3), lambda: Circuit(2).h(-1),
                  lambda: Circuit(1).unitary([[2, 0], [0, 1]], [0]), lambda: Circuit(2).unitary(np.eye(2), [0, 1]),
                  lambda: Circuit(1).compose(Circuit(2).h(1))):
        with pytest.raises(ValueError):
            build()


def test_the_gradient_has_one_entry_per_weight_given():
    qc = Circuit(1).ry(W(0), 0)
    _, g = qc.value_and_grad([0.3, 0.7], None, lambda psi, rows: (float((np.abs(psi[:, 1]) ** 2).sum()), psi * [0, 1]))
    assert g.shape == (2,) and g[0] == pytest.approx(np.sin(0.3) / 2) and g[1] == 0


# ------------------------------------------------------------------------------------------------ binary optimisation
def test_problems_reject_values_that_hang_or_mislead_the_solvers():
    for build in (lambda: Qubo([[np.nan]]), lambda: Qubo(np.ones((2, 3))), lambda: Qubo([[1.0]], offset=np.inf),
                  lambda: grasp_selection([1, np.nan, 2], np.zeros((3, 3)), 1),
                  lambda: multi_robot_allocation(np.ones((2, 3)), balance=-1.0),
                  lambda: trust_aware_allocation(np.ones((2, 2)), [0.5, 0.5], [0.5, 0.5], workload=-3.0)):
        with pytest.raises(ValueError):
            build()


def test_p_optimal_counts_only_optimal_strings_when_costs_are_large():
    pytest.importorskip('qiskit')
    from quantum_mind.computing import qaoa
    p = multi_robot_allocation([[52000, 52000.3], [52000.4, 52000]])
    X = np.array([[(k >> i) & 1 for i in range(4)] for k in range(16)])
    e = np.sort([p.qubo.energy(x) for x in X])
    assert e[1] - e[0] > 0.1                                     # one optimum; near ties must not be counted
    assert qaoa(p.qubo, depth=1, seed=0).info['p_optimal'] < 0.5


# ------------------------------------------------------------------------------------------------ learned models
def test_the_loss_weight_is_used_after_another_model_was_trained():
    pytest.importorskip('jax')
    pytest.importorskip('optax')
    from quantum_mind.cognition import RobotLanguageModel, corpus
    us = corpus.make_corpus(64, 0)

    def weights(lam):
        m = RobotLanguageModel(steps=5, seed=0, lm_weight=lam)
        m.fit(us)
        return np.asarray(m.params['emb'])
    a, b = weights(1.0), weights(0.1)
    assert not np.allclose(a, b)
    RobotLanguageModel._jit_cache.clear()
    assert np.allclose(b, weights(0.1))


def test_the_bayes_core_counts_only_used_parameters_and_has_no_coherence():
    pytest.importorskip('jax')
    pytest.importorskip('optax')
    from quantum_mind.cognition import BayesCore, QuantumCognitionCore
    rng = np.random.default_rng(0)
    X, C, y = rng.normal(size=(60, 4, 3)), np.eye(2)[rng.integers(0, 2, (60, 4))], rng.integers(0, 3, 60)
    m = BayesCore(steps=20, restarts=1).fit(X, C, y)
    assert m.n_params == 15 and QuantumCognitionCore().n_params == 37
    assert np.allclose(m.coherence(X, C), 0, atol=1e-6) and m.rotation_size == 0
    for bad_y, bad_X in ((y + 5, X), (y, np.where(X > 1, np.nan, X)), (y[:10], X)):
        with pytest.raises(ValueError):
            BayesCore(steps=1, restarts=1).fit(bad_X, C, bad_y)


def test_the_bridge_asks_when_the_reply_is_unusable():
    pytest.importorskip('jax')
    from quantum_mind.cognition import LLMBridge, corpus

    class Small:
        def ground_text(self, text, image):
            assert len(text.split()) <= corpus.MAX_WORDS
            return np.full(corpus.N_CELLS, 1 / corpus.N_CELLS)
    u = corpus.make_corpus(1, 0)[0]
    say = lambda reply, text=u.text: LLMBridge(Small(), None if reply is None else lambda p: reply).ground(         # noqa: E731
        text, u.image, u.cells, u.colors).ask
    assert say('garbage') and say('{"reference": "none"}') and say(None, '') and say('{"reference": "red"}', '')
    word = u.text.split()[0]
    assert say(None, ' '.join([word] * 30)) and say(' '.join([word] * 30), 'nip across to that thing')
    assert not say(None)

    def down(prompt):
        raise RuntimeError('server down')
    assert not LLMBridge(Small(), down).ground(u.text, u.image, u.cells, u.colors).ask      # unavailable: the small model works alone
