"""Classical machines and qubits that imitate sequences of answers."""
import numpy as np
import pytest

from quantum_mind.families.dynamics import memory_cost as mc

# Largest classical probability of 0...01, Vieira & Budroni (2022), Table 1: (length, states, value)
PUBLISHED = [(3, 1, 0.148148), (3, 2, 0.296296), (4, 1, 0.105469), (4, 2, 0.25), (4, 3, 0.316406), (5, 1, 0.08192),
             (5, 2, 0.148148), (5, 3, 0.25), (5, 4, 0.32768), (6, 1, 0.066980), (6, 2, 0.148148), (6, 3, 0.25), (6, 4, 0.296296)]


@pytest.mark.parametrize('L, d, value', PUBLISHED)
def test_published_classical_bounds(L, d, value):
    f = mc.fit_machine(mc.one_tick(L), states=d)
    assert np.exp(f.loglik) == pytest.approx(value, abs=2e-5) and f.hits >= 1


@pytest.mark.parametrize('angle, eps, states, nats', [(0.8, 0.1, 2, 0.4492578), (0.8, 0.1, 3, 0.0860960), (0.69, 0.04, 3, 0.0261048)])
def test_the_distance_does_not_depend_on_the_seed(angle, eps, states, nats):
    """The best of 120 starts, which 8 starts missed for some seeds, although their two best agreed."""
    for seed in (1, 2):
        assert mc.imitation(mc.zeno_instrument(angle, eps), 6, states=states, seed=seed)['nats'] == pytest.approx(nats, abs=2e-7)


def test_a_fit_that_did_not_converge_says_so():
    with pytest.warns(RuntimeWarning, match='converged'):
        mc.fit_machine(mc.one_tick(5), states=2, starts=3, maxiter=2)


@pytest.mark.parametrize('kind, d', [('classical', 1), ('classical', 2), ('classical', 3), ('quantum', 2)])
def test_parameter_counts_are_what_the_answers_can_depend_on(kind, d):
    """Rank of the change of all answer probabilities over the parameters."""
    rng, seqs = np.random.default_rng(5), mc.all_answers(7)
    n = 2 + 64 if kind == 'quantum' else d + 2 * d * d
    _, build = mc._objective(kind, d, seqs, np.ones(len(seqs)), 4)
    x, h = rng.standard_normal(n), 1e-4
    J = np.array([(build(x + h * e).probs(seqs) - build(x - h * e).probs(seqs)) / (2 * h) for e in np.eye(n)])
    s = np.linalg.svd(J, compute_uv=False)
    assert (s > 1e-7 * s[0]).sum() == build(x).k


def test_a_qubit_with_many_kraus_operators_can_be_a_start():
    q = mc.zeno_instrument(0.4, 0.1)
    many = mc.QubitMachine(q.rho, np.concatenate([q.K / np.sqrt(6)] * 6, axis=1))
    seqs = mc.all_answers(4)
    p = q.probs(seqs)
    assert mc.fit_machine(seqs, p, quantum=True, starts=0, init=[many]).loglik == pytest.approx(p @ np.log(p), abs=1e-5)


@pytest.mark.parametrize('L', [3, 5])
def test_a_qubit_beats_two_classical_states_on_the_one_tick_sequence(L):
    bit = mc.fit_machine(mc.one_tick(L), states=2, starts=20)
    qubit = mc.fit_machine(mc.one_tick(L), quantum=True, starts=10, init=[bit.machine])
    assert np.exp(qubit.loglik) > np.exp(bit.loglik) + 0.05


@pytest.mark.parametrize('kind, d, n', [('classical', 3, 21), ('quantum', 2, 66)])
def test_gradients(kind, d, n):
    rng = np.random.default_rng(1)
    fun, _ = mc._objective(kind, d, rng.integers(0, 2, (20, 5)), rng.random(20), 4)
    x = rng.standard_normal(n)
    num = [(fun(x + 1e-6 * e)[0] - fun(x - 1e-6 * e)[0]) / 2e-6 for e in np.eye(n)]
    assert np.allclose(num, fun(x)[1], atol=1e-6)


def test_probabilities_match_direct_matrix_products():
    m, seqs = mc.zeno_instrument(0.4, 0.1), mc.all_answers(4)
    direct = []
    for s in seqs:
        r = m.rho
        for a in s:
            r = sum(k @ r @ k.conj().T for k in m.K[a])
        direct.append(np.trace(r).real)
    assert np.allclose(m.probs(seqs), direct) and m.probs(seqs).sum() == pytest.approx(1)
    first = m.probs(np.array([[0, 1]]))[0] / m.probs(np.array([[0]]))[0]
    assert m.next_yes(np.array([[0]]))[0] == pytest.approx(first)


def test_a_classical_machine_with_two_states_fits_into_a_qubit():
    rng = np.random.default_rng(3)
    c = mc.ClassicalMachine([0.7, 0.3], rng.dirichlet(np.ones(4), 2).reshape(2, 2, 2).transpose(1, 0, 2))
    assert np.allclose(c.probs(mc.all_answers(5)), mc.QubitMachine.from_classical(c).probs(mc.all_answers(5)))


def test_control_full_collapse_is_imitated_and_an_unsharp_qubit_is_not():
    control = mc.imitation(mc.zeno_instrument(0.4, 0.05, coherence=0.0), 5)
    assert control['nats'] < 1e-7 and control['people'] == float('inf')
    unsharp = mc.imitation(mc.zeno_instrument(0.4, 0.2), 5)
    assert unsharp['nats'] > 1e-4 and 0 < unsharp['tv'] < 1 and np.isfinite(unsharp['people'])


def test_zeno_instrument_agrees_with_the_path_model():
    from quantum_mind.families.dynamics.zeno_reanalysis import ZenoQubit
    q = ZenoQubit(theta=1.2, eps=0.03, coherence=0.6, spread=0.0, response_sd=0.0)
    keys = [(4, tuple(map(int, s))) for s in mc.all_answers(4)]
    p = q.path_probs(keys, np.ones(12))
    assert np.allclose([p[k] for k in keys], mc.zeno_instrument(1.2 / 4, 0.03, 0.6).probs(mc.all_answers(4)), atol=1e-6)


def test_simulated_answers_and_merged_rows():
    m = mc.zeno_instrument(0.5, 0.1)
    s = m.simulate(20000, 3, rng=0)
    freq = np.array([(s == a).all(1).mean() for a in mc.all_answers(3)])
    assert np.abs(freq - m.probs(mc.all_answers(3))).max() < 0.015
    u, c = np.unique(s, axis=0, return_counts=True)
    assert mc.fit_machine(s, states=1, starts=1).loglik == pytest.approx(mc.fit_machine(u, c, states=1, starts=1).loglik)


@pytest.mark.parametrize('call', [
    lambda: mc.ClassicalMachine([1.0], np.ones((2, 1, 1))),
    lambda: mc.ClassicalMachine([1.0], np.ones((2, 2, 2))),
    lambda: mc.QubitMachine(np.eye(2), np.zeros((2, 1, 2, 2))),
    lambda: mc.QubitMachine(np.eye(2) / 2, np.zeros((2, 1, 2, 2))),
    lambda: mc.QubitMachine(np.eye(2) / 2, np.zeros((2, 2, 2))),
    lambda: mc.QubitMachine.from_classical(mc.ClassicalMachine([1.0], np.full((2, 1, 1), 0.5))),
    lambda: mc.zeno_instrument(0.1, 0.7),
    lambda: mc.fit_machine([[0, 2]]),
    lambda: mc.fit_machine([[0, 1]], states=0),
    lambda: mc.fit_machine([[0.9, 0.2]]),
    lambda: mc.fit_machine([[0, 1], [1, 1]], [1, float('nan')]),
    lambda: mc.fit_machine([[0, 1]], starts=0),
])
def test_wrong_input(call):
    with pytest.raises(ValueError):
        call()
