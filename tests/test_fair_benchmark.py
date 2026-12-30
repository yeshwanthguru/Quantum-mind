"""Equal-budget comparison of QAOA and classical solvers: ground truth, independent simulations and invariants."""
import itertools

import numpy as np
import pytest

from quantum_mind.computing import multi_robot_allocation
from quantum_mind.computing import fair_benchmark as fb

SHAPES = [('allocation', (3, 3)), ('grasps', (8, 3)), ('slots', (3, 3)), ('sensor', (8, 3))]
G, B = [0.7, 1.3], [-0.4, -0.15]


@pytest.fixture(params=SHAPES, ids=[s[0] for s in SHAPES])
def inst(request):
    return fb.make_instance(*request.param, seed=3)


def test_feasible_table_matches_brute_force(inst):
    """Every bit string is checked with the QUBO energy; the violation term must vanish exactly on the table's plans."""
    X = (np.arange(2 ** inst.n)[:, None] >> np.arange(inst.n)) & 1
    cost = X @ inst.linear + 0.5 * np.einsum('bi,ij,bj->b', X, inst.pair, X)
    viol = np.einsum('bi,ij,bj->b', X, inst.penalty_q, X) + inst.penalty_offset
    assert np.allclose(cost, inst.cost_table()) and np.allclose(viol, inst.violation_table())
    assert sorted(np.flatnonzero(np.abs(viol) < 1e-9)) == sorted(inst.codes)
    assert np.allclose(cost[inst.codes], inst.cost)
    full = cost + inst.default_penalty * viol
    assert full.min() == pytest.approx(inst.cost.min()) and int(full.argmin()) in inst.codes[inst.optimal]


def test_table_agrees_with_the_library_problem():
    rng = np.random.default_rng([3, 0, 3, 3])
    p = multi_robot_allocation(rng.uniform(1, 9, (3, 3)), 0.3)
    inst = fb.make_instance('allocation', (3, 3), 3)
    assert p.optimum()[1] == pytest.approx(inst.cost.min())
    assert np.allclose(p.qubo.all_energies(), inst.cost_table() + inst.default_penalty * inst.violation_table())


def test_branch_and_bound_is_exact(inst):
    for seed in range(5):
        i = fb.make_instance(inst.family, inst.shape, seed)
        cost, nodes, found = fb.branch_and_bound(i)
        assert cost == pytest.approx(i.cost.min()) and 0 < found <= nodes


def test_qaoa_x_matches_qiskit(inst):
    pytest.importorskip('qiskit')
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    from quantum_mind.problems import Qubo
    A = 0.25 * inst.default_penalty
    h, J, _ = Qubo(np.diag(inst.linear) + np.triu(inst.pair, 1) + A * inst.penalty_q, A * inst.penalty_offset).to_ising()
    norm = np.sqrt((h ** 2).sum() + (J ** 2).sum())
    qc = QuantumCircuit(inst.n)
    qc.h(range(inst.n))
    for g, b in zip(G, B):
        for i in range(inst.n):
            qc.rz(2 * g * h[i] / norm, i)
            for j in range(i + 1, inst.n):
                if J[i, j]:
                    qc.rzz(2 * g * J[i, j] / norm, i, j)
        qc.rx(2 * b, range(inst.n))
    assert np.allclose(Statevector(qc).probabilities(), fb.qaoa_x_probabilities(inst, G, B, 0.25, full=True), atol=1e-10)
    single = fb.qaoa_x_probabilities(inst, G, B, 0.25, full=True, dtype=np.complex64)
    assert np.allclose(single, fb.qaoa_x_probabilities(inst, G, B, 0.25, full=True), atol=1e-6)


def test_qaoa_xy_matches_the_full_space_exponential_and_stays_feasible(inst):
    """The XY Hamiltonian is built as a 2^n matrix and exponentiated; no mass may leave the feasible subspace."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import expm_multiply
    k = np.arange(2 ** inst.n)
    groups = inst.blocks if inst.blocks is not None else [np.arange(inst.n)]
    rows, cols = [], []
    for block in groups:
        for i, j in itertools.combinations(block, 2):                  # (XX + YY) / 2 swaps the bits when they differ
            differ = ((k >> i) ^ (k >> j)) & 1 == 1
            rows.append(k[differ])
            cols.append(k[differ] ^ ((1 << int(i)) | (1 << int(j))))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    H = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(k),) * 2).tocsr()
    psi = np.zeros(len(k), complex)
    psi[inst.codes] = inst.size ** -0.5
    phase = (inst.cost_table() - inst.cost.mean()) / inst.scale
    for g, b in zip(G, B):
        psi = expm_multiply(-1j * b * H, psi * np.exp(-1j * g * phase))
    out = np.abs(psi) ** 2
    assert out[inst.codes].sum() == pytest.approx(1.0)
    assert np.allclose(out[inst.codes], fb.qaoa_xy_probabilities(inst, G, B), atol=1e-9)


def test_norm_is_preserved_and_zero_angles_are_random_sampling(inst):
    assert np.linalg.norm(fb.qaoa_x_state(inst, G, B)) == pytest.approx(1.0)
    assert np.linalg.norm(fb.qaoa_xy_state(inst, G, B)) == pytest.approx(1.0)
    assert np.allclose(fb.qaoa_x_probabilities(inst, [0], [0]), inst.uniform_bits())
    assert np.allclose(fb.qaoa_xy_probabilities(inst, [0], [0]), inst.uniform_feasible())


def test_best_of_matches_monte_carlo(inst):
    p = fb.qaoa_x_probabilities(inst, G, B, 0.25, full=True)
    rng = np.random.default_rng(0)
    draws = inst.loss_table()[rng.choice(len(p), (20000, 12), p=p)].min(1)
    success, loss = fb.best_of(p[inst.codes], inst, 12)
    assert success == pytest.approx((draws == 0).mean(), abs=0.015)
    assert loss == pytest.approx(draws.mean(), abs=0.015)
    assert fb.best_of(p[inst.codes], inst, 12, feasible_only=True)[1] <= loss
    ones = inst.loss_table()[rng.choice(len(p), 200000, p=p)]
    assert fb.best_of(p[inst.codes], inst, 1)[1] == pytest.approx(ones.mean(), abs=0.01)


def test_classical_solvers_respect_the_budget_and_find_the_optimum(inst):
    plenty = 4000
    for losses in (fb.annealing_flip(inst, plenty, 4.0, 0.2, 200, 0.05, runs=30),
                   fb.annealing_moves(inst, plenty, 0.5, 0.05, 100, runs=30),
                   fb.descent_flip(inst, plenty, runs=30), fb.randomised_greedy(inst, plenty, 0.3, runs=30)):
        assert (losses == 0).mean() > 0.7
    assert np.all(fb.randomised_greedy(inst, 1, 0.3) == 1)             # too little budget for one plan
    one = fb.annealing_moves(inst, 1, 1.0, 0.1, 10, runs=4000)
    assert (one == 0).mean() == pytest.approx(inst.optimal.mean(), abs=0.03)


class Counted(np.ndarray):
    """A table that records how many entries each look-up reads."""
    sizes: list = []

    def __getitem__(self, i):
        out = super().__getitem__(i)
        Counted.sizes.append(np.size(out))
        return np.asarray(out) if np.ndim(out) else out


@pytest.mark.parametrize('budget', [40, 101])
def test_no_solver_looks_at_more_candidates_than_it_is_charged_for(inst, budget, monkeypatch):
    """Counted from outside: every plan whose loss is read (one run), and every marginal cost that greedy compares."""
    table = inst.loss_table().view(Counted)
    monkeypatch.setattr(fb.Instance, 'loss_table', lambda self: table)
    monkeypatch.setattr(inst, 'loss', inst.loss.view(Counted))

    def looked_up(solver, *args, **kw):
        Counted.sizes = []
        solver(inst, budget, *args, runs=1, seed=5, **kw)
        return Counted.sizes

    assert sum(looked_up(fb.annealing_flip, 4.0, 0.2, 15, 0.05)) == budget
    assert sum(looked_up(fb.annealing_moves, 0.5, 0.05, 15)) == budget
    steps = looked_up(fb.descent_flip).count(inst.n)                  # single look-ups may be drawn and not used, so only steps are counted
    assert 1 <= steps and 1 + steps * inst.n <= budget
    compared, where = [], np.where

    def counting_where(condition, *values):
        if values and values[0] is np.inf:                            # the line that masks taken choices just before the cheapest is taken
            compared.append(np.size(condition))
        return where(condition, *values)
    monkeypatch.setattr(np, 'where', counting_where)
    fb.randomised_greedy(inst, budget, 0.3, runs=1)
    assert 0 < sum(compared) <= budget


def test_training_stays_within_half_of_the_budget_and_small_budgets_are_refused(inst):
    for depth, shots in ((2, 32), (8, 256), (8, 36)):
        assert 0 < fb.trained_qaoa(inst, 'xy', shots, depth=depth)['training_shots'] <= shots // 2
    for shots in (0, 8, 31):
        with pytest.raises(ValueError, match='shots'):
            fb.trained_qaoa(inst, 'xy', shots)


@pytest.mark.parametrize('family, shape', [('allocation', (1, 3)), ('grasps', (6, 6)), ('slots', (1, 3))])
def test_problems_without_a_choice_are_refused(family, shape):
    with pytest.raises(ValueError):
        fb.make_instance(family, shape, 0)


def test_separable_allocation_is_solved_by_constructive_greedy():
    for seed in range(5):
        loss, evaluations = fb.constructive_greedy(fb.make_instance('allocation', (3, 4), seed, balance=0.0))
        assert loss == 0 and evaluations == 12


def test_trained_qaoa_charges_its_training(inst):
    for mixer in ('x', 'xy'):
        r = fb.trained_qaoa(inst, mixer, 128, multiplier=0.25, seed=1)
        assert 0 < r['training_shots'] <= 64 and r['loss'] <= r['loss_readout']
        assert fb.trained_qaoa(inst, mixer, 128, multiplier=0.25, seed=1) == r
    assert fb.trained_qaoa(inst, 'xy', 16, free=True)['training_shots'] == 0


def test_neighbours_are_feasible_single_moves(inst):
    nb = inst.neighbours()
    diff = inst.codes[nb] ^ inst.codes[:, None]
    assert all(bin(int(d)).count('1') == 2 for d in diff.ravel())
    assert all(len(set(r)) == nb.shape[1] for r in nb)


def test_depolarising_proxy_limits_and_readout(inst):
    p = fb.embed(inst, inst.uniform_feasible())
    assert np.allclose(fb.depolarise(inst, p, 10, 0.0), inst.uniform_feasible())
    assert np.allclose(fb.depolarise(inst, p, 10 ** 6, 0.01), inst.uniform_bits())
    flipped = fb.depolarise(inst, p, 0, 0.0, readout=0.5)
    assert np.allclose(flipped, inst.uniform_bits())


def test_samples_to_99_and_tuner():
    assert fb.samples_to_99(0.5) == pytest.approx(np.log(0.01) / np.log(0.5))
    assert fb.samples_to_99(0.0) == np.inf and fb.samples_to_99(1.0, unit=8) == 8
    x, v = fb.tune(lambda u: -((u - 0.3) ** 2).sum(), [0, 0], [1, 1], seed=1)
    assert np.allclose(x, 0.3, atol=0.1) and v <= 0
    with pytest.raises(ValueError):
        fb.make_instance('nothing', (3, 3), 0)


def test_depolarising_proxy_against_gate_level_noise():
    """The global proxy against depolarising noise after every CX of a compiled six-qubit circuit (density matrix, Aer)."""
    pytest.importorskip('qiskit_aer')
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    from quantum_mind.problems import Qubo
    inst = fb.make_instance('allocation', (2, 3), 1)
    A, g, b, error = inst.default_penalty / 8, 0.8, -0.4, 0.01
    h, J, _ = Qubo(np.diag(inst.linear) + np.triu(inst.pair, 1) + A * inst.penalty_q, A * inst.penalty_offset).to_ising()
    norm = np.sqrt((h ** 2).sum() + (J ** 2).sum())
    qc = QuantumCircuit(inst.n)
    qc.h(range(inst.n))
    for i in range(inst.n):
        qc.rz(2 * g * h[i] / norm, i)
        for j in range(i + 1, inst.n):
            if J[i, j]:
                qc.cx(i, j)
                qc.rz(2 * g * J[i, j] / norm, j)
                qc.cx(i, j)
    qc.rx(2 * b, range(inst.n))
    gates = qc.count_ops()['cx']
    assert gates == fb.two_qubit_gates(inst, 'x', 1, 1 / 8)
    qc.save_probabilities()
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(error, 2), ['cx'])
    sim = AerSimulator(method='density_matrix', noise_model=noise, basis_gates=['h', 'rz', 'rx', 'cx'])
    noisy = np.asarray(sim.run(qc).result().data(0)['probabilities'])
    ideal = fb.qaoa_x_probabilities(inst, [g], [b], 1 / 8, full=True)
    proxy = fb.depolarise(inst, ideal, gates, error)
    opt = inst.optimal
    true, flat = noisy[inst.codes][opt].sum(), opt.sum() / 2 ** inst.n
    print('optimum: ideal %.4f, gate-level %.4f, proxy %.4f, uniform %.4f' % (ideal[inst.codes][opt].sum(), true, proxy[opt].sum(), flat))
    assert flat < proxy[opt].sum() <= true + 0.01 < ideal[inst.codes][opt].sum() + 0.01      # the proxy is the more pessimistic of the two
