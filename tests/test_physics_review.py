"""Maths and statistics: each test reproduces a defect found in the review before the 3.2.0 release."""
import numpy as np
import pytest
from scipy.linalg import expm

from quantum_mind.applications.ccqdf import CCQDFModel
from quantum_mind.applications.hierarchical import split_rhat
from quantum_mind.belief import COBRA
from quantum_mind.belief.cobra import _expm_skew, _expm_skew_bwd, _expm_skew_fwd
from quantum_mind.core import projector
from quantum_mind.core.fit import compare_individuals, fit, recovery
from quantum_mind.core.linalg import dephase, lindblad_superoperator
from quantum_mind.evaluation.statistics import compare_models, paired_effect_size, paired_permutation_test
from quantum_mind.families.dynamics import MarkovBelief
from quantum_mind.families.dynamics.paths import disturbance_test
from quantum_mind.families.order_effects import AnchoringOrderModel, qq_test
from quantum_mind.families.perception import QuantumZenoBistableModel, dwell_counts, dwell_time_design
from quantum_mind.families.qlbn.models import BayesNet, quantum_like_marginal
from quantum_mind.study.discrimination import candidate_schedules

NAN = float('nan')


def test_projector_accepts_dependent_vectors():
    assert np.allclose(projector([[1, 0, 0], [2, 0, 0], [0, 0, 1]]), np.diag([1, 0, 1]))
    rng = np.random.default_rng(0)
    A = rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4))
    P = projector(np.vstack([A[0], 3j * A[0], A[1]]))
    assert np.allclose(P, projector(A)) and np.allclose(P @ A.T, A.T) and np.allclose(P @ P, P)
    assert np.allclose(projector(np.zeros((1, 3))), 0)


def test_channels_reject_values_that_are_not_physical():
    with pytest.raises(ValueError):
        dephase(np.eye(2) / 2, 3)
    with pytest.raises(ValueError):
        lindblad_superoperator(np.eye(2), [np.eye(2)], [-0.1])


def test_permutation_p_value_counts_ties():
    y, a, b = np.ones(12), np.array([.7] * 8 + [.6] * 4), np.array([.6] * 8 + [.7] * 4)
    from quantum_mind.evaluation import log_loss
    p = paired_permutation_test(y, a, b, log_loss, n_permutations=5000, rng=0)['p_value']
    assert p == pytest.approx(0.388, abs=0.03)                   # exact value from all 2^12 swaps: |8 - 4| or more extreme


def test_comparisons_without_a_partner_or_without_spread():
    from quantum_mind.evaluation import log_loss
    y = np.ones(5)
    assert compare_models(y, {'a': np.full(5, 0.7)}, log_loss) == []
    assert paired_effect_size(y, np.full(5, 0.7), np.full(5, 0.6), log_loss)['effect_size'] is None
    assert paired_effect_size(y, np.full(5, 0.7), np.full(5, 0.7), log_loss)['effect_size'] == 0.0


def test_nan_risk_limits_do_not_open_the_safety_gate():
    with pytest.raises(ValueError):
        CCQDFModel().decide([[1, .2], [.3, -.4]], risk_limits=[NAN] * 4)


def test_qq_test_sees_the_strongest_violation():
    q, z, p = qq_test({'AB': [0, 50, 50, 0], 'BA': [50, 0, 0, 50]})
    assert q == 1.0 and z == pytest.approx(200 ** 0.5) and p < 1e-20
    assert qq_test({'AB': [5, 0, 0, 5], 'BA': [5, 0, 0, 5]})[2] == 1.0


def test_dwell_times_on_bin_edges_match_the_model():
    assert dwell_counts([1, 1, 1, 2.], [0, 1, 2]).tolist() == [3, 1, 0]
    rng, g, dt = np.random.default_rng(0), 0.6, 1.0
    t = dt * rng.geometric(np.sin(g * dt) ** 2, 20000)
    design = dwell_time_design([dt], max_time=10, n_bins=10)
    cond = next(iter(design))
    counts = dwell_counts(t, design[cond][1])
    assert counts.sum() == 20000
    assert fit(QuantumZenoBistableModel, {cond: counts}, design, restarts=3).model.g == pytest.approx(g, abs=0.01)


def test_tied_anchoring_counts_three_parameters_and_keeps_its_own_entry():
    data = {'AB': np.array([40, 10, 15, 35]), 'BA': np.array([35, 20, 10, 35])}
    assert fit(AnchoringOrderModel, data, restarts=2, tied=True).k == 3 and fit(AnchoringOrderModel, data, restarts=2).k == 4
    both = [(AnchoringOrderModel, {}), (AnchoringOrderModel, {'tied': True})]
    r = compare_individuals(both, {'p': data}, restarts=2)
    assert set(r['fits']) == {'AnchoringOrderModel', 'AnchoringOrderModel(tied=True)'} and sum(r['best_counts'].values()) == 1
    rec = recovery({'tied': AnchoringOrderModel(pA=0.6, pB=0.4, wA=0.4, tied=True)}, both, ('AB', 'BA'), 300, reps=2, restarts=2)
    assert len(rec['tied']) == 2 and sum(rec['tied'].values()) == 2
    with pytest.raises(ValueError):
        compare_individuals([AnchoringOrderModel, AnchoringOrderModel], {'p': data}, restarts=1)


def test_rhat_flags_chains_stuck_at_different_values():
    assert split_rhat([[0] * 50, [5] * 50]) == np.inf and split_rhat([[1] * 50, [1] * 50]) == 1.0


@pytest.mark.parametrize('pieces', [4, 5, 8, 9, 10, 12])
def test_schedules_exist_for_any_number_of_pieces_and_end_with_the_last(pieces):
    s = candidate_schedules(pieces)
    assert all(x[-1] == pieces for x in s) and len(set(s)) == len(s)


def test_belief_filter_survives_extreme_evidence():
    m = COBRA(2, 1)
    m.theta = np.zeros_like(m.theta)
    parts = m._unpack(m.theta)
    parts['W'][...] = [[1.0], [0.0]]
    m.theta = np.concatenate([parts[name].ravel() for name, _ in m._shapes])
    p = m._forward(m.theta, np.array([[[800.0], [-800.0]], [[800.0], [800.0]], [[1.0], [-1.0]]]))
    probs = p[0] if isinstance(p, tuple) else p
    assert np.isfinite(probs).all()
    assert np.allclose(probs[0, -1], 0.5) and probs[1, -1, 0] > 0.99 and np.allclose(probs[2, -1], 0.5)
    long = np.concatenate([np.full((1, 6, 1), 800.0), np.full((1, 1, 1), -800.0)], axis=1)
    p = m._forward(m.theta, long)
    assert np.isfinite(p[0] if isinstance(p, tuple) else p).all()


@pytest.mark.parametrize('size', [0.1, 3.0, 20.0, 60.0])
def test_matrix_exponential_is_unitary_for_large_generators(size):
    rng = np.random.default_rng(1)
    A = rng.normal(size=(3, 4, 4)) + 1j * rng.normal(size=(3, 4, 4))
    H = A + A.conj().swapaxes(1, 2)
    H *= size / np.linalg.norm(H, axis=(1, 2))[:, None, None]
    U = _expm_skew(H)
    assert np.allclose(U, [expm(-1j * h) for h in H], atol=1e-7)
    U2, cache = _expm_skew_fwd(H)
    G = rng.normal(size=U.shape) + 1j * rng.normal(size=U.shape)                      # gradient of Re<G, U> along a direction
    D = A + A.conj().swapaxes(1, 2)
    g = _expm_skew_bwd(G, cache)
    f = lambda e: float(np.sum((np.conj(G) * _expm_skew(H + e * D)).real))          # noqa: E731
    assert np.allclose(U, U2) and np.sum((np.conj(g) * D).real) == pytest.approx((f(1e-6) - f(-1e-6)) / 2e-6, rel=1e-4, abs=1e-5)


def test_bayes_net_reports_cycles_and_missing_phases():
    for parents in ({'b': ['typo']}, {'a': ['b'], 'b': ['a']}):
        with pytest.raises(ValueError):
            BayesNet({'a': [0, 1], 'b': [0, 1]}, parents, {})
    net = BayesNet({'a': [0, 1], 'b': [0, 1]}, {'b': ['a']}, {'a': lambda v, p: 0.5, 'b': lambda v, p: 0.7 if v == p['a'] else 0.3})
    assert sum(quantum_like_marginal(net, 'b', phases=[0, 1]).values()) == pytest.approx(1)
    with pytest.raises(ValueError):
        quantum_like_marginal(net, 'b', phases=[0.0])


def test_belief_model_rejects_impossible_queries():
    for queries in ((1, 1), (5,), (-1,)):
        with pytest.raises(ValueError):
            MarkovBelief().predict({'c': ((1, 1), queries)})


def test_disturbance_test_skips_points_without_a_comparison():
    rng = np.random.default_rng(0)
    first = [(1, (int(rng.random() < 0.5),)) for _ in range(20)]
    second = [(2, tuple(int(v) for v in rng.integers(0, 2, 2))) for _ in range(20)]
    assert disturbance_test([first, second], pieces=2, permutations=200, rng=0) == {}      # the two kinds are never in one experiment
    out = disturbance_test([first + second], pieces=2, permutations=200, rng=0)
    assert set(out) == {2} and out[2]['holm_p'] == out[2]['p']
