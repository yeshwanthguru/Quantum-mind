"""The re-analysis models: probabilities, limits that reduce to paths.py, the published formula, quadrature and data summaries."""

import numpy as np
import pytest

from quantum_mind.data.zeno_judgements import EVIDENCE_STRENGTH, load_zeno_judgements, path_counts
from quantum_mind.families.dynamics.paths import MarkovSwitching, ResetChain, WeakMeasurementQubit, all_paths, simulate_paths
from quantum_mind.families.dynamics.zeno_reanalysis import (
    OFF,
    ORIGINAL,
    BayesianSwitch,
    PooledMarkov,
    PooledResetChain,
    ZenoQubit,
    _marginal,
    first_judgement_counts,
    first_switch_counts,
    fit_published,
    fit_zeno,
    last_answer_counts,
    next_answer_probs,
    published_survival,
    survival_counts,
)

W = np.array(EVIDENCE_STRENGTH[2])
ALL = [PooledResetChain, PooledMarkov, ZenoQubit, BayesianSwitch]
SCHEDULES = (1, 3, 6, 12, (2, 5, 12), (4,))


def _same(a, b, schedules=(1, 2, 4, 6, (1, 5, 12)), tol=1e-9):
    for s in schedules:
        p, q = a.path_probs(all_paths(s), W), b.path_probs(all_paths(s), W)
        assert max(abs(p[k] - q[k]) for k in q) < tol


@pytest.mark.parametrize('M', ALL)
def test_all_sequences_sum_to_one(M):
    for discount in (False, True):
        for opts in (OFF, dict(eps=0.05, spread=0.6, response_sd=0.8, power=0.5, order=1.0)):
            m = M(discount=discount, **opts)
            for s in SCHEDULES:
                p = np.array(list(m.path_probs(all_paths(s), W).values()))
                assert p.min() >= -1e-12 and p.sum() == pytest.approx(1, abs=1e-9)
    with pytest.raises(ValueError):
        M().path_probs([(3, (0, 1))], W)
    with pytest.raises(ValueError):
        M().path_probs([(5, (0,) * 5)], W)
    with pytest.raises(ValueError):
        M(nonsense=1)


def test_options_off_reduce_to_the_models_of_paths():
    for d in (False, True):
        b = {'beta': 0.07} if d else {}
        r = dict(rate=0.9, shape=1.7, back=0.1, **b)
        _same(PooledResetChain(discount=d, **{**OFF, **r}), ResetChain(discount=d, **r))
        r = dict(up=0.7, down=0.3, **b)
        _same(PooledMarkov(discount=d, **{**OFF, **r}), MarkovSwitching(discount=d, **r))
        r = dict(theta=1.1, eps=0.03, **b)
        _same(ZenoQubit(discount=d, **{**OFF, **r, 'coherence': 1.0}), WeakMeasurementQubit(discount=d, spread=1e-3, **r), tol=1e-5)
    # differences between people: the same integral as the older qubit
    _same(
        ZenoQubit(**{**OFF, 'theta': 1.1, 'eps': 0.03, 'coherence': 1.0, 'spread': 0.5}),
        WeakMeasurementQubit(theta=1.1, eps=0.03, spread=0.5),
        tol=1e-5,
    )


def test_limits_of_the_measurement():
    base = {**OFF, 'theta': 0.9}
    # a perfect judgement collapses the state whatever the coherence
    _same(ZenoQubit(**{**base, 'eps': 0.0, 'coherence': 1.0}), ZenoQubit(**{**base, 'eps': 0.0, 'coherence': 0.0}))
    # an uninformative judgement gives coin flips
    assert np.allclose(list(ZenoQubit(**{**base, 'eps': 0.5, 'coherence': 1.0}).path_probs(all_paths(3), W).values()), 1 / 8)
    # interference is what separates the two readings, and only from the second judgement on
    a, b = (ZenoQubit(**{**base, 'eps': 0.05, 'coherence': c}) for c in (0.0, 1.0))
    _same(a, b, schedules=(1,))
    p, q = a.path_probs(all_paths(4), W), b.path_probs(all_paths(4), W)
    assert max(abs(p[k] - q[k]) for k in p) > 0.01


def test_square_root_povm_matches_an_explicit_state_vector():
    m = ZenoQubit(discount=True, **{**OFF, 'theta': 1.2, 'eps': 0.04, 'beta': 0.03, 'coherence': 1.0})
    sx, kraus = np.array([[0, 1], [1, 0]]), {0: np.diag(np.sqrt([0.96, 0.04])), 1: np.diag(np.sqrt([0.04, 0.96]))}
    w = W / W.sum()
    for answers in ((0, 0, 0), (0, 1, 0), (1, 1, 1)):
        psi = np.array([1, 0], complex)
        for b, a in zip(w.reshape(3, -1), answers):  # exp(-i sigma_x B), then the judgement
            B = 1.2 * (b * np.exp(-0.03 * np.arange(4) ** 2)).sum()
            psi = kraus[a] @ (np.cos(B) * np.eye(2) - 1j * np.sin(B) * sx) @ psi
        assert m.path_probs([(3, answers)], W)[3, answers] == pytest.approx(np.vdot(psi, psi).real, abs=1e-12)


def test_collapse_with_misreport_is_a_classical_hidden_chain_and_contains_the_published_formula():
    th, eps, beta = 1.2, 0.02, 0.03
    m = ZenoQubit(discount=True, **{**OFF, 'theta': th, 'eps': eps, 'beta': beta})
    w = W / W.sum()
    for J in (1, 2, 3, 6, 12):
        alpha = np.array([1.0, 0.0])  # forward algorithm of a classical hidden Markov chain
        for b in w.reshape(J, -1):
            s = np.sin(th * (b * np.exp(-beta * np.arange(len(b)) ** 2)).sum()) ** 2
            alpha = np.array([[1 - s, s], [s, 1 - s]]) @ alpha * [1 - eps, eps]
        p = m.path_probs([(J, (0,) * J)], W)[J, (0,) * J]
        assert p == pytest.approx(alpha.sum(), abs=1e-12)
        f = published_survival((12 // J,) * J, th, beta, eps, W) / (1 - eps)  # the formula also counts the initial judgement
        assert 0 <= p - f + 1e-12 < 0.005  # it drops the terms of higher order


def test_published_bayes_factors_are_reproduced_from_the_published_parameters():
    w = np.array(ORIGINAL['strength'])
    for e, published in ((1, 3.4e5), (2, 3.2e3)):
        p, recs, sse = ORIGINAL[e], [r for r in load_zeno_judgements() if r['experiment'] == e], {}
        for classical in (False, True):
            sse[classical] = 0.0
            for J in (1, 2, 3, 4, 6, 12):
                y = np.mean([1 - max(r['answers']) for r in recs if r['judgements'] == J])
                f = published_survival((12 // J,) * J, p['alpha'] * w.sum(), p['beta'], p['eps'], w, classical=classical)
                sse[classical] += (f - y) ** 2
        assert 0.5 < (sse[True] / sse[False]) ** 3 / published < 2          # the published parameters are rounded


def test_the_published_formula_omits_an_interference_term_of_lower_order():
    b, w = 0.5, np.ones(2)
    cross = 2 * np.cos(b) ** 2 * np.sin(b) ** 2                              # two equal blocks
    for eps in (1e-3, 1e-5):
        q = ZenoQubit(**{**OFF, 'theta': 2 * b, 'eps': eps, 'coherence': 1.0}).path_probs([(2, (0, 0))], w)[2, (0, 0)]
        gap = published_survival((1, 1), 2 * b, 0.0, eps, w) / (1 - eps) - q
        assert gap == pytest.approx(cross * np.sqrt(eps), rel=0.05)


def test_bayesian_switch_follows_the_published_curve_at_every_time():
    m = BayesianSwitch(discount=True, **{**OFF, 'theta': 1.1, 'beta': 0.02, 'eps': 0.0})
    for J in (1, 3, 12):  # without misreport, asking changes nothing
        assert m.path_probs([(J, (0,) * J)], W)[J, (0,) * J] == pytest.approx(
            published_survival((12,), 1.1, 0.02, 0.0, W, classical=True)
        )
    one = published_survival((12,), 1.1, 0.02, 0.03, W)
    assert published_survival((12,), 1.1, 0.02, 0.03, W, classical=True) == pytest.approx(one)


@pytest.mark.parametrize('M', ALL)
def test_quadrature_has_converged(M):
    opts = dict(eps=0.03, spread=0.8, response_sd=1.0)
    _same(M(**opts), M(nodes=401, **opts), schedules=(1, 4, 12), tol=1e-4)

    class Fine(M):
        RESPONSE_NODES = 161

    for sd in (1.0, 3.0):
        opts['response_sd'] = sd
        _same(M(**opts), Fine(**opts), schedules=(1, 4, 12), tol=5e-4)
    tiny = M(**{**OFF, 'eps': 0.03, 'spread': 1e-3, 'response_sd': 1e-3})  # no differences: the limit of small ones
    _same(tiny, M(**{**OFF, 'eps': 0.03}), tol=1e-4)


def test_data_summaries_agree_with_sums_over_paths():
    c = path_counts(load_zeno_judgements(), 1)
    n = sum(c.values())
    m = PooledResetChain(discount=True, eps=0.02, spread=0.5, response_sd=0.5)
    for g in (first_judgement_counts, survival_counts, last_answer_counts, first_switch_counts):
        assert sum(g(c).values()) == n
    full = m.path_probs(all_paths(4), W)
    p = _marginal(m, [(4, 'last', 0), (4, 'last', 1), (4, 'other'), (4, (0,) * 4)], W)
    assert p[4, 'last', 1] == pytest.approx(sum(v for k, v in full.items() if k[1][-1])) and p[4, 'last', 0] + p[
        4, 'last', 1
    ] == pytest.approx(1)
    assert p[4, 'other'] == pytest.approx(1 - full[4, (0,) * 4])
    q = m.path_probs(first_switch_counts({(4, (0, 1, 0, 1)): 1}), W)
    assert list(q.values())[0] == pytest.approx(sum(v for k, v in full.items() if k[1][:2] == (0, 1)))
    nxt = next_answer_probs(m, (0, 1, 1, 0), W)
    assert np.prod([x if a else 1 - x for x, a in zip(nxt, (0, 1, 1, 0))]) == pytest.approx(full[4, (0, 1, 1, 0)])


def test_fit_published_recovers_known_parameters():
    rates = {b: published_survival(b, 1.4, 0.03, 0.02, W) for b in ((1,), (2,), (3,), (4,), (6,), (12,))}
    f = fit_published(rates, W)
    assert f['theta'] == pytest.approx(1.4, abs=0.02) and f['beta'] == pytest.approx(0.03, abs=0.003) and f['r2'] > 0.999


def test_real_data_ranking_depends_on_the_outcome():
    """Whole sequences favour the reset chain; up to the first switch the original model is level or slightly ahead."""
    c = path_counts(load_zeno_judgements(), 1)
    w = EVIDENCE_STRENGTH[1]
    f = {
        o: (
            fit_zeno(PooledResetChain, g(c), w, True, free=('eps',)),
            fit_zeno(ZenoQubit, g(c), w, True, free=('eps',), fixed={'coherence': 1.0}),
        )
        for o, g in (('all', dict), ('first', first_switch_counts))
    }
    assert f['all'][1].aic - f['all'][0].aic > 20
    assert abs(f['first'][1].loglik - f['first'][0].loglik) < 3
    old = fit_zeno(PooledResetChain, c, w)
    assert old.loglik == pytest.approx(-541.80, abs=0.02) and old.k == 3


def test_simulated_person_differences_are_found_only_when_present():
    rng, people = np.random.default_rng(0), {2: 400, 6: 400, 12: 400}
    gain = []
    for sd in (0.0, 0.8):
        true = ZenoQubit(**{**OFF, 'theta': 1.2, 'eps': 0.01, 'coherence': 1.0, 'spread': sd})
        c = simulate_paths(true, people, W, rng)
        a, b = (
            fit_zeno(
                ZenoQubit, c, W, free=f, fixed={'coherence': 1.0}, polish=False, starts=[dict(theta=1.0, eps=0.03, spread=0.3)]
            )
            for f in (('eps',), ('eps', 'spread'))
        )
        gain.append(a.aic - b.aic)
    assert gain[0] < 4 and gain[1] > 10
