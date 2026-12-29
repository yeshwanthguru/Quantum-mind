"""Path-level judgement models, study designs that separate them, reactive asking and the contextuality diagnostic."""
import numpy as np
import pytest

from quantum_mind.applications.reactive_asking import ReactiveQuestion, estimate_shift
from quantum_mind.data.privacy_order import load_privacy_order, order_counts
from quantum_mind.data.zeno_judgements import EVIDENCE_STRENGTH, load_zeno_judgements, path_counts, switch_counts
from quantum_mind.evaluation import order_contextuality
from quantum_mind.families.dynamics.paths import (PATH_MODELS, BoundedRotationQubit, CommitmentAccumulator, GainLossAccumulator,
                                                  MarkovSwitching, ResetChain,
                                                  UndisturbedAccumulator, VariableCommitmentAccumulator, WeakMeasurementQubit,
                                                  all_paths, disturbance_test, fit_paths, simulate_paths)
from quantum_mind.study.discrimination import (candidate_schedules, discrimination, kl_by_schedule, optimal_design, people_needed,
                                               round_allocation, schedule_probs)

W = np.ones(12)


@pytest.mark.parametrize('M', PATH_MODELS + [VariableCommitmentAccumulator])
def test_path_probabilities_sum_to_one(M):
    for discount in (False, True):
        m = M(discount=discount, grid=60)
        for s in (1, 3, 6, (2, 5, 12), (12,)):
            p = np.array(list(m.path_probs(all_paths(s), W).values()))
            assert p.min() >= 0 and p.sum() == pytest.approx(1, abs=1e-9)
        a, b = m.path_probs(all_paths(3), W), m.path_probs(all_paths((4, 8, 12)), W)      # the same schedule, written two ways
        assert np.allclose(list(a.values()), list(b.values()))
    with pytest.raises(ValueError):
        M(nonsense=1)
    for bad in (5, (3, 3), (0, 12), (4, 13)):
        with pytest.raises(ValueError):
            M().path_probs([(bad, (0,) * (len(bad) if isinstance(bad, tuple) else bad))], W)


def test_qubit_matches_closed_forms():
    m = WeakMeasurementQubit(theta=0.8, spread=1e-3, eps=0.0)
    assert m.path_probs([(1, (1,))], W)[1, (1,)] == pytest.approx(np.sin(0.8) ** 2, abs=1e-5)
    assert m.path_probs([(4, (0,) * 4)], W)[4, (0,) * 4] == pytest.approx(np.cos(0.2) ** 8, abs=1e-5)    # Zeno survival
    k = WeakMeasurementQubit(theta=0.8, spread=1e-3, eps=0.5)                       # an uninformative judgement: coin flips
    assert np.allclose(list(k.path_probs(all_paths(3), W).values()), 1 / 8)


def _last(m, schedules):
    return {s: v[1] for s, v in schedule_probs(m, schedules, W, 'last').items()}


def test_disturbance_is_present_only_in_the_models_that_claim_it():
    early = [(12,), (2, 4, 6, 8, 10, 12)]
    u = _last(UndisturbedAccumulator(grid=200), early)
    assert u[early[0]] == pytest.approx(u[early[1]], abs=0.004)                     # grid error only
    for M, p in ((CommitmentAccumulator, dict(kappa=0.3)), (GainLossAccumulator, dict(lam=0.3)), (WeakMeasurementQubit, {}),
                 (BoundedRotationQubit, {})):
        v = _last(M(**p), early)
        assert v[early[0]] - v[early[1]] > 0.02, M.name
    # ablations: the classical disturbance models contain the undisturbed one
    base = UndisturbedAccumulator().path_probs(all_paths(4), W)
    for m in (CommitmentAccumulator(kappa=0.0), GainLossAccumulator(lam=0.0)):
        p = m.path_probs(all_paths(4), W)
        assert max(abs(p[k] - base[k]) for k in base) < 1e-9
    p, q = VariableCommitmentAccumulator(kappa_sd=1e-3).path_probs(all_paths(4), W), CommitmentAccumulator().path_probs(all_paths(4), W)
    assert max(abs(p[k] - q[k]) for k in q) < 1e-3


def test_chains_nest_the_projective_qubit_and_the_undisturbed_case():
    e = 1 / 6                                                                       # evidence per block of six questions
    m = ResetChain(rate=0.9, shape=2.0, back=0.1)
    up = 1 - np.exp(-(0.9 * e) ** 2)
    assert m.path_probs([(6, (0, 0, 1, 1, 0, 0))], W)[6, (0, 0, 1, 1, 0, 0)] == pytest.approx((1 - up) ** 3 * up * 0.9 * 0.1)
    # a projective qubit is a two-state chain: small angles give shape 2 on sequences without returns
    q = WeakMeasurementQubit(theta=0.3, spread=1e-3, eps=0.0).path_probs(all_paths(4), W)
    c = ResetChain(rate=0.3, shape=2.0, back=np.sin(0.075) ** 2).path_probs(all_paths(4), W)
    assert max(abs(q[k] - c[k]) for k in q) < 1e-4
    # constant rates: the share of "yes" does not depend on the schedule
    u = _last(MarkovSwitching(up=0.6, down=0.3), [(12,), (2, 7, 12), tuple(range(1, 13))])
    assert np.ptp(list(u.values())) < 1e-12
    assert u[(12,)] == pytest.approx(0.6 / 0.9 * (1 - np.exp(-0.9)))


def test_fixed_parameters_give_nested_fits():
    c = path_counts(load_zeno_judgements(), 1)
    full, nested = fit_paths(ResetChain, c, EVIDENCE_STRENGTH[1]), fit_paths(ResetChain, c, EVIDENCE_STRENGTH[1], fixed={'shape': 1.0})
    assert nested.k == full.k - 1 and nested.model.params['shape'] == 1.0 and full.loglik >= nested.loglik - 1e-3
    assert full.loglik - nested.loglik < 1.92                                       # no slowing of the switch by questions
    qubit = fit_paths(WeakMeasurementQubit, c, EVIDENCE_STRENGTH[1], discount=True)
    assert full.aic < qubit.aic - 10
    with pytest.raises(ValueError):
        fit_paths(ResetChain, c, W, fixed={'nope': 1})


def test_grid_is_fine_enough():
    for M in (UndisturbedAccumulator, CommitmentAccumulator, GainLossAccumulator):
        a, b = (M(grid=g).path_probs(all_paths(6), W) for g in (100, 300))
        assert max(abs(a[k] - b[k]) for k in a) < 0.006


def test_fit_recovers_the_generating_family_on_simulated_data():
    truth = BoundedRotationQubit(theta=0.8, spread=0.9, eps=0.02)
    c = simulate_paths(truth, {J: 1500 for J in (1, 2, 3, 6)}, W, rng=0)
    f = fit_paths(BoundedRotationQubit, c, W, starts=[{}])
    assert abs(f.model.params['theta'] - 0.8) < 0.08 and abs(f.model.params['eps'] - 0.02) < 0.02
    assert f.loglik >= truth.loglik(c, W) - 0.05 and f.n == 6000 and f.aic < f.bic
    assert f.aic < fit_paths(WeakMeasurementQubit, c, W, starts=[{}]).aic - 10


def test_bundled_paths_agree_with_the_final_answers():
    recs = load_zeno_judgements()
    assert all(len(r['answers']) == r['judgements'] and r['answers'][-1] == r['guilty'] for r in recs)
    for e in (1, 2):
        c = path_counts(recs, e)
        assert sum(n for (J, a), n in c.items() if J == 6 and a[-1]) == switch_counts(recs, e)['J=6'][0]
        assert len(EVIDENCE_STRENGTH[e]) == 12
    assert sum(path_counts(recs).values()) == 940


def test_disturbance_test_finds_an_effect_and_keeps_its_level():
    def people(m, n, rng):
        return [k for k, c in simulate_paths(m, {J: n for J in (1, 2, 4, 12)}, W, rng).items() for _ in range(c)]
    r = disturbance_test([people(CommitmentAccumulator(kappa=0.8), 400, 0)], permutations=1000, rng=0)
    assert min(v['holm_p'] for v in r.values()) < 0.01 and sorted(r) == [3, 6, 12]
    null = UndisturbedAccumulator(grid=60)
    hits = [min(v['holm_p'] for v in disturbance_test([people(null, 60, s)], permutations=400, rng=s).values()) < 0.05 for s in range(60)]
    assert np.mean(hits) < 0.15


def test_design_beats_equal_shares_and_respects_its_bound():
    a, b = ResetChain(), WeakMeasurementQubit(theta=0.9, spread=0.3, eps=0.02, nodes=31)
    comparisons = [(a, b), (b, a)]
    assert len(candidate_schedules(12, 2)) == 1 + 11 + 3
    sched = candidate_schedules(12, 2, regular=(4, 6))
    assert all(s[-1] == 12 for s in sched)
    r = optimal_design(comparisons, W, sched, max_iter=12)
    assert sum(r.allocation.values()) == pytest.approx(1) and 0 < r.value <= r.bound * (1 + 1e-6) and r.efficiency > 0.8
    equal = {(12,): 1 / 3, (6, 12): 1 / 3, (4, 8, 12): 1 / 3}
    assert r.value > min(discrimination(m, R, W, equal)[0] for m, R in comparisons)
    # last answers only can never carry more than whole sequences
    near = discrimination(a, b, W, equal)[1]
    assert np.all(kl_by_schedule(a, near, list(equal), W, 'last') <= kl_by_schedule(a, near, list(equal), W) + 1e-12)
    # control: a family cannot be told apart from itself
    assert discrimination(a, a, W, equal)[0] < 1e-6
    assert people_needed(a, a, W, equal) == np.inf
    n = people_needed(a, near, W, equal)
    assert 10 < n < 1e5 and people_needed(a, near, W, equal, 0.99) > n
    al = round_allocation(r.allocation, 500)
    assert sum(al.values()) == 500
    with pytest.raises(ValueError):
        schedule_probs(a, [(12,)], W, 'first')


def test_reactive_question_splits_value_and_reduces_to_passive():
    C = [[0, 4], [4, 0]]
    q0 = ReactiveQuestion(C, ask_cost=0.2)
    v = q0.value(0.5)
    assert v.information == pytest.approx(2 - 0.4) and v.change == pytest.approx(0) and v.total == pytest.approx(1.4)
    p = np.linspace(0.02, 0.98, 25)
    for up, down in ((0.3, 0.0), (0.0, 0.3), (0.2, 0.2)):
        q = ReactiveQuestion(C, up=up, down=down, ask_cost=0.2)
        for b in p:
            assert q.value(b).total == pytest.approx(q.realised_cost(b, False) - q.realised_cost(b, True), abs=1e-12)
            assert q.realised_cost(b, q.should_ask(b)) <= q.realised_cost(b, q0.should_ask(b), q0) + 1e-12
    with pytest.raises(ValueError):
        ReactiveQuestion(C, up=1.2)


def test_estimate_shift_recovers_the_truth_and_the_null():
    rng = np.random.default_rng(0)
    for up, down in ((0.25, 0.05), (0.0, 0.0)):
        p, n = 0.6, 40000
        s = rng.random(n) < p
        ans = np.where(s, rng.random(n) < 0.9, rng.random(n) < 0.1)
        end = np.where(s, rng.random(n) >= down, rng.random(n) < up)
        asked = [[np.sum((ans == a) & (end == b)) for b in (0, 1)] for a in (0, 1)]
        e = estimate_shift(asked, [n * (1 - p), n * p])
        assert abs(e['up'] - up) < 0.03 and abs(e['down'] - down) < 0.03 and abs(e['p_yes'] - p) < 0.02
    with pytest.raises(ValueError):
        estimate_shift([[1, 1], [1, 1]], [1, 1], hit=0.5, false_yes=0.5)


def test_order_contextuality_against_the_definition():
    # QQ holds exactly (P(yy)+P(nn) equal in both orders): noncontextual whatever the order effect
    r = order_contextuality({'AB': [40, 20, 30, 10], 'BA': [15, 35, 15, 35]}, rng=0)
    assert r['delta_c'] == pytest.approx(-r['direct_influence']) and not r['contextual']
    # same margins, different correlation: contextual
    r = order_contextuality({'AB': [45, 5, 5, 45], 'BA': [25, 25, 25, 25]}, rng=0)
    assert r['delta_c'] == pytest.approx(0.8) and r['contextual_supported']
    r = order_contextuality(order_counts(load_privacy_order()), rng=0)
    assert not r['contextual_supported']
    with pytest.raises(ValueError):
        order_contextuality({'AB': [1, 2, 3], 'BA': [1, 1, 1, 1]})


def test_evidence_strength_is_in_reading_order():
    # the spreadsheet lists the evidence alphabetically; block means published by the authors: 0.90, 0.98, 1.06, 1.07
    a, b = (np.array(EVIDENCE_STRENGTH[e]) / np.mean(EVIDENCE_STRENGTH[e]) for e in (1, 2))
    np.testing.assert_allclose(((a + b) / 2)[::3], [0.90, 0.98, 1.06, 1.07], atol=0.015)
