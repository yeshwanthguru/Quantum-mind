"""Planning questions with a possibly wrong model of the person."""
import itertools

import numpy as np
import pytest

from quantum_mind.applications.ask_planning import (ASK, COMMIT_NO, COMMIT_YES, WAIT, Costs, DephasedQubit, HistoryTree, disagreement,
                                                    expected_cost, largest_tv, plan, policy_tv, regret_bound, rule_policy)
from quantum_mind.families.dynamics.paths import MarkovSwitching, ResetChain, WeakMeasurementQubit, all_paths

W = np.linspace(1, 2, 12)
COSTS = Costs.grid([(1, 0.25), (1, 1), (0.25, 1)], (0, 0.02, 0.1), (0, 0.1))
CHAIN = ResetChain(rate=1.2, shape=2.0, back=0.05)
QUBIT = WeakMeasurementQubit(theta=1.2, spread=0.3, eps=0.05)


@pytest.mark.parametrize('forced', [False, True])
def test_joint_is_a_distribution_and_consistent_across_levels(forced):
    tree = HistoryTree((3, 6, 9), forced=forced)
    for m in (CHAIN, QUBIT):
        j = tree.joint(m, W)
        assert j[0].sum() == pytest.approx(1)
        for a, b in zip(j, j[1:]):
            skip, ask = tree._children(b)
            np.testing.assert_allclose(ask.sum(1), a.sum(1), atol=1e-9)
            if not forced:
                np.testing.assert_allclose(skip, a, atol=1e-12)


def _by_hand(tree, policy, model, costs, c):
    """Cost of one situation by following every answer sequence with plain Python."""
    def go(i, h, asked, answers):
        code = policy[i][h, c]
        if code <= COMMIT_YES:
            p = model.path_probs([(asked + (12,), answers + (f,)) for f in (0, 1)], W)
            wrong = [costs.false_yes[c], 0.0] if code == COMMIT_YES else [0.0, costs.false_no[c]]
            spent = costs.delay[c] * tree.share[i] + costs.ask[c] * len(asked)
            return sum(p[asked + (12,), answers + (f,)] * (wrong[f] + spent) for f in (0, 1))
        if code == WAIT:
            return go(i + 1, 3 * h, asked, answers)
        return sum(go(i + 1, 3 * h + 1 + a, asked + (tree.times[i],), answers + (a,)) for a in (0, 1))
    return go(0, 0, (), ())


def test_expected_cost_matches_direct_enumeration_and_plan_is_optimal():
    tree = HistoryTree((4, 8))
    p, q = tree.joint(QUBIT, W), tree.joint(CHAIN, W)
    best, value = plan(tree, p, COSTS)
    np.testing.assert_allclose(expected_cost(tree, best, p, COSTS), value, atol=1e-12)
    wrong, _ = plan(tree, q, COSTS)
    for c in (0, 7, 16):
        assert _by_hand(tree, wrong, QUBIT, COSTS, c) == pytest.approx(expected_cost(tree, wrong, p, COSTS)[c], abs=1e-9)
    lowest = np.full(len(COSTS), np.inf)                      # every policy of a one-question tree
    small = HistoryTree((6,))
    p = small.joint(QUBIT, W)
    for first, a, b, d in itertools.product((COMMIT_NO, COMMIT_YES, WAIT, ASK), (0, 1), (0, 1), (0, 1)):
        pol = [np.full((1, len(COSTS)), first), np.tile([[a], [b], [d]], (1, len(COSTS)))]
        lowest = np.minimum(lowest, expected_cost(small, pol, p, COSTS))
    np.testing.assert_allclose(plan(small, p, COSTS)[1], lowest, atol=1e-12)


def test_forced_cost_counts_later_questions():
    tree = HistoryTree((6,), forced=True)
    j = tree.joint(CHAIN, W)
    asked = CHAIN.path_probs(all_paths(2), W)
    assert j[0][0, 1] == pytest.approx(asked[2, (0, 1)] + asked[2, (1, 1)])
    assert plan(tree, j, COSTS)[0][0].max() <= ASK and WAIT not in plan(tree, j, COSTS)[0][0]


def test_regret_is_not_negative_and_within_the_bound():
    tree = HistoryTree((2, 4, 6, 8, 10))
    joints = [tree.joint(m, W) for m in (CHAIN, QUBIT, MarkovSwitching())]
    for p, q in itertools.permutations(joints, 2):
        best, v = plan(tree, p, COSTS)
        pol, _ = plan(tree, q, COSTS)
        regret = expected_cost(tree, pol, p, COSTS) - v
        assert regret.min() > -1e-12
        assert np.all(regret <= regret_bound(tree, pol, best, p, q, COSTS) + 1e-12)
        assert policy_tv(tree, pol, p, q).max() <= largest_tv(tree, p, q) + 1e-12
        assert np.all(regret[disagreement(tree, pol, best, p) == 0] < 1e-12)
        assert np.all(disagreement(tree, pol, best, p) <= 1 + 1e-9)


def test_dephased_qubit_is_the_qubit_when_answers_are_exact_and_differs_otherwise():
    tree = HistoryTree((4, 8))
    a, b = (tree.joint(M(theta=1.3, spread=0.4, eps=0.0), W) for M in (WeakMeasurementQubit, DephasedQubit))
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, atol=1e-12)
    a, b = (tree.joint(M(theta=1.3, spread=0.4, eps=0.2), W) for M in (WeakMeasurementQubit, DephasedQubit))
    assert largest_tv(tree, a, b) > 0.01
    assert b[0].sum() == pytest.approx(1)


def test_rules_and_validation():
    tree = HistoryTree((4, 8))
    j = tree.joint(CHAIN, W)
    p = CHAIN.path_probs(all_paths(3), W)
    one = Costs(1, 1, 0.1, 0)
    last = sum(v for (_, a), v in p.items() if a[1] != a[2])
    assert expected_cost(tree, rule_policy(tree, (4, 8)), j, one)[0] == pytest.approx(last + 0.2)
    first = sum(CHAIN.path_probs([((4, 12), (1, 0))], W).values()) + p[3, (0, 1, 0)] + p[3, (0, 0, 1)]
    asks = 1 + p[3, (0, 0, 0)] + p[3, (0, 0, 1)] + p[3, (0, 1, 0)] + p[3, (0, 1, 1)]
    assert expected_cost(tree, rule_policy(tree, (4, 8), 'first yes'), j, one)[0] == pytest.approx(first + 0.1 * asks)
    assert expected_cost(tree, rule_policy(tree, default=COMMIT_YES), j, one)[0] == pytest.approx(j[0][0, 0])
    for a, b in zip(rule_policy(tree, (8, 4)), rule_policy(tree, (4, 8))):
        np.testing.assert_array_equal(a, b)
    best = plan(tree, j, COSTS)[0]
    rule = rule_policy(tree, (4, 8))
    np.testing.assert_allclose(disagreement(tree, rule, best, j), disagreement(tree, best, rule, j))
    for bad in (lambda: HistoryTree((4, 4)), lambda: HistoryTree((12,)), lambda: rule_policy(tree, (5,)),
                lambda: rule_policy(tree, (4,), 'x'), lambda: Costs(1, 1, -1, 0), lambda: Costs(1, 1, np.nan, 0),
                lambda: rule_policy(HistoryTree((4, 8), forced=True), (8,))):
        with pytest.raises(ValueError):
            bad()
