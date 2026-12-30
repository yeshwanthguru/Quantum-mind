r"""When to ask and when to act, planned with a model of the person that may be wrong.

A person receives evidence and holds a yes/no view that may move, also because they are asked. The robot may ask at some points, and must
commit to an action before the person's last answer, which decides whether the action was right. Any path model of
:mod:`quantum_mind.families.dynamics.paths` can play the person, the robot's model of the person, or both, so the cost of planning with
the wrong model is

.. math:: \text{regret} = J_P(\pi_Q) - \min_\pi J_P(\pi), \qquad \pi_Q = \arg\min_\pi J_Q(\pi),

with :math:`P` the person and :math:`Q` the robot's model. All quantities are exact: histories are enumerated and policies are found by
dynamic programming. The planning is classical whatever the model of the person.

**Bound.** For costs within a range :math:`R` and any policy, :math:`|J_P(\pi) - J_Q(\pi)| \le R\, \mathrm{TV}(P_\pi, Q_\pi)`, so

.. math:: \text{regret} \le R\,[\mathrm{TV}(P_{\pi_Q}, Q_{\pi_Q}) + \mathrm{TV}(P_{\pi^*}, Q_{\pi^*})].

This is the standard argument behind the simulation lemma of reinforcement learning (Kearns and Singh, 2002; see Lobel and Parr, 2024,
arXiv:2406.16249), not a new result.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ..families.dynamics.paths import WeakMeasurementQubit, all_paths

__all__ = ['DephasedQubit', 'HistoryTree', 'Costs', 'COMMIT_NO', 'COMMIT_YES', 'WAIT', 'ASK', 'plan', 'expected_cost', 'policy_tv',
           'largest_tv', 'disagreement', 'regret_bound', 'rule_policy']

#: Action codes of a policy.
COMMIT_NO, COMMIT_YES, WAIT, ASK = 0, 1, 2, 3


class DephasedQubit(WeakMeasurementQubit):
    """:class:`~quantum_mind.families.dynamics.paths.WeakMeasurementQubit` that loses its coherence after each answer (ablation).

    What remains is a classical hidden two-state chain with flip probability ``sin(theta * e) ** 2`` and answer error ``eps``. At
    ``eps = 0`` an answer already removes all coherence, and the two models are identical.
    """
    name = 'Qubit without coherence'
    kind = 'classical (dephased)'

    def _evolve(self, state, e, m):
        flip = np.sin(self._angles(e)) ** 2
        no, yes = state[..., 0], state[..., 1]
        return np.stack([no * (1 - flip) + yes * flip, no * flip + yes * (1 - flip)], axis=-1)

    def _answer(self, state, a):
        g, b = 1 - self.params['eps'], self.params['eps']
        return state * (np.array([b, g]) if a else np.array([g, b]))

    def _mass(self, state):
        return state.sum(-1)


@dataclass(frozen=True)
class Costs:
    """Costs of several situations at once; every field is an array of the same length.

    Parameters
    ----------
    false_yes, false_no : array_like
        Committing to "yes" when the last answer is "no", and the reverse.
    ask : array_like
        Each question.
    delay : array_like
        Waiting through all the evidence; a commitment after a share ``s`` of it costs ``s * delay``.
    """
    false_yes: np.ndarray
    false_no: np.ndarray
    ask: np.ndarray
    delay: np.ndarray

    def __post_init__(self):
        a = np.broadcast_arrays(*[np.atleast_1d(np.asarray(getattr(self, k), float)) for k in ('false_yes', 'false_no', 'ask', 'delay')])
        for k, v in zip(('false_yes', 'false_no', 'ask', 'delay'), a):
            if v.ndim != 1 or not np.all(np.isfinite(v)) or np.any(v < 0):
                raise ValueError('%s must be finite and not negative' % k)
            object.__setattr__(self, k, v)

    @classmethod
    def grid(cls, errors, ask, delay):
        """Every combination of ``(false_yes, false_no)`` pairs, question costs and delay costs."""
        rows = [(*e, a, d) for e in errors for a in ask for d in delay]
        return cls(*np.array(rows, float).T)

    def __len__(self):
        return len(self.ask)


class HistoryTree:
    """All histories of a robot that may ask at given times.

    Parameters
    ----------
    times : sequence of int
        Pieces of evidence after which the robot can ask.
    horizon : int
        Piece after which the person gives the answer that decides the outcome.
    forced : bool
        The person is asked at every time whatever the robot does, and the robot only chooses when to commit. This is the situation
        of recorded data. Otherwise the robot chooses each question, and stops asking once it has committed.

    Notes
    -----
    Level ``i`` holds the histories up to ``times[i - 1]`` (level 0 is the start). The children of history ``h`` are ``3 h`` (not
    asked), ``3 h + 1`` ("no") and ``3 h + 2`` ("yes"), or ``2 h`` and ``2 h + 1`` if ``forced``.
    """

    def __init__(self, times, horizon=12, forced=False):
        self.times, self.horizon, self.forced = tuple(int(t) for t in times), int(horizon), bool(forced)
        if any(b <= a for a, b in zip((0,) + self.times, self.times + (self.horizon,))):
            raise ValueError('times must increase from 1 to below the horizon')
        self.branch = 2 if forced else 3
        self.share = np.array((0,) + self.times) / self.horizon

    def joint(self, model, weights):
        """``[array (histories, 2)]`` by level: probability of the history's answers and of each last answer.

        If not ``forced``, the last answer is the one given when no question follows the history.
        """
        n = len(self.times)
        if self.forced:
            s = self.times + (self.horizon,)
            p = model.path_probs(all_paths(s), weights)
            full = np.array([p[k] for k in all_paths(s)]).reshape((2,) * (n + 1))
            return [full.sum(axis=tuple(range(i, n))).reshape(2 ** i, 2) for i in range(n + 1)]
        paths = [k for j in range(n + 1) for s in combinations(self.times, j) for k in all_paths(s + (self.horizon,))]
        p = model.path_probs(paths, weights)
        out = [np.empty((3 ** i, 2)) for i in range(n + 1)]
        for i in range(n + 1):
            for h in range(3 ** i):
                d = [(h // 3 ** (i - 1 - k)) % 3 for k in range(i)]
                s = tuple(t for t, x in zip(self.times, d) if x) + (self.horizon,)
                a = tuple(x - 1 for x in d if x)
                out[i][h] = p[s, a + (0,)], p[s, a + (1,)]
        return out

    def _children(self, v):
        """Values of the children, ``(not asked or None, asked)``, for an array over the next level."""
        v = v.reshape((-1, self.branch) + v.shape[1:])
        return (None, v[:, 0] + v[:, 1]) if self.forced else (v[:, 0], v[:, 1] + v[:, 2])

    def _pass(self, reach, code):
        """Which histories of the next level are reached."""
        ask = reach & (code == ASK)
        parts = [ask, ask] if self.forced else [reach & (code == WAIT), ask, ask]
        return np.stack(parts, axis=1).reshape((-1,) + reach.shape[1:])

    def walk(self, policy):
        """Yield ``(level, reached, code)`` for a policy (boolean and integer arrays, histories by situations)."""
        reach = np.ones((1, policy[0].shape[1]), bool)
        for i, code in enumerate(policy):
            yield i, reach, code
            if i + 1 < len(policy):
                reach = self._pass(reach, code)


def plan(tree, joint, costs):
    """Best policy under a model, by dynamic programming.

    Returns
    -------
    policy : list of ndarray
        Action codes by level, histories by situations.
    value : ndarray
        Expected cost the model promises in each situation.
    """
    policy, nxt = [], None
    for i in range(len(joint) - 1, -1, -1):
        j = joint[i][:, :, None]
        late = j.sum(1) * (tree.share[i] * costs.delay)
        options = [j[:, 1] * costs.false_no + late, j[:, 0] * costs.false_yes + late]
        if nxt is not None:
            skip, ask = tree._children(nxt)
            never = np.full_like(options[0], np.inf)
            options += [never if skip is None else skip, ask + j.sum(1) * costs.ask]
        table = np.stack(options)
        policy.append(table.argmin(0))
        nxt = table.min(0)
    assert nxt is not None
    return policy[::-1], nxt[0]


def expected_cost(tree, policy, joint, costs):
    """Expected cost of a policy when ``joint`` describes the person."""
    out = np.zeros(len(costs))
    for i, reach, code in tree.walk(policy):
        j = joint[i][:, :, None]
        mass = j.sum(1)
        cost = np.where(code == COMMIT_YES, j[:, 0] * costs.false_yes, j[:, 1] * costs.false_no) + mass * tree.share[i] * costs.delay
        out += np.where(reach & (code <= COMMIT_YES), cost, 0).sum(0) + np.where(reach & (code == ASK), mass * costs.ask, 0).sum(0)
    return out


def policy_tv(tree, policy, joint, other):
    """Total variation distance between two people under the same policy, over what the robot sees and the last answer."""
    out = np.zeros(policy[0].shape[1])
    for i, reach, code in tree.walk(policy):
        out += np.where(reach & (code <= COMMIT_YES), np.abs(joint[i] - other[i]).sum(1)[:, None] / 2, 0).sum(0)
    return out


def largest_tv(tree, joint, other):
    """Largest :func:`policy_tv` over all policies: how different two people can be made to look by asking."""
    v = None
    for p, q in zip(joint[::-1], other[::-1]):
        here = np.abs(p - q).sum(1) / 2
        if v is not None:
            skip, ask = tree._children(v)
            here = np.maximum(here, ask if skip is None else np.maximum(skip, ask))
        v = here
    assert v is not None
    return float(v[0])


def disagreement(tree, policy, other, joint):
    """Probability that two policies choose a different action at some point."""
    n = max(policy[0].shape[1], other[0].shape[1])                    # a policy with one situation is used in all of them
    out, reach = np.zeros(n), np.ones((1, n), bool)
    for i, (a, b) in enumerate(zip(policy, other)):
        out += np.where(reach & (a != b), joint[i].sum(1)[:, None], 0).sum(0)
        if i + 1 < len(policy):
            reach = tree._pass(reach & (a == b), a)
    return out


def regret_bound(tree, policy, best, joint, model, costs):
    """Upper bound on the regret of ``policy`` against ``best`` (see the module notes)."""
    span = np.maximum(costs.false_yes, costs.false_no) + len(tree.times) * costs.ask + tree.share[-1] * costs.delay
    return span * (policy_tv(tree, policy, joint, model) + policy_tv(tree, best, joint, model))


def rule_policy(tree, asks=(), kind='last', default=COMMIT_NO):
    """Policy of a simple rule that uses no model.

    Parameters
    ----------
    asks : sequence of int
        Times at which to ask, in any order; the commitment follows the last one. Empty: commit to ``default`` at the start.
    kind : {'last', 'first yes'}
        Commit to the last answer, or commit to "yes" at the first "yes" and to "no" if none came.

    Examples
    --------
    >>> tree = HistoryTree((6,))
    >>> [p[:, 0].tolist() for p in rule_policy(tree, (6,))]
    [[3], [0, 0, 1]]
    """
    if kind not in ('last', 'first yes'):
        raise ValueError("kind must be 'last' or 'first yes'")
    asks = tuple(sorted(asks))
    if not set(asks) <= set(tree.times) or (tree.forced and asks != tree.times[:len(asks)]):
        raise ValueError('the rule asks at a time that the tree does not allow')
    end = tree.times.index(asks[-1]) + 1 if asks else 0
    out = []
    for i in range(len(tree.times) + 1):
        code = np.full(tree.branch ** i, COMMIT_NO)
        yes = np.arange(tree.branch ** i) % tree.branch == tree.branch - 1
        if i >= end:
            code[:] = default
            if asks:
                code[yes], code[~yes] = COMMIT_YES, COMMIT_NO
        else:
            code[:] = ASK if tree.times[i] in asks else WAIT
            if kind == 'first yes' and i:
                code[yes] = COMMIT_YES
        out.append(code[:, None])
    return out
