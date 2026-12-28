r"""Study designs that tell judgement models apart: when to ask, and how many people to give each schedule.

A design gives a share :math:`w_s` of the people to each question schedule :math:`s` (the pieces of evidence after which a
person is asked). If model :math:`m` is true, the evidence per person against a rival family :math:`r` is

.. math:: D_{m \to r}(w) = \min_{\theta_r} \sum_s w_s\, \mathrm{KL}\bigl(P_m(\cdot \mid s)\,\|\,P_r(\cdot \mid s, \theta_r)\bigr),

the expected log-likelihood ratio per person after the rival has been refitted as well as it can be (T-optimality,
Atkinson and Fedorov, 1975; the KL form is due to López-Fidalgo, Tommasi and Trandafir, 2007).
:func:`optimal_design` maximises the smallest :math:`D` over the comparisons asked for, by cutting planes: a linear program
over :math:`w` alternates with a refit of each rival. The criterion is standard; it is applied here to
:mod:`quantum_mind.families.dynamics.paths`.

The result is only locally optimal: it depends on the parameters assumed for the true models. Check it at others with
:func:`discrimination`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.stats import norm

from ..families.dynamics.paths import all_paths

__all__ = ['candidate_schedules', 'schedule_probs', 'kl_by_schedule', 'discrimination', 'optimal_design', 'DesignResult',
           'round_allocation', 'people_needed']


def candidate_schedules(pieces=12, max_questions=3, regular=(4, 6, 12)):
    """Schedules that end after all the evidence: every one with up to ``max_questions``, and equally spaced ones
    (each ``J`` in ``regular`` that divides ``pieces``)."""
    out = [c + (pieces,) for k in range(max_questions) for c in combinations(range(1, pieces), k)]
    for J in regular:
        if pieces % J:
            continue
        s = tuple(range(pieces // J, pieces + 1, pieces // J))
        if s not in out:
            out.append(s)
    return out


def schedule_probs(model, schedules, weights, answers='all'):
    """``{schedule: array of outcome probabilities}``; ``answers='last'`` keeps only the last answer."""
    if answers not in ('all', 'last'):
        raise ValueError("answers must be 'all' or 'last'")
    keys = {s: all_paths(s) for s in schedules}
    pr = model.path_probs([k for v in keys.values() for k in v], weights)
    out = {}
    for s, ks in keys.items():
        p = np.array([pr[k] for k in ks])
        out[s] = p if answers == 'all' else np.array([p[::2].sum(), p[1::2].sum()])
    return out


def _kl(p, q):
    ok = p > 0
    return float(np.sum(p[ok] * np.log(p[ok] / np.maximum(q[ok], 1e-300))))


def kl_by_schedule(true, rival, schedules, weights, answers='all'):
    """Kullback-Leibler divergence of two fully specified models for each schedule."""
    p, q = (schedule_probs(m, schedules, weights, answers) for m in (true, rival))
    return np.array([_kl(p[s], q[s]) for s in schedules])


def discrimination(true, rival, weights, allocation, answers='all', starts=None, maxiter=400):
    """Evidence per person against the best-fitting member of a rival family.

    Parameters
    ----------
    true : PathModel
        The model assumed to be true.
    rival : PathModel
        A member of the rival family; its class, options and numerics are used, and its parameters are the first start.
    weights : array_like
        Strength of each piece of evidence.
    allocation : dict
        ``{schedule: share of people}``.
    answers : {'all', 'last'}
        Use whole answer sequences or only the last answer.
    starts : list of dict, optional
        Further starting parameters for the refit.

    Returns
    -------
    (float, PathModel)
        ``D`` in nats per person and the closest rival.
    """
    alloc = {s: v for s, v in allocation.items() if v > 1e-9}
    p = schedule_probs(true, list(alloc), weights, answers)
    cls = type(rival)

    def build(x):
        return cls(discount=rival.discount, nodes=rival.nodes, grid=rival.grid, **cls.from_free(x, rival.discount))

    def loss(x):
        q = schedule_probs(build(x), list(alloc), weights, answers)
        return sum(w * _kl(p[s], q[s]) for s, w in alloc.items())

    best = None
    for start in [rival.params, *(starts or [])]:
        r = minimize(loss, cls.to_free({**rival.params, **start}, rival.discount), method='Nelder-Mead',
                     options=dict(maxiter=maxiter, xatol=2e-3, fatol=1e-6))
        if best is None or r.fun < best.fun:
            best = r
    assert best is not None
    return max(float(best.fun), 0.0), build(best.x)


@dataclass
class DesignResult:
    """Result of :func:`optimal_design`: ``value`` is reached by ``allocation``, ``bound`` is an upper bound on any design."""
    allocation: dict
    value: float
    bound: float
    per_comparison: list = field(default_factory=list)
    iterations: int = 0

    @property
    def efficiency(self):
        """Share of the best possible value that is guaranteed to have been reached."""
        return self.value / self.bound if self.bound > 0 else 1.0


def optimal_design(comparisons, weights, schedules=None, answers='all', tol=0.05, max_iter=25, maxiter=250):
    """Allocation of people to schedules that maximises the smallest :func:`discrimination` over the comparisons.

    Parameters
    ----------
    comparisons : list of (PathModel, PathModel)
        Pairs of a true model and a member of the rival family to rule out (see
        :func:`discrimination`). Give both directions of a pair of models.
    weights : array_like
        Strength of each piece of evidence.
    schedules : list of tuple, optional
        Candidates; default :func:`candidate_schedules`.
    tol : float
        Stop when the value is within this fraction of the upper bound.

    Returns
    -------
    DesignResult
        The upper bound assumes that each refit found the closest rival.
    """
    schedules = schedules or candidate_schedules(len(weights))
    w = np.full(len(schedules), 1 / len(schedules))
    cuts: list = []
    last: dict = {}
    best = DesignResult({}, -1.0, np.inf)
    for it in range(1, max_iter + 1):
        alloc = {s: float(v) for s, v in zip(schedules, w) if v > 1e-6}
        values = []
        for i, (true, rival) in enumerate(comparisons):
            d, m = discrimination(true, rival, weights, alloc, answers, last.get(i), maxiter)
            values.append(d)
            last[i] = [m.params]                                    # also start the next refit from here
            cuts.append(kl_by_schedule(true, m, schedules, weights, answers))
        if min(values) > best.value:
            best = DesignResult(alloc, min(values), best.bound, values, it)
        # max t subject to cut . w >= t, w >= 0, sum w = 1; costs scaled for the solver
        A = np.array(cuts)
        scale = A.max()
        r = linprog(np.r_[np.zeros(len(w)), -1.0], A_ub=np.c_[-A / scale, np.ones(len(A))], b_ub=np.zeros(len(A)),
                    A_eq=[np.r_[np.ones(len(w)), 0.0]], b_eq=[1.0], bounds=[(0, None)] * len(w) + [(None, None)])
        if r.status != 0:
            raise RuntimeError('linear program failed: %s' % r.message)
        best.bound, best.iterations = min(best.bound, float(-r.fun * scale)), it
        if best.value >= (1 - tol) * best.bound:
            break
        new = np.clip(r.x[:-1], 0, None)
        w = 0.5 * new / new.sum() + 0.5 * np.array([best.allocation.get(s, 0.0) for s in schedules])   # damped step
        w /= w.sum()
    return best


def round_allocation(allocation, people, smallest=0.02):
    """Whole numbers of people per schedule (largest remainder), dropping shares below ``smallest``."""
    a = {s: v for s, v in allocation.items() if v >= smallest}
    if not a:
        raise ValueError('no schedule has a share of at least %g' % smallest)
    tot = sum(a.values())
    exact = {s: people * v / tot for s, v in a.items()}
    out = {s: int(v) for s, v in exact.items()}
    for s in sorted(exact, key=lambda s: out[s] - exact[s])[:people - sum(out.values())]:
        out[s] += 1
    return {s: n for s, n in out.items() if n}


def people_needed(true, rival, weights, allocation, probability=0.9, answers='all'):
    """People needed for the true model to have the higher likelihood with the given probability.

    A normal approximation to the sum of log-likelihood ratios against one fixed ``rival`` (use the closest one from
    :func:`discrimination`). It ignores the refit of both models to the sample; check important designs by simulation.
    """
    p, q = (schedule_probs(m, list(allocation), weights, answers) for m in (true, rival))
    tot = sum(allocation.values())
    mean = second = 0.0
    for s, w in allocation.items():
        ok = p[s] > 0
        lr = np.log(p[s][ok] / np.maximum(q[s][ok], 1e-300))
        mean += w / tot * float(p[s][ok] @ lr)
        second += w / tot * float(p[s][ok] @ lr ** 2)
    if mean <= 0:
        return np.inf
    return int(np.ceil((norm.ppf(probability) * np.sqrt(max(second - mean ** 2, 0)) / mean) ** 2))
