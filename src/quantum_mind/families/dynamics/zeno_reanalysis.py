r"""Re-analysis of repeated judgements: the original quantum Zeno model next to classical chains, with differences between people.

The models extend :mod:`quantum_mind.families.dynamics.paths` (same data format, same probabilities of whole answer sequences) so that
every option can be switched on alike in the quantum-like and in the classical class:

* ``eps``: misreport, the chance that a stated answer is not the held one;
* ``spread``: differences between people in evidence sensitivity (log-normal), integrated by quadrature (partial pooling);
* ``response_sd``: differences between people in the response parameter (``eps``, ``back`` or ``down``);
* ``power``: evidence weights are the mean ratings to this power (1: ratings; 0: equal weights; free: estimated from the answers);
* ``beta`` (``discount=True``): diminishing returns within a block; the ``j``-th piece counts ``exp(-beta (j - 1)^order)``.

Options are held off with ``fixed``; :func:`fit_zeno` starts from :data:`OFF`, which switches all of them off.

**The original model.** Yearsley and Pothos (2016; accepted manuscript at https://openaccess.city.ac.uk/id/eprint/13724/) start a two-state
system in "innocent" and evolve it by :math:`U = \exp(-i\sigma_x B)`,
:math:`B(t_m, t_n) = \alpha \sum_{j=m+1}^{n} a_j e^{-\beta (j-m-1)^2}`,
where a judgement was made at :math:`t_m` and :math:`a_j` are the mean ratings divided by their overall mean, averaged within blocks of
three pieces. For measurements that are diagonal in the answers this equals the real rotation used here. Judgements are imperfect: the
article defines a POVM with the square-root state change (eq. S5) and then approximates its survival probability by two terms (eq. 3,
:func:`published_survival`). The approximation leaves out an interference term of order :math:`\sqrt\epsilon`, larger than the term of
order :math:`\epsilon` that it keeps. What was compared with the data is therefore, to a close approximation, full collapse plus misreport.

:class:`ZenoQubit` covers both with ``coherence``: 1 is the square-root (Lueders) POVM, the stated model, as in
:class:`~quantum_mind.families.dynamics.paths.WeakMeasurementQubit`; 0 is full collapse plus misreport, whose leading terms are the
published formula. At 0 the model is a hidden two-state Markov chain, so it has a classical twin.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from .paths import PathFit, PathModel

__all__ = [
    'ZenoQubit',
    'PooledResetChain',
    'PooledMarkov',
    'BayesianSwitch',
    'OFF',
    'STARTS',
    'fit_zeno',
    'ORIGINAL',
    'published_survival',
    'fit_published',
    'first_judgement_counts',
    'survival_counts',
    'last_answer_counts',
    'first_switch_counts',
    'next_answer_probs',
]

#: Published estimates by experiment (accepted manuscript, p. 8), and the relative strength of the evidence, averaged by block (Table S1).
ORIGINAL = {
    1: dict(alpha=0.091, beta=0.010, eps=0.030),
    2: dict(alpha=0.114, beta=0.0285, eps=0.0110),
    'strength': tuple(np.repeat([0.90, 0.98, 1.06, 1.07], 3)),
}
#: Values that switch every option off.
OFF = {'eps': 0.0, 'spread': 0.0, 'response_sd': 0.0, 'power': 1.0, 'order': 2.0}


@lru_cache(maxsize=256)
def _tree(paths):
    """Layout of the answer tree of a set of paths: per schedule the answers, their leaves, and per level (parents, yes, no)."""
    out = []
    for schedule in dict.fromkeys(p[0] for p in paths):
        keys = list(dict.fromkeys(p[1] for p in paths if p[0] == schedule))
        J = max(len(k) for k in keys)
        levels, before = [], {(): 0}
        for m in range(J):
            prefixes = sorted({k[: m + 1] for k in keys if len(k) > m})
            last = np.array([k[-1] for k in prefixes])
            levels.append((np.array([before[k[:-1]] for k in prefixes]), np.flatnonzero(last == 1), np.flatnonzero(last == 0)))
            before = {k: i for i, k in enumerate(prefixes)}
        if len({len(k) for k in keys}) > 1:
            raise ValueError('a path must have one answer per judgement')
        out.append((schedule, keys, [before[k] for k in keys], levels))
    return out


class _Pooled(PathModel):
    """Two states ("no", "yes") per quadrature node; subclasses define how evidence moves them."""

    RESPONSE = 'eps'  # parameter that differs between people with response_sd
    OPTIONS = {
        'spread': ('positive', 0.4, 1e-3, 5.0),
        'response_sd': ('positive', 0.5, 1e-3, 5.0),
        'power': ('real', 1.0, -10.0, 10.0),
        'order': ('real', 2.0, 0.5, 4.0),
    }
    NODES = 41
    RESPONSE_NODES = 21

    def __init__(self, discount=False, nodes=None, grid=100, **params):
        super().__init__(discount, nodes, grid, **params)
        x, wx = self._line(self.nodes) if self.params['spread'] > 0 else (np.zeros(1), np.ones(1))
        y, wy = np.zeros(1), np.ones(1)
        if self.params['response_sd'] > 0:
            y, wy = self._line(self.RESPONSE_NODES)
        self._x, self._w = np.repeat(x, len(y)), np.outer(wx, wy).ravel()
        y = np.tile(y, len(x))
        self._sens = np.exp(np.clip(self.params['spread'] * self._x, -50, 50))
        kind, _, lo, hi = self.PARAMS[self.RESPONSE]
        v = self.params[self.RESPONSE]
        if self.params['response_sd'] == 0 or v <= lo:
            self._resp = np.full(len(y), v)
        elif kind == 'positive':
            self._resp = v * np.exp(np.clip(self.params['response_sd'] * y, -50, 50))
        else:
            self._resp = lo + (hi - lo) * expit(
                logit(np.clip((v - lo) / (hi - lo), 1e-9, 1 - 1e-9)) + self.params['response_sd'] * y
            )
        self._eps = self._resp if self.RESPONSE == 'eps' else np.full(len(y), self.params['eps'])

    @staticmethod
    def _quadrature(n):  # replaced in __init__ by the grid over both random effects
        return _Pooled._line(n)

    @staticmethod
    def _line(n):
        x = np.linspace(-4.5, 4.5, n)
        w = np.exp(-(x**2) / 2)
        return x, w / w.sum()

    def path_probs(self, paths, weights):
        """As :meth:`PathModel.path_probs`, with the ratings raised to ``power`` and the layout of the answer tree reused."""
        w = np.asarray(weights, float) ** self.params['power']
        w, out = w / w.sum(), {}
        for schedule, keys, last, levels in _tree(tuple(paths)):
            blocks = self._blocks(schedule, w)
            if any(len(k) != len(blocks) for k in keys):
                raise ValueError('a path must have one answer per judgement')
            states = self._start()[None]
            for m, (parent, yes, no) in enumerate(levels):
                moved = self._evolve(states, blocks[m], m)
                states = np.empty((len(parent),) + moved.shape[1:])
                for a, idx in ((1, yes), (0, no)):
                    if len(idx):
                        states[idx] = self._answer(moved[parent[idx]], a)
            mass = self._mass(states) @ self._w
            out.update({(schedule, k): float(mass[i]) for k, i in zip(keys, last)})
        return out

    def _decay(self, n):
        return np.exp(-self.params['beta'] * np.arange(n) ** self.params['order']) if self.discount else np.ones(n)

    def _times(self, schedule, T):
        super()._blocks(schedule, np.ones(T))  # validates the schedule
        return np.array(schedule, int) if isinstance(schedule, tuple) else np.arange(1, schedule + 1) * (T // schedule)

    def _blocks(self, schedule, weights):
        times = self._times(schedule, len(weights))
        return [float((weights[a:b] * self._decay(b - a)).sum()) for a, b in zip(np.r_[0, times[:-1]], times)]

    def _start(self):
        return np.stack([np.ones(len(self._x)), np.zeros(len(self._x))], axis=-1)

    def _answer(self, state, a):
        e = self._eps[:, None]
        return state * (np.concatenate([e, 1 - e], 1) if a else np.concatenate([1 - e, e], 1))

    def _mass(self, state):
        return state[..., 0] + state[..., 1]

    @staticmethod
    def _move(state, up, down):
        no, yes = state[..., 0], state[..., 1]
        return np.stack([no * (1 - up) + yes * down, no * up + yes * (1 - down)], axis=-1)


class PooledResetChain(_Pooled):
    """:class:`~quantum_mind.families.dynamics.paths.ResetChain` with misreport and differences between people.

    ``back`` is the chance per question of returning to "no"; it varies between people with ``response_sd`` (logit-normal).
    """

    PARAMS = {
        'rate': ('positive', 0.8, 1e-3, 20.0),
        'shape': ('positive', 1.2, 0.05, 10.0),
        'back': ('bounded', 0.05, 0.0, 1.0),
        'eps': ('bounded', 0.02, 0.0, 0.5),
        **_Pooled.OPTIONS,
    }
    RESPONSE = 'back'
    name = 'Reset chain'

    def _evolve(self, state, e, m):
        return self._move(state, -np.expm1(-((self.params['rate'] * self._sens * e) ** self.params['shape'])), self._resp)


class PooledMarkov(_Pooled):
    """:class:`~quantum_mind.families.dynamics.paths.MarkovSwitching` with misreport and differences between people.

    Sensitivity scales both rates; ``response_sd`` lets the return rate ``down`` vary further (log-normal).
    """

    PARAMS = {
        'up': ('positive', 0.6, 1e-3, 20.0),
        'down': ('positive', 0.2, 1e-4, 20.0),
        'eps': ('bounded', 0.02, 0.0, 0.5),
        **_Pooled.OPTIONS,
    }
    RESPONSE = 'down'
    name = 'Markov switching'

    def _evolve(self, state, e, m):
        u, d = self.params['up'] * self._sens, self._resp * self._sens
        gone = -np.expm1(-(u + d) * e) / (u + d)
        return self._move(state, u * gone, d * gone)


class ZenoQubit(_Pooled):
    """The original two-state quantum model, for whole sequences, with differences between people.

    Parameters
    ----------
    theta : float
        Rotation produced by all the evidence without discount or judgements, ``alpha * sum(a)`` in the original notation.
    eps : float
        Error of a judgement, in (0, 0.5).
    coherence : float
        Share of the coherence allowed by the POVM that survives a judgement: 1 square-root POVM, 0 full collapse plus misreport.
    """

    PARAMS = {
        'theta': ('positive', 1.0, 1e-3, 10.0),
        'eps': ('bounded', 0.04, 0.0, 0.5),
        'coherence': ('bounded', 0.0, 0.0, 1.0),
        **_Pooled.OPTIONS,
    }
    NODES = 81  # the integrand oscillates
    name = 'Zeno qubit'
    kind = 'quantum-like'

    def _start(self):  # density matrix: rho_00, rho_11, Re rho_01 (the rotation is real)
        return np.stack([np.ones(len(self._x)), np.zeros(len(self._x)), np.zeros(len(self._x))], axis=-1)

    def _evolve(self, state, e, m):
        t = self.params['theta'] * self._sens * e
        c, s = np.cos(t), np.sin(t)
        a, b, r = state[..., 0], state[..., 1], state[..., 2]
        return np.stack(
            [c * c * a + s * s * b - 2 * c * s * r, s * s * a + c * c * b + 2 * c * s * r, c * s * (a - b) + (c * c - s * s) * r],
            axis=-1,
        )

    def _answer(self, state, a):
        g, b = 1 - self._eps, self._eps
        if a:
            g, b = b, g
        return state * np.stack([g, b, np.sqrt(g * b) * self.params['coherence']], axis=-1)


class BayesianSwitch(_Pooled):
    r"""The original classical rival: belief follows the evidence whether or not it is asked for; answers are misreported with ``eps``.

    The published model gives the probability of holding "innocent" after all the evidence, :math:`\cos^2 B_C(0, T)`, with the discount
    counted from the start and not from the last judgement. For whole sequences this class reads that curve as the distribution of the
    time of one hidden, one-way switch. This reading is an extension made here, not part of the published model.
    """

    PARAMS = {'theta': ('positive', 1.0, 1e-3, 10.0), 'eps': ('bounded', 0.04, 0.0, 0.5), **_Pooled.OPTIONS}
    name = 'Bayesian switch'

    def _blocks(self, schedule, weights):
        times = self._times(schedule, len(weights))
        c = np.r_[0.0, np.cumsum(weights * self._decay(len(weights)))]
        return list(zip(c[np.r_[0, times[:-1]]], c[times]))

    def _evolve(self, state, e, m):
        a, b = (np.cos(np.minimum(self.params['theta'] * self._sens * v, np.pi / 2)) ** 2 for v in e)
        return self._move(state, 1 - np.divide(b, a, out=np.zeros_like(b), where=a > 1e-300), 0.0)


#: Starting points of the optimiser.
STARTS: dict[type, list[dict]] = {
    PooledResetChain: [
        dict(rate=0.8, shape=1.1, back=0.05, eps=0.01, beta=0.02),
        dict(rate=1.0, shape=1.8, back=0.1, eps=0.04, beta=0.2),
    ],
    PooledMarkov: [dict(up=0.6, down=0.2, eps=0.01, beta=0.02), dict(up=0.9, down=0.6, eps=0.05, beta=0.2)],
    ZenoQubit: [
        dict(theta=1.0, eps=0.03, beta=0.02),
        dict(theta=2.5, eps=0.03, beta=0.25),
        dict(theta=1.8, eps=0.1, beta=0.08, spread=1.0),
    ],
    BayesianSwitch: [dict(theta=0.8, eps=0.05, beta=0.01), dict(theta=1.5, eps=0.15, beta=0.05)],
}


def fit_zeno(cls, counts, weights, discount=False, fixed=None, free=(), starts=None, nodes=None, polish=True):
    """Maximum likelihood with quasi-Newton steps from several starts and a simplex polish.

    Parameters
    ----------
    cls : type
        :class:`ZenoQubit`, :class:`PooledResetChain`, :class:`PooledMarkov` or :class:`BayesianSwitch`.
    counts : dict
        ``{(schedule, answers): people}``; see also :func:`survival_counts`, :func:`last_answer_counts`, :func:`first_switch_counts`.
    weights : array_like
        Mean rating of each piece of evidence.
    discount : bool
        Estimate ``beta``.
    free : iterable of str
        Options of :data:`OFF` to estimate.
    fixed : dict, optional
        Further parameters to hold.

    Returns
    -------
    PathFit
    """
    held = {k: v for k, v in OFF.items() if k not in free}
    if cls is ZenoQubit:
        held['coherence'] = 0.0
    held.update(fixed or {})
    held = {k: v for k, v in held.items() if k in cls.spec(discount)}
    default = {k: v[1] for k, v in cls.spec(discount).items()}
    mask = np.array([k not in held for k in default])

    def build(x):
        full = np.zeros(len(mask))
        full[mask] = np.clip(x, -30, 30)
        return cls(discount=discount, nodes=nodes, **{**cls.from_free(full, discount), **held})

    def loss(x):
        return -_loglik(build(x), counts, weights)

    best = None
    for s in starts or STARTS[cls]:
        s = {k: v for k, v in s.items() if k in default}
        x0 = cls.to_free({**default, **s, **held}, discount)[mask]
        r = minimize(loss, x0, method='L-BFGS-B', options=dict(maxiter=200, ftol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    assert best is not None
    if polish:
        r = minimize(loss, best.x, method='Nelder-Mead', options=dict(maxiter=150 * int(mask.sum()), xatol=1e-3, fatol=1e-4))
        best = r if r.fun < best.fun else best
    return PathFit(build(best.x), -float(best.fun), int(mask.sum()), int(round(sum(counts.values()))))


def _marginal(model, keys, weights):
    """Probabilities of ordinary paths and of ``(J, 'last', a)`` and ``(J, 'other')`` summaries."""
    plain = [k for k in keys if k[1] not in ('last', 'other')]
    need = set(plain)
    for J in {k[0] for k in keys if k[1] == 'other'}:
        need.add((J, (0,) * J))
    lasts = {k[0] for k in keys if k[1] == 'last'}
    p = model.path_probs(need, weights) if need else {}
    out = {k: p[k] for k in plain}
    for k in keys:
        if k[1] == 'other':
            out[k] = 1 - p[k[0], (0,) * k[0]]
    for J in lasts:  # sum over all earlier answers in one pass, without a tree
        w = np.asarray(weights, float) ** model.params['power']
        state = model._start()[None]
        blocks = model._blocks(J, w / w.sum())
        for m, e in enumerate(blocks):
            state = model._evolve(state, e, m)
            if m < len(blocks) - 1:
                state = model._answer(state, 0) + model._answer(state, 1)
        for a in (0, 1):
            if (J, 'last', a) in keys:
                out[J, 'last', a] = float(model._mass(model._answer(state, a))[0] @ model._w)
    return out


def _loglik(model, counts, weights):
    p = _marginal(model, list(counts), weights)
    return float(sum(n * np.log(max(p[k], 1e-300)) for k, n in counts.items()))


def first_judgement_counts(counts, pieces=12):
    """Each person's first judgement only, as one-question schedules: nothing can have been disturbed by an earlier judgement."""
    out: dict = {}
    for (J, a), n in counts.items():
        k = ((pieces // J,), a[:1])
        out[k] = out.get(k, 0) + n
    return out


def survival_counts(counts):
    """The outcome of the original study from path counts: all judgements "no" (kept as a path) or anything else (``(J, 'other')``)."""
    out: dict = {}
    for (J, a), n in counts.items():
        k = (J, a) if not any(a) else (J, 'other')
        out[k] = out.get(k, 0) + n
    return out


def last_answer_counts(counts):
    """Counts of the last answer only, as ``(J, 'last', answer)``."""
    out: dict = {}
    for (J, a), n in counts.items():
        out[J, 'last', a[-1]] = out.get((J, 'last', a[-1]), 0) + n
    return out


def first_switch_counts(counts, pieces=12):
    """Answers up to and including the first "yes", as shorter schedules; what follows a switch is dropped."""
    out: dict = {}
    for (J, a), n in counts.items():
        m = a.index(1) + 1 if any(a) else J
        k = (tuple(int(t) for t in np.arange(1, m + 1) * (pieces // J)), a[:m])
        out[k] = out.get(k, 0) + n
    return out


def next_answer_probs(model, answers, weights, pieces=12):
    """Probability of "yes" at each question given the person's earlier answers."""
    J = len(answers)
    times = tuple(int(t) for t in np.arange(1, J + 1) * (pieces // J))
    keys = [(times[: m + 1], tuple(answers[:m]) + (1,)) for m in range(J)] + [(times[:m], tuple(answers[:m])) for m in range(1, J)]
    p = model.path_probs(set(keys), weights)
    return np.array(
        [p[times[: m + 1], tuple(answers[:m]) + (1,)] / (p[times[:m], tuple(answers[:m])] if m else 1.0) for m in range(J)]
    )


def published_survival(blocks, theta, beta, eps, weights, classical=False, order=2.0):
    r"""The published two-term formulas for "every judgement so far said innocent" (Yearsley & Pothos, 2016, eqs. 3 and 4).

    Quantum: :math:`(1-\epsilon)^{J+1} \prod_i \cos^2 B_i + \epsilon (1-\epsilon)^{J} \sin^2 B_J \prod_{i<J} \cos^2 B_i`, where
    :math:`B_i` is the evidence of block *i*, discounted within the block. Classical (their Bayesian model): with :math:`C(m, n)`
    discounted from the start,
    :math:`(1-\epsilon)^{J+1} \cos^2 C(0, T) + \epsilon (1-\epsilon)^{J} \cos^2 C(0, t_{J-1}) \sin^2 C(t_{J-1}, T)`.
    The extra factor :math:`1-\epsilon` belongs to the judgement before any evidence.

    Parameters
    ----------
    blocks : sequence of int
        Pieces of evidence in each block, for example ``[4, 4, 4]`` for three judgements, or ``[4]`` for a first judgement after four.
    theta : float
        Rotation by all the evidence without discount.
    """
    w, J = np.asarray(weights, float) / np.sum(weights), len(blocks)
    w = theta * w[: sum(blocks)]
    if classical:
        w = w * np.exp(-beta * np.arange(len(w)) ** order)
        before, last = w[: len(w) - blocks[-1]].sum(), w[len(w) - blocks[-1] :].sum()
        kept, missed = np.cos(before + last) ** 2, np.cos(before) ** 2 * np.sin(last) ** 2
    else:
        b = np.array([(x * np.exp(-beta * np.arange(len(x)) ** order)).sum() for x in np.split(w, np.cumsum(blocks)[:-1])])
        earlier = (np.cos(b[:-1]) ** 2).prod()
        kept, missed = earlier * np.cos(b[-1]) ** 2, earlier * np.sin(b[-1]) ** 2
    return float((1 - eps) ** (J + 1) * kept + eps * (1 - eps) ** J * missed)


def fit_published(rates, weights, classical=False, order=2.0):
    """Least-squares fit of :func:`published_survival`, as in the original study.

    Parameters
    ----------
    rates : dict
        ``{blocks: share of people}``, with ``blocks`` a tuple: ``{(1,): .., (2,): ..}`` for first judgements (the original fit), or
        ``{(12,): .., (6, 6): ..}`` for survival.

    Returns
    -------
    dict
        ``theta``, ``alpha`` (per piece of average strength, as published), ``beta``,
        ``eps``, ``sse``, ``r2`` and ``bic`` = :math:`n \\ln(SSE/n) + 3 \\ln n`.
    """
    y = np.array(list(rates.values()))

    def pred(x):
        return np.array([published_survival(b, x[0], x[1], x[2], weights, classical, order) for b in rates])

    best = None
    for th in (1.0, 2.0, 4.0):
        for b in (0.01, 0.1, 0.3):
            r = minimize(
                lambda x: ((pred(x) - y) ** 2).sum() * 1e3,
                [th, b, 0.02],
                method='L-BFGS-B',
                bounds=[(1e-3, 15), (0, 3), (0, 0.3)],
                options=dict(ftol=1e-13, gtol=1e-9),
            )
            if best is None or r.fun < best.fun:
                best = r
    assert best is not None
    sse, n = float(best.fun) / 1e3, len(y)
    return dict(
        theta=float(best.x[0]),
        alpha=float(best.x[0]) / len(weights),
        beta=float(best.x[1]),
        eps=float(best.x[2]),
        sse=sse,
        r2=float(1 - sse / ((y - y.mean()) ** 2).sum()),
        bic=float(n * np.log(max(sse, 1e-12) / n) + 3 * np.log(n)),
    )
