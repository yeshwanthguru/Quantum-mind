r"""Path-level models of repeated yes/no judgements: the likelihood of a person's whole sequence of answers.

People start committed to one answer ("no", for example "innocent") and read :math:`T` pieces of evidence for the other.
They are asked :math:`J` times, at equal spacing or on any schedule. :class:`ZenoJudgement` and its rivals predict only the last answer; the
models here give :math:`P(a_1, \dots, a_J)`, so intermediate answers and switches back also count.

In the accumulators and the qubits each person has their own evidence sensitivity, integrated out numerically; the two chains
assume that people are alike.

* :class:`MarkovSwitching`: people switch between the answers at constant rates per unit of evidence; answering only reads
  the state (simplest classical baseline).
* :class:`UndisturbedAccumulator`: a latent belief drifts and diffuses with the evidence from -1; the answer is "yes" when it
  is above 0. Answering only reads the belief (classical baseline).
* :class:`CommitmentAccumulator`: each stated answer also pushes the belief by ``kappa`` toward that answer.
* :class:`GainLossAccumulator`: each stated answer multiplies the sensitivity to later evidence by ``1 - lam``
  (after the reduced sensitivity reported by Bronfman et al., 2015).
* :class:`ResetChain`: each stated answer resets the evidence; a classical rival that can match a projective Zeno effect.
* :class:`WeakMeasurementQubit`: evidence rotates a qubit; a judgement is an unsharp measurement with error ``eps`` whose
  back-action partly collapses the state. This is the kind of model proposed by Yearsley and Pothos (2016).
* :class:`BoundedRotationQubit`: as above, but evidence cannot rotate the state past "yes". This rule is nonlinear in the
  state, so it is **not** a quantum (unitary) evolution; it is included as the most favourable collapse-type rival.

``discount=True`` adds a parameter ``beta`` to any model: within a block between two judgements the ``j``-th piece of evidence
counts ``exp(-beta (j - 1)^2)``, the diminishing-returns form used with the original Zeno model.

:func:`disturbance_test` needs no model: if answering does not change people, the answer at a given point cannot depend on
whether they were asked before (the no-signalling-in-time condition of Kofler and Brukner, 2013).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, ndtr

__all__ = ['PathModel', 'MarkovSwitching', 'UndisturbedAccumulator', 'CommitmentAccumulator', 'VariableCommitmentAccumulator',
           'GainLossAccumulator', 'ResetChain', 'WeakMeasurementQubit', 'BoundedRotationQubit', 'PATH_MODELS', 'PathFit', 'fit_paths',
           'all_paths', 'simulate_paths', 'disturbance_test']


def all_paths(schedule):
    """Every answer sequence of a schedule as keys ``(schedule, answers)``.

    ``schedule`` is a number of equally spaced questions, or a tuple of the times (pieces of evidence read) of each question.
    """
    J = len(schedule) if isinstance(schedule, tuple) else schedule
    return [(schedule, tuple((k >> (J - 1 - i)) & 1 for i in range(J))) for k in range(2 ** J)]


class PathModel:
    """Base class. Parameters are given by name; :attr:`PARAMS` maps names to ``(kind, default, lower, upper)``.

    Parameters
    ----------
    discount : bool
        Add the within-block evidence discount ``beta``.
    nodes, grid : int
        Quadrature nodes for differences between people (default :attr:`NODES`), and cells of the belief grid (accumulator
        models; even).
    **params
        Parameter values; missing ones take their default.
    """
    PARAMS: dict[str, tuple[str, float, float, float]] = {}
    name = 'path model'
    kind = 'classical'
    NODES = 9

    def __init__(self, discount=False, nodes=None, grid=100, **params):
        self.discount, self.nodes, self.grid = bool(discount), int(nodes or self.NODES), int(grid)
        spec = self.spec(discount)
        unknown = set(params) - set(spec)
        if unknown:
            raise ValueError('unknown parameters %s' % sorted(unknown))
        self.params = {k: float(params.get(k, v[1])) for k, v in spec.items()}
        self._x, self._w = self._quadrature(self.nodes)

    @staticmethod
    def _quadrature(n):
        x, w = np.polynomial.hermite_e.hermegauss(n)
        return x, w / w.sum()

    @classmethod
    def spec(cls, discount=False):
        """Parameter specification, with ``beta`` if ``discount``."""
        return {**cls.PARAMS, **({'beta': ('positive', 0.05, 1e-4, 5.0)} if discount else {})}

    @classmethod
    def to_free(cls, params, discount=False):
        """Unconstrained vector of a parameter dict."""
        out = []
        for k, (kind, _, lo, hi) in cls.spec(discount).items():
            v = float(np.clip(params[k], lo, hi))
            if kind == 'bounded':
                v = logit(np.clip((v - lo) / (hi - lo), 1e-6, 1 - 1e-6))
            out.append(np.log(v) if kind == 'positive' else v)
        return np.array(out)

    @classmethod
    def from_free(cls, x, discount=False):
        """Parameter dict of an unconstrained vector (clipped to the bounds)."""
        out = {}
        for v, (k, (kind, _, lo, hi)) in zip(x, cls.spec(discount).items()):
            v = np.exp(np.clip(v, -50, 50)) if kind == 'positive' else lo + (hi - lo) * expit(v) if kind == 'bounded' else v
            out[k] = float(np.clip(v, lo, hi))
        return out

    def _blocks(self, schedule, weights):
        """Evidence in each block between two judgements, discounted within a block if asked for."""
        T = len(weights)
        if isinstance(schedule, tuple):
            times = np.array(schedule, int)
            if len(times) == 0 or times[0] < 1 or times[-1] > T or np.any(np.diff(times) < 1):
                raise ValueError('a schedule must be increasing times between 1 and the number of pieces of evidence')
        else:
            if schedule < 1 or T % schedule:
                raise ValueError('the number of judgements must divide the number of pieces of evidence')
            times = np.arange(1, schedule + 1) * (T // schedule)
        out = []
        for a, b in zip(np.r_[0, times[:-1]], times):
            w = weights[a:b]
            out.append(float((w * np.exp(-self.params['beta'] * np.arange(b - a) ** 2)).sum() if self.discount else w.sum()))
        return out

    def _start(self) -> np.ndarray:
        raise NotImplementedError

    def _evolve(self, state, e, m) -> np.ndarray:
        raise NotImplementedError

    def _answer(self, state, a) -> np.ndarray:
        raise NotImplementedError

    def _mass(self, state) -> np.ndarray:
        raise NotImplementedError

    def path_probs(self, paths, weights):
        """Probability of each path.

        Parameters
        ----------
        paths : iterable of (int, tuple of int)
            ``(schedule, answers)`` with answers 1 = "yes" (switched) and 0 = "no"; see :func:`all_paths`.
        weights : array_like
            Strength of each piece of evidence (normalised to sum to 1).

        Returns
        -------
        dict
            ``{path: probability}``; the probabilities of all paths of one schedule sum to 1.
        """
        paths = list(paths)
        weights = np.asarray(weights, float) / np.sum(weights)
        out = {}
        for J in {p[0] for p in paths}:
            blocks = self._blocks(J, weights)
            keys = [p[1] for p in paths if p[0] == J]
            if any(len(k) != len(blocks) for k in keys):
                raise ValueError('a path must have one answer per judgement')
            level, states = {(): 0}, self._start()[None]
            for m in range(len(blocks)):                            # one level of the answer tree at a time
                moved = self._evolve(states, blocks[m], m)
                prefixes = sorted({k[:m + 1] for k in keys})
                new = np.empty((len(prefixes),) + moved.shape[1:])
                for a in (0, 1):
                    idx = [i for i, k in enumerate(prefixes) if k[-1] == a]
                    if idx:
                        new[idx] = self._answer(moved[[level[prefixes[i][:-1]] for i in idx]], a)
                level, states = {k: i for i, k in enumerate(prefixes)}, new
            mass = self._mass(states) @ self._w
            out.update({(J, k): float(mass[level[k]]) for k in keys})
        return out

    def loglik(self, counts, weights):
        """Log-likelihood of ``{path: count}``."""
        p = self.path_probs(counts, weights)
        return float(sum(n * np.log(max(p[k], 1e-300)) for k, n in counts.items()))


class _Accumulator(PathModel):
    PARAMS = {'mu': ('real', 0.4, -10.0, 10.0), 'spread': ('positive', 1.0, 1e-3, 20.0), 'noise': ('positive', 1.0, 0.05, 20.0)}
    LIMIT = 5.0

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        if self.grid % 2:
            raise ValueError('grid must be even, so that the threshold lies on a cell edge')
        self._edges = np.linspace(-self.LIMIT, self.LIMIT, self.grid + 1)
        self._z = (self._edges[1:] + self._edges[:-1]) / 2
        self._drift = self.params['mu'] + self.params['spread'] * self._x

    def _gain(self, m):
        return 1.0

    def _start(self):
        p = np.zeros((self.nodes, self.grid))
        k = int(np.searchsorted(self._edges, -1.0 + 1e-9)) - 1
        f = (-1.0 - self._z[k]) / (self._z[1] - self._z[0])         # split so that the mean is exactly -1
        j = k + 1 if f > 0 else k - 1
        p[:, k], p[:, j] = 1 - abs(f), abs(f)
        return p

    def _evolve(self, state, e, m):
        g = self._gain(m)
        ed = self._edges.copy()
        ed[0], ed[-1] = -np.inf, np.inf
        sd = self.params['noise'] * g * np.sqrt(max(e, 1e-12))
        T = np.diff(ndtr((ed[None, None, :] - self._z[None, :, None] - (self._drift * e * g)[:, None, None]) / sd), axis=2)
        return np.matmul(state.transpose(1, 0, 2), T).transpose(1, 0, 2)

    def _answer(self, state, a):
        return state * ((self._z > 0) if a else (self._z < 0))

    def _mass(self, state):
        return state.sum(-1)


class UndisturbedAccumulator(_Accumulator):
    """Evidence accumulation; answering reads the belief without changing it.

    Parameters
    ----------
    mu, spread : float
        Mean and standard deviation across people of the total drift produced by the evidence.
    noise : float
        Standard deviation of the diffusion over all the evidence.
    """
    name = 'Undisturbed accumulator'


class CommitmentAccumulator(_Accumulator):
    """Evidence accumulation in which each stated answer pushes the belief by ``kappa`` toward that answer.

    ``kappa = 0`` is :class:`UndisturbedAccumulator`; ``kappa < 0`` is reactance (away from the stated answer).
    """
    PARAMS = {**_Accumulator.PARAMS, 'kappa': ('real', 0.1, -2.0, 2.0)}
    name = 'Commitment accumulator'

    def _answer(self, state, a):
        p = super()._answer(state, a)
        k = self.params['kappa'] * (1 if a else -1)
        n = abs(k) / (self._z[1] - self._z[0])
        i, f = int(n), n - int(n)
        return (1 - f) * self._roll(p, i, k) + f * self._roll(p, i + 1, k)

    @staticmethod
    def _roll(p, n, sign):
        if n == 0:
            return p
        o = np.zeros_like(p)                                        # mass pushed off the grid stays in the end cell
        if sign > 0:
            o[..., n:] = p[..., :-n]
            o[..., -1] += p[..., -n:].sum(-1)
        else:
            o[..., :-n] = p[..., n:]
            o[..., 0] += p[..., :n].sum(-1)
        return o


class VariableCommitmentAccumulator(CommitmentAccumulator):
    """:class:`CommitmentAccumulator` in which ``kappa`` also differs between people (normal, standard deviation ``kappa_sd``).

    It is used to ask whether person-level measurement strength can be learned from one answer sequence per person;
    ``kappa_sd`` near 0 is :class:`CommitmentAccumulator`.
    """
    PARAMS = {**CommitmentAccumulator.PARAMS, 'kappa_sd': ('positive', 0.1, 1e-3, 2.0)}
    name = 'Commitment accumulator, kappa varies'

    def path_probs(self, paths, weights):
        paths = list(paths)
        x, w = self._quadrature(5)
        base = {k: v for k, v in self.params.items() if k not in ('kappa_sd', 'beta')}
        extra = {'beta': self.params['beta']} if self.discount else {}
        out = dict.fromkeys(paths, 0.0)
        for xi, wi in zip(x, w):
            m = CommitmentAccumulator(self.discount, self.nodes, self.grid,
                                      **{**base, **extra, 'kappa': self.params['kappa'] + xi * self.params['kappa_sd']})
            for k, v in m.path_probs(paths, weights).items():
                out[k] += wi * v
        return out


class GainLossAccumulator(_Accumulator):
    """Evidence accumulation in which each stated answer multiplies the weight of later evidence by ``1 - lam``."""
    PARAMS = {**_Accumulator.PARAMS, 'lam': ('bounded', 0.1, 0.0, 1.0)}
    name = 'Gain-loss accumulator'

    def _gain(self, m):
        return max((1 - self.params['lam']) ** m, 1e-6)


class ResetChain(PathModel):
    """Two-state chain of stated answers: each answer resets the evidence, and only what is read after it counts.

    A classical rival made to match the projective Zeno effect. After "no", evidence ``e`` leads to "yes" with probability
    ``1 - exp(-(rate * e) ** shape)``; after "yes", people go back with probability ``back`` at each question.
    ``shape = 1`` means that answering does not matter (constant hazard); above 1, frequent questions slow the switch. A
    projective qubit is the chain with ``sin(theta * e) ** 2`` in both directions, close to ``shape = 2``.

    Parameters
    ----------
    rate, shape : float
        Scale and shape of the switching probability.
    back : float
        Probability of returning to "no" between two answers.
    """
    PARAMS = {'rate': ('positive', 0.8, 1e-3, 20.0), 'shape': ('positive', 1.5, 0.05, 10.0), 'back': ('bounded', 0.05, 0.0, 1.0)}
    name = 'Reset chain'
    NODES = 1

    def _start(self):
        return np.array([[1.0, 0.0]])

    def _evolve(self, state, e, m):
        up = 1 - np.exp(-(self.params['rate'] * e) ** self.params['shape'])
        no, yes, back = state[..., 0], state[..., 1], self.params['back']
        return np.stack([no * (1 - up) + yes * back, no * up + yes * (1 - back)], axis=-1)

    def _answer(self, state, a):
        return state * (np.array([0.0, 1.0]) if a else np.array([1.0, 0.0]))

    def _mass(self, state):
        return state.sum(-1)


class MarkovSwitching(ResetChain):
    """Two-state Markov process read without disturbance: the simplest classical account of a sequence of answers.

    Per unit of evidence people go from "no" to "yes" at rate ``up`` and back at rate ``down``. Answering changes nothing, so
    the share of "yes" at any point is the same on every schedule.
    """
    PARAMS = {'up': ('positive', 0.6, 1e-3, 20.0), 'down': ('positive', 0.2, 1e-4, 20.0)}
    name = 'Markov switching'

    def _evolve(self, state, e, m):
        u, d = self.params['up'], self.params['down']
        gone = -np.expm1(-(u + d) * e) / (u + d)
        no, yes = state[..., 0], state[..., 1]
        return np.stack([no * (1 - u * gone) + yes * d * gone, no * u * gone + yes * (1 - d * gone)], axis=-1)


class WeakMeasurementQubit(PathModel):
    """Qubit rotated by the evidence and measured unsharply by each judgement.

    The Kraus operators of the answers are ``diag(sqrt(1 - eps), sqrt(eps))`` ("no") and the reverse ("yes").

    Parameters
    ----------
    theta, spread : float
        Median total rotation, and the standard deviation across people of its logarithm.
    eps : float
        Error of a judgement as a measurement, in (0, 0.5); 0 is a projective judgement.
    """
    PARAMS = {'theta': ('positive', 0.8, 1e-3, 10.0), 'spread': ('positive', 0.5, 1e-3, 5.0), 'eps': ('bounded', 0.05, 0.0, 0.5)}
    name = 'Weak-measurement qubit'
    kind = 'quantum-like'
    NODES = 161

    @staticmethod
    def _quadrature(n):
        x = np.linspace(-5, 5, n)                                   # the integrand oscillates: a uniform grid converges faster
        w = np.exp(-x ** 2 / 2)
        return x, w / w.sum()

    def _start(self):
        return np.stack([np.ones(self.nodes), np.zeros(self.nodes)], axis=-1)

    def _angles(self, e):
        return self.params['theta'] * np.exp(self.params['spread'] * self._x) * e

    def _evolve(self, state, e, m):
        t = self._angles(e)
        c, s = np.cos(t), np.sin(t)
        return np.stack([c * state[..., 0] - s * state[..., 1], s * state[..., 0] + c * state[..., 1]], axis=-1)

    def _answer(self, state, a):
        g, b = np.sqrt(1 - self.params['eps']), np.sqrt(self.params['eps'])
        return state * (np.array([b, g]) if a else np.array([g, b]))

    def _mass(self, state):
        return (state ** 2).sum(-1)


class BoundedRotationQubit(WeakMeasurementQubit):
    """:class:`WeakMeasurementQubit` whose rotation stops at "yes". Not a unitary evolution (see the module notes)."""
    name = 'Bounded-rotation qubit'
    kind = 'collapse, not unitary'

    def _evolve(self, state, e, m):
        r = np.hypot(state[..., 0], state[..., 1])
        t = np.minimum(np.arctan2(state[..., 1], state[..., 0]) + self._angles(e), np.pi / 2)
        return np.stack([r * np.cos(t), r * np.sin(t)], axis=-1)


#: Models compared in the study, in reporting order.
PATH_MODELS = [MarkovSwitching, UndisturbedAccumulator, CommitmentAccumulator, GainLossAccumulator, ResetChain, WeakMeasurementQubit,
               BoundedRotationQubit]

#: Extra starting points for the optimiser (parameters not named take their default).
_STARTS: dict[str, list[dict]] = {
    'accumulator': [dict(mu=0.7, spread=1.2, noise=1.4), dict(mu=0.1, spread=2.2, noise=1.3), dict(mu=0.3, spread=0.4, noise=0.8)],
    'markov': [dict(up=0.6, down=0.2), dict(up=0.6, down=1.0)],
    'chain': [dict(rate=0.8, shape=1.0, back=0.05), dict(rate=0.8, shape=2.0, back=0.05)],
    'qubit': [dict(theta=0.8, spread=0.9, eps=0.03), dict(theta=1.0, spread=0.3, eps=0.2), dict(theta=0.6, spread=1.4, eps=0.01)],
}


@dataclass
class PathFit:
    """Result of :func:`fit_paths`."""
    model: Any
    loglik: float
    k: int
    n: int

    @property
    def aic(self):
        return 2 * self.k - 2 * self.loglik

    @property
    def bic(self):
        return self.k * np.log(self.n) - 2 * self.loglik


def fit_paths(cls, counts, weights, discount=False, starts=None, maxiter=600, nodes=None, grid=100, fixed=None):
    """Maximum-likelihood fit of a path model.

    Parameters
    ----------
    cls : type
        One of :data:`PATH_MODELS`.
    counts : dict
        ``{(schedule, answers): number of people}`` (expected counts are accepted too).
    weights : array_like or list of array_like
        Strength of each piece of evidence.
    discount : bool
        Fit the within-block discount as well.
    starts : list of dict, optional
        Starting parameters; the default is two or three per model.
    fixed : dict, optional
        Parameters held at a value and not counted, for nested tests (``{'shape': 1.0}``).

    Returns
    -------
    PathFit
    """
    if starts is None:
        groups = (('accumulator', _Accumulator), ('markov', MarkovSwitching), ('chain', ResetChain), ('qubit', WeakMeasurementQubit))
        starts = next(_STARTS[g] for g, base in groups if issubclass(cls, base))
    default = cls(discount=discount).params
    fixed = dict(fixed or {})
    if set(fixed) - set(default):
        raise ValueError('unknown fixed parameters')
    free = np.array([k not in fixed for k in default])

    def build(x):
        full = np.zeros(len(free))
        full[free] = x
        return cls(discount=discount, nodes=nodes, grid=grid, **{**cls.from_free(full, discount), **fixed})

    def loss(x):
        return -build(x).loglik(counts, weights)

    best = None
    for s in starts:
        r = minimize(loss, cls.to_free({**default, **s, **fixed}, discount)[free], method='Nelder-Mead',
                     options=dict(maxiter=maxiter, xatol=1e-3, fatol=1e-4 * max(1.0, min(sum(counts.values()) / 100, 10.0))))
        if best is None or r.fun < best.fun:
            best = r
    assert best is not None
    return PathFit(build(best.x), -float(best.fun), int(free.sum()), int(round(sum(counts.values()))))


def simulate_paths(model, people, weights, rng=None):
    """Simulated path counts. ``people`` is ``{schedule: number of people}``."""
    rng = np.random.default_rng(rng)
    out = {}
    for J, n in people.items():
        keys = all_paths(J)
        pr = model.path_probs(keys, weights)
        p = np.clip([pr[k] for k in keys], 0, None)
        out.update({k: int(c) for k, c in zip(keys, rng.multinomial(int(n), p / p.sum())) if c})
    return out


def disturbance_test(groups, pieces=12, permutations=10000, rng=None):
    """Does having been asked before change the answer? A permutation test that assumes no model of the belief.

    At each point ``t`` of the evidence where some people are asked for the first time and others are asked again, the
    difference in "yes" rate (first time minus asked before) is averaged over groups, weighted by size, and compared with
    random relabelling within groups. It needs people to be randomly assigned to the number of judgements.

    Parameters
    ----------
    groups : list of list of (int, tuple of int)
        One list of paths per experiment.
    pieces : int
        Number of pieces of evidence.

    Returns
    -------
    dict
        ``{t: {'difference', 'p', 'holm_p', 'per_group'}}``; ``holm_p`` corrects for the number of points, and ``per_group``
        lists (rate first time, people, rate asked before, people).
    """
    rng = np.random.default_rng(rng)
    data = []
    for g in groups:
        J = np.array([p[0] for p in g])
        ans = np.full((len(g), pieces + 1), np.nan)
        for i, (j, a) in enumerate(g):
            ans[i, np.arange(1, j + 1) * (pieces // j)] = a
        data.append((J, ans))
    present = sorted({int(j) for J, _ in data for j in J})
    points = [t for t in range(1, pieces + 1) if t % (pieces // max(present)) == 0
              and any(pieces // j == t for j in present) and any(t % (pieces // j) == 0 and pieces // j < t for j in present)]

    obs: dict = {}
    null: dict = {}
    per: dict = {}
    for t in points:
        parts = []
        for J, ans in data:
            asked = ~np.isnan(ans[:, t])
            y, f = ans[asked, t], (pieces // J)[asked] == t
            if f.any() and (~f).any():
                parts.append((y, f))
        if not parts:                                               # no single experiment has both kinds of people here
            continue
        total = sum(len(y) for y, _ in parts)
        per[t] = [(float(y[f].mean()), int(f.sum()), float(y[~f].mean()), int((~f).sum())) for y, f in parts]
        obs[t] = sum(len(y) / total * (y[f].mean() - y[~f].mean()) for y, f in parts)
        d = np.zeros(permutations)
        for y, f in parts:
            order = np.argsort(rng.random((permutations, len(y))), axis=1)[:, :f.sum()]
            s = y[order].sum(1)
            d += len(y) / total * (s / f.sum() - (y.sum() - s) / (~f).sum())
        null[t] = d
    points = list(obs)
    out: dict = {t: {'difference': float(obs[t]), 'p': float((1 + np.sum(np.abs(null[t]) >= abs(obs[t]) - 1e-12)) / (permutations + 1)),
                     'per_group': per[t]} for t in points}
    if points:                                                      # Holm over the points
        ps = sorted((out[t]['p'], t) for t in points)
        run = 0.0
        for i, (p, t) in enumerate(ps):
            run = max(run, min(1.0, (len(ps) - i) * p))
            out[t]['holm_p'] = run
    return out
