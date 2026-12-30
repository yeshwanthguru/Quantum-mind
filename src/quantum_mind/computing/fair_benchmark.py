r"""Equal-budget comparison of QAOA variants and classical solvers on robot problems (simulation).

One unit of budget is one evaluated candidate: a circuit shot, a proposed move, an examined neighbour, a marginal cost examined by a
constructive method or a branch-and-bound node. Every solver returns the best *feasible* candidate among all it evaluated.

The module provides instances with their complete table of feasible plans (:func:`make_instance`), two QAOA simulators (the penalty
QUBO with the transverse-field mixer in the full space, :func:`qaoa_x_probabilities`; the constraint-preserving XY mixer in the feasible
subspace, :func:`qaoa_xy_probabilities`), exact best-of-B formulae for independent samplers (:func:`best_of`), and classical solvers
run as batches of independent repetitions. Sizes that can be simulated here can also be enumerated, so results
describe solution quality at a fixed budget and say nothing about asymptotic advantage.

Examples
--------
>>> from quantum_mind.computing.fair_benchmark import make_instance, best_of
>>> inst = make_instance('allocation', (3, 3), seed=0)
>>> inst.n, inst.size                                  # nine qubits, 27 feasible plans
(9, 27)
>>> success, loss = best_of(inst.uniform_feasible(), inst, 27)
>>> 0 < success < 1
True
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from functools import partial
from typing import Callable

import numpy as np

from .problems import grasp_selection, multi_robot_allocation, slot_scheduling

__all__ = ['Instance', 'make_instance', 'best_of', 'samples_to_99', 'qaoa_x_probabilities', 'qaoa_xy_probabilities', 'trained_qaoa',
           'depolarise', 'two_qubit_gates', 'annealing_flip', 'annealing_moves', 'descent_flip', 'randomised_greedy',
           'constructive_greedy', 'branch_and_bound', 'tune']

FAMILIES = ('allocation', 'grasps', 'slots', 'sensor')


@dataclass
class Instance:
    """A robot problem with the complete table of its feasible plans.

    Attributes
    ----------
    family : str
    shape : tuple
        ``(robots, tasks)``, ``(items, k)`` or ``(robots, slots)``.
    n : int
        Number of binary variables (qubits).
    codes : numpy.ndarray
        Bit string of every feasible plan as an integer, variable 0 least significant.
    cost, loss : numpy.ndarray
        True objective of every feasible plan, and the same scaled to 0 (optimum) .. 1 (worst feasible plan).
    optimal : numpy.ndarray
        Whether each feasible plan is an exact optimum.
    linear, pair : numpy.ndarray
        ``cost = linear @ x + x @ pair @ x / 2`` on feasible plans (``pair`` symmetric with zero diagonal).
    penalty_q, penalty_offset : numpy.ndarray, float
        The violation term: the QUBO with penalty ``A`` is the cost QUBO plus ``A`` times this one.
    default_penalty : float
        The library builder's default ``A``.
    """
    family: str
    shape: tuple
    n: int
    codes: np.ndarray
    cost: np.ndarray
    linear: np.ndarray
    pair: np.ndarray
    penalty_q: np.ndarray
    penalty_offset: float
    default_penalty: float
    blocks: np.ndarray | None = None
    extra: object = None
    loss: np.ndarray = field(init=False)
    optimal: np.ndarray = field(init=False)
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        lo, hi = float(self.cost.min()), float(self.cost.max())
        if hi - lo < 1e-9:
            raise ValueError('every feasible plan has the same cost')
        self.loss = (self.cost - lo) / (hi - lo)
        self.loss[self.loss < 1e-9] = 0.0
        self.optimal = self.loss == 0.0

    @property
    def size(self):
        """int: number of feasible plans."""
        return len(self.codes)

    @property
    def scale(self):
        """float: root of the summed squared Ising coefficients of the cost (needs no solution)."""
        return _ising_norm(self.linear, self.pair)

    def uniform_feasible(self):
        """Uniform distribution over the feasible plans."""
        return np.full(self.size, 1.0 / self.size)

    def uniform_bits(self):
        """Probability of every feasible plan under uniformly random bit strings (sums to the feasible fraction)."""
        return np.full(self.size, 0.5 ** self.n)

    def cost_table(self):
        """Cost QUBO of all ``2**n`` bit strings."""
        return self._table('cost', self.linear, self.pair, 0.0)

    def violation_table(self):
        """Violation term of all ``2**n`` bit strings (0 exactly on the feasible ones)."""
        q = self.penalty_q
        return self._table('violation', np.diag(q).copy(), q + q.T - 2 * np.diag(np.diag(q)), self.penalty_offset)

    def loss_table(self):
        """Loss of all ``2**n`` bit strings, 1 for infeasible ones."""
        if 'loss' not in self._cache:
            t = np.ones(2 ** self.n)
            t[self.codes] = self.loss
            self._cache['loss'] = t
        return self._cache['loss']

    def _table(self, key, linear, pair, offset):
        if key not in self._cache:
            if self.n > 22:
                raise ValueError('full tables are limited to 22 variables')
            t = np.array([float(offset)])
            for i in range(self.n):                                # append variable i as the new highest bit
                gain = np.array([float(linear[i])])
                for j in range(i):
                    gain = np.concatenate([gain, gain + pair[i, j]])
                t = np.concatenate([t, t + gain])
            self._cache[key] = t
        return self._cache[key]

    def neighbours(self):
        """Feasible plans one move away (reassign one block, or swap one item), as an index table ``(size, moves)``."""
        if 'nb' not in self._cache:
            if self.blocks is not None:
                m, d = self.blocks.shape
                j = np.arange(self.size)
                cols = []
                for b in range(m):
                    w = d ** b
                    digit = (j // w) % d
                    cols += [j + ((digit + s) % d - digit) * w for s in range(1, d)]
                self._cache['nb'] = np.stack(cols, 1)
            else:
                order = np.argsort(self.codes)
                ordered = self.codes[order]
                bits = 1 << np.arange(self.n)
                rows = []
                for code in self.codes:
                    on, off = bits[(code & bits) > 0], bits[(code & bits) == 0]
                    rows.append((code - on[:, None] + off[None, :]).ravel())
                self._cache['nb'] = order[np.searchsorted(ordered, np.array(rows))]
        return self._cache['nb']


def _ising_norm(linear, pair):
    h = linear / 2 + pair.sum(1) / 4
    return float(np.sqrt((h ** 2).sum() + (np.triu(pair, 1) ** 2).sum() / 16))


def make_instance(family, shape, seed, balance=0.3, _redraws=20):
    """Random instance of a robot problem (simulated data).

    Parameters
    ----------
    family : {'allocation', 'grasps', 'slots', 'sensor'}
    shape : tuple
        ``(robots, tasks)``, ``(candidates, k)``, ``(robots, slots)`` or ``(time slots, k)``.
    seed : int
    balance : float, optional
        Load-balancing weight for ``'allocation'``; 0 makes the problem separable.

    Returns
    -------
    Instance
    """
    if family not in FAMILIES:
        raise ValueError('family must be one of %s' % (FAMILIES,))
    rng = np.random.default_rng([seed, FAMILIES.index(family), *shape])
    a, b = shape
    if family == 'slots' and a < 2:
        raise ValueError('slot scheduling needs at least two robots')
    blocks = extra = None
    build: Callable
    while True:
        if family == 'allocation':
            costs = rng.uniform(1, 9, (a, b))
            build = partial(multi_robot_allocation, costs, balance)
            blocks = np.arange(a * b).reshape(a, b).T                  # block = task, digit = robot
        elif family == 'slots':
            g = np.triu(rng.random((a, a)) < 0.7, 1)
            g = (g | g.T).astype(int)
            build = partial(slot_scheduling, g, b)
            blocks = np.arange(a * b).reshape(a, b)                    # block = robot, digit = slot
        elif family == 'grasps':
            c = rng.uniform(0, 0.6, (a, a))
            q, c = rng.uniform(0, 1, a), (c + c.T) / 2
            build = partial(grasp_selection, q, c, b)
        else:
            from ..sensing.scheduling import random_mission
            extra = random_mission(int(rng.integers(2 ** 31)), n_slots=a, k=b, unusable=0.0, dt=0.5)
            lin, quad, _ = extra.local_quadratic(extra.uniform().slots)
            s = np.abs(lin).max() + 1e-12
            build = partial(grasp_selection, -lin / s, quad / s, b)
        q1, q2 = build(1.0).qubo.normalised(), build(2.0).qubo.normalised()
        penalty_q, penalty_offset = q2.Q - q1.Q, q2.offset - q1.offset
        q0 = q1.Q - penalty_q
        linear = np.diag(q0).copy()
        pair = q0 - np.diag(linear)
        pair = pair + pair.T
        if family != 'slots' or np.any(pair):
            break
    n = len(linear)
    i0 = int(np.argmax(np.abs(np.diag(penalty_q))))
    default = (build().qubo.normalised().Q[i0, i0] - linear[i0]) / penalty_q[i0, i0]
    if blocks is not None:
        m, d = blocks.shape
        j = np.arange(d ** m)
        chosen = np.stack([blocks[t][(j // d ** t) % d] for t in range(m)], 1)
    else:
        chosen = np.array(list(itertools.combinations(range(n), b)))
    codes = (1 << chosen).sum(1)
    cost = linear[chosen].sum(1)
    for s, t in itertools.combinations(range(chosen.shape[1]), 2):
        cost = cost + pair[chosen[:, s], chosen[:, t]]
    try:
        return Instance(family, tuple(shape), n, codes, cost, linear, pair, penalty_q, float(penalty_offset), float(default), blocks, extra)
    except ValueError:                                                 # a flat instance: draw another
        if _redraws == 0:
            raise ValueError('every plan of %s %s costs the same: there is nothing to optimise' % (family, tuple(shape))) from None
        return make_instance(family, shape, seed + 10 ** 6, balance, _redraws - 1)


# ---- independent samplers ---------------------------------------------------------------------------------------------------------

def best_of(p, inst, shots, feasible_only=False):
    """Exact success probability and expected loss of the best of ``shots`` independent samples.

    Parameters
    ----------
    p : numpy.ndarray
        Probability of every feasible plan; the missing mass is infeasible (loss 1).
    inst : Instance
    shots : int
    feasible_only : bool, optional
        Condition the loss on at least one feasible sample (this hides failed runs).

    Returns
    -------
    success, loss : float
    """
    p_opt = float(np.clip(p[inst.optimal].sum(), 0, 1))
    success = 1 - (1 - p_opt) ** shots
    order = np.argsort(inst.loss, kind='stable')
    levels = np.append(inst.loss[order], 1.0)
    miss = np.clip(1 - np.cumsum(p[order]), 0, 1) ** shots             # no sample among the best j plans
    loss = float((np.diff(levels) * miss).sum())
    if feasible_only:
        none = float(np.clip(1 - p.sum(), 0, 1)) ** shots
        loss = (loss - none) / (1 - none) if none < 1 else np.nan
    return float(success), loss


def samples_to_99(p_success, unit=1):
    """Evaluations until an optimum has been seen with probability 0.99, given the success probability of ``unit`` evaluations."""
    if p_success <= 0:
        return np.inf
    return unit * max(1.0, np.log(0.01) / np.log1p(-min(p_success, 1 - 1e-12)))


# ---- QAOA -------------------------------------------------------------------------------------------------------------------------

def _mix_x(psi, n, beta):
    u1 = np.array([[np.cos(beta), -1j * np.sin(beta)], [-1j * np.sin(beta), np.cos(beta)]])
    left = n
    while left:                                                       # six qubits at a time; the axes come back in order
        s = min(6, left)
        u = np.ones((1, 1))
        for _ in range(s):
            u = np.kron(u, u1)
        psi = (psi.reshape(-1, 2 ** s) @ u.astype(psi.dtype)).T.reshape(-1)
        left -= s
    return psi


def qaoa_x_state(inst, gammas, betas, multiplier=1.0, phase_from=None, dtype=np.complex128):
    """State of penalty QAOA: phases of the penalty QUBO and ``exp(-i beta X)`` on every qubit, from the uniform state.

    ``gammas`` are divided by the root of the summed squared Ising coefficients of the penalty QUBO. ``multiplier`` scales the
    library's default penalty.
    """
    src = phase_from or inst
    A = multiplier * src.default_penalty
    q = A * src.penalty_q
    lin = src.linear + np.diag(q)
    e = (src.cost_table() + A * src.violation_table()) / _ising_norm(lin, src.pair + q + q.T - 2 * np.diag(np.diag(q)))
    psi = np.full(2 ** inst.n, 2 ** (-inst.n / 2), dtype)
    for g, b in zip(gammas, betas):
        psi = _mix_x(psi * np.exp(-1j * g * e).astype(dtype), inst.n, b)
    return psi


def qaoa_x_probabilities(inst, gammas, betas, multiplier=1.0, phase_from=None, dtype=np.complex128, full=False):
    """Probability of every feasible plan (or of all bit strings with ``full``) after penalty QAOA; see :func:`qaoa_x_state`."""
    p = np.abs(qaoa_x_state(inst, gammas, betas, multiplier, phase_from, dtype)) ** 2
    p = p / p.sum()
    return p if full else p[inst.codes]


def _mix_xy(psi, inst, beta):
    if inst.blocks is not None:
        m, d = inst.blocks.shape
        f = (np.exp(-1j * beta * d) - 1) / d
        t = psi.reshape((d,) * m)
        for ax in range(m):
            t = t + f * t.sum(axis=ax, keepdims=True)
        return np.exp(1j * beta * m) * t.reshape(-1)
    k = inst.shape[1]
    lam = np.array([(k - j) * (inst.n - k - j) - j for j in range(min(k, inst.n - k) + 1)], float)
    coef = np.exp(-1j * beta * lam)                                    # Newton interpolation: exact on the few distinct eigenvalues
    for s in range(1, len(lam)):
        coef[s:] = (coef[s:] - coef[s - 1:-1]) / (lam[s:] - lam[:-s])
    nb = inst.neighbours()
    out, v = coef[0] * psi, psi
    for s in range(1, len(lam)):
        v = v[nb].sum(1) - lam[s - 1] * v
        out = out + coef[s] * v
    return out


def qaoa_xy_state(inst, gammas, betas, phase_from=None):
    """State (on the feasible plans) of QAOA with the complete-graph XY mixer, started in the uniform feasible state.

    The mixer is ``exp(-i beta sum (XX + YY) / 2)`` over all pairs of a one-hot block, or over all pairs of items for exactly-k problems;
    it never leaves the feasible subspace. It is the ideal exponential, not a Trotter product.
    """
    src = phase_from or inst
    e = (src.cost - src.cost.mean()) / src.scale
    psi = np.full(inst.size, inst.size ** -0.5, complex)
    for g, b in zip(gammas, betas):
        psi = _mix_xy(psi * np.exp(-1j * g * e), inst, b)
    return psi


def qaoa_xy_probabilities(inst, gammas, betas, phase_from=None):
    """Probability of every feasible plan after constraint-preserving QAOA; see :func:`qaoa_xy_state`."""
    p = np.abs(qaoa_xy_state(inst, gammas, betas, phase_from)) ** 2
    return p / p.sum()


def mixer_gap(inst, mixer):
    """Spectral gap of the mixer above its start state; mixer angles are quoted in units of ``2 / gap``."""
    if mixer == 'x':
        return 2.0
    return float(inst.blocks.shape[1] if inst.blocks is not None else inst.n)


def linear_ramp(depth):
    """Generic annealing-like starting angles ``(gammas, betas)`` (betas in units of ``2 / gap``)."""
    t = (np.arange(depth) + 0.5) / depth
    return t, -0.8 * (1 - t)


def trained_qaoa(inst, mixer, shots, depth=2, multiplier=1.0, evaluations=16, seed=0, free=False, start=None):
    """QAOA trained on one instance with the training shots charged to the budget.

    Half of ``shots`` is spent on ``evaluations`` noisy estimates of the mean energy (COBYLA from a linear ramp), the rest on sampling
    at the best angles.

    Parameters
    ----------
    inst : Instance
    mixer : {'x', 'xy'}
    shots : int
        At least two for every training evaluation, unless ``free``.
    depth, evaluations : int, optional
        COBYLA needs at least ``2 depth + 2`` evaluations; fewer are raised to that number, with fewer shots for each.
    multiplier : float, optional
        Penalty as a multiple of the library default (``mixer='x'``).
    seed : int, optional
    free : bool, optional
        Train on exact expectations instead (three starts, 100 evaluations each) and spend all ``shots`` on sampling: the unfair
        accounting that ignores the training cost.

    Returns
    -------
    dict
        ``success`` and ``loss`` of the best sample of all shots, ``success_readout`` and ``loss_readout`` of the final shots only,
        ``p_opt`` of the final state and ``training_shots``.
    """
    from scipy.optimize import minimize
    evaluations = max(evaluations, 2 * depth + 2)
    if shots < (1 if free else 2 * evaluations):
        raise ValueError('%d shots are too few: %d training evaluations need at least %d' % (shots, evaluations, 2 * evaluations))
    rng = np.random.default_rng(seed)
    unit = 2.0 / mixer_gap(inst, mixer)
    if mixer == 'x':
        energy = inst.cost_table() + multiplier * inst.default_penalty * inst.violation_table()
        loss = inst.loss_table()
        def probs(th): return qaoa_x_probabilities(inst, th[:depth], th[depth:] * unit, multiplier, dtype=np.complex64, full=True)
    else:
        energy, loss = inst.cost, inst.loss
        def probs(th): return qaoa_xy_probabilities(inst, th[:depth], th[depth:] * unit)
    norm = float(energy.std())
    seen, used = [], [0]
    per_eval = shots // (2 * evaluations)
    trace = []

    def draw(p, size):
        c = np.cumsum(p, dtype=float)
        return np.minimum(np.searchsorted(c, rng.random(size) * c[-1], side='right'), len(p) - 1)

    def objective(th):
        p = probs(th)
        if free:
            value = float(p @ energy) / norm
        else:
            k = draw(p, per_eval)
            used[0] += per_eval
            seen.append(loss[k].min())
            value = float(energy[k].mean()) / norm
        trace.append((value, th.copy()))
        return value

    starts = [np.concatenate(linear_ramp(depth))]
    if free:
        starts += [np.concatenate([rng.uniform(0, 2, depth), rng.uniform(-1.5, 1.5, depth)]) for _ in range(2)]
    for x0 in starts:
        minimize(objective, x0, method='COBYLA', options=dict(maxiter=100 if free else evaluations, rhobeg=0.3))
    p = probs(min(trace, key=lambda t: t[0])[1])
    final = float(loss[draw(p, shots - used[0])].min())
    best = min([final] + seen)
    return dict(success=float(best == 0), loss=best, success_readout=float(final == 0), loss_readout=final,
                p_opt=float(p[loss == 0].sum()), training_shots=used[0])


# ---- noise ------------------------------------------------------------------------------------------------------------------------

def two_qubit_gates(inst, mixer, depth, multiplier=1.0):
    """Two-qubit gates with all-to-all connectivity: two CX per ZZ term and per XY pair, plus the start state for ``mixer='xy'``."""
    pair = inst.pair
    if mixer == 'x':
        q = multiplier * inst.default_penalty * inst.penalty_q
        return int(2 * depth * np.count_nonzero(np.abs(np.triu(pair + q, 1)) > 1e-12))
    phase = 2 * np.count_nonzero(np.abs(np.triu(pair, 1)) > 1e-12)
    if inst.blocks is not None:
        m, d = inst.blocks.shape
        return int(2 * (d - 1) * m + depth * (phase + m * d * (d - 1)))
    k = inst.shape[1]
    return int(5 * inst.n * k + depth * (phase + inst.n * (inst.n - 1)))


def depolarise(inst, p_full, gates, error, readout=0.0):
    """Feasible-plan probabilities after a global depolarising channel and independent readout flips.

    With probability ``(1 - error) ** gates`` the ideal distribution over all bit strings, otherwise a uniform one.
    """
    keep = (1 - error) ** gates
    p = keep * np.asarray(p_full, float) + (1 - keep) / len(p_full)
    if readout:
        for q in range(inst.n):
            t = p.reshape(-1, 2, 2 ** q)
            p = ((1 - readout) * t + readout * t[:, ::-1]).reshape(-1)
    return p[inst.codes]


def embed(inst, p):
    """Distribution over all bit strings that carries ``p`` on the feasible plans."""
    out = np.zeros(2 ** inst.n)
    out[inst.codes] = p
    return out


# ---- classical solvers (batches of independent runs) ------------------------------------------------------------------------------

def _schedule(length, t0, t1):
    return t0 * (t1 / t0) ** (np.arange(length) / max(length - 1, 1))


def annealing_flip(inst, budget, t0, t1, length, multiplier=1.0, runs=200, seed=0):
    """Single-flip annealing on the penalty QUBO; a new chain starts every ``length`` evaluations.

    Temperatures are in units of ``inst.scale``. Returns the loss of the best feasible candidate of every run.
    """
    rng = np.random.default_rng(seed)
    e = inst.cost_table() + multiplier * inst.default_penalty * inst.violation_table()
    loss = inst.loss_table()
    length = int(np.clip(length, 2, budget))
    temps = _schedule(length - 1, t0 * inst.scale, t1 * inst.scale)
    best = np.ones(runs)
    x = None
    for step in range(budget):
        phase = step % length
        if phase == 0:
            x = rng.integers(0, 2 ** inst.n, runs)
            best = np.minimum(best, loss[x])
            continue
        y = x ^ (1 << rng.integers(0, inst.n, runs))
        best = np.minimum(best, loss[y])
        accept = rng.random(runs) < np.exp(-np.clip((e[y] - e[x]) / temps[phase - 1], 0, 700))
        x = np.where(accept, y, x)
    return best


def annealing_moves(inst, budget, t0, t1, length, runs=200, seed=0):
    """Annealing on feasible plans (reassign one block or swap one item): the classical counterpart of the XY mixer.

    Arguments and result as in :func:`annealing_flip`.
    """
    rng = np.random.default_rng(seed)
    nb = inst.neighbours()
    length = int(np.clip(length, 2, budget))
    temps = _schedule(length - 1, t0 * inst.scale, t1 * inst.scale)
    best = np.ones(runs)
    x = None
    for step in range(budget):
        phase = step % length
        if phase == 0:
            x = rng.integers(0, inst.size, runs)
            best = np.minimum(best, inst.loss[x])
            continue
        y = nb[x, rng.integers(0, nb.shape[1], runs)]
        best = np.minimum(best, inst.loss[y])
        accept = rng.random(runs) < np.exp(-np.clip((inst.cost[y] - inst.cost[x]) / temps[phase - 1], 0, 700))
        x = np.where(accept, y, x)
    return best


def descent_flip(inst, budget, multiplier=1.0, runs=200, seed=0):
    """Best-improvement single-flip descent with restarts on the penalty QUBO; each step examines (and is charged for) ``n`` flips."""
    rng = np.random.default_rng(seed)
    e = inst.cost_table() + multiplier * inst.default_penalty * inst.violation_table()
    loss = inst.loss_table()
    flips = 1 << np.arange(inst.n)
    best = np.ones(runs)
    x = rng.integers(0, 2 ** inst.n, runs)
    left = np.full(runs, budget - 1)
    best = np.minimum(best, loss[x])
    while True:
        go = left >= inst.n
        if not go.any():
            return best
        nb = x[:, None] ^ flips
        best = np.where(go, np.minimum(best, loss[nb].min(1)), best)
        left = left - inst.n * go
        i = e[nb].argmin(1)
        y = nb[np.arange(runs), i]
        better = e[y] < e[x] - 1e-12
        fresh = rng.integers(0, 2 ** inst.n, runs)
        restart = go & ~better & (left >= 1)
        x = np.where(better, y, np.where(restart, fresh, x))
        best = np.where(restart, np.minimum(best, loss[x]), best)
        left = left - restart


def _plan_loss(inst, code):
    if 'order' not in inst._cache:
        order = np.argsort(inst.codes)
        inst._cache['order'] = order, inst.codes[order]
    order, ordered = inst._cache['order']
    return inst.loss[order[np.searchsorted(ordered, code)]]


def _plan_price(inst):
    """Marginal costs examined to construct one plan."""
    return inst.n if inst.blocks is not None else inst.n * inst.shape[1]


def _construct(inst, count, temperature, rng):
    field_ = np.tile(inst.linear, (count, 1))
    code = np.zeros(count, dtype=np.int64)
    taken = np.zeros((count, inst.n), bool)
    row = np.arange(count)
    steps = inst.blocks if inst.blocks is not None else [np.arange(inst.n)] * inst.shape[1]
    for options in steps:
        score = field_[:, options]
        if temperature > 0:
            score = score - temperature * inst.scale * rng.gumbel(size=score.shape)      # softmax choice
        score = np.where(taken[:, options], np.inf, score)
        v = options[score.argmin(1)]
        taken[row, v] = True
        code += 1 << v
        field_ += inst.pair[v]
    return _plan_loss(inst, code)


def constructive_greedy(inst):
    """Loss of the plan built by always taking the cheapest next choice, and the number of marginal costs examined."""
    return float(_construct(inst, 1, 0.0, None)[0]), _plan_price(inst)


def randomised_greedy(inst, budget, temperature, runs=200, seed=0, price=None):
    """Best of repeated constructions with softmax choices at ``temperature`` (units of ``inst.scale``); loss of every run.

    A plan is charged with every marginal cost it examined unless ``price`` is given; ``price=1`` charges it like a circuit shot, whose
    preparation also uses all cost coefficients without being charged for them.
    """
    plans = budget // (price or _plan_price(inst))
    if plans < 1:
        return np.ones(runs)
    rng = np.random.default_rng(seed)
    return _construct(inst, plans * runs, temperature, rng).reshape(runs, plans).min(1)


def branch_and_bound(inst):
    """Exact optimum by depth-first branch and bound with a simple additive bound.

    Returns
    -------
    cost : float
    nodes : int
        Partial plans whose bound was computed until the optimum was proven.
    found : int
        Nodes after which the optimal plan was first held (an anytime user could have stopped there without knowing it).
    """
    pair, negative = inst.pair, np.minimum(inst.pair, 0)
    best, nodes, found = np.inf, 0, 0
    if inst.blocks is not None:
        m = len(inst.blocks)

        def assign(b, partial, field_):
            nonlocal best, nodes, found
            if b == m:
                if partial < best - 1e-12:
                    best, found = partial, nodes
                return
            children = []
            for v in inst.blocks[b]:
                nodes += 1
                f = field_ + pair[v]
                value = partial + field_[v]
                bound = value + (f[inst.blocks[b + 1:]].min(1).sum() if b + 1 < m else 0.0)
                children.append((bound, int(v), value, f))
            for bound, _, value, f in sorted(children, key=lambda c: c[:2]):
                if bound < best - 1e-12:
                    assign(b + 1, value, f)
        assign(0, 0.0, inst.linear)
    else:
        k = inst.shape[1]
        order = np.argsort(inst.linear)
        help_ = np.sort(negative, 1)

        def include(first, left, partial, field_):
            nonlocal best, nodes, found
            if left == 0:
                if partial < best - 1e-12:
                    best, found = partial, nodes
                return
            for pos in range(first, inst.n - left + 1):
                nodes += 1
                rest = order[pos:]
                relaxed = field_[rest] + 0.5 * help_[rest, :left - 1].sum(1)
                if partial + np.partition(relaxed, left - 1)[:left].sum() >= best - 1e-12:
                    return                                             # neither this item nor any later one can help
                v = order[pos]
                include(pos + 1, left - 1, partial + field_[v], field_ + pair[v])
        include(0, k, 0.0, inst.linear)
    return float(best), nodes, found


# ---- equal-effort tuning ----------------------------------------------------------------------------------------------------------

def tune(score, low, high, trials=200, explore=60, step=0.12, seed=0):
    """Maximise ``score(parameters)`` by random search followed by Gaussian steps from the incumbent.

    The same routine and the same number of trials are used for every tuned solver, quantum or classical.

    Returns
    -------
    parameters : numpy.ndarray
    value : float
    """
    rng = np.random.default_rng(seed)
    low, high = np.asarray(low, float), np.asarray(high, float)
    best, best_value = np.full(len(low), 0.5), -np.inf
    for t in range(trials):
        u = rng.random(len(low)) if t < explore else np.clip(best + rng.normal(0, step, len(low)), 0, 1)
        value = score(low + u * (high - low))
        if value > best_value:
            best, best_value = u, value
    return low + best * (high - low), float(best_value)
