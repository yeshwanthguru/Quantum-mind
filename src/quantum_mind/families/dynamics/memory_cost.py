r"""How much classical memory does it take to imitate a quantum-like mind?

Named models are compared elsewhere in this package. Here whole classes are compared. The same yes/no question is asked :math:`L` times,
with
the same evidence in between, so the same rule applies at every step:

* :class:`ClassicalMachine`: **any** classical mind with ``d`` internal states. ``T[a, s, s']`` is the probability to answer ``a`` and
move from
  ``s`` to ``s'``. Asking may change the person in any way. At equal spacing the reset chain, Markov switching and full collapse with
  misreport are
  special cases with ``d = 2``.
* :class:`QubitMachine`: **any** two-level quantum system, with a general instrument of four Kraus operators per answer. It contains every
  classical machine with two states.

:func:`fit_machine` finds the machine nearest to a set of answers, or to the exact distribution of another model, and :func:`imitation`
reports how far that is.
A quantum-like model at distance 0 from the class ``d = 2`` says nothing that two classical states cannot say.

The idea that memory separates classical from quantum sequences of answers is from physics: Budroni, Fagundes & Kleinmann (2019),
https://doi.org/10.1088/1367-2630/ab3cb4, and Vieira & Budroni (2022), https://doi.org/10.22331/q-2022-01-18-623, whose bounds for the
sequence
``0...01`` the tests reproduce. The use on human answers is ours, and no result here says that a mind is quantum.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize

__all__ = ['ClassicalMachine', 'QubitMachine', 'MachineFit', 'all_answers', 'zeno_instrument', 'fit_machine', 'imitation', 'one_tick']


def all_answers(L):
    """All ``2**L`` answer sequences as rows of 0 and 1."""
    return (np.arange(2 ** L)[:, None] >> np.arange(L)[::-1]) & 1


def one_tick(L):
    """The sequence ``0...01`` as a one-row array."""
    return np.eye(L, dtype=int)[-1:]


def _softmax(x):
    z = np.exp(x - x.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def _sweep(v, M, seqs):
    """Probabilities of the sequences, and the sums needed for gradients.

    A machine is a row vector ``v`` and one matrix ``M[a]`` per answer; the probability is ``v M[a1] ... M[aL] u`` with ``u`` such that
    nothing is lost.
    Real for both classes (the qubit uses the Pauli basis).
    """
    n, L = seqs.shape
    f = np.empty((L + 1, n, len(v)))
    f[0] = v
    for t in range(L):
        f[t + 1] = np.einsum('ni,nij->nj', f[t], M[seqs[:, t]])
    return f


class ClassicalMachine:
    """Any classical machine with ``d`` states.

    Parameters
    ----------
    start : array (d,)
        Distribution of the state before the first question.
    T : array (2, d, d)
        ``T[a, s, s']``, summing to 1 over ``a`` and ``s'``.
    """

    kind = 'classical'

    def __init__(self, start, T):
        self.start, self.T = np.asarray(start, float), np.asarray(T, float)
        d = len(self.start)
        if self.T.shape != (2, d, d) or np.any(self.T < 0) or np.any(self.start < 0):
            raise ValueError('need a distribution over d states and non-negative T of shape (2, d, d)')
        if not (np.isclose(self.start.sum(), 1) and np.allclose(self.T.sum(axis=(0, 2)), 1)):
            raise ValueError('probabilities must sum to 1')

    @property
    def states(self):
        return len(self.start)

    @property
    def name(self):
        return 'classical, %d state%s' % (self.states, '' if self.states == 1 else 's')

    @property
    def k(self):
        """Numbers that the answer probabilities can depend on, ``d ** 2 + d - 1``.

        A machine is written with ``2 d ** 2 - 1`` free numbers, but ``d ** 2 - d`` of them only redescribe the hidden states.
        """
        return self.states ** 2 + self.states - 1

    def _linear(self):
        return self.start, self.T, np.ones(self.states)

    def probs(self, seqs):
        """Probability of each answer sequence (rows of 0 and 1)."""
        v, M, u = self._linear()
        return np.clip(_sweep(v, M, np.atleast_2d(seqs))[-1] @ u, 0, None)

    def next_yes(self, seqs):
        """Probability that the next answer is 1 after each of the given sequences."""
        v, M, u = self._linear()
        s = _sweep(v, M, np.atleast_2d(seqs))[-1]
        return np.clip(s @ M[1] @ u / np.maximum(s @ u, 1e-300), 0, 1)

    def simulate(self, n, L, rng=None):
        """Answers of ``n`` simulated people to ``L`` questions."""
        rng = np.random.default_rng(rng)
        v, M, u = self._linear()
        s, out = np.tile(v, (n, 1)), np.empty((n, L), int)
        for t in range(L):
            p = np.clip(s @ M[1] @ u / (s @ u), 0, 1)
            out[:, t] = rng.random(n) < p
            s = np.einsum('ni,nij->nj', s, M[out[:, t]])
            s /= (s @ u)[:, None]
        return out


class QubitMachine(ClassicalMachine):
    """Any two-level quantum system asked the same yes/no question repeatedly.

    Parameters
    ----------
    rho : array (2, 2)
        State before the first question.
    K : array (2, r, 2, 2)
        Kraus operators of each answer; ``sum K^dagger K = 1`` over all of them.
    """

    kind = 'quantum'

    def __init__(self, rho, K):
        self.rho, self.K = np.asarray(rho, complex), np.asarray(K, complex)
        if self.rho.shape != (2, 2) or self.K.ndim != 4 or self.K.shape[0] != 2 or self.K.shape[2:] != (2, 2):
            raise ValueError('need a 2 x 2 state and Kraus operators of shape (2, r, 2, 2)')
        if not np.isclose(np.trace(self.rho).real, 1) or np.any(np.linalg.eigvalsh(self.rho) < -1e-9):
            raise ValueError('rho is not a state')
        if not np.allclose(np.einsum('arji,arjk->ik', self.K.conj(), self.K), np.eye(2)):
            raise ValueError('the Kraus operators do not sum to 1')

    states = 2                                                        # type: ignore[assignment]
    name = 'any qubit'                                                # type: ignore[assignment]
    k = 19                                                            # type: ignore[assignment]  # state 3, instrument 2 * 16 - 4, description -12

    @classmethod
    def from_classical(cls, m):
        """The same answers from a qubit, for a classical machine with two states."""
        if m.states != 2:
            raise ValueError('only machines with two states fit into a qubit')
        K = np.zeros((2, 4, 2, 2), complex)
        for a in range(2):
            for s in range(2):
                for s2 in range(2):
                    K[a, 2 * s + s2, s2, s] = np.sqrt(m.T[a, s, s2])
        return cls(np.diag(m.start), K)

    def _linear(self):
        rho = np.einsum('kij,ji->k', _PAULI, self.rho).real
        M = np.einsum('kij,arjl,mln,arin->amk', _PAULI, self.K, _PAULI, self.K.conj()).real / 2
        return rho, M, np.array([1.0, 0, 0, 0])


_PAULI = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def zeno_instrument(angle, eps, coherence=1.0):
    """The quantum Zeno model of judgement as a machine: rotate by ``angle``, then an unsharp judgement with error ``eps``.

    ``coherence`` 1 is the square-root measurement of the original article; 0 is full collapse plus misreport, which two classical
    states reproduce.
    """
    U = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    if not (0 <= eps <= 0.5 and 0 <= coherence <= 1):
        raise ValueError('eps must be in [0, 0.5] and coherence in [0, 1]')
    E = [np.sqrt([1 - eps, eps]), np.sqrt([eps, 1 - eps])]
    # keeping a share c of the coherence = the root operator with weight (1+c)/2 and the same with a sign flip with weight (1-c)/2
    K = [[np.sqrt((1 + coherence) / 2) * np.diag(e) @ U, np.sqrt((1 - coherence) / 2) * np.diag(e * [1, -1]) @ U] for e in E]
    return QubitMachine(np.diag([1.0, 0.0]), np.array(K))


@dataclass
class MachineFit:
    """Result of :func:`fit_machine`.

    ``loglik`` is the weighted sum of log-probabilities, ``spread`` the gap between the two best starts and ``hits`` the number of starts
    that ended within 1e-6 (per unit of weight) of the best. Neither proves that the best machine was found: several starts can end in the
    same local maximum. ``hits = 1`` is a reason to use more starts.
    """

    machine: Any
    loglik: float
    starts: int
    spread: float = field(default=float('nan'))
    hits: int = 1


def _objective(kind, d, seqs, w, r):
    """Negative weighted log-likelihood and its gradient as a function of unconstrained numbers."""
    n, L = seqs.shape
    onehot = np.stack([(seqs == a) for a in range(2)]).astype(float)   # answer, sequence, step

    def common(v, M, u):
        f = _sweep(v, M, seqs)
        b = np.tile(u, (n, 1))
        p = np.maximum(f[-1] @ u, 1e-300)
        g = w / p
        dM = np.zeros_like(M)
        for t in range(L - 1, -1, -1):
            dM += np.einsum('an,ni,nj->aij', onehot[:, :, t] * g, f[t], b)
            b = np.einsum('nij,nj->ni', M[seqs[:, t]], b)
        return float(w @ np.log(p)), g @ b, dM

    if kind == 'classical':
        def fun(x):
            v, Y = _softmax(x[:d]), _softmax(x[d:].reshape(d, 2 * d))
            ll, dv, dM = common(v, Y.reshape(d, 2, d).transpose(1, 0, 2), np.ones(d))
            G = dM.transpose(1, 0, 2).reshape(d, 2 * d)
            return -ll, -np.concatenate([v * (dv - v @ dv), (Y * (G - (Y * G).sum(1, keepdims=True))).ravel()])

        def build(x):
            return ClassicalMachine(_softmax(x[:d]), _softmax(x[d:].reshape(d, 2 * d)).reshape(d, 2, d).transpose(1, 0, 2))
        return fun, build

    size = 2 * r * 4                                                  # real numbers in each of Re A, Im A

    def unpack(x):
        A = (x[2:2 + size] + 1j * x[2 + size:]).reshape(4 * r, 2)      # all Kraus operators stacked: an isometry after normalisation
        lam, V = np.linalg.eigh(A.conj().T @ A)
        return x[:2], A, np.maximum(lam, 1e-12), V

    def state(x):
        q = _softmax(x[:2])
        return q, np.array([1.0, 0, 0, q[0] - q[1]])                  # diagonal without loss: the instrument can absorb a rotation

    def qubit_fun(x):
        _, A, lam, V = unpack(x)
        W = (V * lam ** -0.5) @ V.conj().T
        K = (A @ W).reshape(2, r, 2, 2)
        q, v = state(x)
        M = np.einsum('kij,arjl,mln,arin->amk', _PAULI, K, _PAULI, K.conj(), optimize=_PATH).real / 2
        ll, dv, dM = common(v, M, np.array([1.0, 0, 0, 0]))
        # d ll = Re sum conj(G) dK
        G = np.einsum('amk,kij,arjl,mln->arin', dM, _PAULI, K, _PAULI, optimize=_PATH).reshape(4 * r, 2)
        H = G.conj().T @ A                                            # part that goes through W = (A^dagger A)^(-1/2)
        s = lam ** -0.5
        with np.errstate(divide='ignore', invalid='ignore'):
            F = np.where(np.abs(lam[:, None] - lam) > 1e-9 * lam.max(), (s[:, None] - s) / (lam[:, None] - lam), -0.5 * lam ** -1.5)
        Q = V @ (F * (V.conj().T @ H @ V)) @ V.conj().T               # d ll = Re tr(H dW) = Re tr(Q dS), dS = dA^dagger A + A^dagger dA
        gA = G @ W + A @ (Q + Q.conj().T)
        gq = q * (dv[3] * np.array([1.0, -1.0]) - dv[3] * (q[0] - q[1]))
        return -ll, -np.concatenate([gq, gA.real.ravel(), gA.imag.ravel()])

    def qubit_build(x):
        _, A, lam, V = unpack(x)
        q, _ = state(x)
        return QubitMachine(np.diag(q), (A @ (V * lam ** -0.5) @ V.conj().T).reshape(2, r, 2, 2))
    return qubit_fun, qubit_build


_PATH = ['einsum_path', (0, 1), (0, 2), (0, 1)]


#: Random starts by number of classical states. For 2 and 3 states several of them found the best machine in all cases tested. With 4 states
#: this holds for the published sequences, but not for the distribution of a qubit, where often only one start does.
_STARTS = {1: 4, 2: 40, 3: 120, 4: 250}


def _vector(m, rng, noise):
    """Unconstrained numbers of a machine, moved a little so that no entry is stuck at 0."""
    if m.kind == 'classical':
        x = np.concatenate([np.log(m.start + 1e-4), np.log(m.T.transpose(1, 0, 2) + 1e-4).ravel()])
    else:
        p, V = np.linalg.eigh(m.rho)
        A = np.einsum('ij,arjk,kl->aril', V.conj().T, m.K, V)          # basis in which the start is diagonal
        if A.shape[1] > 4:                                            # four operators per answer are always enough
            svd = [np.linalg.svd(a.reshape(-1, 4), full_matrices=False) for a in A]
            A = np.array([(s[:, None] * Vh).reshape(4, 2, 2) for _, s, Vh in svd])
        A = np.concatenate([A, np.zeros((2, 4 - A.shape[1], 2, 2))], axis=1) if A.shape[1] < 4 else A
        x = np.concatenate([np.log(np.clip(p, 0, None) + 1e-6), A.real.ravel(), A.imag.ravel()])
    return x + noise * rng.standard_normal(len(x))


def fit_machine(seqs, weights=None, states=2, quantum=False, starts=None, init=(), seed=0, maxiter=2000):
    """The machine that makes the given sequences most likely, as far as a local search from many starts can find it.

    Parameters
    ----------
    seqs : array (n, L)
        Answer sequences of equal length, 0 or 1. Repeated rows are merged.
    weights : array (n,), optional
        Counts, or the probabilities of an exact distribution (default 1 each).
    states : int
        Internal states of the classical machine.
    quantum : bool
        Fit a qubit instead (``states`` is then ignored).
    starts : int, optional
        Random starts. The likelihood has many local maxima, more with more states, so the default is 40, 120 and 250 for two, three and
        four classical states (400 above) and 8 for a qubit. :attr:`MachineFit.hits` counts the starts that found the best value.
        **With four or more states the result is not reliably the best machine** (in one test, 3.5% between seeds). For sequences
        of 12 answers the default takes about half a minute with two states and three minutes with three.
    init : iterable of machines
        Further starting points. A classical machine with two states is accepted by a qubit.
    """
    seqs = np.atleast_2d(np.asarray(seqs))
    w = np.ones(len(seqs)) if weights is None else np.asarray(weights, float)
    if len(w) != len(seqs) or not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0 or np.any((seqs != 0) & (seqs != 1)):
        raise ValueError('need sequences of 0 and 1 with finite, non-negative weights')
    seqs = seqs.astype(int)
    if states < 1:
        raise ValueError('need at least one state')
    if starts is None:
        starts = 8 if quantum else _STARTS.get(int(states), 400)
    seqs, inv = np.unique(seqs, axis=0, return_inverse=True)
    w = np.bincount(np.ravel(inv), weights=w)
    seqs, w = seqs[w > 0], w[w > 0]
    total = w.sum()
    r = 4
    fun, build = _objective('quantum' if quantum else 'classical', int(states), seqs, w / total, r)
    size = 2 + 16 * r if quantum else states + 2 * states ** 2
    rng = np.random.default_rng(seed)
    xs = [_vector(QubitMachine.from_classical(m) if quantum and m.kind == 'classical' else m, rng, 1e-3) for m in init]
    xs += [rng.standard_normal(size) * (1.0 if quantum else 2.0) for _ in range(starts)]
    if not xs:
        raise ValueError('need at least one start')
    res = sorted((minimize(fun, x, jac=True, method='L-BFGS-B',
                    options=dict(maxiter=maxiter, maxfun=2 * maxiter, ftol=1e-13, gtol=1e-8)) for x in xs),
                 key=lambda s: s.fun)
    if res[0].status == 1:
        warnings.warn('the best fit stopped at the limit of %d iterations before it converged' % maxiter, RuntimeWarning, stacklevel=2)
    return MachineFit(build(res[0].x), -res[0].fun * total, len(xs), (res[1].fun - res[0].fun) * total if len(res) > 1 else float('nan'),
                      sum(s.fun < res[0].fun + 1e-6 for s in res))


def imitation(target, L, states=2, starts=None, seed=0, power=0.9):
    """How well can a classical machine with ``states`` states imitate ``target`` over ``L`` questions?

    Returns
    -------
    dict
        ``nats`` per person (Kullback-Leibler distance from the target to the nearest machine found, so an upper bound on the distance to
        the class), ``tv`` (total variation), ``people`` needed for the likelihood ratio to name the target with probability ``power`` when
        the target is true (normal approximation; the other direction can need slightly more; infinite below 1e-7 nats, the numerical
        limit), ``machine``, and ``spread`` and ``hits`` of the fit (see :class:`MachineFit`).
    """
    from scipy.stats import norm
    seqs = all_answers(L)
    p = target.probs(seqs)
    f = fit_machine(seqs, p, states=states, starts=starts, seed=seed)
    q = f.machine.probs(seqs)
    on = p > 0
    lr = np.log(p[on]) - np.log(np.maximum(q[on], 1e-300))
    D = float(max(p[on] @ lr, 0.0))
    sd = float(np.sqrt(max(p[on] @ lr ** 2 - D ** 2, 0.0)))
    people = float(max((norm.ppf(power) * sd / D) ** 2, 1.0)) if D > 1e-7 else float('inf')
    return dict(nats=D, tv=float(np.abs(p - q).sum() / 2), people=people, machine=f.machine, spread=f.spread, hits=f.hits)
