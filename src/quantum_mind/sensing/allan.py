r"""Allan variance and fitting of the standard inertial noise terms.

:func:`allan_deviation` computes the overlapping Allan deviation of a rate signal (accelerometer or gyroscope samples);
:func:`fit_allan` fits the standard noise model (IEEE Std 952 / 1293) by non-negative least squares on the Allan variance:

.. math::

    \sigma^2(\tau) = \frac{3Q^2}{\tau^2} + \frac{N^2}{\tau} + \frac{2\ln 2}{\pi} B^2 + \frac{K^2 \tau}{3},

with quantisation noise :math:`Q`, white noise (velocity or angle random walk) :math:`N`, bias instability :math:`B` and
rate random walk :math:`K` (the bias random-walk density used by :class:`~quantum_mind.sensing.Sensor`). Bias instability is
a flicker process that the constant term only approximates. :func:`simulate_imu_noise` makes test signals with known
:math:`N` and :math:`K` (simulated data).
"""
from __future__ import annotations

import numpy as np

__all__ = ['allan_deviation', 'fit_allan', 'simulate_imu_noise']


def allan_deviation(x, rate_hz, taus=None, n_taus=30):
    """Overlapping Allan deviation.

    Parameters
    ----------
    x : array_like
        Rate samples (for example m/s^2 or rad/s), equally spaced.
    rate_hz : float
        Sample rate.
    taus : array_like, optional
        Averaging times in seconds (rounded to whole samples); default ``n_taus`` log-spaced values from one sample to a
        tenth of the record.
    n_taus : int, optional

    Returns
    -------
    taus : numpy.ndarray
    adev : numpy.ndarray
    n_clusters : numpy.ndarray
        Number of independent clusters per tau (the estimate's confidence shrinks as this falls).
    """
    x = np.asarray(x, float)
    dt = 1.0 / rate_hz
    n = len(x)
    if taus is None:
        m = np.unique(np.logspace(0, np.log10(max(n // 10, 2)), n_taus).astype(int))
    else:
        m = np.unique(np.maximum(1, np.round(np.asarray(taus) / dt).astype(int)))
    m = m[m <= (n - 1) // 2]
    theta = np.concatenate([[0.0], np.cumsum(x) * dt])          # integrated signal
    adev = []
    for k in m:
        d = theta[2 * k:] - 2 * theta[k:-k] + theta[:-2 * k]
        adev.append(np.sqrt(np.sum(d ** 2) / (2 * (k * dt) ** 2 * len(d))))
    return m * dt, np.array(adev), n // m


def fit_allan(taus, adev, terms=('Q', 'N', 'B', 'K'), weights=None):
    """Fit the noise terms to an Allan deviation curve (non-negative least squares on the variance).

    Each point is weighted by the inverse of its variance (relative errors), so every decade of tau counts.

    Parameters
    ----------
    taus, adev : array_like
        From :func:`allan_deviation`.
    terms : tuple of str, optional
        Which of ``'Q', 'N', 'B', 'K'`` to fit.
    weights : array_like, optional
        Extra weights per point (for example the number of clusters).

    Returns
    -------
    dict
        Fitted ``Q``, ``N``, ``B``, ``K`` (0 for terms left out) and ``model``, the fitted Allan deviation at ``taus``.
    """
    t = np.asarray(taus, float)
    v = np.asarray(adev, float) ** 2
    if not (len(t) and np.isfinite(t).all() and np.isfinite(v).all() and (t > 0).all() and (v > 0).all()):
        raise ValueError('taus and adev must be finite and positive (a constant or invalid signal has no noise to fit)')
    basis = {'Q': 3.0 / t ** 2, 'N': 1.0 / t, 'B': np.full_like(t, 2 * np.log(2) / np.pi), 'K': t / 3.0}
    A = np.stack([basis[k] for k in terms], axis=1)
    w = 1.0 / v * (np.ones_like(t) if weights is None else np.sqrt(np.asarray(weights, float)))
    coef = _nnls(A * w[:, None], v * w)
    out = {k: 0.0 for k in 'QNBK'}
    for k, c in zip(terms, coef):
        out[k] = float(np.sqrt(c))
    out['model'] = np.sqrt(A @ coef)
    return out


def _nnls(A, b, iters=500):
    """Small non-negative least squares (Lawson-Hanson active set)."""
    n = A.shape[1]
    x, passive = np.zeros(n), np.zeros(n, bool)
    for _ in range(iters):
        w = A.T @ (b - A @ x)
        if passive.all() or np.max(np.where(passive, -np.inf, w)) <= 1e-12 * np.abs(w).max(initial=1):
            break
        passive[int(np.argmax(np.where(passive, -np.inf, w)))] = True
        while True:
            z = np.zeros(n)
            z[passive] = np.linalg.lstsq(A[:, passive], b, rcond=None)[0]
            if np.all(z[passive] > 0):
                x = z
                break
            neg = passive & (z <= 0)
            alpha = np.min(x[neg] / (x[neg] - z[neg] + 1e-300))
            x = x + alpha * (z - x)
            passive &= x > 1e-15
    return x


def simulate_imu_noise(n, rate_hz, N=0.0, K=0.0, bias=0.0, rng=None):
    """Rate samples with white noise of density ``N`` and a bias random walk of density ``K`` (simulated).

    Returns
    -------
    numpy.ndarray
    """
    rng = np.random.default_rng(0) if rng is None else rng
    dt = 1.0 / rate_hz
    white = N / np.sqrt(dt) * rng.standard_normal(n)
    walk = bias + np.cumsum(K * np.sqrt(dt) * rng.standard_normal(n))
    return white + walk
