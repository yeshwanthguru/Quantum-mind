r"""Contextuality-by-Default for two yes/no questions asked in two orders.

Dzhafarov, Zhang and Kujala (2015) ask whether a question-order data set is contextual beyond what the direct influence of
order on each answer explains. With answers coded ±1 and :math:`A_o, B_o` the answers in order :math:`o`, the system is
noncontextual exactly when

.. math:: \Delta C = |\langle A_1 B_1\rangle - \langle A_2 B_2\rangle|
          - |\langle A_1\rangle - \langle A_2\rangle| - |\langle B_1\rangle - \langle B_2\rangle| \le 0 .

The QQ equality makes the first term zero, so it implies noncontextuality: the two are not separate findings. The method is
theirs; this module only computes it, with a bootstrap interval.
"""
from __future__ import annotations

import numpy as np

__all__ = ['order_contextuality']


def _delta(ab, ba):
    """ab: [yy, yn, ny, nn], first letter = question A asked first; ba: first letter = question B asked first."""
    p, q = (np.asarray(x, float) / np.sum(x, axis=-1, keepdims=True) for x in (ab, ba))
    corr = [x[..., 0] + x[..., 3] - x[..., 1] - x[..., 2] for x in (p, q)]
    first = [2 * (x[..., 0] + x[..., 1]) - 1 for x in (p, q)]
    second = [2 * (x[..., 0] + x[..., 2]) - 1 for x in (p, q)]
    influence = np.abs(first[0] - second[1]) + np.abs(second[0] - first[1])
    return np.abs(corr[0] - corr[1]) - influence, influence


def order_contextuality(counts, n_boot=5000, confidence=0.95, rng=None):
    """Degree of contextuality of question-order counts.

    Parameters
    ----------
    counts : dict
        ``{'AB': [yy, yn, ny, nn], 'BA': [...]}``, the first letter being the answer to the question asked first (the format
        of :mod:`quantum_mind.families.order_effects`).
    n_boot : int
        Bootstrap samples of people within each order (percentile interval).

    Returns
    -------
    dict
        ``delta_c``, ``ci``, ``direct_influence``, ``contextual`` (the point value is above 0) and ``contextual_supported``
        (the whole interval is above 0).

    Examples
    --------
    >>> r = order_contextuality({'AB': [50, 0, 0, 50], 'BA': [0, 50, 50, 0]}, rng=0)   # opposite correlations, same margins
    >>> float(r['delta_c']), r['contextual_supported']
    (2.0, True)
    """
    ab, ba = (np.asarray(counts[k], float) for k in ('AB', 'BA'))
    if ab.shape != (4,) or ba.shape != (4,) or min(ab.min(), ba.min()) < 0 or min(ab.sum(), ba.sum()) <= 0:
        raise ValueError('each order needs four non-negative counts with a positive total')
    rng = np.random.default_rng(rng)
    d, infl = _delta(ab, ba)
    boot = _delta(*(rng.multinomial(int(round(x.sum())), x / x.sum(), size=n_boot) for x in (ab, ba)))[0]
    lo, hi = np.quantile(boot, [(1 - confidence) / 2, (1 + confidence) / 2])
    return dict(delta_c=float(d), ci=(float(lo), float(hi)), direct_influence=float(infl), contextual=bool(d > 1e-12),
                contextual_supported=bool(lo > 0))
