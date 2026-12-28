r"""Full hierarchical Bayesian inference for per-person quantum-like (and classical) models.

:mod:`~quantum_mind.applications.personalisation` gives *partial pooling by MAP*: the population prior is
estimated once from per-person maximum-likelihood fits (empirical Bayes) and each person gets a point
estimate. That ignores the uncertainty in the population itself and in each person. This module samples
the full joint posterior of the two-level model

.. math::

    x_i \mid \mu, \Sigma &\sim \mathcal N(\mu, \Sigma), \qquad i = 1..P, \\
    \Sigma &\sim \mathcal W^{-1}(\Psi_0, \nu_0), \qquad \mu \mid \Sigma \sim \mathcal N(\mu_0, \Sigma / \kappa_0), \\
    y_i \mid x_i &\sim \prod_c \mathrm{Multinomial}\bigl(n_{ic}, p_c(x_i)\bigr),

where :math:`x_i` is person *i*'s parameter vector in the model's unconstrained space
(:meth:`quantum_mind.core.Param.to_free`) and :math:`p_c` the model's predicted outcome probabilities.
The sampler is Metropolis-within-Gibbs: :math:`(\mu, \Sigma)` are drawn exactly from their
normal-inverse-Wishart conditional, and each :math:`x_i` by a random-walk Metropolis step whose proposal
covariance adapts during warm-up (and is then frozen, so the kept draws are a valid Markov chain). It
works for any multinomial model class of the library and needs only NumPy. Angle parameters are periodic
(period :math:`2\pi`), so each person's angle is kept on the copy nearest the population mean: the population
distribution of an angle is then a normal on the unwrapped circle, accurate while its spread is well below
:math:`\pi`; chains are checked with the
split-:math:`\hat R` and the effective sample size, and :func:`posterior_predictive_check` compares the data
with replicated data sets.

Examples
--------
>>> import numpy as np
>>> from quantum_mind.families.order_effects import BayesOrderModel
>>> from quantum_mind.applications.hierarchical import fit_hierarchical
>>> rng = np.random.default_rng(0)
>>> data = {i: BayesOrderModel(pA=0.6, pB=0.5, rho=0.3).sample(None, 8, rng) for i in range(6)}
>>> post = fit_hierarchical(BayesOrderModel, data, draws=100, warmup=100, chains=2)
>>> post.person_mean(0).shape
(3,)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ['HierarchicalPosterior', 'fit_hierarchical', 'posterior_predictive_check', 'split_rhat',
           'effective_sample_size']


# --------------------------------------------------------------------------------------- diagnostics
def split_rhat(chains):
    """Split-:math:`\\hat R` (Gelman et al., 2013) of draws shaped (chains, draws).

    Values near 1 (below about 1.01-1.05) indicate that the chains agree.
    """
    x = np.asarray(chains, float)
    if x.ndim != 2 or x.shape[1] < 4:
        raise ValueError('need draws shaped (chains, draws) with at least 4 draws')
    half = x.shape[1] // 2
    x = np.concatenate([x[:, :half], x[:, half:2 * half]], axis=0)
    n = x.shape[1]
    w = x.var(axis=1, ddof=1).mean()
    b = n * x.mean(axis=1).var(ddof=1)
    if w <= 0:                                       # constant chains: fine only if they are all at the same value
        return 1.0 if b <= 0 else float('inf')
    return float(np.sqrt(((n - 1) / n * w + b / n) / w))


def effective_sample_size(chains):
    """Effective sample size of draws shaped (chains, draws), from Geyer's initial positive sequence."""
    x = np.asarray(chains, float)
    m, n = x.shape
    x = x - x.mean(axis=1, keepdims=True)
    var = x.var(axis=1).mean()
    if var <= 0:
        return float(m * n)
    f = np.fft.rfft(x, 2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n
    rho = acov.mean(axis=0) / var
    s, t = 0.0, 1
    while t + 1 < n:
        pair = rho[t] + rho[t + 1]
        if pair < 0:
            break
        s += pair
        t += 2
    return float(m * n / (1 + 2 * s))


# --------------------------------------------------------------------------------------- result
@dataclass
class HierarchicalPosterior:
    """Posterior draws of a hierarchical fit.

    Attributes
    ----------
    model_cls : type
        The model class.
    people : list
        Person keys, in the order of the person axis.
    x : numpy.ndarray
        Person parameters in the free space, shape (chains, draws, people, k).
    mu : numpy.ndarray
        Population mean, shape (chains, draws, k).
    sigma : numpy.ndarray
        Population covariance, shape (chains, draws, k, k).
    acceptance : numpy.ndarray
        Metropolis acceptance rate per chain and person after warm-up, shape (chains, people).
    design, options :
        Passed through to the model.
    """
    model_cls: Any
    people: list
    x: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    acceptance: np.ndarray
    design: object = None
    options: dict = field(default_factory=dict)

    @property
    def names(self):
        """Names of the free parameters."""
        return [p.name for p in self.model_cls.free_params()]

    def _index(self, person):
        return self.people.index(person)

    def person_draws(self, person):
        """All kept draws of one person's free parameters, shape (chains * draws, k)."""
        return self.x[:, :, self._index(person)].reshape(-1, self.x.shape[-1])

    def person_mean(self, person):
        """Posterior mean of one person's free parameters."""
        return self.person_draws(person).mean(axis=0)

    def model(self, person):
        """Model at the posterior mean of the person's free parameters."""
        return self.model_cls.from_vector(self.person_mean(person), **self.options)

    def predict(self, person, design=None):
        """Posterior predictive outcome probabilities for one person (averaged over draws)."""
        design = self.design if design is None else design
        draws = self.person_draws(person)
        step = max(len(draws) // 200, 1)
        preds = [self.model_cls.from_vector(v, **self.options).predict(design) for v in draws[::step]]
        return {c: np.mean([p[c] for p in preds], axis=0) for c in preds[0]}

    def credible_interval(self, person, name, level=0.9):
        """Equal-tailed credible interval of a parameter on its natural (constrained) scale."""
        k = self.names.index(name)
        par = self.model_cls.free_params()[k]
        vals = np.array([par.from_free(v) for v in self.person_draws(person)[:, k]])
        a = (1 - level) / 2
        return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))

    def diagnostics(self):
        """Convergence summary.

        ``max_rhat`` and ``min_ess`` cover every parameter (population mean, log population variances, person
        parameters); ``max_rhat_predictive`` and ``min_ess_predictive`` (a lower bound, from about 100
        draws per chain) cover every person's predicted outcome
        probabilities, which are identified even when the parameters are not (a design that cannot separate
        two parameters leaves a ridge; periodic angles leave copies). For prediction the second pair matters.
        """
        series = [self.mu[..., j] for j in range(self.mu.shape[-1])]
        series += [np.log(self.sigma[..., j, j]) for j in range(self.sigma.shape[-1])]
        series += [self.x[:, :, i, j] for i in range(self.x.shape[2]) for j in range(self.x.shape[3])]
        rhat = [split_rhat(s) for s in series]
        ess = [effective_sample_size(s) for s in series]
        out = {'max_rhat': float(max(rhat)), 'min_ess': float(min(ess)),
               'acceptance': (float(self.acceptance.min()), float(self.acceptance.max()))}
        # Predicted probabilities are identified even where parameters are not (ridges, periodic copies).
        thin = max(self.x.shape[1] // 100, 1)
        pred_series: dict = {}
        for c in range(self.x.shape[0]):
            for j in range(0, self.x.shape[1], thin):
                for i in range(self.x.shape[2]):
                    pred = self.model_cls.from_vector(self.x[c, j, i], **self.options).predict(self.design)
                    for cond, p in pred.items():
                        for o, v in enumerate(np.ravel(p)):
                            pred_series.setdefault((i, cond, o), {}).setdefault(c, []).append(float(v))
        pr = [split_rhat(np.array([v[c] for c in sorted(v)])) for v in pred_series.values()]
        pe = [effective_sample_size(np.array([v[c] for c in sorted(v)])) for v in pred_series.values()]
        out['max_rhat_predictive'] = float(max(pr))
        out['min_ess_predictive'] = float(min(pe))
        return out


# --------------------------------------------------------------------------------------- sampler
def _niw_draw(xs, mu0, kappa0, psi0, nu0, rng):
    """One draw of (mu, Sigma) from the normal-inverse-Wishart conditional given person vectors xs (P, k)."""
    p, k = xs.shape
    xbar = xs.mean(axis=0)
    s = (xs - xbar).T @ (xs - xbar)
    kappa_n, nu_n = kappa0 + p, nu0 + p
    mu_n = (kappa0 * mu0 + p * xbar) / kappa_n
    d = (xbar - mu0)[:, None]
    psi_n = psi0 + s + kappa0 * p / kappa_n * (d @ d.T)
    # Sigma ~ InvWishart(psi_n, nu_n): invert a Wishart(psi_n^-1, nu_n) draw (Bartlett decomposition)
    chol = np.linalg.cholesky(np.linalg.inv(psi_n))
    a = np.zeros((k, k))
    a[np.diag_indices(k)] = np.sqrt(rng.chisquare(nu_n - np.arange(k)))
    a[np.tril_indices(k, -1)] = rng.standard_normal(k * (k - 1) // 2)
    la = chol @ a
    sigma = np.linalg.inv(la @ la.T)
    sigma = 0.5 * (sigma + sigma.T)
    mu = rng.multivariate_normal(mu_n, sigma / kappa_n)
    return mu, sigma


def fit_hierarchical(model_cls, data_by_person, design=None, *, draws=1000, warmup=1000, chains=4, seed=0,
                     prior_scale=2.0, kappa0=0.1, init='pooled', **options):
    """Sample the joint posterior of person parameters and the population distribution.

    Parameters
    ----------
    model_cls : type
        A multinomial model class (any family, quantum-like or classical).
    data_by_person : dict
        ``{person: {condition: counts}}``.
    design : iterable, optional
        Conditions passed to ``predict``.
    draws, warmup, chains : int, optional
        Kept draws and warm-up iterations per chain, and the number of chains.
    seed : int, optional
    prior_scale : float, optional
        Scale of the inverse-Wishart prior (:math:`\\Psi_0 = s^2 (\\nu_0 - k - 1) I` with :math:`\\nu_0 = k + 3`,
        so the prior mean of :math:`\\Sigma` is :math:`s^2 I`) and of the prior on :math:`\\mu` (centred at 0).
    kappa0 : float, optional
        Prior pseudo-count of :math:`\\mu` (small = vague).
    init : dict or 'pooled', optional
        ``{person: free vector}`` starting points, or ``'pooled'`` (default): every person starts at the
        maximum-likelihood fit to everyone's data combined, jittered per chain. Starting all people on the same
        branch matters for quantum-like models, whose angle parameters are periodic: the likelihood repeats,
        the posterior is multimodal, and chains started apart can sit in different copies of the same mode
        (:meth:`HierarchicalPosterior.diagnostics` then reports a large :math:`\\hat R`).
    **options
        Structural options of the model.

    Returns
    -------
    HierarchicalPosterior
    """
    if getattr(model_cls, 'LOSS', 'multinomial') != 'multinomial':
        raise ValueError('fit_hierarchical supports multinomial models')
    people = list(data_by_person)
    if len(people) < 2:
        raise ValueError('need at least two people')
    k = len(model_cls.free_params())
    if k == 0:
        raise ValueError('the model has no free parameters')
    rng = np.random.default_rng(seed)
    nu0 = k + 3
    psi0 = prior_scale ** 2 * (nu0 - k - 1) * np.eye(k)
    mu0 = np.zeros(k)
    default = model_cls(**options).to_vector()
    if isinstance(init, str):
        if init != 'pooled':
            raise ValueError("init must be a dict or 'pooled'")
        from ..core.fit import fit
        pooled: dict = {}
        for d in data_by_person.values():
            for cond, counts in d.items():
                pooled[cond] = pooled.get(cond, 0) + np.asarray(counts, float)
        default = fit(model_cls, pooled, design, restarts=6, rng=np.random.default_rng(seed), **options).model.to_vector()
        init = None

    def loglik(v, person):
        try:
            ll = model_cls.from_vector(v, **options).loglik(data_by_person[person], design)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return -np.inf
        return ll if np.isfinite(ll) else -np.inf

    angles = np.array([p.kind == 'angle' for p in model_cls.free_params()])
    P = len(people)
    out_x = np.empty((chains, draws, P, k))
    out_mu = np.empty((chains, draws, k))
    out_sigma = np.empty((chains, draws, k, k))
    acc = np.zeros((chains, P))
    for c in range(chains):
        x = np.array([np.asarray(init[p], float) if init and p in init else default for p in people], float)
        x = x + 0.3 * rng.standard_normal(x.shape)
        ll = np.array([loglik(x[i], p) for i, p in enumerate(people)])
        scale = np.full(P, 2.38 ** 2 / k * 0.5)
        prop = np.stack([np.eye(k)] * P)
        hist: list[list] = [[] for _ in range(P)]
        mu, sigma = x.mean(axis=0), np.eye(k)
        for it in range(warmup + draws):
            mu, sigma = _niw_draw(x, mu0, kappa0, psi0, nu0, rng)
            prec = np.linalg.inv(sigma)
            for i, person in enumerate(people):
                cand = x[i] + rng.multivariate_normal(np.zeros(k), scale[i] * prop[i])
                lc = loglik(cand, person)
                d_new, d_old = cand - mu, x[i] - mu
                log_a = lc - ll[i] - 0.5 * (d_new @ prec @ d_new - d_old @ prec @ d_old)
                ok = np.log(rng.random()) < log_a
                if ok:
                    x[i], ll[i] = cand, lc
                if angles.any():                       # angles live on a circle: keep the copy nearest mu
                    x[i, angles] -= 2 * np.pi * np.round((x[i, angles] - mu[angles]) / (2 * np.pi))
                if it < warmup:                       # adapt the proposal, then freeze it
                    scale[i] *= np.exp(3.0 * (float(ok) - 0.3) / (it + 1) ** 0.6)
                    hist[i].append(x[i].copy())
                    if it >= 50 and it % 50 == 0:
                        h = np.array(hist[i][len(hist[i]) // 2:])
                        prop[i] = np.cov(h.T).reshape(k, k) + 1e-6 * np.eye(k)
                else:
                    acc[c, i] += ok
            if it >= warmup:
                j = it - warmup
                out_x[c, j], out_mu[c, j], out_sigma[c, j] = x, mu, sigma
    return HierarchicalPosterior(model_cls=model_cls, people=people, x=out_x, mu=out_mu, sigma=out_sigma,
                                 acceptance=acc / draws, design=design, options=dict(options))


def posterior_predictive_check(post, data_by_person, n_rep=200, seed=0):
    """Posterior predictive check with the chi-square discrepancy (Gelman, Meng & Stern, 1996).

    For draws :math:`x^{(s)}` the discrepancy :math:`T(y, x) = \\sum_{i,c,o} (y_{ico} - n_{ic}p_{co})^2 / (n_{ic}p_{co})`
    is computed for the observed data and for a data set replicated from the same draw; the posterior
    predictive p-value is :math:`P(T(y^{rep}, x) \\ge T(y, x))`. Values near 0 or 1 flag misfit; about 0.5
    is consistent with the model.

    Returns
    -------
    dict
        ``p_value`` overall, ``p_value_by_person`` and the observed and replicated discrepancies.
    """
    rng = np.random.default_rng(seed)
    flat = post.x.reshape(-1, *post.x.shape[2:])
    idx = rng.choice(len(flat), size=min(n_rep, len(flat)), replace=False)
    t_obs, t_rep = np.zeros((len(idx), len(post.people))), np.zeros((len(idx), len(post.people)))
    for s, j in enumerate(idx):
        for i, person in enumerate(post.people):
            model = post.model_cls.from_vector(flat[j, i], **post.options)
            pred = model.predict(post.design)
            for cond, counts in data_by_person[person].items():
                counts = np.asarray(counts, float)
                n = counts.sum()
                p = np.clip(np.asarray(pred[cond], float), 1e-12, None)
                p = p / p.sum()
                rep = rng.multinomial(int(n), p)
                e = n * p
                t_obs[s, i] += np.sum((counts - e) ** 2 / e)
                t_rep[s, i] += np.sum((rep - e) ** 2 / e)
    return {'p_value': float(np.mean(t_rep.sum(1) >= t_obs.sum(1))),
            'p_value_by_person': {p: float(np.mean(t_rep[:, i] >= t_obs[:, i])) for i, p in enumerate(post.people)},
            't_obs': t_obs.sum(1), 't_rep': t_rep.sum(1)}
