"""Hierarchical Bayesian inference: diagnostics, sampler, posterior predictive check and the study script."""
import sys
from pathlib import Path

import numpy as np
import pytest

from quantum_mind.applications.hierarchical import (effective_sample_size, fit_hierarchical,
                                                    posterior_predictive_check, split_rhat)
from quantum_mind.families.order_effects import BayesOrderModel
from quantum_mind.families.perception import QuantumZenoBistableModel

ROOT = Path(__file__).resolve().parents[1]


def test_rhat_and_ess_on_known_chains():
    rng = np.random.default_rng(0)
    iid = rng.standard_normal((4, 1000))
    assert split_rhat(iid) < 1.01
    assert effective_sample_size(iid) > 2500
    apart = iid + np.arange(4)[:, None]                      # chains in different places
    assert split_rhat(apart) > 1.5
    ar = np.zeros((4, 1000))
    for t in range(1, 1000):
        ar[:, t] = 0.95 * ar[:, t - 1] + rng.standard_normal(4)
    assert effective_sample_size(ar) < 0.1 * 4000            # strongly autocorrelated
    with pytest.raises(ValueError):
        split_rhat(np.zeros(5))


def test_hierarchical_fit_recovers_the_population_and_converges():
    rng = np.random.default_rng(1)
    true_mu, true_sd = 0.3, 0.4
    people = {i: QuantumZenoBistableModel.from_vector([true_mu + true_sd * rng.standard_normal()]).sample(None, 40, rng)
              for i in range(10)}
    post = fit_hierarchical(QuantumZenoBistableModel, people, draws=400, warmup=400, chains=3, seed=2)
    d = post.diagnostics()
    assert d['max_rhat'] < 1.1 and d['max_rhat_predictive'] < 1.1 and d['min_ess'] > 50
    assert abs(post.mu.mean() - true_mu) < 0.4
    p = post.predict(0)
    assert all(abs(v.sum() - 1) < 1e-9 for v in p.values())
    lo, hi = post.credible_interval(0, 'g')
    assert lo < hi
    assert post.person_draws(0).shape == (3 * 400, 1)
    ppc = posterior_predictive_check(post, people, n_rep=50)
    assert 0 <= ppc['p_value'] <= 1 and set(ppc['p_value_by_person']) == set(people)


def test_hierarchical_shrinks_sparse_people_toward_the_population():
    rng = np.random.default_rng(3)
    data = {i: BayesOrderModel(pA=0.7, pB=0.4, rho=0.2).sample(None, 30, rng) for i in range(8)}
    data['sparse'] = {'AB': np.array([2, 0, 0, 0]), 'BA': np.array([2, 0, 0, 0])}      # extreme answers, very few
    post = fit_hierarchical(BayesOrderModel, data, draws=300, warmup=300, chains=2)
    from quantum_mind.core.fit import fit
    mle = fit(BayesOrderModel, data['sparse'], None, restarts=4, rng=np.random.default_rng(0)).model
    assert abs(post.model('sparse').pA - 0.7) < abs(mle.pA - 0.7)


def test_hierarchical_validates_inputs():
    one = {0: {'AB': np.array([1, 1, 1, 1]), 'BA': np.array([1, 1, 1, 1])}}
    with pytest.raises(ValueError):
        fit_hierarchical(BayesOrderModel, one)
    with pytest.raises(ValueError):
        fit_hierarchical(BayesOrderModel, {**one, 1: one[0]}, init='other')


def test_hierarchical_benchmark_quick_runs():
    sys.path.insert(0, str(ROOT / 'benchmarks'))
    import hierarchical_inference_benchmark as b
    res = b.main(['--quick'])
    fam = next(iter(res['task']))
    assert set(res['task'][fam]['log_loss']) == {'per-person ML', 'MAP partial pooling', 'hierarchical posterior'}
    assert 'max_rhat_predictive' in res['control'][fam]['diagnostics']
