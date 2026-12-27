"""Full hierarchical Bayesian inference against MAP partial pooling and per-person fits (simulated data).

For one quantum-like model of each of the four families (order effects, QLBN, dynamics, perception) a
simulated population of people is drawn: person parameters ``x_i = mu + 0.4 z_i`` in the model's free space.
Each person answers every condition of the family's default design. Three ways of predicting a person's
held-out answers are compared:

* per-person maximum likelihood (no pooling; the classical baseline for inference),
* MAP partial pooling (:mod:`quantum_mind.applications.personalisation`, empirical-Bayes prior),
* the full hierarchical posterior (:mod:`quantum_mind.applications.hierarchical`, posterior predictive).

Task: 10 answers per condition per person, where pooling should help. Control: 400 answers per condition,
where the data dominate and the methods should agree. The metric is the expected log loss of one new answer
under each true person model (computed exactly, averaged over conditions). Paired sign-flip tests over people
(pooled over seeds), Holm-corrected within each table. The hierarchical fit also reports its largest
split-R-hat, smallest effective sample size and the posterior predictive p-value. All data are simulated.

Usage::

    python benchmarks/hierarchical_inference_benchmark.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from quantum_mind.applications.hierarchical import fit_hierarchical, posterior_predictive_check
from quantum_mind.applications.personalisation import fit_map, population_prior
from quantum_mind.core.fit import fit
from quantum_mind.evaluation import holm_bonferroni
from quantum_mind.families.dynamics import OpenSystemBelief
from quantum_mind.families.order_effects import QuantumOrderModel
from quantum_mind.families.perception import QuantumZenoBistableModel
from quantum_mind.families.qlbn import for_network
from quantum_mind.families.qlbn.models import BayesNet

OUT = Path(__file__).parent / 'results' / 'hierarchical_inference'
NET = BayesNet({'O': ['w', 'l'], 'P': ['y', 'n']}, {'P': ['O']},
               {'O': {(): {'w': .5, 'l': .5}}, 'P': {('w',): {'y': .69, 'n': .31}, ('l',): {'y': .59, 'n': .41}}})
QLBN_OPTIONS = dict(net=NET, query='P', conditions={'unknown': {}, 'won': {'O': 'w'}, 'lost': {'O': 'l'}})


def families():
    qlbn = for_network(NET, 'P', QLBN_OPTIONS['conditions'])
    return {
        'order effects (QuantumOrderModel)': (QuantumOrderModel, {}, np.array([0.8, 1.2, 0.3])),
        'QLBN (one phase)': (qlbn, QLBN_OPTIONS, np.array([2.2])),
        'dynamics (OpenSystemBelief)': (OpenSystemBelief, {}, OpenSystemBelief().to_vector()),
        'perception (QuantumZenoBistableModel)': (QuantumZenoBistableModel, {}, np.array([0.3])),
    }


def sign_flip_p(diff, n_perm=4000, seed=0):
    rng = np.random.default_rng(seed)
    obs = abs(diff.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    return float((np.sum(np.abs((signs * diff).mean(axis=1)) >= obs - 1e-15) + 1) / (n_perm + 1))


def log_loss(pred, truth_model):
    """Expected log loss per answer against the true model (exact expectation, not a sample)."""
    true = truth_model.predict(None)
    return float(np.mean([-np.dot(true[c], np.log(np.clip(pred[c], 1e-12, None))) for c in true]))


def run_family(name, cls, opts, mu, n_answers, seeds, people, sampler):
    rows = {'per-person ML': [], 'MAP partial pooling': [], 'hierarchical posterior': []}
    diag = []
    for seed in range(seeds):
        rng = np.random.default_rng(100 * seed + n_answers)
        k = len(mu)
        truths = [cls.from_vector(mu + 0.4 * rng.standard_normal(k), **opts) for _ in range(people)]
        data = {i: m.sample(None, n_answers, rng) for i, m in enumerate(truths)}
        fits = {i: fit(cls, d, None, restarts=4, rng=np.random.default_rng(seed), **opts) for i, d in data.items()}
        prior = population_prior(cls, data, restarts=4, rng=np.random.default_rng(seed)) if not opts else None
        if prior is None:                         # population_prior does not pass options through
            from quantum_mind.applications.personalisation import PopulationPrior
            prior = PopulationPrior.from_fits(list(fits.values()))
        post = fit_hierarchical(cls, data, seed=seed, **sampler, **opts)
        d = post.diagnostics()
        d['acceptance'] = list(d['acceptance'])
        d['ppc_p'] = posterior_predictive_check(post, data, n_rep=100, seed=seed)['p_value']
        diag.append(d)
        for i, truth in enumerate(truths):
            rows['per-person ML'].append(log_loss(fits[i].model.predict(None), truth))
            m = fit_map(cls, data[i], prior, rng=np.random.default_rng(seed), **opts).model
            rows['MAP partial pooling'].append(log_loss(m.predict(None), truth))
            rows['hierarchical posterior'].append(log_loss(post.predict(i), truth))
    rows = {k: np.array(v) for k, v in rows.items()}
    return rows, diag


def table(results):
    out, pvals, keys = {}, [], []
    for fam, (rows, diag) in results.items():
        base = rows['hierarchical posterior']
        out[fam] = {'log_loss': {k: float(v.mean()) for k, v in rows.items()},
                    'diagnostics': {'max_rhat': max(d['max_rhat'] for d in diag), 'min_ess': min(d['min_ess'] for d in diag),
                                    'max_rhat_predictive': max(d['max_rhat_predictive'] for d in diag),
                                    'min_ess_predictive': min(d['min_ess_predictive'] for d in diag),
                                    'ppc_p': [round(d['ppc_p'], 3) for d in diag]},
                    'vs_hierarchical': {}}
        for k in ('per-person ML', 'MAP partial pooling'):
            diff = rows[k] - base
            p = sign_flip_p(diff)
            out[fam]['vs_hierarchical'][k] = {'diff': float(diff.mean()), 'p': p}
            pvals.append(p)
            keys.append((fam, k))
    adj = holm_bonferroni(pvals)['adjusted_p_values']
    for (fam, k), a in zip(keys, adj):
        out[fam]['vs_hierarchical'][k]['holm_p'] = float(a)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--quick', action='store_true', help='small run for tests (does not write results)')
    args = ap.parse_args(argv)
    if args.quick:
        seeds, people, sampler = 1, 4, dict(draws=60, warmup=60, chains=2)
        fams = dict(list(families().items())[3:])
    else:
        seeds, people, sampler = 3, 12, dict(draws=1000, warmup=1000, chains=4)
        fams = families()
    t0 = time.time()
    res = {}
    for label, n in (('task', 10), ('control', 400)):
        res[label] = table({f: run_family(f, cls, opts, mu, n, seeds, people, sampler) for f, (cls, opts, mu) in fams.items()})
    res['settings'] = dict(seeds=seeds, people=people, **sampler, note='simulated data only')
    res['seconds'] = round(time.time() - t0, 1)
    if not args.quick:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'results.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


if __name__ == '__main__':
    main()
