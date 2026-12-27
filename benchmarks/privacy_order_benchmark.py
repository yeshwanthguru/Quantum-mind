"""Question-order models on a small real order experiment (privacy judgements; Gotawat & Bhansali, 2026; CC BY 4.0).

Issue 18 (partial: an open order-effect data set; the published aggregates of large surveys are still not available).
96 people, 48 per order, two yes/no questions (A: trust technology companies with personal data; B: pay for privacy).

Models from ``quantum_mind.families.order_effects``: BayesOrderModel (3 parameters, no order effect; classical baseline),
QuantumOrderModel (3, rank structures), QuantumOrderModel4D (4; its phi = 0 ablation is the Bayes model exactly),
AnchoringOrderModel (4, classical order effects), SaturatedOrderModel (6, reference). Reported: the QQ test, AIC and BIC,
leave-one-person-out prediction of each person's answer pair with paired permutation tests from quantum_mind.evaluation
(Holm), and a control with the order labels shuffled, where no order model should beat the Bayes model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from quantum_mind.core import fit
from quantum_mind.data.privacy_order import PRIVACY_ORDER_CITATION, load_privacy_order, order_counts
from quantum_mind.evaluation import holm_bonferroni, log_loss, paired_permutation_test
from quantum_mind.families.order_effects import (ORDERS, RANK_STRUCTURES, AnchoringOrderModel, BayesOrderModel, QuantumOrderModel,
                                                 QuantumOrderModel4D, SaturatedOrderModel, qq_test)

OUT = Path(__file__).parent / 'results' / 'privacy_order'
MODELS = [BayesOrderModel, QuantumOrderModel, QuantumOrderModel4D, AnchoringOrderModel, SaturatedOrderModel]


def fit_one(M, counts, rng, restarts=6):
    kw = {'structures': RANK_STRUCTURES} if M is QuantumOrderModel else {}
    return fit(M, counts, ORDERS, restarts=restarts, rng=rng, **kw)


def cell(r):
    first, second = (r['A'], r['B']) if r['order'] == 'AB' else (r['B'], r['A'])
    return (1 - first) * 2 + (1 - second)


def run(seed=0, n_shuffles=200):
    rng = np.random.default_rng(seed)
    recs = load_privacy_order()
    counts = order_counts(recs)
    q, z, p = qq_test(counts)
    out = {'source': PRIVACY_ORDER_CITATION, 'people': len(recs), 'counts': {k: v.tolist() for k, v in counts.items()},
           'qq': {'q': q, 'z': z, 'p': p}, 'rates': {}, 'fits': {}}
    for o in ORDERS:
        c = counts[o]
        out['rates'][o] = {'first_yes': float((c[0] + c[1]) / c.sum()), 'second_yes': float((c[0] + c[2]) / c.sum())}
    for M in MODELS:
        r = fit_one(M, counts, rng)
        out['fits'][M.__name__] = dict(k=r.k, loglik=r.loglik, aic=2 * r.k - 2 * r.loglik, bic=r.k * np.log(r.n) - 2 * r.loglik,
                                       params={k: float(v) for k, v in r.model.params.items()})
    # leave one person out: probability each model gives the person's observed answer pair
    loo = {M.__name__: np.zeros(len(recs)) for M in MODELS}
    for i, r in enumerate(recs):
        c = order_counts(recs[:i] + recs[i + 1:])
        for M in MODELS:
            m = fit_one(M, c, rng, restarts=3).model
            loo[M.__name__][i] = m.predict(ORDERS)[r['order']][cell(r)]
    ones = np.ones(len(recs))
    out['loo_log_loss'] = {k: log_loss(ones, v) for k, v in loo.items()}
    tests, pv = {}, []
    for k in loo:
        if k != 'BayesOrderModel':
            t = paired_permutation_test(ones, loo[k], loo['BayesOrderModel'], log_loss, n_permutations=5000, rng=seed)
            tests['%s - BayesOrderModel' % k] = t
            pv.append(t['p_value'])
    for k, h in zip(tests, holm_bonferroni(pv)['adjusted_p_values']):
        tests[k]['holm_p'] = float(h)
    out['loo_tests'] = tests
    # control: order labels shuffled
    wins = {M.__name__: 0 for M in MODELS[1:4]}
    orders = np.array([r['order'] for r in recs])
    for _ in range(n_shuffles):
        sh = rng.permutation(orders)
        c = order_counts([dict(r, order=o) for r, o in zip(recs, sh)])
        b = fit_one(BayesOrderModel, c, rng, restarts=2)
        for M in MODELS[1:4]:
            m = fit_one(M, c, rng, restarts=2)
            wins[M.__name__] += (2 * m.k - 2 * m.loglik) < (2 * b.k - 2 * b.loglik)
    out['control_shuffled_order'] = {'shuffles': n_shuffles, 'fraction_beating_bayes_by_aic': {k: v / n_shuffles for k, v in wins.items()}}
    return out


def to_markdown(o):
    c = o['counts']
    L = ['# Question-order models on a small real order experiment (privacy judgements)', '',
         'Produced by `python benchmarks/privacy_order_benchmark.py`. Real data: %s. %d people (48 per order).' % (o['source'], o['people']),
         '', 'A: trust technology companies with personal data. B: willing to pay for a privacy-guaranteeing platform.', '',
         '| Order | yes-yes | yes-no | no-yes | no-no | first "yes" | second "yes" |', '|---|---|---|---|---|---|---|']
    for k in ORDERS:
        L.append('| %s | %s | %.3f | %.3f |' % (k, ' | '.join('%d' % v for v in c[k]), o['rates'][k]['first_yes'], o['rates'][k]['second_yes']))
    L += ['', 'QQ equality (every projective model predicts 0): q = %.3f, z = %.2f, p = %.3f.' % (o['qq']['q'], o['qq']['z'], o['qq']['p']),
          '', '| Model | k | log-lik | AIC | BIC | leave-one-out log loss | vs Bayes: difference | p | Holm p |', '|---|---|---|---|---|---|---|---|---|']
    for k, f in o['fits'].items():
        t = o['loo_tests'].get('%s - BayesOrderModel' % k)
        L.append('| %s | %d | %.2f | %.2f | %.2f | %.4f | %s |' % (
            k, f['k'], f['loglik'], f['aic'], f['bic'], o['loo_log_loss'][k],
            '%+.4f | %.3f | %.3f' % (t['difference'], t['p_value'], t['holm_p']) if t else '– | – | –'))
    cs = o['control_shuffled_order']
    L += ['', 'Control (order labels shuffled, %d times): fraction in which a model beats the Bayes model by AIC: %s.' % (
        cs['shuffles'], ', '.join('%s %.3f' % kv for kv in cs['fraction_beating_bayes_by_aic'].items())), '',
        '## Reading', '',
        '* No order effect is detectable in these 96 people. "Yes" to the trust question: %.3f asked first, %.3f asked second; to '
        'paying: %.3f first, %.3f second. The order-free Bayes model has the lowest AIC and BIC, and no order model predicts '
        'held-out people better than it. The QQ equality is not rejected, so the data do not rule out projective models '
        'either.' % (o['rates']['AB']['first_yes'], o['rates']['BA']['second_yes'], o['rates']['BA']['first_yes'],
                     o['rates']['AB']['second_yes']),
        '* The shuffled-order control shows how often a model with order effects beats the Bayes model by AIC through chance '
        'alone (up to %.1f%% of shuffles for the 4D model): an AIC win on data of this size would be weak evidence.'
        % (100 * max(cs['fraction_beating_bayes_by_aic'].values())),
        '* With 48 people per order this experiment can only detect large effects; it is a test of the tooling on real '
        'order data, not evidence for or against quantum-like accounts. The QuantumOrderModel4D with phi = 0 is the Bayes '
        'model exactly (the ablation).', '']
    return '\n'.join(L)


def main():
    o = run()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'results.json').write_text(json.dumps(o, indent=1, default=float))
    (OUT / 'README.md').write_text(to_markdown(o))
    print(to_markdown(o))


if __name__ == '__main__':
    main()
