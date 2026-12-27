"""Sample sizes for the two real-person study protocols (simulated data).

Trust study (``docs/help/protocols/trust_study.md``): for N participants split evenly between asking about trust
only at the end and also half-way (``TRUST_PROTOCOL``),

* power of a two-sided two-proportion test (alpha 0.05) for the question effect when people follow the
  open-system model of ``TRUST_MODELS``, and its false-positive rate when they follow the closest Markov model
  (which has no question effect: the control);
* model recovery: how often BIC picks the generating model (``quantum_mind.core.recovery``);
* the order block: power of the order-effect test on question A for each ``HRI_DOMAINS`` population, and recovery
  of the quantum-like, Bayesian and anchoring order models.

COBRA study (``docs/help/protocols/cobra_study.md``): how often COBRA beats the Gaussian Bayes filter on the
context task of ``benchmarks/context_intent_benchmark.py`` (paired sign-flip test on per-sequence cost, alpha
0.05) as a function of the number of recorded sequences, and on the control task. Each sequence is one episode of
a participant.

Usage::

    python benchmarks/study_power.py [--quick] [--skip-cobra]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

from quantum_mind.applications.robotics import HRI_DOMAINS, TRUST_MODELS, TRUST_PROTOCOL, domain_models
from quantum_mind.core import fit, recovery
from quantum_mind.families.dynamics import MarkovBelief, OpenSystemBelief
from quantum_mind.families.order_effects import AnchoringOrderModel, BayesOrderModel, QuantumOrderModel, RANK_STRUCTURES

OUT = Path(__file__).parent / 'results' / 'study_power'


def two_prop_power(p1, p0, n1, n0, reps, rng, alpha=0.05):
    a, b = rng.binomial(n1, p1, reps) / n1, rng.binomial(n0, p0, reps) / n0
    pool = (a * n1 + b * n0) / (n1 + n0)
    se = np.sqrt(np.clip(pool * (1 - pool), 1e-12, None) * (1 / n1 + 1 / n0))
    return float(np.mean(2 * norm.sf(np.abs(a - b) / se) < alpha))


def final_yes(model, cond):
    p = model.predict({cond: TRUST_PROTOCOL[cond]})[cond]
    return float(p[0] if cond == 'end_only' else p[0] + p[2])


def closest_markov():
    """Markov model fitted to a very large sample of the open-system model's answers (the classical rival)."""
    qm = TRUST_MODELS['open_system']
    design = {c: TRUST_PROTOCOL[c] for c in TRUST_PROTOCOL}
    big = {c: 100000 * v for c, v in qm.predict(design).items()}
    return fit(MarkovBelief, big, design, restarts=8, rng=np.random.default_rng(0)).model


def trust_power(sizes, reps, rng):
    qm, mk = TRUST_MODELS['open_system'], closest_markov()
    design = {c: TRUST_PROTOCOL[c] for c in TRUST_PROTOCOL}
    rows = []
    for n in sizes:
        h = n // 2
        row = {'participants': n,
               'question_effect_true': final_yes(qm, 'also_midway') - final_yes(qm, 'end_only'),
               'power_question_effect': two_prop_power(final_yes(qm, 'also_midway'), final_yes(qm, 'end_only'), h, h, 4000, rng),
               'false_positive_markov': two_prop_power(final_yes(mk, 'also_midway'), final_yes(mk, 'end_only'), h, h, 4000, rng)}
        rec = recovery({'open_system': qm, 'markov': mk}, [OpenSystemBelief, MarkovBelief], design, h, reps=reps, rng=rng,
                       restarts=4)
        row['recovery'] = {g: {k: v / reps for k, v in r.items()} for g, r in rec.items()}
        rows.append(row)
        print('trust', n, row['power_question_effect'], row['recovery'], flush=True)
    return {'markov_rival': mk.params, 'rows': rows}


def order_power(sizes, reps, rng):
    out = {}
    for dom in HRI_DOMAINS:
        pops = domain_models(dom)
        ab, ba = pops['QL'].predict(None)['AB'], pops['QL'].predict(None)['BA']
        pa_first, pa_second = ab[0] + ab[1], ba[0] + ba[2]          # BA cells are (B answer, A answer)
        rows = []
        for n in sizes:
            h = n // 2
            row = {'participants': n, 'order_effect_A': float(pa_first - pa_second),
                   'power_order_effect': two_prop_power(pa_first, pa_second, h, h, 4000, rng)}
            rec = recovery({'quantum-like': pops['QL'], 'bayes': pops['Bayes']},
                           [(QuantumOrderModel, {'structures': RANK_STRUCTURES}), BayesOrderModel, AnchoringOrderModel],
                           None, h, reps=reps, rng=rng, restarts=4)
            row['recovery'] = {g: {k: v / reps for k, v in r.items()} for g, r in rec.items()}
            rows.append(row)
            print('order', dom, n, row['power_order_effect'], flush=True)
        out[dom] = rows
    return out


def cobra_power(sizes, seeds):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import context_intent_benchmark as b
    from quantum_mind.belief import COBRA, GaussianBayesFilter, min_cost_action
    rows = []
    for kind in ('context', 'control'):
        for n in (sizes if kind == 'context' else sizes[-1:]):
            wins, sig, diffs = 0, 0, []
            for seed in range(seeds):
                x, z = b.simulate(kind, n, np.random.default_rng(5000 + 100 * seed + n))
                xt, zt = b.simulate(kind, 3000, np.random.default_rng(9000 + seed))
                cobra = COBRA(3, 3, steps=300, restarts=16, finalists=4, batch=200, seed=seed).fit(x, z)
                bayes = GaussianBayesFilter(3).fit(x, z)
                cost = lambda m: b.COST[min_cost_action(m.predict_proba(xt), b.COST), zt]
                d = cost(cobra) - cost(bayes)
                p = b.paired_sign_flip(d, seed=seed)
                diffs.append(float(d.mean()))
                wins += d.mean() < 0
                sig += (d.mean() < 0) and p < 0.05
            rows.append({'generator': kind, 'sequences': n, 'seeds': seeds, 'cobra_cheaper': wins / seeds,
                         'cobra_significantly_cheaper': sig / seeds, 'mean_cost_difference': float(np.mean(diffs))})
            print('cobra', rows[-1], flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--skip-cobra', action='store_true')
    args = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    sizes, reps = ([40, 120], 6) if args.quick else ([40, 120, 300, 1000, 3000], 40)
    t0 = time.time()
    res = {'note': 'simulated data only; power and recovery under the stated generating models',
           'trust': trust_power(sizes, reps, rng), 'order': order_power(sizes, reps, rng)}
    if not args.skip_cobra:
        res['cobra'] = cobra_power([250, 500, 1000] if not args.quick else [120], 6 if not args.quick else 1)
    res['seconds'] = round(time.time() - t0, 1)
    if not args.quick:
        OUT.mkdir(parents=True, exist_ok=True)
        name = 'results_no_cobra.json' if args.skip_cobra else 'results.json'
        (OUT / name).write_text(json.dumps(res, indent=2, default=float))
    return res


if __name__ == '__main__':
    main()
