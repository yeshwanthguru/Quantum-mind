"""Does the conclusion about the Zeno judgements survive the original model, differences between people and other assumptions?

Real data (Yearsley & Pothos, 2016; CC0): 940 people judged guilt 1 to 12 times while reading 12 pieces of evidence. The plan was
written before fitting (``results/zeno_reanalysis/PLAN.md``); the analysis is exploratory because the data had been seen.

Stages (``--stage``; each writes its own JSON, finished stages are skipped unless ``--force``): ``original`` (the published tests at the published
parameters), ``published`` (the original fit and protocol), ``fits``, ``likelike``, ``slowing``, ``bootstrap``, ``heldout`` (new people, new
experiment, next answers), ``robust``, ``recovery`` (simulated).
One process, about 25 minutes on one core.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np  # noqa: E402
from scipy.stats import chi2  # noqa: E402

from quantum_mind.data.zeno_judgements import EVIDENCE_STRENGTH, ZENO_CITATION, load_zeno_judgements, path_counts  # noqa: E402
from quantum_mind.evaluation import holm_bonferroni, log_loss, paired_permutation_test  # noqa: E402
from quantum_mind.families.dynamics.paths import simulate_paths  # noqa: E402
from quantum_mind.families.dynamics.zeno_reanalysis import (
    OFF,
    ORIGINAL,
    STARTS,
    BayesianSwitch,
    PooledMarkov,
    PooledResetChain,
    ZenoQubit,  # noqa: E402
    first_judgement_counts,
    first_switch_counts,
    fit_published,
    fit_zeno,
    last_answer_counts,
    next_answer_probs,
    published_survival,
    survival_counts,
)

OUT = Path(__file__).parent / 'results' / 'zeno_reanalysis'
JS = (1, 2, 3, 4, 6, 12)
MODELS = {
    'Reset chain': (PooledResetChain, {}),
    'Markov switching': (PooledMarkov, {}),
    'Bayesian switch': (BayesianSwitch, {}),
    'Qubit, collapse + misreport': (ZenoQubit, {'coherence': 0.0}),
    'Qubit, square-root POVM': (ZenoQubit, {'coherence': 1.0}),
}
VARIANTS = {
    'plain': (),
    'misreport': ('eps',),
    'pooled, sensitivity': ('eps', 'spread'),
    'pooled, both': ('eps', 'spread', 'response_sd'),
}
#: Holds the return parameter of the chains at zero where returns cannot be observed.
NO_RETURNS = {'Reset chain': {'back': 0.0}, 'Markov switching': {'down': 1e-4}}
OUTCOMES = {
    'whole sequence': lambda c: c,
    'first switch': first_switch_counts,
    'survival': survival_counts,
    'last answer': last_answer_counts,
}
QUBITS = [m for m in MODELS if m.startswith('Qubit')]
CHAINS = ['Reset chain', 'Markov switching']


def free_for(model, variant):
    """The qubit and the Bayesian switch are not usable without misreport, so their plain version already has it (as published)."""
    f = VARIANTS[variant]
    return f if model in CHAINS or 'eps' in f else ('eps',) + f


_CACHE: dict = {'stage': None, 'data': {}, 'stop': float('inf')}


def unit(key, job):
    """Run one piece of a stage, or read it from the checkpoint file; stop cleanly when the time budget is used up."""
    if key not in _CACHE['data']:
        if time.time() > _CACHE['stop']:
            raise SystemExit('time budget used: run the same command again to continue')
        _CACHE['data'][key] = json.loads(json.dumps(job(), default=float))
        (OUT / ('partial_%s.json' % _CACHE['stage'])).write_text(json.dumps(_CACHE['data']))
    return _CACHE['data'][key]


def fit(model, counts, w, variant='misreport', discount=True, fixed=None, **kw):
    cls, held = MODELS[model]
    return fit_zeno(
        cls, counts, w, discount=discount, free=kw.pop('free', free_for(model, variant)), fixed={**held, **(fixed or {})}, **kw
    )


def records(e, comprehension=False):
    return [r for r in load_zeno_judgements(comprehension_only=comprehension) if r['experiment'] == e]


def published():
    out = {}
    for e in (1, 2):
        recs, w = records(e), np.array(EVIDENCE_STRENGTH[e])
        first = {(t,): float(np.mean([1 - r['answers'][0] for r in recs if 12 // r['judgements'] == t])) for t in JS}
        surv = {(12 // J,) * J: float(np.mean([1 - max(r['answers']) for r in recs if r['judgements'] == J])) for J in JS}
        use = {k: v for k, v in first.items() if not (e == 1 and k == (3,))}
        res = dict(
            people={J: sum(r['judgements'] == J for r in recs) for J in JS},
            first=list(first.values()),
            survival=list(surv.values()),
            rows=[],
        )
        for order in (2.0, 1.0):
            for name, ww in (('ratings', w), ('equal', np.full(12, w.mean()))):
                f = fit_published(use, ww, order=order)
                a = (f['theta'], f['beta'], f['eps'], ww)
                q = np.array([published_survival(b, *a, order=order) for b in surv])
                c = np.array([published_survival(b, *a, classical=True, order=order) for b in surv])
                y = np.array(list(surv.values()))
                sq, sc = float(((q - y) ** 2).sum()), float(((c - y) ** 2).sum())
                res['rows'].append(
                    dict(
                        order=order,
                        weights=name,
                        fit=f,
                        quantum=q.tolist(),
                        classical=c.tolist(),
                        sse_quantum=sq,
                        sse_classical=sc,
                        bayes_factor=(sc / sq) ** 3,
                        direct=fit_published(surv, ww, order=order),
                    )
                )
        # the same protocol by likelihood: fit first judgements, predict what follows up to the first switch
        c0 = path_counts(recs)
        res['protocol'] = {}
        for label, d in [(m, True) for m in MODELS] + [
            ('Reset chain, no discount', False),
            ('Markov switching, no discount', False),
        ]:
            m = label.split(', no')[0]
            fixed = NO_RETURNS.get(m, {})  # returns are not seen here
            g = fit(m, first_judgement_counts(c0), w, discount=d, fixed=fixed)
            k = first_switch_counts(c0)
            from quantum_mind.families.dynamics.zeno_reanalysis import _loglik

            later = _loglik(g.model, k, w) - _loglik(g.model, first_judgement_counts(c0), w)
            p = g.model.path_probs([(J, (0,) * J) for J in JS], w)
            res['protocol'][label] = dict(
                k=g.k,
                loglik_first=g.loglik,
                loglik_later=later,
                params=g.model.params,
                survival=[p[J, (0,) * J] for J in JS],
                sse=float(sum((p[J, (0,) * J] - y) ** 2 for J, y in zip(JS, surv.values()))),
            )
        out[str(e)] = res
    return out


def original():
    """The published tests at the published parameters: their two formulas, and the model that eq. 3 approximates."""
    out = {}
    w = np.array(ORIGINAL['strength'])
    for e in (1, 2):
        recs, par = records(e), ORIGINAL[e]
        a = (par['alpha'] * w.sum(), par['beta'], par['eps'], w)
        many = np.array([r['answers'] for r in recs if r['judgements'] == 12])
        tests = {
            'schedules': ([(12 // J,) * J for J in JS], [float(np.mean([1 - max(r['answers']) for r in recs if r['judgements'] == J])) for J in JS]),
            'after each of 12': ([(1,) * t for t in range(1, 13)], [float(np.mean(many[:, :t].sum(1) == 0)) for t in range(1, 13)]),
        }

        def full(coherence, blocks, a=a, par=par):
            m = ZenoQubit(discount=True, **{**OFF, 'theta': a[0], 'beta': par['beta'], 'eps': par['eps'], 'coherence': coherence})
            k = (tuple(int(t) for t in np.cumsum(blocks)), (0,) * len(blocks))
            return (1 - par['eps']) * m.path_probs([k], w)[k]                       # the formula also counts the initial judgement

        out[str(e)] = {}
        for name, (blocks, y) in tests.items():
            pred = {
                'eq. 3 (published)': [published_survival(b, *a) for b in blocks],
                'full collapse + misreport, all terms': [full(0.0, b) for b in blocks],
                'square-root POVM, exact (eq. S5)': [full(1.0, b) for b in blocks],
                'eq. 4 (Bayesian)': [published_survival(b, *a, classical=True) for b in blocks],
            }
            sse = {k: float(((np.array(v) - y) ** 2).sum()) for k, v in pred.items()}
            out[str(e)][name] = dict(observed=y, predicted=pred, sse=sse,
                                     bayes_factor={k: (sse['eq. 4 (Bayesian)'] / v) ** (len(y) / 2) for k, v in sse.items()})
    return out


def fits():
    out = {}
    for e in (1, 2):
        c, w = path_counts(records(e)), EVIDENCE_STRENGTH[e]
        for m in MODELS:
            for d in (False, True):
                last = None
                for v in VARIANTS:
                    if v == 'plain' and m not in CHAINS:
                        continue

                    def job(v=v, last=last):
                        starts = STARTS[MODELS[m][0]] + ([{**last, 'spread': 0.02, 'response_sd': 0.05}] if last else [])
                        f = fit(m, c, w, v, d, starts=starts)
                        return dict(params=f.model.params, loglik=f.loglik, k=f.k, aic=f.aic, bic=f.bic)

                    r = unit('%s|%s|%s|%s' % (e, m, d, v), job)
                    last = r['params']
                    out.setdefault(m, {}).setdefault(v + (' (d)' if d else ''), {})[str(e)] = r
    return out


def bootstrap(reps=100):
    """AIC difference, best qubit minus reset chain, when people are resampled within conditions and both are refitted."""
    out = {}
    for name in ('whole sequence', 'first switch'):
        g = OUTCOMES[name]
        for e in (1, 2):
            recs, w = records(e), EVIDENCE_STRENGTH[e]
            full = {m: fit(m, g(path_counts(recs)), w) for m in CHAINS + QUBITS}
            d, rng = [], np.random.default_rng([7, e])
            groups = [[r for r in recs if r['judgements'] == J] for J in JS]
            for i in range(reps):
                c = g(path_counts([q[i] for q in groups for i in rng.integers(len(q), size=len(q))]))
                a = unit(
                    '%s|%s|%d' % (name, e, i),
                    lambda: {m: fit(m, c, w, starts=[f.model.params], polish=False).aic for m, f in full.items()},
                )
                d.append([min(a[q] for q in QUBITS) - a[m] for m in CHAINS])
            d = np.array(d)
            out.setdefault(name, {})[str(e)] = {
                m: dict(
                    observed=min(full[q].aic for q in QUBITS) - full[m].aic,
                    low=float(np.quantile(d[:, i], 0.025)),
                    high=float(np.quantile(d[:, i], 0.975)),
                    share_chain=float((d[:, i] > 0).mean()),
                )
                for i, m in enumerate(CHAINS)
            }
    return out


HELD = [
    ('Reset chain', 'misreport'),
    ('Reset chain', 'pooled, both'),
    ('Markov switching', 'misreport'),
    ('Markov switching', 'pooled, both'),
    ('Bayesian switch', 'pooled, both'),
    ('Qubit, collapse + misreport', 'misreport'),
    ('Qubit, collapse + misreport', 'pooled, both'),
    ('Qubit, square-root POVM', 'misreport'),
    ('Qubit, square-root POVM', 'pooled, both'),
]


def _people(model, recs, w):
    """Per person: probability of the sequence, and of "yes" at each question given the earlier answers."""
    seqs = {r['answers'] for r in recs}
    nxt = {a: next_answer_probs(model, a, w) for a in seqs}
    seq = {a: float(np.prod([q if x else 1 - q for q, x in zip(nxt[a], a)])) for a in seqs}
    return [seq[r['answers']] for r in recs], [nxt[r['answers']].tolist() for r in recs]


def heldout(folds=10):
    data = {e: records(e) for e in (1, 2)}
    full = json.loads((OUT / 'fits.json').read_text())
    key = {(m, v): '%s, %s' % (m, v) for m, v in HELD}
    seq = {s: {k: [] for k in key.values()} for s in ('new people', 'new experiment')}
    nxt = {k: [] for k in key.values()}
    answers = []
    for e in (1, 2):
        recs, w = data[e], EVIDENCE_STRENGTH[e]
        rng, fold = np.random.default_rng([11, e]), np.empty(len(recs), int)
        for J in JS:
            i = rng.permutation([i for i, r in enumerate(recs) if r['judgements'] == J])
            fold[i] = np.arange(len(i)) % folds
        answers += [r['answers'] for r in recs]
        for (m, v), k in key.items():
            start = [full[m][v + ' (d)'][str(e)]['params']]
            p, q = [0.0] * len(recs), [[]] * len(recs)
            for f in range(folds):
                te = np.flatnonzero(fold == f)
                a, b = unit(
                    '%s|%s|%d' % (e, k, f),
                    lambda: _people(
                        fit(m, path_counts([r for r, g in zip(recs, fold) if g != f]), w, v, starts=start, polish=False).model,
                        [recs[i] for i in te],
                        w,
                    ),
                )
                for i, x, y in zip(te, a, b):
                    p[i], q[i] = x, y
            seq['new people'][k] += p
            nxt[k] += q
            cls, held = MODELS[m]
            other = str(3 - e)
            seq['new experiment'][k] += _people(cls(discount=True, **full[m][v + ' (d)'][other]['params']), recs, w)[0]
    out = {'people': [len(data[1]), len(data[2])], 'loss': {}, 'tests': [], 'next': {}}
    exp1 = np.arange(sum(out['people'])) < out['people'][0]
    for s, d in seq.items():
        out['loss'][s] = {
            k: [float(-np.log(np.array(p))[i].mean()) for i in (exp1, ~exp1)] + [float(-np.log(p).mean())] for k, p in d.items()
        }
    rc, ms, q0, q1 = 'Reset chain', 'Markov switching', QUBITS[0], QUBITS[1]
    both = ', pooled, both'
    pairs = [
        (q1 + both, rc + both),
        (q1 + both, ms + both),
        (q0 + both, rc + both),
        (rc + both, ms + both),
        (rc + both, rc + ', misreport'),
        (q1 + both, q1 + ', misreport'),
        (q1 + both, 'Bayesian switch' + both),
    ]
    for s, d in seq.items():
        for a, b in pairs:
            x, y = (np.clip(d[k], 1e-12, 1 - 1e-12) for k in (a, b))
            t = dict(paired_permutation_test(np.ones(len(x)), x, y, log_loss, n_permutations=10000, rng=0))
            diff = np.log(y) - np.log(x)
            out['tests'].append(
                dict(
                    sample=s,
                    a=a,
                    b=b,
                    difference=float(diff.mean()),
                    se=float(diff.std(ddof=1) / np.sqrt(len(diff))),
                    p=t['p_value'],
                )
            )
    for t, h in zip(out['tests'], holm_bonferroni([t['p'] for t in out['tests']])['adjusted_p_values']):
        t['holm_p'] = float(h)
    y = np.concatenate([np.array(a) for a in answers])
    prev = np.concatenate([np.r_[0, a[:-1]] for a in answers])  # control: "the last stated answer again"
    P = {k: np.concatenate([np.array(v) for v in q]) for k, q in nxt.items()}
    for k, p in P.items():
        out['next'][k] = dict(
            log_loss=float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12))),
            accuracy=float(((p > 0.5) == y).mean()),
            decisions_unlike_chain=float(((p > 0.5) != (P[rc + both] > 0.5)).mean()),
            mean_gap_to_chain=float(np.abs(p - P[rc + both]).mean()),
        )
    out['next']['repeat the last answer'] = dict(accuracy=float((prev == y).mean()), answers=int(len(y)))
    return out


def likelike():
    """One chain against one qubit with the same options (discount and misreport on for all), per outcome."""
    rows = [
        ('Reset chain', 'Reset chain', {}),
        ('Reset chain, no returns', 'Reset chain', {'back': 0.0}),
        ('Reset chain, no returns, shape 2', 'Reset chain', {'back': 0.0, 'shape': 2.0}),
        ('Reset chain, shape 2', 'Reset chain', {'shape': 2.0}),
        ('Markov switching', 'Markov switching', {}),
        ('Markov switching, no returns', 'Markov switching', {'down': 1e-4}),
    ] + [(q, q, {}) for q in QUBITS]
    out: dict = {}
    for o, g in OUTCOMES.items():
        for label, m, fixed in rows:
            if fixed and 'shape' not in fixed and o in ('whole sequence', 'last answer'):
                continue  # returns matter there; the chains of shape 2 are kept as the rivals of equal size
            out.setdefault(o, {})[label] = [
                unit(
                    '%s|%s|%d' % (o, label, e),
                    lambda: (lambda f: dict(loglik=f.loglik, k=f.k, aic=f.aic, bic=f.bic, params=f.model.params))(
                        fit(m, g(path_counts(records(e))), EVIDENCE_STRENGTH[e], fixed=fixed)
                    ),
                )
                for e in (1, 2)
            ]
    return out


def slowing():
    """Is the slowing of a projective qubit (shape 2), or no slowing (shape 1), rejected in the reset chain once misreport is allowed?"""
    out = []
    for o in ('whole sequence', 'first switch'):
        for e in (1, 2):
            c, w = OUTCOMES[o](path_counts(records(e))), EVIDENCE_STRENGTH[e]
            for d in (False, True):
                for v in ('plain', 'misreport'):
                    a = fit('Reset chain', c, w, v, d)
                    row = dict(outcome=o, experiment=e, discount=d, misreport=v == 'misreport', shape=a.model.params['shape'])
                    for k in (1.0, 2.0):
                        lr = max(2 * (a.loglik - fit('Reset chain', c, w, v, d, fixed={'shape': k}).loglik), 0.0)
                        row['p_%d' % k] = float(chi2.sf(lr, 1))
                    out.append(row)
    return out


def robust():
    rows = []
    core = CHAINS + QUBITS

    def cell(label, outcome, **kw):
        rows.append(unit(outcome + '|' + label, lambda: _cell(label, outcome, **kw)))

    def _cell(label, outcome, **kw):
        exc, drop, w0 = kw.pop('comprehension', False), kw.pop('drop', None), kw.pop('weights', 'ratings')
        row = dict(label=label, outcome=outcome, aic={}, loglik={})
        for m in core:
            tot, ll, params = 0.0, [], []
            for e in (1, 2):
                c = OUTCOMES[outcome](path_counts([r for r in records(e, exc) if r['judgements'] != drop]))
                w = np.array(EVIDENCE_STRENGTH[e]) if w0 != 'equal' else np.ones(12)
                free = (('eps',) if kw.get('misreport', True) else ()) + (('power',) if w0 == 'fitted' else ())
                f = fit(
                    m,
                    c,
                    w,
                    discount=kw.get('discount', True),
                    free=free,
                    fixed={'order': kw.get('order', 2.0), **({} if kw.get('returns', True) else NO_RETURNS.get(m, {}))},
                )
                tot, ll = tot + f.aic, ll + [f.loglik]
                params.append(f.model.params)
            row['aic'][m], row['loglik'][m] = tot, ll
            if drop:  # predict the condition that was left out
                row.setdefault('left_out_loss', {})[m] = _left_out(m, params, outcome, drop)
        return row

    for outcome in OUTCOMES:
        for w in ('ratings', 'equal', 'fitted'):
            for mis in (True, False):
                for exc in (False, True):
                    cell(
                        'weights %s, misreport %s, %s'
                        % (w, 'on' if mis else 'off', 'comprehension failures out' if exc else 'everyone'),
                        outcome,
                        weights=w,
                        misreport=mis,
                        comprehension=exc,
                    )
        cell('no discount', outcome, discount=False)
        if outcome != 'whole sequence':  # returns cannot be seen here: do not charge the chains for them
            cell('chains without returns', outcome, returns=False)
        cell('discount not squared', outcome, order=1.0)
        if outcome in ('whole sequence', 'first switch'):
            for J in JS:
                cell('without the %d-judgement group' % J, outcome, drop=J)
    return rows


def _left_out(m, params, outcome, J):
    from quantum_mind.families.dynamics.zeno_reanalysis import _loglik

    ll, n = 0.0, 0
    for e, p in zip((1, 2), params):
        c = OUTCOMES[outcome](path_counts([r for r in records(e) if r['judgements'] == J]))
        ll, n = ll + _loglik(MODELS[m][0](discount=True, **p), c, EVIDENCE_STRENGTH[e]), n + sum(c.values())
    return -ll / n


def recovery(reps=30):
    """Simulated data in the design of experiment 2 (516 people)."""
    w, people = EVIDENCE_STRENGTH[2], dict(zip(JS, (90, 89, 88, 95, 81, 73)))
    full = json.loads((OUT / 'fits.json').read_text())
    pair, out = ['Reset chain', QUBITS[1]], []
    for truth in pair:
        for sd in (0.0, 0.5):
            base = {**full[truth]['misreport (d)']['2']['params'], 'spread': sd, 'response_sd': sd}
            true, res = MODELS[truth][0](discount=True, **base), []
            for s in range(reps):

                def job():
                    c = simulate_paths(true, people, w, np.random.default_rng([s, pair.index(truth), int(10 * sd)]))
                    row = {}
                    for m in pair:
                        st = full[m]['misreport (d)']['2']['params']
                        for v in ('misreport', 'pooled, both'):
                            f = fit(m, c, w, v, starts=[{**st, 'spread': 0.3, 'response_sd': 0.3}], polish=False)
                            row['%s, %s' % (m, v)] = dict(aic=f.aic, params=f.model.params)
                    return row

                res.append(unit('%s|%s|%d' % (truth, sd, s), job))
            names = ['rate', 'shape', 'back'] if truth == 'Reset chain' else ['theta', 'eps']
            est = {n: [r['%s, pooled, both' % truth]['params'][n] for r in res] for n in names + ['beta', 'spread', 'response_sd']}
            win = [min(r, key=lambda k: r[k]['aic']) for r in res]
            out.append(
                dict(
                    truth=truth,
                    spread=sd,
                    reps=reps,
                    true=base,
                    winners={k: win.count(k) for k in res[0]},
                    right_class=sum(k.startswith(truth) for k in win),
                    recovered={
                        n: dict(median=float(np.median(v)), low=float(np.quantile(v, 0.05)), high=float(np.quantile(v, 0.95)))
                        for n, v in est.items()
                    },
                )
            )
    return out


STAGES = {
    'original': original,
    'published': published,
    'fits': fits,
    'likelike': likelike, 'slowing': slowing,
    'bootstrap': bootstrap,
    'heldout': heldout,
    'robust': robust,
    'recovery': recovery,
}


def report():
    R = {s: json.loads((OUT / ('%s.json' % s)).read_text()) for s in STAGES if (OUT / ('%s.json' % s)).exists()}
    L = [
        '# Re-analysis of the Zeno judgements',
        '',
        'Produced by `python benchmarks/zeno_reanalysis_benchmark.py`. Real data: %s. Exploratory; '
        'see `PLAN.md` for the plan and its amendments. Published numbers and formulas are from the accepted manuscript '
        '(https://openaccess.city.ac.uk/id/eprint/13724/).'
        % ZENO_CITATION,
        '',
        'd = with discount. Lower AIC and log loss are better.',
        '',
    ]

    def table(head, rows):
        L.extend(
            ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
            + ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
            + ['']
        )

    if 'original' in R:
        L.extend(['## The published tests at the published parameters (real data)', '',
                  'Published Bayes factors: 3.4e5 and 3.2e3 for the schedules, 8.2e9 and 1.3e9 after each of 12 judgements. Published parameters '
                  'are rounded.', ''])
        table(['exp.', 'test', 'prediction', 'squared error', 'Bayes factor against eq. 4'],
              [[e, t, k, '%.4f' % v, '%.2g' % x['bayes_factor'][k]] for e, d in R['original'].items() for t, x in d.items() for k, v in x['sse'].items()])
    if 'published' in R:
        L.extend(
            [
                '## The original protocol: fit first judgements, predict survival (real data)',
                '',
                'Published: exp. 1 alpha 0.091, beta 0.010, eps 0.030, R2 0.996, Bayes factor 3.4e5; exp. 2 alpha 0.114, beta 0.0285, '
                'eps 0.011, R2 0.99, Bayes factor 3.2e3. Ratings, exponent 2 and exp. 1 without the point at three pieces, as published.',
                '',
            ]
        )
        table(
            [
                'exp.',
                'discount exponent',
                'weights',
                'alpha',
                'beta',
                'eps',
                'R2 of the fit',
                'SSE survival, quantum',
                'SSE survival, Bayesian',
                'Bayes factor',
            ],
            [
                [
                    e,
                    '%g' % r['order'],
                    r['weights'],
                    '%.4f' % r['fit']['alpha'],
                    '%.3f' % r['fit']['beta'],
                    '%.3f' % r['fit']['eps'],
                    '%.3f' % r['fit']['r2'],
                    '%.4f' % r['sse_quantum'],
                    '%.4f' % r['sse_classical'],
                    '%.2g' % r['bayes_factor'],
                ]
                for e, x in R['published'].items()
                for r in x['rows']
            ],
        )
        L.extend(
            [
                'Every model in the same protocol, by likelihood: parameters from first judgements only, then the answers '
                'that follow, up to the '
                'first switch. No parameter is fitted to the later answers.',
                '',
            ]
        )
        table(
            ['exp.', 'model', 'parameters', 'log-lik, first judgements', 'log-lik, later answers (predicted)', 'SSE of survival']
            + ['J=%d' % J for J in JS],
            [
                r
                for e, x in R['published'].items()
                for r in [[e, 'observed', '', '', '', ''] + ['%.3f' % v for v in x['survival']]]
                + [
                    [e, m, p['k'], '%.2f' % p['loglik_first'], '%.2f' % p['loglik_later'], '%.4f' % p['sse']]
                    + ['%.3f' % v for v in p['survival']]
                    for m, p in x['protocol'].items()
                ]
            ],
        )
    if 'fits' in R:
        L.extend(['## Whole sequences, with and without differences between people (real data)', ''])
        table(
            ['model', 'options', 'k', 'exp. 1 log-lik', 'exp. 2 log-lik', 'exp. 1 AIC', 'exp. 2 AIC', 'summed AIC', 'summed BIC'],
            [
                [
                    m,
                    v,
                    x['1']['k'],
                    '%.2f' % x['1']['loglik'],
                    '%.2f' % x['2']['loglik'],
                    '%.1f' % x['1']['aic'],
                    '%.1f' % x['2']['aic'],
                    '%.1f' % (x['1']['aic'] + x['2']['aic']),
                    '%.1f' % (x['1']['bic'] + x['2']['bic']),
                ]
                for m, d in R['fits'].items()
                for v, x in d.items()
            ],
        )
        spread = {m: [x['1']['aic'] + x['2']['aic'] for x in d.values()] for m, d in R['fits'].items()}
        chains, qubits = spread['Reset chain'] + spread['Markov switching'], sum((spread[q] for q in QUBITS), [])
        L.extend(
            [
                'Variants tried on whole sequences: %d of the two chains, %d of the qubits, %d of the Bayesian switch. The '
                'conclusion does not come '
                'from picking: the worst chain has summed AIC %.1f, the best qubit %.1f.'
                % (len(chains), len(qubits), len(spread['Bayesian switch']), max(chains), min(qubits)),
                '',
            ]
        )
    if 'likelike' in R:
        L.extend(
            [
                '## Like for like (real data)',
                '',
                'All models with discount and misreport, nobody pooled. Outcomes after "whole sequence" contain only what '
                'the published formula covers or less. Shape 2 is the small-angle form of a projective qubit, with the same '
                'three parameters.',
                '',
            ]
        )
        table(
            [
                'outcome',
                'model',
                'k',
                'exp. 1 log-lik',
                'exp. 2 log-lik',
                'exp. 1 AIC',
                'exp. 2 AIC',
                'summed AIC',
                'behind the best',
            ],
            [
                [
                    o,
                    m,
                    x[0]['k'],
                    '%.2f' % x[0]['loglik'],
                    '%.2f' % x[1]['loglik'],
                    '%.1f' % x[0]['aic'],
                    '%.1f' % x[1]['aic'],
                    '%.1f' % (x[0]['aic'] + x[1]['aic']),
                    '%.1f' % (x[0]['aic'] + x[1]['aic'] - min(y[0]['aic'] + y[1]['aic'] for y in d.values())),
                ]
                for o, d in R['likelike'].items()
                for m, x in d.items()
            ],
        )
    if 'slowing' in R:
        L.extend(['## Strength of slowing (real data)', '', 'Likelihood-ratio tests in the reset chain, 16 fits, p uncorrected. Shape 1: '
                  'questions do not slow the switch. Shape 2: about the slowing of a projective qubit.', ''])
        table(['outcome', 'exp.', 'discount', 'misreport', 'fitted shape', 'p, shape 1', 'p, shape 2'],
              [[r['outcome'], r['experiment'], 'yes' if r['discount'] else 'no', 'yes' if r['misreport'] else 'no', '%.2f' % r['shape'],
                '%.2g' % r['p_1'], '%.2g' % r['p_2']] for r in R['slowing']])
    if 'bootstrap' in R:
        L.extend(
            [
                '## Uncertainty of the AIC lead (real data)',
                '',
                'Better qubit minus chain; positive favours the chain. People resampled within '
                'conditions 100 times, both models refitted.',
                '',
            ]
        )
        table(
            ['outcome', 'exp.', 'chain', 'observed', '95% interval', 'share of resamples with the chain ahead'],
            [
                [o, e, m, '%.1f' % b['observed'], '%.1f to %.1f' % (b['low'], b['high']), '%.0f%%' % (100 * b['share_chain'])]
                for o, x in R['bootstrap'].items()
                for e, y in x.items()
                for m, b in y.items()
            ],
        )
    if 'heldout' in R:
        H = R['heldout']
        L.extend(
            ['## Held-out prediction (real data)', '', 'Log loss of a person\'s whole sequence. All models with discount.', '']
        )
        table(
            ['model', 'new people, exp. 1', 'exp. 2', 'all', 'new experiment, exp. 1', 'exp. 2', 'all'],
            [
                [k] + ['%.4f' % v for s in ('new people', 'new experiment') for v in H['loss'][s][k]]
                for k in H['loss']['new people']
            ],
        )
        table(
            ['sample', 'comparison', 'difference (SE)', 'p', 'Holm p'],
            [
                [
                    t['sample'],
                    '%s - %s' % (t['a'], t['b']),
                    '%+.4f (%.4f)' % (t['difference'], t['se']),
                    '%.4f' % t['p'],
                    '%.4f' % t['holm_p'],
                ]
                for t in H['tests']
            ],
        )
        L.extend(
            [
                '### The next answer, which is what a robot would act on',
                '',
                '%d answers of new people. Control: predict the last stated answer again.'
                % H['next']['repeat the last answer']['answers'],
                '',
            ]
        )
        table(
            ['model', 'log loss', 'accuracy at 0.5', 'decisions unlike the pooled reset chain', 'mean gap in probability'],
            [
                [
                    k,
                    '%.4f' % v['log_loss'] if 'log_loss' in v else '-',
                    '%.4f' % v['accuracy'],
                    '%.2f%%' % (100 * v['decisions_unlike_chain']) if 'log_loss' in v else '-',
                    '%.3f' % v['mean_gap_to_chain'] if 'log_loss' in v else '-',
                ]
                for k, v in H['next'].items()
            ],
        )
    if 'robust' in R:
        L.extend(
            [
                '## Robustness (real data)',
                '',
                'Summed AIC minus the best of the four models in the row; 0 is the winner. The margin is the '
                'better qubit minus the better chain: positive favours the chains.',
                '',
            ]
        )
        core = CHAINS + QUBITS
        rows = []
        for r in R['robust']:
            a = r['aic']
            mg = min(a[q] for q in QUBITS) - min(a[c] for c in CHAINS)
            rows.append(
                [r['outcome'], r['label']]
                + ['%.1f' % (a[m] - min(a.values())) for m in core]
                + [
                    '%+.1f' % mg,
                    'tie' if abs(mg) < 2 else ('chain' if mg > 0 else '**qubit**') + (' (clear)' if abs(mg) > 10 else ' (leaning)'),
                ]
            )
        table(['outcome', 'assumptions'] + core + ['margin', 'ahead'], rows)
        L.extend(['Log loss per person on the group that was left out:', ''])
        table(
            ['outcome', 'left out'] + core,
            [
                [r['outcome'], r['label']] + ['%.4f' % r['left_out_loss'][m] for m in core]
                for r in R['robust']
                if 'left_out_loss' in r
            ],
        )
    if 'recovery' in R:
        L.extend(
            [
                '## Recovery (simulated)',
                '',
                '%d simulated repeats of experiment 2 per row. Winner: lowest AIC among reset chain and square-root '
                'qubit, each with and without pooling. Spread 0 is the control in which pooling should not win.'
                % R['recovery'][0]['reps'],
                '',
            ]
        )
        table(
            ['truth', 'true spread and response sd', 'right class', 'winners'],
            [
                [
                    r['truth'],
                    r['spread'],
                    '%d of %d' % (r['right_class'], r['reps']),
                    '; '.join('%s: %d' % kv for kv in r['winners'].items() if kv[1]),
                ]
                for r in R['recovery']
            ],
        )
        table(
            ['truth', 'true sd', 'parameter', 'true', 'median estimate', '5% to 95%'],
            [
                [r['truth'], r['spread'], n, '%.3f' % r['true'][n], '%.3f' % v['median'], '%.3f to %.3f' % (v['low'], v['high'])]
                for r in R['recovery']
                for n, v in r['recovered'].items()
            ],
        )
    (OUT / 'results.md').write_text('\n'.join(L).rstrip() + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--stage', choices=list(STAGES) + ['all', 'report'], default='all')
    ap.add_argument('--force', action='store_true', help='rerun finished stages')
    ap.add_argument('--budget', type=float, default=float('inf'), help='seconds; stop at a checkpoint after this time')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for s in STAGES if args.stage == 'all' else [args.stage] if args.stage != 'report' else []:
        path = OUT / ('%s.json' % s)
        if path.exists() and not args.force and args.stage == 'all':
            continue
        t0, part = time.time(), OUT / ('partial_%s.json' % s)
        _CACHE.update(stage=s, data=json.loads(part.read_text()) if part.exists() and not args.force else {}, stop=t0 + args.budget)
        res = STAGES[s]()
        path.write_text(json.dumps(res, default=float, indent=1))
        part.unlink(missing_ok=True)
        print('%s: %.0f s' % (s, time.time() - t0), flush=True)
    report()
