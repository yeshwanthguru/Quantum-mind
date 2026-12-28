"""What repeated judgements can and cannot say about quantum-like models: whole answer sequences, and better designs.

Real data (Yearsley & Pothos, 2016; CC0): 940 people in two experiments judged guilt 1 to 12 times while reading 12 pieces of
evidence. Earlier analyses here used only the final answer; this one uses every answer.

Stages (``--stage``, each writes its own JSON; run all, then ``--stage report``):

* ``real``: a model-free test of whether answering changes people; maximum-likelihood fits of seven path models, with and
  without the evidence discount; prediction of the other experiment with paired permutation tests; whether person-level
  measurement strength can be estimated; absolute fit; comprehension failures removed.
* ``slowing``: do questions slow the switch, with and without the discount?
* ``recovery`` (simulated): data from each fitted model in the original design; which model does AIC choose? The undisturbed
  generator is the control in which no disturbance model should win.
* ``design`` (simulated): the design that best separates the best classical from the best quantum-like model,
  against the original design and against last answers only, checked by simulating and refitting.
* ``asking`` (simulated): when the effect of asking changes a robot's decision to ask, and how large a trial must be to
  estimate it well enough to help.
* ``order``: the Contextuality-by-Default diagnostic on the bundled question-order data.

The disturbance test and the model set were settled after exploring the same data (the two chains were added last, after the
discounted qubit had won), so the real-data results are exploratory.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np  # noqa: E402
from scipy.stats import chi2  # noqa: E402

from quantum_mind.applications.reactive_asking import ReactiveQuestion, estimate_shift  # noqa: E402
from quantum_mind.data.privacy_order import load_privacy_order, order_counts  # noqa: E402
from quantum_mind.data.zeno_judgements import EVIDENCE_STRENGTH, ZENO_CITATION, load_zeno_judgements, path_counts  # noqa: E402
from quantum_mind.evaluation import holm_bonferroni, log_loss, order_contextuality, paired_permutation_test  # noqa: E402
from quantum_mind.families.dynamics.paths import (PATH_MODELS, CommitmentAccumulator, ResetChain,  # noqa: E402
                                                  VariableCommitmentAccumulator, disturbance_test, fit_paths, simulate_paths)
from quantum_mind.study.discrimination import discrimination, optimal_design, people_needed, round_allocation  # noqa: E402

OUT = Path(__file__).parent / 'results' / 'repeated_judgement_paths'
MODELS = {M.__name__: M for M in PATH_MODELS}
JS = (1, 2, 3, 4, 6, 12)
FINE = 200                                              # belief grid for reported likelihoods


def _fit_real(job):
    e, name, discount = job
    M, c, w = MODELS[name], path_counts(load_zeno_judgements(), e), EVIDENCE_STRENGTH[e]
    f = fit_paths(M, c, w, discount=discount)
    if name.endswith('Accumulator'):                    # polish on a finer grid from the coarse optimum
        f = fit_paths(M, c, w, discount=discount, starts=[f.model.params], grid=FINE, maxiter=120)
    return e, name, discount, dict(params=f.model.params, loglik=f.loglik, k=f.k, aic=f.aic, bic=f.bic)


def _g2(counts, model, w):
    n: dict = {}
    for k, v in counts.items():
        n[k[0]] = n.get(k[0], 0) + v
    p = model.path_probs(counts, w)
    return float(2 * sum(v * np.log(v / n[k[0]] / p[k]) for k, v in counts.items()))


def _g2_boot(job):
    m, e, seed = job
    t, w = _true(m, e), EVIDENCE_STRENGTH[e]
    n: dict = {}
    for r in load_zeno_judgements():
        if r['experiment'] == e:
            n[r['judgements']] = n.get(r['judgements'], 0) + 1
    c = simulate_paths(t, n, w, np.random.default_rng([seed, e]))
    return _g2(c, fit_paths(MODELS[m], c, w, discount=t.discount, starts=[t.params]).model, w)


def _fit_person(job):
    e, sd = job
    c, w = path_counts(load_zeno_judgements(), e), EVIDENCE_STRENGTH[e]
    f = fit_paths(VariableCommitmentAccumulator, c, w, starts=[dict(mu=0.66, spread=1.17, noise=1.4, kappa=0.13, kappa_sd=sd)],
                  grid=60, maxiter=250)
    g = fit_paths(CommitmentAccumulator, c, w, starts=[{k: v for k, v in f.model.params.items() if k != 'kappa_sd'}],
                  grid=60, maxiter=250)
    return e, sd, dict(params=f.model.params, loglik=f.loglik, loglik_without=g.loglik)


def real(pool):
    recs = load_zeno_judgements()
    groups = [[(r['judgements'], r['answers']) for r in recs if r['experiment'] == e] for e in (1, 2)]
    out = {'source': ZENO_CITATION, 'people': [len(g) for g in groups], 'disturbance': disturbance_test(groups, permutations=20000, rng=0),
           'fits': {}}
    jobs = [(e, m, d) for d in (False, True) for e in (1, 2) for m in MODELS]
    for e, m, d, r in pool.map(_fit_real, jobs):
        out['fits'].setdefault('discount' if d else 'plain', {}).setdefault(str(e), {})[m] = r
    (OUT / 'real.json').write_text(json.dumps(out, default=float))                    # best_variants reads the fits
    pairs = [('WeakMeasurementQubit', 'MarkovSwitching'), ('WeakMeasurementQubit', 'ResetChain'), ('ResetChain', 'MarkovSwitching'),
             ('CommitmentAccumulator', 'UndisturbedAccumulator')]
    out['prediction'], tests = {}, []
    for a, b in ((1, 2), (2, 1)):
        people, w = groups[b - 1], EVIDENCE_STRENGTH[b]
        pr = {}
        for m in MODELS:
            table = _true(m, a, FINE).path_probs(set(people), w)
            pr[m] = np.clip([table[k] for k in people], 1e-12, 1 - 1e-12)
        res = {'log_loss': {m: log_loss(np.ones(len(people)), p) for m, p in pr.items()}, 'tests': {}}
        for x, y in pairs:                              # the "outcome" is each person's own sequence, so loss = -log p(sequence)
            t = dict(paired_permutation_test(np.ones(len(people)), pr[x], pr[y], log_loss, n_permutations=10000, rng=0))
            res['tests']['%s - %s' % (x, y)] = t
            tests.append(t)
        out['prediction']['fit %d, predict %d' % (a, b)] = res
    for t, h in zip(tests, holm_bonferroni([t['p_value'] for t in tests])['adjusted_p_values']):
        t['holm_p'] = float(h)
    best: dict = {}
    for e, _, r in pool.map(_fit_person, [(e, sd) for e in (1, 2) for sd in (0.05, 0.4)]):
        if str(e) not in best or r['loglik'] > best[str(e)]['loglik']:
            best[str(e)] = r
    out['person_level'] = best
    out['absolute_fit'] = {}
    for m in ('MarkovSwitching', 'ResetChain', 'WeakMeasurementQubit'):
        for e in (1, 2):
            obs = _g2(path_counts(recs, e), _true(m, e), EVIDENCE_STRENGTH[e])
            null = list(pool.map(_g2_boot, [(m, e, s) for s in range(400)], chunksize=10))
            out['absolute_fit'].setdefault(m, {})[str(e)] = dict(g2=obs, p=float((1 + np.sum(np.array(null) >= obs)) / (len(null) + 1)))
    out['comprehension_only'] = {}
    good = load_zeno_judgements(comprehension_only=True)
    for m in ('MarkovSwitching', 'ResetChain', 'WeakMeasurementQubit'):
        out['comprehension_only'][m] = [fit_paths(MODELS[m], path_counts(good, e), EVIDENCE_STRENGTH[e], discount=_true(m, e).discount).aic for e in (1, 2)]
    return out


def slowing():
    """Real data. Does asking slow the switch? Shape = 1 means no; a projective qubit is close to shape = 2."""
    recs, out = load_zeno_judgements(), []
    for d in (False, True):
        for e in (1, 2):
            c, w = path_counts(recs, e), EVIDENCE_STRENGTH[e]
            full = fit_paths(ResetChain, c, w, discount=d)
            row = dict(experiment=e, discount=d, shape=full.model.params['shape'])
            for k in (1.0, 2.0):
                lr = max(2 * (full.loglik - fit_paths(ResetChain, c, w, discount=d, fixed={'shape': k}).loglik), 0.0)
                row.update({'lr_%d' % k: lr, 'p_%d' % k: float(chi2.sf(lr, 1))})
            out.append(row)
    return out


def best_variants():
    """``{model: (discount, {experiment: params})}``: each model in the version with the lower AIC summed over experiments."""
    f = json.loads((OUT / 'real.json').read_text())['fits']
    out = {}
    for m in MODELS:
        v = min(('plain', 'discount'), key=lambda v: f[v]['1'][m]['aic'] + f[v]['2'][m]['aic'])
        out[m] = (v == 'discount', {e: f[v][str(e)][m]['params'] for e in (1, 2)})
    return out


def _true(name, e, grid=60):
    disc, params = best_variants()[name]
    return MODELS[name](discount=disc, grid=grid, **params[e])


def _recover(job):
    truth, seed = job
    rng = np.random.default_rng([seed, list(MODELS).index(truth)])
    people = dict(zip(JS, (90, 89, 88, 95, 81, 73)))                                   # experiment 2
    c = simulate_paths(_true(truth, 2, FINE), people, EVIDENCE_STRENGTH[2], rng)
    v = best_variants()
    aic = {m: fit_paths(M, c, EVIDENCE_STRENGTH[2], discount=v[m][0], starts=[v[m][1][2]], grid=60, maxiter=250).aic for m, M in MODELS.items()}
    return truth, aic


def recovery(pool, reps=24):
    conf = {m: dict.fromkeys(MODELS, 0) for m in MODELS}
    for truth, aic in pool.map(_recover, [(m, s) for m in MODELS for s in range(reps)]):
        conf[truth][min(aic, key=aic.__getitem__)] += 1
    return {'reps': reps, 'people': 516, 'chosen_by_aic': conf}


ORIGINAL = {tuple(range(12 // J, 13, 12 // J)): 1 / 6 for J in JS}
PAIR = ('ResetChain', 'WeakMeasurementQubit')                                         # best classical and best quantum-like


def _discriminate(job):
    label, alloc, t, r, e, answers = job
    alloc = dict(alloc)
    m = _true(t, e)
    d, near = discrimination(m, _true(r, e), EVIDENCE_STRENGTH[2], alloc, answers, [_true(r, 3 - e).params])
    return label, dict(true=t, rival=r, params_from=e, answers=answers, nats_per_person=d,
                       people_90=people_needed(m, near, EVIDENCE_STRENGTH[2], alloc, 0.9, answers))


def _check(job):
    label, alloc, t, n, answers, seed = job
    rng = np.random.default_rng([seed, n, PAIR.index(t), len(label), len(answers)])
    c = simulate_paths(_true(t, 2), round_allocation(dict(alloc), n), EVIDENCE_STRENGTH[2], rng)
    ll = {m: fit_paths(MODELS[m], c, EVIDENCE_STRENGTH[2], discount=_true(m, 2).discount, starts=[_true(m, 2).params, _true(m, 1).params],
                       maxiter=300).loglik for m in PAIR}
    return label, t, n, max(ll, key=ll.__getitem__) == t


def design(pool, reps=100):
    a, b = (_true(m, 2) for m in PAIR)
    r = optimal_design([(a, b), (b, a)], EVIDENCE_STRENGTH[2])
    best = {s: v for s, v in r.allocation.items() if v >= 0.02}
    best = {s: v / sum(best.values()) for s, v in best.items()}
    out = {'pair': PAIR, 'allocation': [[list(s), v] for s, v in sorted(best.items(), key=lambda kv: -kv[1])], 'value': r.value,
           'bound': r.bound, 'iterations': r.iterations}
    designs = {'original': ORIGINAL, 'optimised': best}
    jobs = [(k, list(d.items()), x, y, e, ans) for k, d in designs.items() for x, y in (PAIR, PAIR[::-1]) for e in (2, 1)
            for ans in ('all', 'last')]
    out['comparisons'] = [dict(design=k, **v) for k, v in pool.map(_discriminate, jobs)]
    jobs = [(k, list(d.items()), t, n, 'all', s) for k, d in designs.items() for t in PAIR for n in (50, 100, 200, 400) for s in range(reps)]
    tally: dict = {}
    for k, t, n, ok in pool.map(_check, jobs, chunksize=4):
        tally.setdefault((k, t, n), []).append(ok)
    out['check'] = [dict(design=k, true=t, people=n, correct=int(sum(v)), reps=len(v)) for (k, t, n), v in tally.items()]
    return out


COSTS = [[0.0, 4.0], [4.0, 0.0], [1.5, 1.5]]              # act as if "no", act as if "yes", wait


def asking(trials=400, seed=0):
    """Simulated. Mean cost over beliefs spread evenly, for policies that know, ignore or misjudge the effect of asking."""
    beliefs = np.linspace(0.01, 0.99, 99)
    out = {'costs': COSTS, 'ask_cost': 0.3, 'known_effect': [], 'estimated_effect': []}
    never = ReactiveQuestion(COSTS, ask_cost=0.3)

    def mean_cost(true, planner=None, ask=None):
        return float(np.mean([true.realised_cost(b, (planner or true).should_ask(b) if ask is None else ask, planner or true) for b in beliefs]))

    for up, down in ((0.0, 0.0), (0.0, 0.1), (0.0, 0.3), (0.1, 0.0), (0.3, 0.0), (0.15, 0.15)):
        q = ReactiveQuestion(COSTS, up=up, down=down, ask_cost=0.3)
        wrong = ReactiveQuestion(COSTS, up=down, down=up, ask_cost=0.3)
        out['known_effect'].append(dict(up=up, down=down, never=mean_cost(never, ask=False), always=mean_cost(q, ask=True),
                                        passive=mean_cost(q, never), reactive=mean_cost(q), wrong_sign=mean_cost(q, wrong),
                                        decisions_changed=float(np.mean([q.should_ask(b) != never.should_ask(b) for b in beliefs]))))
    rng = np.random.default_rng(seed)
    for up, down in ((0.0, 0.0), (0.0, 0.1), (0.0, 0.3)):
        q = ReactiveQuestion(COSTS, up=up, down=down, ask_cost=0.3)
        for n in (40, 100, 400, 1600):
            diff = []
            for _ in range(trials):
                h, p = n // 2, 0.6
                s = rng.random(h) < p
                ans = np.where(s, rng.random(h) < 0.9, rng.random(h) < 0.1)
                end = np.where(s, rng.random(h) >= down, rng.random(h) < up)
                k = rng.binomial(h, p)
                est = estimate_shift([[np.sum((ans == a) & (end == b)) for b in (0, 1)] for a in (0, 1)], [h - k, k])
                diff.append(mean_cost(q, ReactiveQuestion(COSTS, up=est['up'], down=est['down'], ask_cost=0.3)) - mean_cost(q, never))
            out['estimated_effect'].append(dict(up=up, down=down, people=n, change_vs_passive=float(np.mean(diff)),
                                                share_worse=float(np.mean(np.array(diff) > 1e-9))))
    return out


def order():
    return {k: v if not isinstance(v, tuple) else list(v) for k, v in order_contextuality(order_counts(load_privacy_order()), rng=0).items()}


def _table(head, rows):
    return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows] + ['']


def report():
    R = {k: json.loads((OUT / (k + '.json')).read_text()) for k in ('real', 'slowing', 'recovery', 'design', 'asking', 'order')}
    r = R['real']
    kinds = {m: M.kind for m, M in MODELS.items()}
    L = ['# Repeated judgements: whole answer sequences and better designs', '',
         'Produced by `python benchmarks/repeated_judgement_paths_benchmark.py`. Real data: %s (%d and %d people). The analyses of the '
         'real data are exploratory: the test and the model set were settled after looking at them, and the two chains were added last.'
         % (r['source'], *r['people']), '', '## Does answering change people? (real data, no model)', '',
         'People asked for the first time after piece *t* against people asked before; share answering "guilty".', '']
    L += _table(['t', 'exp. 1: first / asked before', 'exp. 2: first / asked before', 'difference', 'p', 'Holm p'],
                [[t] + ['%.3f (%d) / %.3f (%d)' % tuple(x) for x in v['per_group']] + ['%+.3f' % v['difference'], '%.4f' % v['p'], '%.4f' % v['holm_p']]
                 for t, v in r['disturbance'].items()])
    for d, title in (('plain', 'Fits to whole sequences (real data)'), ('discount', 'The same with an evidence discount (one more parameter)')):
        f = r['fits'][d]
        tot = {m: f['1'][m]['aic'] + f['2'][m]['aic'] for m in MODELS}
        L += ['## ' + title, '']
        L += _table(['model', 'kind', 'k', 'exp. 1 log-lik', 'exp. 1 AIC', 'exp. 2 log-lik', 'exp. 2 AIC', 'summed AIC'],
                    [[m, kinds[m], f['1'][m]['k']] + [x for e in '12' for x in ('%.2f' % f[e][m]['loglik'], '%.1f' % f[e][m]['aic'])]
                     + ['%.1f%s' % (tot[m], ' (lowest)' if tot[m] == min(tot.values()) else '')] for m in MODELS])
    L += ['Without the people who failed a comprehension question, summed AIC: %s.' % ', '.join(
        '%s %.1f' % (m, sum(v)) for m, v in r['comprehension_only'].items()), '', '## Do questions slow the switch? (real data)', '',
          'Likelihood-ratio tests in the reset chain: shape = 1 is no slowing, and a projective qubit is close to shape = 2.', '']
    L += _table(['experiment', 'discount', 'fitted shape', 'p, shape = 1', 'p, shape = 2'],
                [[x['experiment'], 'yes' if x['discount'] else 'no', '%.2f' % x['shape'], '%.3f' % x['p_1'], '%.1e' % x['p_2']] for x in R['slowing']])
    L += ['## Absolute fit (real data)', '', 'Parametric bootstrap of G-squared, 400 samples, refitted. A small p means that the model misses structure.', '']
    L += _table(['model', 'exp. 1 G2', 'exp. 1 p', 'exp. 2 G2', 'exp. 2 p'],
                [[m] + [x for e in '12' for x in ('%.1f' % v[e]['g2'], '%.4f' % v[e]['p'])] for m, v in r['absolute_fit'].items()])
    L += ['## Predicting the other experiment (real data)', '', 'Log loss per person of the whole sequence, each model in its better version; a negative '
          'difference favours the first model.', '']
    L += _table(['', *MODELS], [[k] + ['%.4f' % v['log_loss'][m] for m in MODELS] for k, v in r['prediction'].items()])
    L += _table(['', 'comparison', 'difference', 'p', 'Holm p'], [[k, c, '%+.4f' % t['difference'], '%.4f' % t['p_value'], '%.4f' % t['holm_p']]
                                                                 for k, v in r['prediction'].items() for c, t in v['tests'].items()])
    L += ['## Person-level measurement strength (real data)', '', 'Letting the commitment strength differ between people adds one parameter.', '']
    L += _table(['experiment', 'gain in log-likelihood', 'fitted sd of kappa'],
                [[e, '%.2f' % (v['loglik'] - v['loglik_without']), '%.3f' % v['params']['kappa_sd']] for e, v in r['person_level'].items()])
    c = R['recovery']
    L += ['## Can the original design tell the models apart? (simulated)', '', '%d simulated repeats of experiment 2 (%d people) per true model; share in '
          'which each model has the lowest AIC. MarkovSwitching and UndisturbedAccumulator are the controls.' % (c['reps'], c['people']), '']
    L += _table(['true model', *MODELS], [[m] + ['%.0f%%' % (100 * v[x] / c['reps']) for x in MODELS] for m, v in c['chosen_by_aic'].items()])
    d = R['design']
    L += ['## A design that separates the best classical and the best quantum-like model (simulated)', '',
          '%s against %s. Smallest evidence %.4f nats per person; no design in the candidate set can exceed %.4f.' % (*d['pair'], d['value'], d['bound']), '']
    L += _table(['ask after piece', 'share of people'], [[', '.join(map(str, s)), '%.0f%%' % (100 * v)] for s, v in d['allocation']])
    L += _table(['design', 'answers used', 'true model', 'parameters from exp.', 'nats per person', 'people for 90%, approx.'],
                [[x['design'], x['answers'], x['true'], x['params_from'], '%.4f' % x['nats_per_person'],
                  format(int(x['people_90']), ',') if np.isfinite(x['people_90']) and x['nats_per_person'] > 1e-6 else 'cannot be told apart']
                 for x in d['comparisons']])
    L += ['Check by simulation with whole sequences: both models refitted to each simulated study, higher likelihood wins.', '']
    L += _table(['design', 'true model', 'people', 'correct'], [[x['design'], x['true'], x['people'], '%d of %d' % (x['correct'], x['reps'])] for x in d['check']])
    a = R['asking']
    L += ['## When asking changes the person: should a robot ask? (simulated)', '',
          'Mean cost over beliefs from 0.01 to 0.99. *Passive* ignores the change; *reactive* includes it. The first row is the control.', '']
    cols = ('never', 'always', 'passive', 'reactive', 'wrong_sign')
    L += _table(['up', 'down', 'never ask', 'always ask', 'passive', 'reactive', 'wrong sign', 'decisions changed'],
                [['%.2f' % x['up'], '%.2f' % x['down']] + ['%.3f' % x[k] for k in cols] + ['%.0f%%' % (100 * x['decisions_changed'])] for x in a['known_effect']])
    L += ['With the effect estimated from a randomised ask / no-ask trial:', '']
    L += _table(['up', 'down', 'people in trial', 'change in cost vs passive', 'trials where it is worse'],
                [['%.2f' % x['up'], '%.2f' % x['down'], x['people'], '%+.4f' % x['change_vs_passive'], '%.0f%%' % (100 * x['share_worse'])]
                 for x in a['estimated_effect']])
    o = R['order']
    L += ['## Contextuality of the bundled question-order data (real data, 96 people)', '', 'Delta C = %.3f, 95%% bootstrap interval %.3f to %.3f '
          '(above 0 would be contextual); direct influence %.3f. %s' % (o['delta_c'] + 0.0, *o['ci'], o['direct_influence'],
              'Contextuality is supported.' if o['contextual_supported'] else 'No support for contextuality.'), '']
    (OUT / 'results.md').write_text('\n'.join(L).replace('-0.000,', '0.000,'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['all', 'real', 'slowing', 'recovery', 'design', 'asking', 'order', 'report'], default='all')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for name, f in (('real', lambda: real(pool)), ('order', order), ('slowing', slowing), ('asking', asking), ('recovery', lambda: recovery(pool)),
                        ('design', lambda: design(pool))):
            if a.stage in ('all', name):
                (OUT / (name + '.json')).write_text(json.dumps(f(), indent=1, default=float) + '\n')
                print('done', name, flush=True)
    if a.stage in ('all', 'report'):
        report()


if __name__ == '__main__':
    main()
