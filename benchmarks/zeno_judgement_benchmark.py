"""Quantum Zeno versus classical models of repeated guilt judgements, on real data (Yearsley & Pothos, 2016; CC0).

Issue 22. 940 participants, two experiments, asked for a guilt judgement 1, 2, 3, 4, 6 or 12 times while reading 12 pieces
of incriminating evidence (between subjects). Outcome: final judgement guilty (a switch from the initial "innocent").

Models (``quantum_mind.families.dynamics``), each fitted by maximum likelihood to the six condition counts:
* ConstantJudgement (1 parameter): classical baseline, asking does not change the belief;
* ZenoJudgement (1): projective judgements (matched capacity with the baseline);
* PartialZenoJudgement (2): judgements remove a fraction eta of the coherence; eta = 0 is the ablation (no effect of asking);
* CommitmentJudgement (2): classical rival, each stated answer reduces responsiveness to later evidence (matched capacity
  with the partial Zeno model).

Tests: a model-free trend test (permutation of J labels); AIC and BIC; cross-experiment prediction (fit on one experiment,
predict each participant of the other) with paired permutation tests on per-person log loss from quantum_mind.evaluation,
Holm-corrected; a control with J labels shuffled within experiment, where no model should beat the baseline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from quantum_mind.core import fit
from quantum_mind.data.zeno_judgements import ZENO_CITATION, load_zeno_judgements, switch_counts
from quantum_mind.evaluation import holm_bonferroni, log_loss, paired_permutation_test
from quantum_mind.families.dynamics import CommitmentJudgement, ConstantJudgement, PartialZenoJudgement, ZenoJudgement

OUT = Path(__file__).parent / 'results' / 'zeno_judgement'
MODELS = [ConstantJudgement, ZenoJudgement, PartialZenoJudgement, CommitmentJudgement]
JS = (1, 2, 3, 4, 6, 12)


def design(counts):
    return {c: int(c[2:]) for c in counts}


def fit_all(counts, restarts=8, seed=0):
    out = {}
    for M in MODELS:
        r = fit(M, counts, design(counts), restarts=restarts, rng=np.random.default_rng(seed))
        out[M.__name__] = dict(model=r.model, loglik=r.loglik, k=r.k, aic=2 * r.k - 2 * r.loglik,
                               bic=r.k * np.log(r.n) - 2 * r.loglik, params=r.model.params,
                               predicted={J: r.model.p_switch(J) for J in JS})
    return out


def trend_p(recs, n_perm=20000, seed=0):
    rng = np.random.default_rng(seed)
    J = np.log(np.array([r['judgements'] for r in recs], float))
    y = np.array([r['guilty'] for r in recs], float)
    obs = np.corrcoef(J, y)[0, 1]
    null = np.array([np.corrcoef(rng.permutation(J), y)[0, 1] for _ in range(n_perm)])
    return float(obs), float((1 + np.sum(null <= obs)) / (n_perm + 1))       # one-sided: fewer switches with more J


def run(comprehension_only=False, n_shuffles=200, seed=0):
    recs = load_zeno_judgements(comprehension_only=comprehension_only)
    out = {'source': ZENO_CITATION, 'comprehension_only': comprehension_only, 'people': len(recs), 'experiments': {}}
    fits = {}
    for e in (1, 2):
        sub = [r for r in recs if r['experiment'] == e]
        counts = switch_counts(sub)
        f = fit_all(counts)
        fits[e] = f
        rho, p = trend_p(sub, seed=seed + e)
        out['experiments'][e] = {
            'people': len(sub), 'observed': {J: float(counts['J=%d' % J][0] / counts['J=%d' % J].sum()) for J in JS},
            'n': {J: int(counts['J=%d' % J].sum()) for J in JS}, 'trend_corr_logJ': rho, 'trend_p_one_sided': p,
            'fits': {k: {kk: vv for kk, vv in v.items() if kk != 'model'} for k, v in f.items()}}
    # cross-experiment prediction, per participant
    pairs = [('ZenoJudgement', 'ConstantJudgement'), ('PartialZenoJudgement', 'ConstantJudgement'),
             ('PartialZenoJudgement', 'CommitmentJudgement'), ('CommitmentJudgement', 'ConstantJudgement')]
    cross, pv, keys = {}, [], []
    for train, test in ((1, 2), (2, 1)):
        sub = [r for r in recs if r['experiment'] == test]
        y = np.array([r['guilty'] for r in sub])
        preds = {k: np.array([fits[train][k]['model'].p_switch(r['judgements']) for r in sub]) for k in fits[train]}
        res = {'log_loss': {k: log_loss(y, p) for k, p in preds.items()}}
        for a, b in pairs:
            t = paired_permutation_test(y, preds[a], preds[b], log_loss, n_permutations=5000, rng=seed)
            res['%s - %s' % (a, b)] = t
            pv.append(t['p_value'])
            keys.append(('fit %d -> predict %d' % (train, test), '%s - %s' % (a, b)))
        cross['fit %d -> predict %d' % (train, test)] = res
    for (c, k), h in zip(keys, holm_bonferroni(pv)['adjusted_p_values']):
        cross[c][k]['holm_p'] = float(h)
    out['cross_experiment'] = cross
    # control: J labels shuffled within experiment; count how often each model beats the baseline by AIC
    rng = np.random.default_rng(seed)
    wins = {k: 0 for k in ('ZenoJudgement', 'PartialZenoJudgement', 'CommitmentJudgement')}
    total = 0
    for _ in range(n_shuffles):
        for e in (1, 2):
            sub = [r for r in recs if r['experiment'] == e]
            Js = rng.permutation([r['judgements'] for r in sub])
            counts = switch_counts([dict(r, judgements=int(j)) for r, j in zip(sub, Js)])
            f = fit_all(counts, restarts=2, seed=int(rng.integers(1 << 30)))
            total += 1
            for k in wins:
                wins[k] += f[k]['aic'] < f['ConstantJudgement']['aic']
    out['control_shuffled_J'] = {'fits': total, 'fraction_beating_baseline_by_aic': {k: v / total for k, v in wins.items()}}
    return out


def to_markdown(o):
    L = ['# Quantum Zeno versus classical models of repeated judgements (real data)', '',
         'Produced by `python benchmarks/zeno_judgement_benchmark.py`. Real data: %s. %d participants%s.'
         % (o['source'], o['people'], ' (all comprehension answers correct)' if o['comprehension_only'] else ''), '']
    for e, r in o['experiments'].items():
        L += ['## Experiment %s (%d people)' % (e, r['people']), '',
              'Model-free trend: correlation of log J with a final "guilty" r = %.3f, one-sided permutation p = %.4f.'
              % (r['trend_corr_logJ'], r['trend_p_one_sided']), '',
              '| | ' + ' | '.join('J=%d' % J for J in JS) + ' | k | log-lik | AIC | BIC |', '|---|' + '---|' * (len(JS) + 4),
              '| observed (n) | ' + ' | '.join('%.3f (%d)' % (r['observed'][J], r['n'][J]) for J in JS) + ' | | | | |']
        best = min(v['aic'] for v in r['fits'].values())
        for k, v in r['fits'].items():
            L.append('| %s | %s | %d | %.2f | %.2f%s | %.2f |' % (k, ' | '.join('%.3f' % v['predicted'][J] for J in JS), v['k'],
                                                                v['loglik'], v['aic'], ' (best)' if v['aic'] == best else '', v['bic']))
        L.append('')
        L.append('Fitted parameters: ' + '; '.join('%s %s' % (k, ', '.join('%s=%.3f' % kv for kv in v['params'].items()))
                                                   for k, v in r['fits'].items()) + '.')
        L.append('')
    L += ['## Cross-experiment prediction (per-person log loss; lower is better)', '',
          '| Fit → predict | ' + ' | '.join(o['cross_experiment']['fit 1 -> predict 2']['log_loss']) + ' |',
          '|---|' + '---|' * len(MODELS)]
    for c, r in o['cross_experiment'].items():
        L.append('| %s | %s |' % (c, ' | '.join('%.4f' % v for v in r['log_loss'].values())))
    L += ['', '| Fit → predict | Comparison | Difference | p | Holm p |', '|---|---|---|---|---|']
    for c, r in o['cross_experiment'].items():
        for k, v in r.items():
            if k != 'log_loss':
                L.append('| %s | %s | %+.4f | %.4f | %.4f |' % (c, k, v['difference'], v['p_value'], v['holm_p']))
    cs = o['control_shuffled_J']
    L += ['', '## Control: J labels shuffled within experiment (%d fits)' % cs['fits'], '',
          'Fraction of shuffles in which a model beats the classical baseline by AIC: ' +
          ', '.join('%s %.3f' % kv for kv in cs['fraction_beating_baseline_by_aic'].items()) + '.', '']
    return '\n'.join(L)


def bic_sentence(f1, f2):
    parts = []
    for e, f in ((1, f1), (2, f2)):
        c = f['ConstantJudgement']['bic']
        parts.append('experiment %d: constant %.1f, partial Zeno %.1f, commitment %.1f' % (
            e, c, f['PartialZenoJudgement']['bic'], f['CommitmentJudgement']['bic']))
    return 'BIC, which penalises the extra parameter more, is close in both experiments (%s).' % '; '.join(parts)


def reading(o):
    e1, e2 = o['experiments'][1], o['experiments'][2]
    f1, f2 = e1['fits'], e2['fits']
    cx = o['cross_experiment']
    return '\n'.join([
        '', '## Reading', '',
        '* The effect is real in these data: more judgements, fewer switches to "guilty" (one-sided p = %.3f and %.3f), except '
        'that in experiment 2 the single-judgement group switched less often than the two-judgement group.'
        % (e1['trend_p_one_sided'], e2['trend_p_one_sided']),
        '* The projective Zeno model, with the same single parameter as the classical baseline, fits far worse than the baseline '
        '(AIC %.1f vs %.1f and %.1f vs %.1f) and predicts worse across experiments (Holm p = %.3f and %.3f): it predicts a far '
        'steeper fall than people show.' % (f1['ZenoJudgement']['aic'], f1['ConstantJudgement']['aic'], f2['ZenoJudgement']['aic'],
                                            f2['ConstantJudgement']['aic'], cx['fit 1 -> predict 2']['ZenoJudgement - ConstantJudgement']['holm_p'],
                                            cx['fit 2 -> predict 1']['ZenoJudgement - ConstantJudgement']['holm_p']),
        '* With partial collapse (judgement strength eta about %.2f) the quantum model captures the trend, but so does the '
        'classical commitment model with the same number of parameters: AIC within %.1f in both experiments, and no difference in '
        'cross-experiment prediction. %s Setting eta = 0 (the ablation) gives the constant baseline exactly.'
        % (f1['PartialZenoJudgement']['params']['eta'],
           max(abs(f['PartialZenoJudgement']['aic'] - f['CommitmentJudgement']['aic']) for f in (f1, f2)), bic_sentence(f1, f2)),
        '* These data therefore show an effect of asking, but do not distinguish a quantum account from a classical one. No '
        'quantum advantage is claimed.', ''])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--shuffles', type=int, default=200)
    a = ap.parse_args(argv)
    res = {'all': run(False, a.shuffles), 'comprehension_only': run(True, a.shuffles)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'results.json').write_text(json.dumps(res, indent=1, default=float))
    md = to_markdown(res['all']) + reading(res['all']) + '\n---\n\n' + to_markdown(res['comprehension_only']).split('\n', 2)[2]
    (OUT / 'README.md').write_text(md)
    print(md)


if __name__ == '__main__':
    main()
