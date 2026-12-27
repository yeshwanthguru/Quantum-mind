"""Trust ratings from a real human-robot collaboration study (Drapebot, Zenodo 8224067, CC BY 4.0).

Issue 19. 20 workers, two tasks each (transport, draping; counterbalanced, order not recorded), robot speed fast or slow
between subjects, the 14-item Trust Perception Scale-HRI after each task. The file supports only classical comparisons; the
library's question-order, QQ-equality and trust-dynamics models need binary answers, an order manipulation or repeated
ratings, none of which the file has, so they are not fitted.

Analyses, under both the file's own score (plain item mean) and the reverse-scored total of Schaefer (2016):
* robot speed (between subjects, per-person mean over the two tasks): exact permutation test over all 184,756 splits;
* task (within subjects): exact paired sign-flip test over all 2^20 sign patterns;
* scale check: Cronbach's alpha with and without reversing the three negative items, and their item-rest correlations.
Holm correction over the four effect tests.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from quantum_mind.data.drapebot import DRAPEBOT_CITATION, REVERSED_ITEMS, TPS_ITEMS, load_drapebot_trust
from quantum_mind.evaluation import holm_bonferroni

OUT = Path(__file__).parent / 'results' / 'drapebot_trust'


def exact_sign_flip(diff):
    diff = np.asarray(diff, float)
    n = len(diff)
    signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    stats = np.abs(signs @ diff) / n
    return float(np.mean(stats >= abs(diff.mean()) - 1e-12))


def exact_permutation(a, b):
    x = np.concatenate([a, b])
    n, k = len(x), len(a)
    obs = abs(np.mean(a) - np.mean(b))
    total, hits = 0, 0
    s = x.sum()
    for idx in itertools.combinations(range(n), k):
        sa = x[list(idx)].sum()
        d = abs(sa / k - (s - sa) / (n - k))
        hits += d >= obs - 1e-12
        total += 1
    return float(hits / total)


def cronbach(X):
    X = np.asarray(X, float)
    k = X.shape[1]
    return float(k / (k - 1) * (1 - X.var(axis=0, ddof=1).sum() / X.sum(axis=1).var(ddof=1)))


def run(path=None):
    d = load_drapebot_trust(path)
    rev = np.array([k in REVERSED_ITEMS for k in TPS_ITEMS])
    out = {'data': {'source': DRAPEBOT_CITATION, 'records': len(d), 'people': len({r['subject'] for r in d})}, 'scorings': {}}
    keys, pv = [], []
    for scoring in ('score', 'score_reverse_scored'):
        people = sorted({r['subject'] for r in d})
        by = {(r['subject'], r['task']): r for r in d}
        speed = {r['subject']: r['speed'] for r in d}
        mean_p = np.array([(by[(p, 'Transport')][scoring] + by[(p, 'Draping')][scoring]) / 2 for p in people])
        fast = mean_p[[speed[p] == 'Fast' for p in people]]
        slow = mean_p[[speed[p] == 'Slow' for p in people]]
        task_diff = np.array([by[(p, 'Draping')][scoring] - by[(p, 'Transport')][scoring] for p in people])
        res = {'fast_mean': float(fast.mean()), 'slow_mean': float(slow.mean()), 'fast_minus_slow': float(fast.mean() - slow.mean()),
               'p_speed': exact_permutation(fast, slow),
               'transport_mean': float(np.mean([by[(p, 'Transport')][scoring] for p in people])),
               'draping_mean': float(np.mean([by[(p, 'Draping')][scoring] for p in people])),
               'draping_minus_transport': float(task_diff.mean()), 'p_task': exact_sign_flip(task_diff)}
        out['scorings'][scoring] = res
        keys += [(scoring, 'p_speed'), (scoring, 'p_task')]
        pv += [res['p_speed'], res['p_task']]
    for (sc, k), h in zip(keys, holm_bonferroni(pv)['adjusted_p_values']):
        out['scorings'][sc]['holm_' + k] = float(h)
    X = np.array([r['items'] for r in d])
    Xr = np.where(rev, 1 - X, X)
    rest = {}
    for j, name in enumerate(TPS_ITEMS):
        others = np.delete(Xr, j, axis=1).mean(axis=1)
        rest[name] = float(np.corrcoef(Xr[:, j], others)[0, 1]) if Xr[:, j].std() > 0 else None
    out['scale'] = {'alpha_plain': cronbach(X), 'alpha_reverse_scored': cronbach(Xr), 'item_rest_correlation_reverse_scored': rest,
                    'max_abs_file_score_minus_reverse_scored': float(max(abs(r['score'] - r['score_reverse_scored']) for r in d))}
    return out


def to_markdown(o):
    L = ['# Trust ratings from a real human-robot collaboration study (Drapebot)', '',
         'Produced by `python benchmarks/drapebot_trust_benchmark.py`. Real data: %s. %d people, %d ratings.'
         % (o['data']['source'], o['data']['people'], o['data']['records']), '',
         'The file records neither task order nor repeated ratings nor binary answers, so the question-order, QQ-equality and '
         'trust-dynamics models of this library cannot be tested on it. Only classical comparisons are reported.', '',
         '| Scoring | Fast | Slow | Fast − slow | p (exact) | Holm p | Transport | Draping | Draping − transport | p (exact) | Holm p |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    names = {'score': "file's score (plain item mean)", 'score_reverse_scored': 'reverse-scored (Schaefer, 2016)'}
    for k, r in o['scorings'].items():
        L.append('| %s | %.3f | %.3f | %+.3f | %.3f | %.3f | %.3f | %.3f | %+.3f | %.3f | %.3f |' % (
            names[k], r['fast_mean'], r['slow_mean'], r['fast_minus_slow'], r['p_speed'], r['holm_p_speed'], r['transport_mean'],
            r['draping_mean'], r['draping_minus_transport'], r['p_task'], r['holm_p_task']))
    s = o['scale']
    L += ['', "Scale check: Cronbach's alpha %.2f on the raw items and %.2f after reversing the three negative items. The file's score"
          ' differs from the reverse-scored total by up to %.2f.' % (s['alpha_plain'], s['alpha_reverse_scored'],
                                                                      s['max_abs_file_score_minus_reverse_scored']), '',
          '| Item (reverse-scored where negative) | Item-rest correlation |', '|---|---|']
    for k, v in s['item_rest_correlation_reverse_scored'].items():
        L.append('| %s%s | %s |' % (k, ' (reversed)' if k in REVERSED_ITEMS else '', '–' if v is None else '%.2f' % v))
    L += ['', '## Reading', '',
          '* No effect survives the Holm correction. Before correction, people paired with the slow robot rated trust higher on the '
          "file's score; with Schaefer's reverse scoring the difference is smaller and not significant either way.",
          '* The scale behaves poorly in this file: alpha is low, and some positive items (for example "Reliable") correlate '
          'negatively with the rest. That may be a data-entry or coding issue; it should be checked with the authors before the '
          'ratings are used as a trust label. Correlations pool the two ratings of each person, which are not independent.',
          "* The file's TrustScore is the plain mean of the 14 items; reversing the negative items, as the scale's author "
          'specifies, changes individual scores by up to the amount shown above.']
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--path', help='local trustscores.xlsx (default: download into the cache)')
    ap.add_argument('--no-write', action='store_true')
    a = ap.parse_args(argv)
    o = run(a.path)
    if not a.no_write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'results.json').write_text(json.dumps(o, indent=1))
        (OUT / 'README.md').write_text(to_markdown(o))
    print(to_markdown(o))
    return o


if __name__ == '__main__':
    main()
