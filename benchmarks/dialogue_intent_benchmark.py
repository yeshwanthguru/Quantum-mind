"""COBRA on real task-oriented dialogues (MultiWOZ 2.2) against matched-capacity classical baselines.

Real data (issue 21). Each user turn of MultiWOZ 2.2 becomes a 4-number feature vector (hashed TF-IDF bag of
words reduced by an SVD fitted on training turns, :mod:`quantum_mind.data.multiwoz`). A sequence holds the last 4
user turns; the label is the service of the last turn's active intent (restaurant, hotel, train, attraction).
Turns such as "yes, book it for 4 people" carry little information on their own, so context can matter.

Models, all given exactly the same sequences: COBRA (d = 4 hypotheses, exact gradients, multi-start), the Gaussian
Bayes filter (frames independent given the label), logistic regression on the flattened sequence (68 parameters,
close to COBRA's 105), logistic regression on the last turn only, and a 16-unit MLP on the flattened sequence.

Task: sequences in their real order. Control: the three earlier turns are replaced by turns from random other
sequences, which destroys context; COBRA should then not beat the last-turn model.

Training uses a random subset of the training split (``--n-train`` sequences per seed); testing uses a fixed random
subset of the test split. Metric: log loss and accuracy of the last-turn label; paired sign-flip test on
per-sequence log loss of COBRA against each baseline, Holm-corrected within each condition.

Usage::

    python benchmarks/dialogue_intent_benchmark.py --multiwoz PATH/TO/multiwoz/data/MultiWOZ_2.2 [--quick]

Without ``--multiwoz`` the JSON files are downloaded from GitHub into the cache (pinned commit).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from quantum_mind.belief import COBRA, GaussianBayesFilter
from quantum_mind.data.multiwoz import MULTIWOZ_COMMIT, TurnFeaturizer, intent_sequences, load_multiwoz
from quantum_mind.evaluation import holm_bonferroni

import sys

sys.path.insert(0, str(Path(__file__).parent))
from _ml_baselines import MLP, LogisticRegression  # noqa: E402

OUT = Path(__file__).parent / 'results' / 'dialogue_intent'
SERVICES = ('restaurant', 'hotel', 'train', 'attraction')


def sign_flip_p(diff, n_perm=4000, seed=0):
    rng = np.random.default_rng(seed)
    obs = abs(diff.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    return float((np.sum(np.abs((signs * diff).mean(axis=1)) >= obs - 1e-15) + 1) / (n_perm + 1))


class LastTurn:
    """Logistic regression on the last turn only."""

    def __init__(self, d, seed):
        self.m = LogisticRegression(d, epochs=300, seed=seed)

    def fit(self, x, y):
        self.m.fit(x[:, -1:], y)
        self.n_params = self.m.n_params
        return self

    def predict_proba(self, x):
        return self.m.predict_proba(x[:, -1:])


def models(seed, steps, restarts):
    d, m = len(SERVICES), 4
    return {
        'COBRA': COBRA(d, m, steps=steps, restarts=restarts, finalists=max(restarts // 4, 1), batch=200, seed=seed),
        'Bayes filter': GaussianBayesFilter(d),
        'Logistic reg. (flattened)': LogisticRegression(d, epochs=300, seed=seed),
        'Logistic reg. (last turn)': LastTurn(d, seed),
        'MLP (16 hidden)': MLP(d, hidden=16, epochs=300, seed=seed),
    }


def run(path, n_train, n_test, seeds, steps, restarts):
    tr, te = load_multiwoz('train', path=path), load_multiwoz('test', path=path)
    fz = TurnFeaturizer(4).fit([u['utterance'] for d in tr for u in d])
    out = {}
    for cond in ('task', 'control'):
        shuffle = cond == 'control'
        xa, ya = intent_sequences(tr, fz, SERVICES, shuffle_context=shuffle, rng=np.random.default_rng(1))
        xb, yb = intent_sequences(te, fz, SERVICES, shuffle_context=shuffle, rng=np.random.default_rng(2))
        test = np.random.default_rng(3).choice(len(xb), size=min(n_test, len(xb)), replace=False)
        xt, yt = xb[test], yb[test]
        per = {}
        for seed in range(seeds):
            idx = np.random.default_rng(100 + seed).choice(len(xa), size=min(n_train, len(xa)), replace=False)
            for name, model in models(seed, steps, restarts).items():
                t0 = time.time()
                model.fit(xa[idx], ya[idx])
                p = np.clip(model.predict_proba(xt), 1e-9, 1)
                p /= p.sum(1, keepdims=True)
                nll = -np.log(p[np.arange(len(yt)), yt])
                r = per.setdefault(name, {'nll': [], 'acc': [], 'params': getattr(model, 'n_params', 0), 'fit_s': []})
                r['nll'].append(nll)
                r['acc'].append(float((p.argmax(1) == yt).mean()))
                r['fit_s'].append(time.time() - t0)
                print(cond, seed, name, round(float(nll.mean()), 4), round(r['acc'][-1], 3), flush=True)
        rows, pv, keys = {}, [], []
        cobra = np.mean(per['COBRA']['nll'], axis=0)
        for name, r in per.items():
            nll = np.mean(r['nll'], axis=0)                 # per test sequence, averaged over seeds
            rows[name] = {'log_loss': float(nll.mean()), 'log_loss_by_seed': [float(v.mean()) for v in r['nll']],
                          'accuracy': float(np.mean(r['acc'])), 'params': int(r['params']),
                          'fit_seconds': float(np.mean(r['fit_s']))}
            if name != 'COBRA':
                diff = cobra - nll
                rows[name]['cobra_minus_this'] = float(diff.mean())
                pv.append(sign_flip_p(diff))
                keys.append(name)
        adj = holm_bonferroni(pv)['adjusted_p_values']
        for k, p, a in zip(keys, pv, adj):
            rows[k]['p'], rows[k]['holm_p'] = p, float(a)
        out[cond] = {'n_train_sequences': int(min(n_train, len(xa))), 'n_test_sequences': int(len(yt)),
                     'label_counts_test': np.bincount(yt, minlength=len(SERVICES)).tolist(), 'models': rows}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--multiwoz', help='path to data/MultiWOZ_2.2 of a local clone (default: download to cache)')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n-train', type=int, default=2000)
    ap.add_argument('--seeds', type=int, default=3)
    args = ap.parse_args(argv)
    if args.quick:
        res = run(args.multiwoz, 300, 500, 1, 30, 2)
    else:
        res = run(args.multiwoz, args.n_train, 3000, args.seeds, 300, 16)
    res['data'] = {'corpus': 'MultiWOZ 2.2 (real dialogues)', 'commit': MULTIWOZ_COMMIT, 'licence': 'MIT',
                   'services': SERVICES}
    if not args.quick:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'results.json').write_text(json.dumps(res, indent=2))
    return res


if __name__ == '__main__':
    main()
