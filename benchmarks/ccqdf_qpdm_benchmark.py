"""CCQDF hand-over decisions and QPDM perception features against classical baselines (simulated data only).

CCQDF (``quantum_mind.applications.ccqdf``) chooses hand over, slow hand-over, ask or wait from ordered context
channels. Its scores are hand-set engineering priors; nothing in it is fitted to outcomes. The study gives every policy
the same simulated people: the chance that a hand-over succeeds is a logistic function of three context features, and
each action has an expected cost (hand over 6(1-p), slow hand-over 0.4 + 3(1-p), ask 1, wait 2). Policies: the oracle that
knows p; a classical expected-cost policy with a logistic regression fitted on 500 simulated training outcomes; CCQDF as
ported; CCQDF without its interference term (ablation); CCQDF with the channel order reversed (order ablation); always ask.
A control task has a constant success chance, so no policy can gain from the context.

QPDM (``quantum_mind.applications.perception_dexterity``) classifies sensor frames with a trigonometric feature map
("classical" backend) or Pauli-Z expectations of an entangling circuit ("qiskit" backend, exact statevector), both with the
same softmax readout. Baselines: logistic regression on the raw readings, and on quadratic features (the fair
classical rival, since the task boundary is a sphere), with its L2 penalty chosen on a validation split. QPDM keeps its
default epochs and learning rate (no tuning), so the comparison slightly favours the baseline. Task: a ring-shaped class boundary in
three sensor readings; control: labels independent of the readings.

All data are simulated. Paired sign-flip tests on per-episode cost or per-example log loss, Holm correction per study.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from quantum_mind.applications.ccqdf import CCQDFModel, HandoverProfile
from quantum_mind.applications.perception_dexterity import QuantumPerceptionDexterityModel
from quantum_mind.evaluation import holm_bonferroni

ACTIONS = HandoverProfile().actions          # handover, slow_handover, ask, wait


def sign_flip_p(diff, n_perm=4000, seed=0):
    diff = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    obs = abs(diff.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    return float((np.sum(np.abs((signs * diff).mean(axis=1)) >= obs - 1e-15) + 1) / (n_perm + 1))


def expected_costs(p):
    """Expected cost of each action when the hand-over succeeds with probability p."""
    p = np.asarray(p, float)
    return np.stack([6 * (1 - p), 0.4 + 3 * (1 - p), np.ones_like(p), 2 * np.ones_like(p)], axis=-1)


def people(n, rng, control=False):
    """Context channels (attention, hand open), (grip, size), (clutter, noise) in [-1, 1] and the success chance."""
    x = rng.uniform(-1, 1, size=(n, 6))
    if control:
        p = np.full(n, 0.7)
    else:
        p = 1 / (1 + np.exp(-(2.5 * x[:, 0] + 1.5 * x[:, 1] - 1.0 * x[:, 4] + 0.5)))
    return x, p


def fit_logistic(x, y, l2=1e-2, iters=500):
    """Binary or multinomial logistic regression by Newton/gradient steps (no external dependency)."""
    X = np.hstack([x, np.ones((len(x), 1))])
    k = int(y.max()) + 1
    W = np.zeros((X.shape[1], k))
    Y = np.eye(k)[y]
    for _ in range(iters):
        z = X @ W
        z -= z.max(axis=1, keepdims=True)
        P = np.exp(z)
        P /= P.sum(axis=1, keepdims=True)
        W -= 0.5 * (X.T @ (P - Y) / len(X) + l2 * W)
    return W


def tune_l2(x, y, seed, grid=(1e-1, 1e-2, 1e-3, 1e-4)):
    """Choose the L2 penalty on a 25% validation split of the training data."""
    idx = np.random.default_rng(seed + 1).permutation(len(x))
    va, tr = idx[:len(x) // 4], idx[len(x) // 4:]
    def loss(l2):
        p = predict_logistic(fit_logistic(x[tr], y[tr], l2=l2, iters=5000), x[va])[np.arange(len(va)), y[va]]
        return -np.mean(np.log(p + 1e-9))
    return min(grid, key=loss)


def predict_logistic(W, x):
    z = np.hstack([x, np.ones((len(x), 1))]) @ W
    z -= z.max(axis=1, keepdims=True)
    P = np.exp(z)
    return P / P.sum(axis=1, keepdims=True)


def ccqdf_actions(x, interference=0.35, reverse=False):
    model = CCQDFModel(interference=interference)
    prof = HandoverProfile()
    out = []
    for row in x:
        model.reset()
        channels = [row[0:2], row[2:4], row[4:6]]
        if reverse:
            channels = channels[::-1]
        d = model.decide(channels, utilities=prof.utility, risk_limits=prof.risk_limit)
        out.append(ACTIONS.index(d.action))
    return np.array(out)


def ccqdf_study(n_train=500, n_test=2000, seed=0, control=False):
    rng = np.random.default_rng(seed)
    xtr, ptr = people(n_train, rng, control)
    ytr = (rng.random(n_train) < ptr).astype(int)
    xte, pte = people(n_test, rng, control)
    C = expected_costs(pte)
    W = fit_logistic(xtr, ytr)
    p_hat = predict_logistic(W, xte)[:, 1]
    choice = {
        'oracle': C.argmin(axis=1),
        'classical expected cost': expected_costs(p_hat).argmin(axis=1),
        'CCQDF': ccqdf_actions(xte),
        'CCQDF, no interference': ccqdf_actions(xte, interference=0.0),
        'CCQDF, channels reversed': ccqdf_actions(xte, reverse=True),
        'always ask': np.full(n_test, ACTIONS.index('ask')),
    }
    cost = {k: C[np.arange(n_test), a] for k, a in choice.items()}
    base = cost['classical expected cost']
    rows, pvals = {}, []
    for k, c in cost.items():
        share = {a: float(np.mean(choice[k] == i)) for i, a in enumerate(ACTIONS)}
        rows[k] = dict(mean_cost=float(c.mean()), actions=share)
        if k not in ('classical expected cost', 'oracle'):
            p = sign_flip_p(c - base, seed=seed)
            rows[k]['vs_classical'] = dict(diff=float((c - base).mean()), p=p)
            pvals.append((k, p))
    holm = holm_bonferroni([p for _, p in pvals])
    for (k, _), adj in zip(pvals, holm['adjusted_p_values']):
        rows[k]['vs_classical']['holm_p'] = adj
    return rows


def ring_task(n, rng, control=False):
    x = rng.normal(size=(n, 3))
    r = np.sqrt((x ** 2).sum(axis=1))
    y = (r > 1.55).astype(int)
    if control:
        y = rng.permutation(y)
    return x, y


def frames(x):
    return [{'a': float(r[0]), 'b': float(r[1]), 'c': float(r[2])} for r in x]


def qpdm_study(n_train=300, n_test=300, seed=0, control=False, qiskit=True):
    rng = np.random.default_rng(seed)
    xtr, ytr = ring_task(n_train, rng, control)
    xte, yte = ring_task(n_test, rng, control)
    labels = ['inside', 'outside']
    probs = {}
    W = fit_logistic(xtr, ytr)
    probs['logistic regression (raw readings)'] = predict_logistic(W, xte)[:, 1]
    quad = lambda x: np.hstack([x, x ** 2, x[:, [0]] * x[:, [1]], x[:, [0]] * x[:, [2]], x[:, [1]] * x[:, [2]]])
    W2 = fit_logistic(quad(xtr), ytr, l2=tune_l2(quad(xtr), ytr, seed), iters=5000)
    probs['logistic regression (quadratic features)'] = predict_logistic(W2, quad(xte))[:, 1]
    backends = ['classical'] + (['qiskit'] if qiskit else [])
    for b in backends:
        m = QuantumPerceptionDexterityModel(labels=labels, mode='perception', backend=b, n_qubits=3, seed=seed)
        m.fit(frames(xtr), [labels[i] for i in ytr])
        probs['QPDM %s features' % b] = np.array([m.predict_proba(f)['outside'] for f in frames(xte)])
    eps = 1e-9
    ll = {k: -(yte * np.log(p + eps) + (1 - yte) * np.log(1 - p + eps)) for k, p in probs.items()}
    base = ll['logistic regression (quadratic features)']
    rows, pvals = {}, []
    for k, v in ll.items():
        rows[k] = dict(log_loss=float(v.mean()), accuracy=float(np.mean((probs[k] > 0.5) == yte)))
        if k != 'logistic regression (quadratic features)':
            p = sign_flip_p(v - base, seed=seed)
            rows[k]['vs_quadratic_logistic'] = dict(diff=float((v - base).mean()), p=p)
            pvals.append((k, p))
    if pvals:
        holm = holm_bonferroni([p for _, p in pvals])
        for (k, _), adj in zip(pvals, holm['adjusted_p_values']):
            rows[k]['vs_quadratic_logistic']['holm_p'] = adj
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--quick', action='store_true', help='small sizes, classical backend only (for tests)')
    ap.add_argument('--out', default='benchmarks/results/ccqdf_qpdm')
    a = ap.parse_args(argv)
    kw = dict(n_train=200, n_test=400) if a.quick else {}
    qk = dict(n_train=80, n_test=80, qiskit=False) if a.quick else {}
    res = {'ccqdf': {'task': ccqdf_study(**kw), 'control': ccqdf_study(control=True, **kw)},
           'qpdm': {'task': qpdm_study(**qk), 'control': qpdm_study(control=True, **qk)},
           'note': 'simulated data only'}
    if not a.quick:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'results.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


if __name__ == '__main__':
    main()
