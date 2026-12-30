"""How much classical memory does it take to imitate a quantum-like mind?

Protocol: ``paper/protocols/classical_memory.md``. Real data: Yearsley & Pothos (2016; CC0), 137 people who judged guilt 12 times and the groups with 6 and 4 judgements;
exploratory, because the data had been used before. Everything else is simulated or exact.

Stages (``--stage``; each writes its own JSON, finished stages are skipped unless ``--force``): ``fitted``, ``map``, ``real``, ``power``, ``prediction``.
Uses ``--workers`` processes.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np  # noqa: E402

from quantum_mind.data.zeno_judgements import ZENO_CITATION, load_zeno_judgements  # noqa: E402
from quantum_mind.evaluation import holm_bonferroni  # noqa: E402
from quantum_mind.families.dynamics.memory_cost import (  # noqa: E402
    ClassicalMachine,
    all_answers,
    fit_machine,
    imitation,
    zeno_instrument,
)

RESULTS = Path(__file__).parent / 'results'
OUT = RESULTS / 'classical_memory'
LENGTHS = (3, 4, 6, 12)
ANGLES, ERRORS = (0.05, 0.1, 0.2, 0.4, 0.8, 1.2), (0.01, 0.03, 0.1, 0.2, 0.3, 0.4)
SIZES = (73, 300, 1000)
SAMPLES = 200


def answers(e, J):
    """Answers of the people of experiment ``e`` who were asked ``J`` times."""
    return np.array([r['answers'] for r in load_zeno_judgements() if r['experiment'] == e and r['judgements'] == J])


def stated(e, L):
    """The stated qubit with the parameters fitted to experiment ``e``: rotation per step for ``L`` equal steps, and error."""
    p = json.loads((RESULTS / 'zeno_reanalysis' / 'likelike.json').read_text())['whole sequence']['Qubit, square-root POVM'][e - 1]['params']
    pieces = 12 // L
    return p['theta'] / 12 * float(np.exp(-p['beta'] * np.arange(pieces) ** p['order']).sum()), p['eps']


def distance(job):
    angle, eps, coherence, L, d = job
    r = imitation(zeno_instrument(angle, eps, coherence), L, states=d)
    m = r.pop('machine')
    return dict(angle=angle, eps=eps, coherence=coherence, L=L, states=d, **r, start=m.start.tolist(), T=m.T.tolist())


def fitted(pool):
    jobs = [(*stated(e, L), c, L, d) for L in LENGTHS[::-1] for d in (3, 2, 1) for e in (1, 2) for c in (1.0, 0.0) if c or d == 2]
    exp = [e for _ in LENGTHS for d in (3, 2, 1) for e in (1, 2) for c in (1.0, 0.0) if c or d == 2]
    return [dict(experiment=e, **r) for e, r in zip(exp, pool.map(distance, jobs, chunksize=1))]


def landscape(pool):
    return pool.map(distance, [(a, e, 1.0, L, 2) for L in (12, 6) for a in ANGLES for e in ERRORS], chunksize=1)


def gain(seqs, truth=None, seed=0):
    """Log-likelihoods of the nearest classical machine with two states and of the nearest qubit."""
    c = fit_machine(seqs, states=2, starts=40 if truth is None else 12, init=[] if truth is None else [truth], seed=seed)
    q = fit_machine(seqs, quantum=True, starts=8 if truth is None else 4, init=[c.machine], seed=seed)
    return c, q


def gain_of(job):
    source, null, n, L, seed = job
    make = ClassicalMachine(*source) if isinstance(source[0], list) else zeno_instrument(*source)
    c, q = gain(make.simulate(n, L, rng=seed), ClassicalMachine(*null), seed)
    return q.loglik - c.loglik


def real_fit(job):
    e, J, d = job
    s = answers(e, J)
    if d == 'qubit':
        c, f = gain(s)
        extra = dict(bit_start=c.machine.start.tolist(), bit_T=c.machine.T.tolist(), gain=f.loglik - c.loglik)
    else:
        f, extra = fit_machine(s, states=d), {}
    return dict(experiment=e, judgements=J, people=len(s), model=f.machine.name, k=f.machine.k, loglik=f.loglik, hits=f.hits, starts=f.starts, **extra)


def real(pool):
    groups = [(e, J) for J in (12, 6, 4) for e in (1, 2)]
    rows = pool.map(real_fit, [(e, J, d) for e, J in groups for d in (3, 2, 1, 'qubit')], chunksize=1)
    tests = []
    for e, J in groups:
        r = next(x for x in rows if (x['experiment'], x['judgements']) == (e, J) and 'gain' in x)
        null = (r['bit_start'], r['bit_T'])
        g = np.array(pool.map(gain_of, [(null, null, r['people'], J, 1000 * J + 10 ** 5 * e + i) for i in range(SAMPLES)], chunksize=4))
        _, c = np.unique(answers(e, J), axis=0, return_counts=True)
        tests.append(dict(experiment=e, judgements=J, people=r['people'], gain=r['gain'], null_95=float(np.quantile(g, 0.95)),
                          p=float((1 + (g >= r['gain'] - 1e-6).sum()) / (1 + len(g))), saturated=float(c @ np.log(c / c.sum())), distinct=len(c)))
    for t, p in zip(tests, holm_bonferroni([t['p'] for t in tests])['adjusted_p_values']):
        t['p_holm'] = float(p)
    return dict(fits=rows, tests=tests)


def power(pool):
    done = {s: json.loads((OUT / (s + '.json')).read_text()) for s in ('fitted', 'map', 'real')}
    out = []
    near = [r for r in done['fitted'] if r['L'] == 12 and r['states'] == 2 and r['coherence'] == 1]
    far = max((r for r in done['map'] if r['L'] == 12), key=lambda r: r['nats'])
    bit = next(r for r in done['real']['fits'] if r['experiment'] == 1 and r['judgements'] == 12 and 'gain' in r)
    b = (bit['bit_start'], bit['bit_T'])
    truths = [('fitted qubit, exp. %d' % r['experiment'], (r['angle'], r['eps']), (r['start'], r['T'])) for r in near]
    truths += [('qubit hardest to imitate', (far['angle'], far['eps']), (far['start'], far['T'])), ('two classical states (level)', b, b)]
    for name, source, null in truths:
        for n in SIZES:
            crit = np.quantile(pool.map(gain_of, [(null, null, n, 12, 7000 + i) for i in range(100)], chunksize=2), 0.95)
            g = np.array(pool.map(gain_of, [(source, null, n, 12, 9000 + i) for i in range(100)], chunksize=2))
            out.append(dict(truth=name, people=n, critical=float(crit), median_gain=float(np.median(g)), rejected=float((g > crit).mean())))
            print('  power', name, n, out[-1]['rejected'], flush=True)
    return out


def predict(e):
    train, test = answers(e, 12), answers(3 - e, 12)
    c, q = gain(train)
    models = {'classical, 1 state': fit_machine(train, states=1).machine, 'classical, 2 states': c.machine,
              'classical, 3 states': fit_machine(train, states=3, init=[]).machine, 'any qubit': q.machine}
    loss = {m: (-np.log(0.99 * f.probs(test) + 0.01 / 2 ** 12)).tolist() for m, f in models.items()}
    wrong = {m: np.mean([(f.next_yes(test[:, :t]) > 0.5) != test[:, t] for t in range(1, 12)], axis=0).tolist() for m, f in models.items()}
    wrong['repeat the last answer'] = np.mean(test[:, 1:] != test[:, :-1], axis=1).tolist()
    return loss, wrong


def sign_flip(d, n=20000, seed=0):
    d = np.asarray(d)
    s = np.random.default_rng(seed).choice([-1, 1], (n, len(d)))
    return float((1 + (np.abs(s @ d) >= abs(d.sum()) - 1e-12).sum()) / (n + 1))


def prediction(pool):
    parts = pool.map(predict, (1, 2))
    loss, wrong = ({m: sum((p[i][m] for p in parts), []) for m in parts[0][i]} for i in (0, 1))
    pairs = [('any qubit', 'classical, 2 states'), ('classical, 3 states', 'classical, 2 states'), ('any qubit', 'classical, 3 states')]
    tests = []
    for a, b in pairs:
        d = np.subtract(loss[a], loss[b])
        tests.append(dict(first=a, second=b, difference=float(d.mean()), se=float(d.std(ddof=1) / len(d) ** 0.5), p=sign_flip(d)))
    for t, p in zip(tests, holm_bonferroni([t['p'] for t in tests])['adjusted_p_values']):
        t['p_holm'] = float(p)
    return dict(people=len(loss['any qubit']), log_loss={m: float(np.mean(v)) for m, v in loss.items()},
                next_error={m: float(np.mean(v)) for m, v in wrong.items()}, tests=tests)


STAGES = {'fitted': fitted, 'map': landscape, 'real': real, 'power': power, 'prediction': prediction}


def report():
    R = {s: json.loads((OUT / (s + '.json')).read_text()) for s in STAGES if (OUT / (s + '.json')).exists()}
    L = ['# How much classical memory does it take to imitate a quantum-like mind?', '',
         'Produced by `python benchmarks/classical_memory_benchmark.py`; protocol in `paper/protocols/classical_memory.md`. Real data: %s. Results on real data are exploratory.' % ZENO_CITATION, '']

    def table(head, rows):
        L.extend(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows] + [''])

    def people(x):
        return 'cannot be told apart' if not np.isfinite(x) else '{:,}'.format(int(np.ceil(x)))
    if 'fitted' in R:
        L.extend(['## The qubit fitted to people, against the nearest classical machine (exact calculation, simulated people)', '',
                  'Equal evidence per step. Full collapse is the control: two classical states must imitate it. *Found by*: starts that reached the best machine; distances are upper bounds.', ''])
        table(['exp.', 'judgement', 'questions', 'classical states', 'nats per person', 'total variation', 'people for 90%', 'found by'],
              [[r['experiment'], 'stated qubit' if r['coherence'] else 'full collapse (control)', r['L'], r['states'], '%.2g' % r['nats'], '%.2g' % r['tv'], people(r['people']), r['hits']]
               for r in R['fitted']])
    if 'map' in R:
        for n in (6, 12):
            L.extend(['## Any qubit of this kind against two classical states, %d questions (exact calculation)' % n, '', 'People needed for 90%. Columns: error of a judgement.', ''])
            cell = {(r['angle'], r['eps']): r for r in R['map'] if r['L'] == n}
            table(['rotation per step'] + ['%g' % e for e in ERRORS], [['%g' % a] + [people(cell[a, e]['people']) for e in ERRORS] for a in ANGLES])
    if 'real' in R:
        L.extend(['## Real people: the best machine of each class', ''])
        table(['judgements', 'exp.', 'people', 'model', 'parameters', 'log-lik', 'AIC', 'found by'],
              [[r['judgements'], r['experiment'], r['people'], r['model'], r['k'], '%.2f' % r['loglik'], '%.1f' % (2 * r['k'] - 2 * r['loglik']), '%d of %d' % (r['hits'], r['starts'])] for r in R['real']['fits']])
        L.extend(['Do two classical states suffice? Gain in log-likelihood of any qubit over any classical machine with two states; parametric bootstrap, %d samples.' % SAMPLES, ''])
        table(['judgements', 'exp.', 'people', 'gain', '95% point if two states are true', 'p', 'Holm p', 'log-lik, observed frequencies', 'different sequences'],
              [[t['judgements'], t['experiment'], t['people'], '%.2f' % t['gain'], '%.2f' % t['null_95'], '%.3f' % t['p'], '%.3f' % t['p_holm'], '%.2f' % t['saturated'], t['distinct']] for t in R['real']['tests']])
    if 'power' in R:
        L.extend(['## Could the test have noticed? (simulated, 12 judgements)', '', 'Share of 100 simulated studies that reject two classical states at 5%. The last truth is the control.', ''])
        table(['people are', 'people in the study', 'rejected'], [[r['truth'], r['people'], '%.0f%%' % (100 * r['rejected'])] for r in R['power']])
    if 'prediction' in R:
        P = R['prediction']
        L.extend(['## Predicting people in the other experiment (real, %d people, 12 judgements)' % P['people'], ''])
        table(['model', 'log loss per person', 'next answer wrong'], [[m, '%.3f' % P['log_loss'][m] if m in P['log_loss'] else '-', '%.4f' % v] for m, v in P['next_error'].items()])
        table(['comparison', 'difference (SE)', 'p', 'Holm p'], [['%s - %s' % (t['first'], t['second']), '%+.3f (%.3f)' % (t['difference'], t['se']), '%.4f' % t['p'], '%.4f' % t['p_holm']] for t in P['tests']])
    (OUT / 'results.md').write_text('\n'.join(L).rstrip() + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--stage', choices=list(STAGES) + ['all', 'report'], default='all')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        for s in STAGES if args.stage == 'all' else [args.stage] if args.stage != 'report' else []:
            if (OUT / (s + '.json')).exists() and not args.force:
                continue
            t0 = time.time()
            res = STAGES[s](pool)
            (OUT / (s + '.json')).write_text(json.dumps(res, default=float, indent=1))
            print('%s: %.0f s' % (s, time.time() - t0), flush=True)
    report()
