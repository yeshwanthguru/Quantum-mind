"""QUBO scaling study beyond enumeration: robot problems from 12 to 160 variables (simulated instances).

Problems (random instances, simulated): multi-robot allocation with load balancing (robots x tasks), slot scheduling of robots
that share a workspace (random conflict graphs, 4 slots), and grasp selection (choose k of n candidates). Solvers: greedy descent,
simulated annealing, tabu search, parallel tempering, random sampling, and QAOA (Qiskit, exact statevector simulation, only up to
12 variables, depth 2). Above 20 variables there is no exact optimum; the reference is the best feasible objective found by any
solver on that instance (best known), so gaps are upper bounds on the true gap.

Reported in robot terms: share of instances where the answer is a valid plan (feasible), extra cost over the best known plan
(allocation: total cost incl. balance term; scheduling: conflicting pairs moving together; grasps: quality lost), and runtime.
Paired sign-flip test on per-instance gaps of tabu search against parallel tempering, Holm-corrected across problem sizes.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from quantum_mind.computing import (greedy_descent, grasp_selection, multi_robot_allocation, parallel_tempering, qaoa,
                                    random_sampling, simulated_annealing, slot_scheduling, tabu_search)
from quantum_mind.evaluation import holm_bonferroni

OUT = Path(__file__).parent / 'results' / 'qubo_scaling'


def instance(kind, size, rng):
    if kind == 'allocation':
        nr, nt = size
        return multi_robot_allocation(rng.uniform(1, 10, (nr, nt)), balance=1.0)
    if kind == 'scheduling':
        n = size
        G = (rng.random((n, n)) < 3.0 / n).astype(float)        # sparse conflict graph, mean degree about 3
        G = np.triu(G, 1)
        return slot_scheduling(G + G.T, 4)
    n = size
    q = rng.uniform(0, 1, n)
    c = rng.uniform(0, 1, (n, n)) * (rng.random((n, n)) < 0.2)
    c = np.triu(c, 1)
    return grasp_selection(q, c + c.T, max(2, n // 4))


SIZES = {'allocation': [(3, 4), (4, 10), (6, 15), (8, 20)],
         'scheduling': [3, 10, 25, 40],
         'grasps': [12, 40, 100, 160]}


def solvers(n, quick):
    s = {'greedy descent': lambda q: greedy_descent(q, restarts=20 if quick else 100),
         'simulated annealing': lambda q: simulated_annealing(q, sweeps=200 if quick else 1000, restarts=3 if quick else 10),
         'tabu search': lambda q: tabu_search(q, restarts=2 if quick else 5),
         'parallel tempering': lambda q: parallel_tempering(q, sweeps=150 if quick else 600),
         'random sampling': lambda q: random_sampling(q, shots=1000)}
    if n <= 12:
        s['QAOA (depth 2)'] = lambda q: qaoa(q, depth=2, restarts=1 if quick else 2, maxiter=60 if quick else 150)
    return s


def sign_flip_p(diff, n_perm=4000, seed=0):
    diff = np.asarray(diff, float)
    if not np.any(diff):
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    return float((np.sum(np.abs((signs * diff).mean(axis=1)) >= abs(diff.mean()) - 1e-15) + 1) / (n_perm + 1))


def run(quick=False):
    n_inst = 3 if quick else 10
    out = {}
    for kind, sizes in SIZES.items():
        for size in (sizes[:2] if quick else sizes):
            rows, n = {}, None
            for k in range(n_inst):
                p = instance(kind, size, np.random.default_rng(1000 * k + 7))
                n = p.n_variables
                res = {}
                for name, f in solvers(n, quick).items():
                    t0 = time.time()
                    try:
                        r = f(p.qubo)
                    except ImportError:
                        continue
                    res[name] = (bool(p.feasible(r.x)), float(p.objective(r.x)), time.time() - t0)
                if n <= 20:
                    best = p.optimum()[1]
                else:
                    best = min(v for ok, v, _ in res.values() if ok)
                for name, (ok, v, dt) in res.items():
                    d = rows.setdefault(name, dict(feasible=[], gap=[], seconds=[]))
                    d['feasible'].append(ok)
                    d['gap'].append(v - best if ok else np.nan)
                    d['seconds'].append(dt)
            key = '%s %s' % (kind, 'x'.join(map(str, size)) if isinstance(size, tuple) else size)
            out[key] = {'variables': n, 'instances': n_inst, 'exact_reference': n <= 20, 'solvers': {
                name: {'feasible': float(np.mean(d['feasible'])),
                       'mean_gap_feasible': float(np.nanmean(d['gap'])) if np.any(np.isfinite(d['gap'])) else None,
                       'optimal_or_best_known': float(np.mean([g is not None and np.isfinite(g) and g < 1e-9 for g in d['gap']])),
                       'seconds': float(np.mean(d['seconds'])), 'gaps': [None if not np.isfinite(g) else float(g) for g in d['gap']]}
                for name, d in rows.items()}}
            print(key, n, {k: (round(v['feasible'], 2), v['mean_gap_feasible'] and round(v['mean_gap_feasible'], 3),
                               round(v['seconds'], 2)) for k, v in out[key]['solvers'].items()}, flush=True)
    keys, pv = [], []
    for key, r in out.items():
        a, b = r['solvers']['tabu search']['gaps'], r['solvers']['parallel tempering']['gaps']
        diff = [x - y for x, y in zip(a, b) if x is not None and y is not None]
        if diff:
            keys.append(key)
            pv.append(sign_flip_p(diff))
    for key, p, adj in zip(keys, pv, holm_bonferroni(pv)['adjusted_p_values'] if pv else []):
        out[key]['tabu_vs_pt'] = {'p': p, 'holm_p': float(adj)}
    return out


def to_markdown(out):
    L = ['# QUBO scaling beyond enumeration (simulated instances)', '',
         'Produced by `python benchmarks/qubo_scaling_benchmark.py`. Random robot-problem instances (simulated). Feasible = share of '
         'instances where the answer is a valid plan; gap = mean extra objective over the exact optimum (up to 20 variables) or the '
         'best plan any solver found (above 20 variables, so an upper bound on the true gap), over feasible answers only. '
         'QAOA is simulated exactly and only run up to 12 variables.', '']
    for key, r in out.items():
        L += ['## %s (%d variables, %s)' % (key, r['variables'], 'exact optimum' if r['exact_reference'] else 'best known'), '',
              '| Solver | Feasible | Mean gap | At optimum / best known | Seconds |', '|---|---|---|---|---|']
        for name, v in r['solvers'].items():
            g = '–' if v['mean_gap_feasible'] is None else '%.3f' % v['mean_gap_feasible']
            L.append('| %s | %.2f | %s | %.2f | %.2f |' % (name, v['feasible'], g, v['optimal_or_best_known'], v['seconds']))
        if 'tabu_vs_pt' in r:
            L.append('')
            L.append('Tabu search vs parallel tempering, paired sign-flip test on gaps: p = %.4f (Holm %.4f).'
                     % (r['tabu_vs_pt']['p'], r['tabu_vs_pt']['holm_p']))
        L.append('')
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args(argv)
    out = run(a.quick)
    if not a.quick:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'results.json').write_text(json.dumps(out, indent=1))
        (OUT / 'README.md').write_text(to_markdown(out))
    return out


if __name__ == '__main__':
    main()
