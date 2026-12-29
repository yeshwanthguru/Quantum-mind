"""QAOA on robot problems at an equal budget, and what common evaluation choices do to the verdict. A simulation study.

Protocol: paper/protocols/qaoa_evaluation_choices_protocol.md (written before the first run; deviations are listed there).
Four robot problems (allocation, grasp selection, slot scheduling, sensor scheduling), QAOA with a penalty and with a
constraint-preserving mixer, tuned classical solvers, random sampling, an ablation and two controls. Every solver has the same number
of evaluated candidates, training shots included. Everything is simulated and small enough to enumerate, so nothing here says anything about
asymptotic behaviour or about hardware run time.

Usage: python benchmarks/qaoa_evaluation_choices_benchmark.py [--quick] [--retune] [--out DIR]

Tuned parameters are read from benchmarks/configs/qaoa_evaluation_choices_tuned.json; --retune recomputes them (about 15 minutes).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from quantum_mind.computing import simulated_annealing
from quantum_mind.computing import fair_benchmark as fb
from quantum_mind.evaluation import holm_bonferroni, paired_bootstrap_difference, paired_permutation_test
from quantum_mind.problems import Qubo

HERE = Path(__file__).parent
CONFIG = HERE / 'configs' / 'qaoa_evaluation_choices_tuned.json'
BUDGET = 256
MORE = 1000                                # tuning trials of the effort check (deviation D5)
TIGHT = 32                                  # secondary budget, for which every solver is tuned again (deviation D1)
SWEEP = (16, 64, 256, 1024, 4096)
METRES_BUDGETS = [16, 64, 256]
GAMMA_XY = 8                                # upper end of the cost angle searched for QAOA-XY (deviation D3)
PRIMARY = {'allocation': (3, 6), 'grasps': (16, 4), 'slots': (6, 3), 'sensor': (16, 4)}
SCALING = {'allocation': [(3, t) for t in range(3, 11)], 'grasps': [(8, 2), (12, 3), (16, 4), (20, 5)],
           'slots': [(r, 3) for r in range(3, 11)], 'sensor': [(8, 2), (12, 3), (16, 4), (20, 5)]}
UNITS = {'allocation': 'cost units', 'grasps': 'quality units', 'slots': 'extra conflicts', 'sensor': 'scaled variance'}


# ---- tuning -----------------------------------------------------------------------------------------------------------------------

def angles(inst, mixer, theta, depth):
    unit = 2.0 / fb.mixer_gap(inst, mixer)
    return theta[:depth], np.asarray(theta[depth:2 * depth]) * unit


def sa_args(theta):
    t0 = 10 ** theta[0]
    return dict(t0=t0, t1=t0 * 10 ** theta[1], length=int(round(2 ** theta[2])))


def tuned_solver(kind, insts, trials, depth=2, multiplier=None, budget=BUDGET):
    """Tune one solver on ``insts``: the same search routine, number of trials and criterion for all of them."""
    def criterion(pairs):
        s, l = np.array(pairs).T
        return s.mean() - l.mean()

    def runs(losses):
        return (losses == 0).mean(), losses.mean()
    sa_low, sa_high = [-2, -3, 3], [1, 0, 8]
    if kind == 'xy':
        def score(th): return criterion([fb.best_of(fb.qaoa_xy_probabilities(i, *angles(i, 'xy', th, depth)), i, budget) for i in insts])
        low, high = [0] * depth + [-np.pi / 2] * depth, [GAMMA_XY] * depth + [np.pi / 2] * depth
    elif kind == 'x':
        def score(th):
            m = multiplier or 2 ** th[-1]
            return criterion([fb.best_of(fb.qaoa_x_probabilities(i, *angles(i, 'x', th, depth), m, dtype=np.complex64), i, budget)
                              for i in insts])
        low, high = [0] * depth + [-np.pi / 2] * depth + [-6], [4] * depth + [np.pi / 2] * depth + [0]
    elif kind == 'sa_moves':
        def score(th): return criterion([runs(fb.annealing_moves(i, budget, **sa_args(th), runs=64, seed=1)) for i in insts])
        low, high = sa_low, sa_high
    elif kind == 'sa_flip':
        def score(th):
            m = multiplier or 2 ** th[-1]
            return criterion([runs(fb.annealing_flip(i, budget, **sa_args(th), multiplier=m, runs=64, seed=1)) for i in insts])
        low, high = sa_low + [-6], sa_high + [0]
    else:
        price = 1 if kind == 'greedy_plan' else None

        def score(th): return criterion([runs(fb.randomised_greedy(i, budget, 10 ** th[0], runs=64, seed=1, price=price)) for i in insts])
        low, high = [-3], [0.5]
    theta, value = fb.tune(score, low, high, trials=trials, explore=max(1, int(0.3 * trials)))
    return dict(theta=[float(t) for t in theta], value=value)


def load_or_tune(retune, n_tune=8):
    """Tuned parameters of every solver, checkpointed after each one."""
    done = {} if retune == 'restart' or not CONFIG.exists() else json.loads(CONFIG.read_text())
    jobs = []
    for fam in PRIMARY:
        s = PRIMARY[fam]
        jobs += [(fam, s, k, 2, None) for k in ('xy', 'sa_moves', 'sa_flip', 'greedy', 'greedy_plan', 'x')]
        jobs += [(fam, s, k, 2, None, TIGHT) for k in ('xy', 'sa_moves', 'sa_flip', 'greedy', 'greedy_plan', 'x')]
        jobs += [(fam, s, 'xy', 1, None), (fam, s, 'xy', 3, None), (fam, s, 'x', 1, None), (fam, s, 'x', 3, None)]
        jobs += [(fam, s, 'sa_flip', 2, 1.0), (fam, s, 'x', 2, 1.0)]
        jobs += [(fam, s, k, 2, None, BUDGET, MORE) for k in ('xy', 'sa_moves', 'sa_flip', 'x')]
        for s in SCALING[fam]:
            jobs += [(fam, s, 'xy', 2, None), (fam, s, 'sa_moves', 2, None)]
            if n_qubits(fam, s) <= 18:
                jobs.append((fam, s, 'x', 2, None))
    for fam, s, kind, depth, mult, *rest in jobs:
        budget, trials = rest + [BUDGET, 200][len(rest):]
        key = tuned_key(fam, s, kind, depth, mult, budget, trials)
        if key in done:
            continue
        if not retune:
            raise SystemExit('missing tuned parameters for %s: run with --retune' % key)
        t0 = time.time()
        insts = [fb.make_instance(fam, s, i) for i in range(n_tune)]
        done[key] = tuned_solver(kind, insts, trials, depth, mult, budget)
        CONFIG.write_text(json.dumps(done, indent=1))
        print('%-45s %.4f  (%.0f s)' % (key, done[key]['value'], time.time() - t0), flush=True)
    return done


def n_qubits(fam, s):
    return s[0] * s[1] if fam in ('allocation', 'slots') else s[0]


def tuned_key(fam, s, kind, depth=2, mult=None, budget=BUDGET, trials=200):
    return '%s %dx%d %s%s%s%s%s' % (fam, *s, kind, ' p%d' % depth if kind in ('x', 'xy') else '', ' default penalty' if mult else '',
                                  '' if budget == BUDGET else ' B%d' % budget, '' if trials == 200 else ' %d trials' % trials)


# ---- statistics -------------------------------------------------------------------------------------------------------------------

def paired(effect, span=2.0, seed=0):
    """Mean of per-instance effects in [-span, span] with a bootstrap interval and a sign-flip p-value (library routines)."""
    e = np.asarray(effect, float)
    zeros, half = np.zeros(len(e)), np.full(len(e), 0.5)
    def metric(y, p): return float(np.mean(p))
    a = np.clip((e / span + 1) / 2, 0, 1)
    b = paired_bootstrap_difference(zeros, a, half, metric, rng=seed)
    t = paired_permutation_test(zeros, a, half, metric, rng=seed)
    return dict(effect=float(e.mean()), low=2 * span * b['ci_low'], high=2 * span * b['ci_high'], p=t['p_value'], n=len(e))


def unpaired(a, b, seed=0, n=5000):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    boot = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(2000)]
    both, d = np.concatenate([a, b]), a.mean() - b.mean()
    hits = 0
    for _ in range(n):
        q = rng.permutation(both)
        hits += abs(q[:len(a)].mean() - q[len(a):].mean()) >= abs(d) - 1e-12
    return dict(effect=float(d), low=float(np.quantile(boot, .025)), high=float(np.quantile(boot, .975)), p=(1 + hits) / (n + 1),
                n=[len(a), len(b)])


def add_holm(rows):
    adj = holm_bonferroni([r['p'] for r in rows])['adjusted_p_values']
    for r, p in zip(rows, adj):
        r['p_holm'] = p


# ---- the study --------------------------------------------------------------------------------------------------------------------

def relabelled(inst, rng):
    """The same costs with the blocks and options (or the items) renamed at random: position no longer carries information."""
    if inst.blocks is None:
        new = rng.permutation(inst.n)
    else:
        m, d = inst.blocks.shape
        new = np.empty(inst.n, int)
        new[inst.blocks] = inst.blocks[rng.permutation(m)][:, rng.permutation(d)]
    linear, pair = inst.linear[new], inst.pair[np.ix_(new, new)]
    x = (inst.codes[:, None] >> np.arange(inst.n)) & 1
    return replace(inst, cost=x @ linear + 0.5 * ((x @ pair) * x).sum(1), linear=linear, pair=pair, _cache={})


def library_annealing(inst, runs):
    q = Qubo(np.diag(inst.linear) + np.triu(inst.pair, 1) + inst.default_penalty * inst.penalty_q,
             inst.default_penalty * inst.penalty_offset)
    codes = [int((simulated_annealing(q, sweeps=BUDGET // inst.n, restarts=1, seed=s).x << np.arange(inst.n)).sum()) for s in range(runs)]
    return inst.loss_table()[codes]


def study_family(fam, tuned, n_inst, runs, x_runs):
    """All solvers on the primary-size instances: per-instance success and loss for every budget."""
    shape = PRIMARY[fam]
    insts = [fb.make_instance(fam, shape, 1000 + i) for i in range(n_inst)]
    def par(kind, *a, **k): return tuned[tuned_key(fam, shape, kind, *a, **k)]['theta']
    out = {}                                                           # (solver, budget) -> [(success, loss) per instance]
    single = {}                                                        # sampler -> [(feasible fraction, p_opt, single-shot loss)]
    extra = {k: [] for k in ('feasible_only', 'feasible_only_32', 'loss_32', 'ratio_library', 'ratio_uniform', 'readout', 'free', 'train_p',
                             'nodes', 'noise', 'gates', 'greedy_cost', 'uniform_loss_1')}

    def add(name, budget, value):
        out.setdefault((name, budget), []).append([float(value[0]), float(value[1])])

    def add_runs(name, budget, losses):
        add(name, budget, ((losses == 0).mean(), losses.mean()))
    rng, rng_labels = np.random.default_rng(77), np.random.default_rng(78)
    for i, inst in enumerate(insts):
        other = insts[(i + 1) % n_inst]
        mult = 2 ** par('x')[-1]
        samplers = {'random bits': inst.uniform_bits(), 'random feasible': inst.uniform_feasible()}
        for d in (1, 2, 3):
            samplers['QAOA-XY fixed p=%d' % d] = fb.qaoa_xy_probabilities(inst, *angles(inst, 'xy', par('xy', d), d))
            samplers['QAOA-X fixed p=%d' % d] = fb.qaoa_x_probabilities(inst, *angles(inst, 'x', par('x', d), d), 2 ** par('x', d)[-1])
        samplers['QAOA-X fixed p=2, library penalty'] = fb.qaoa_x_probabilities(inst, *angles(inst, 'x', par('x', 2, 1.0), 2), 1.0)
        samplers['control A: phases of another instance'] = fb.qaoa_xy_probabilities(
            inst, *angles(inst, 'xy', par('xy'), 2), phase_from=other)
        samplers['control A2: another instance, labels shuffled'] = fb.qaoa_xy_probabilities(
            inst, *angles(inst, 'xy', par('xy'), 2), phase_from=relabelled(other, rng_labels))
        tm = par('x', trials=MORE)
        samplers['QAOA-X fixed p=2, 1000 tuning trials'] = fb.qaoa_x_probabilities(inst, *angles(inst, 'x', tm, 2), 2 ** tm[-1])
        samplers['QAOA-XY fixed p=2, 1000 tuning trials'] = fb.qaoa_xy_probabilities(inst, *angles(inst, 'xy', par('xy', trials=MORE), 2))
        for name, p in samplers.items():
            single.setdefault(name, []).append([p.sum(), p[inst.optimal].sum(), fb.best_of(p, inst, 1)[1]])
            for B in SWEEP:
                add(name, B, fb.best_of(p, inst, B))
        draws, random_p = [], []
        for _ in range(20):
            th = np.concatenate([rng.uniform(0, GAMMA_XY, 2), rng.uniform(-np.pi / 2, np.pi / 2, 2)])
            p = fb.qaoa_xy_probabilities(inst, *angles(inst, 'xy', th, 2))
            random_p.append(p)
            draws.append([fb.best_of(p, inst, B) for B in SWEEP])
        for B, v in zip(SWEEP, np.mean(draws, 0)):
            add('ablation: QAOA-XY random angles', B, v)
        for B in SWEEP:
            add_runs('SA-moves tuned', B, fb.annealing_moves(inst, B, **sa_args(par('sa_moves')), runs=runs, seed=i))
            sf, sd = par('sa_flip'), par('sa_flip', 2, 1.0)
            add_runs('SA-flip tuned', B, fb.annealing_flip(inst, B, **sa_args(sf), multiplier=2 ** sf[-1], runs=runs, seed=i))
            add_runs('SA-flip tuned, library penalty', B, fb.annealing_flip(inst, B, **sa_args(sd), runs=runs, seed=i))
            sm = par('sa_flip', trials=MORE)
            add_runs('SA-moves tuned, 1000 tuning trials', B,
                     fb.annealing_moves(inst, B, **sa_args(par('sa_moves', trials=MORE)), runs=runs, seed=i))
            add_runs('SA-flip tuned, 1000 tuning trials', B,
                     fb.annealing_flip(inst, B, **sa_args(sm), multiplier=2 ** sm[-1], runs=runs, seed=i))
            add_runs('flip descent, restarts', B, fb.descent_flip(inst, B, runs=runs, seed=i))
            add_runs('randomised greedy tuned', B, fb.randomised_greedy(inst, B, 10 ** par('greedy')[0], runs=runs, seed=i))
            add_runs('randomised greedy tuned, a plan priced as a shot', B,
                     fb.randomised_greedy(inst, B, 10 ** par('greedy_plan')[0], runs=runs, seed=i, price=1))
            if B >= 64:
                r = [fb.trained_qaoa(inst, 'xy', B, seed=s) for s in range(10)]
                add('QAOA-XY trained p=2', B, (np.mean([x['success'] for x in r]), np.mean([x['loss'] for x in r])))
                if B == BUDGET:
                    extra['readout'].append(np.mean([x['success_readout'] for x in r]))
                    extra['train_p'].append(np.mean([x['p_opt'] for x in r]))
        # the tight budget: the same solvers, tuned again for it
        for name, B, v in (('random bits', TIGHT, samplers['random bits']), ('random feasible', TIGHT, samplers['random feasible'])):
            add(name, B, fb.best_of(v, inst, B))
        t32 = par('x', budget=TIGHT)
        add('QAOA-X fixed p=2', TIGHT, fb.best_of(fb.qaoa_x_probabilities(inst, *angles(inst, 'x', t32, 2), 2 ** t32[-1]), inst, TIGHT))
        p = fb.qaoa_xy_probabilities(inst, *angles(inst, 'xy', par('xy', budget=TIGHT), 2))
        add('QAOA-XY fixed p=2', TIGHT, fb.best_of(p, inst, TIGHT))
        add('ablation: QAOA-XY random angles', TIGHT, np.mean([fb.best_of(p, inst, TIGHT) for p in random_p], 0))
        r = [fb.trained_qaoa(inst, 'xy', TIGHT, seed=s) for s in range(10)]
        add('QAOA-XY trained p=2', TIGHT, (np.mean([x['success'] for x in r]), np.mean([x['loss'] for x in r])))
        sf = par('sa_flip', budget=TIGHT)
        add_runs('SA-moves tuned', TIGHT, fb.annealing_moves(inst, TIGHT, **sa_args(par('sa_moves', budget=TIGHT)), runs=runs, seed=i))
        add_runs('SA-flip tuned', TIGHT, fb.annealing_flip(inst, TIGHT, **sa_args(sf), multiplier=2 ** sf[-1], runs=runs, seed=i))
        add_runs('flip descent, restarts', TIGHT, fb.descent_flip(inst, TIGHT, runs=runs, seed=i))
        t32 = 10 ** par('greedy_plan', budget=TIGHT)[0]
        add_runs('randomised greedy tuned, a plan priced as a shot', TIGHT,
                 fb.randomised_greedy(inst, TIGHT, t32, runs=runs, seed=i, price=1))
        g, price = fb.constructive_greedy(inst)
        if price <= TIGHT:
            add('constructive greedy (one plan)', TIGHT, (g == 0, g))
        if TIGHT >= price:
            t32 = 10 ** par('greedy', budget=TIGHT)[0]
            add_runs('randomised greedy tuned', TIGHT, fb.randomised_greedy(inst, TIGHT, t32, runs=runs, seed=i))
        r = [fb.trained_qaoa(inst, 'x', BUDGET, multiplier=mult, seed=s) for s in range(x_runs)]
        add('QAOA-X trained p=2', BUDGET, (np.mean([x['success'] for x in r]), np.mean([x['loss'] for x in r])))
        extra['free'].append(np.mean([fb.trained_qaoa(inst, 'xy', BUDGET, seed=s, free=True)['success'] for s in range(10)]))
        add_runs('SA library default', BUDGET, library_annealing(inst, 10))
        g, price = fb.constructive_greedy(inst)
        add('constructive greedy (one plan)', BUDGET, (g == 0, g))
        extra['greedy_cost'].append(price)
        extra['nodes'].append(fb.branch_and_bound(inst)[1])
        # numbers for the evaluation choices
        p2 = samplers['QAOA-X fixed p=2']
        extra['feasible_only'].append(fb.best_of(p2, inst, BUDGET, feasible_only=True)[1])
        extra['feasible_only_32'].append(fb.best_of(p2, inst, 32, feasible_only=True)[1])
        extra['loss_32'].append(fb.best_of(p2, inst, 32)[1])
        full = fb.qaoa_x_probabilities(inst, *angles(inst, 'x', par('x'), 2), mult, full=True)
        e = inst.cost_table() + mult * inst.default_penalty * inst.violation_table()
        extra['ratio_library'].append((e.max() - full @ e) / (e.max() - e.min()))
        extra['ratio_uniform'].append((e.max() - e.mean()) / (e.max() - e.min()))
        extra['uniform_loss_1'].append(fb.best_of(inst.uniform_bits(), inst, 1)[1])
        # noise
        gates = [fb.two_qubit_gates(inst, 'x', 2, mult), fb.two_qubit_gates(inst, 'xy', 2)]
        extra['gates'].append(gates)
        xy_full = fb.embed(inst, samplers['QAOA-XY fixed p=2'])
        extra['noise'].append([[fb.best_of(fb.depolarise(inst, p, G, err, 0.01), inst, BUDGET)[0] for p, G in zip((full, xy_full), gates)]
                               for err in (0.0, 0.001, 0.005, 0.01)])
    data = {k: np.array(v) for k, v in out.items()}
    return insts, data, {k: np.array(v) for k, v in single.items()}, {k: np.array(v) for k, v in extra.items()}


def scaling_family(fam, tuned, n_inst):
    rows = []
    for shape in SCALING[fam]:
        n = n_qubits(fam, shape)
        th = tuned[tuned_key(fam, shape, 'xy')]['theta']
        sa = sa_args(tuned[tuned_key(fam, shape, 'sa_moves')]['theta'])
        rec = dict(family=fam, shape=shape, qubits=n, instances=[])
        for i in range(n_inst):
            inst = fb.make_instance(fam, shape, 2000 + i)
            pf = inst.uniform_feasible()
            pq = fb.qaoa_xy_probabilities(inst, *angles(inst, 'xy', th, 2))
            s = (fb.annealing_moves(inst, BUDGET, **sa, runs=400, seed=i) == 0).mean()
            r = dict(plans=inst.size, random_feasible=pf[inst.optimal].sum(), random_bits=inst.optimal.sum() / 2.0 ** n,
                     xy=pq[inst.optimal].sum(), sa_success=s, xy_success=fb.best_of(pq, inst, BUDGET)[0],
                     random_success=fb.best_of(pf, inst, BUDGET)[0], nodes=fb.branch_and_bound(inst)[1],
                     greedy=fb.constructive_greedy(inst)[0] == 0)
            if n <= 18:
                tx = tuned[tuned_key(fam, shape, 'x')]['theta']
                r['x'] = fb.qaoa_x_probabilities(inst, *angles(inst, 'x', tx, 2), 2 ** tx[-1])[inst.optimal].sum()
            rec['instances'].append({k: float(v) for k, v in r.items()})
        rows.append(rec)
        print('scaling', fam, shape, flush=True)
    return rows


def control_b(tuned, n_inst):
    """Separable allocation (no balance term): one greedy pass of n evaluations is exact."""
    th = tuned[tuned_key('allocation', PRIMARY['allocation'], 'xy')]['theta']
    sa = sa_args(tuned[tuned_key('allocation', PRIMARY['allocation'], 'sa_moves')]['theta'])
    rows = []
    for i in range(n_inst):
        inst = fb.make_instance('allocation', PRIMARY['allocation'], 1000 + i, balance=0.0)
        p = fb.qaoa_xy_probabilities(inst, *angles(inst, 'xy', th, 2))
        rows.append([fb.constructive_greedy(inst)[0] == 0] + [f for B in (inst.n, BUDGET) for f in (
            fb.best_of(p, inst, B)[0], fb.best_of(inst.uniform_feasible(), inst, B)[0],
            (fb.annealing_moves(inst, B, **sa, seed=i) == 0).mean())])
    return np.array(rows, float).mean(0).tolist()


def sensor_metres(insts, tuned, budgets, n_inst):
    """Weighted RMS position standard deviation (m) of the schedule each solver returns, under the exact Kalman model."""
    par = tuned[tuned_key('sensor', PRIMARY['sensor'], 'xy')]['theta']
    sa = sa_args(tuned[tuned_key('sensor', PRIMARY['sensor'], 'sa_moves')]['theta'])
    rows = []
    for i, inst in enumerate(insts[:n_inst]):
        m = inst.extra
        true = np.array([m.objective([int(m.feasible[v]) for v in range(inst.n) if c >> v & 1]) for c in inst.codes])
        order = np.argsort(inst.loss, kind='stable')
        def returned(p, B, true=true, order=order):
            q = np.clip(1 - np.concatenate([[0], np.cumsum(p[order])]), 0, 1) ** B
            return float((q[:-1] - q[1:]) @ true[order])
        ranks = inst.loss[order]
        row = [true.min(), true[order[0]], m.uniform().objective]
        for B in budgets:
            losses = fb.annealing_moves(inst, B, **sa, seed=i)
            row += [returned(inst.uniform_feasible(), B), returned(fb.qaoa_xy_probabilities(inst, *angles(inst, 'xy', par, 2)), B),
                    float(true[order[np.searchsorted(ranks, losses)]].mean())]
        rows.append(row)
    return np.array(rows)


def primary_tests(fam, data, budget=BUDGET):
    def s(name): return data[(name, budget)][:, 0]
    def loss(name): return data[(name, budget)][:, 1]
    pairs = [('QAOA-X fixed p=2', 'random bits'), ('QAOA-XY fixed p=2', 'random feasible'), ('QAOA-XY trained p=2', 'random feasible'),
             ('QAOA-X fixed p=2', 'SA-flip tuned'), ('QAOA-XY fixed p=2', 'SA-moves tuned'),
             ('QAOA-XY fixed p=2', 'ablation: QAOA-XY random angles')]
    rows = [dict(family=fam, a=a, b=b, **paired(s(a) - s(b))) for a, b in pairs]
    for r, (a, b) in zip(rows, pairs):
        r['loss_difference'] = paired(loss(a) - loss(b))
    return rows


def choice_effects(fam, data, single, extra, scaling):
    def s(name, B=BUDGET): return data[(name, B)][:, 0]
    x, xy, train = 'QAOA-X fixed p=2', 'QAOA-XY fixed p=2', 'QAOA-XY trained p=2'
    small = [r['xy_success'] for r in scaling[0]['instances']]
    t = s(train)
    greedy32 = s('randomised greedy tuned', TIGHT) if ('randomised greedy tuned', TIGHT) in data else np.zeros(len(t))
    rows = {'C1a no sampling null (QAOA-X)': paired(s('random bits')),
            'C1b no sampling null (QAOA-XY)': paired(s('random feasible')),
            'C2 training cost ignored': paired(extra['free'] - t),
            'C3a weak annealing (flips)': paired(s('SA-flip tuned') - s('SA library default')),
            'C3b weak annealing (moves)': paired(s('SA-moves tuned') - s('SA library default')),
            'C4 one library penalty for all': paired((s('QAOA-X fixed p=2, library penalty') - s('SA-flip tuned, library penalty'))
                                                     - (s(x) - s('SA-flip tuned'))),
            'C5 feasible-only loss': paired(data[(x, BUDGET)][:, 1] - extra['feasible_only']),
            'C6 uniform bits as null for QAOA-XY': paired(s('random feasible') - s('random bits')),
            'C7 approximation ratio on penalised range': paired(extra['ratio_library'] - (1 - single[x][:, 2])),
            'C8 smallest instead of primary size': unpaired(small, s(xy)),
            'C9 final read-out only': paired(extra['readout'] - t),
            'C10 best of 10 repeats': paired(1 - (1 - t) ** 10 - t),
            'C11 circuit preparation not priced (B = %d)' % TIGHT:
                paired(s('randomised greedy tuned, a plan priced as a shot', TIGHT) - greedy32)}
    return [dict(family=fam, choice=k, **v) for k, v in rows.items()]


def timings(insts):
    """Median milliseconds per decision on this machine (Python/NumPy, one thread)."""
    def ms(f):
        t = []
        for i in insts[:10]:
            t0 = time.perf_counter(); f(i); t.append(1000 * (time.perf_counter() - t0))
        return float(np.median(t))
    return dict(greedy=ms(fb.constructive_greedy), branch_and_bound=ms(fb.branch_and_bound),
                enumeration=ms(lambda i: fb.make_instance(i.family, i.shape, 5)) if insts[0].family != 'sensor' else None,
                annealing=ms(lambda i: fb.annealing_moves(i, BUDGET, 0.3, 0.03, 64, runs=1)))


def slope(rows, key, seed=0):
    """Growth of log2(samples to 99 %) per qubit over the simulated sizes, with an instance bootstrap (descriptive only)."""
    rng = np.random.default_rng(seed)
    sel = [r for r in rows if key in r['instances'][0]]
    if len(sel) < 3:
        return None
    n = np.array([r['qubits'] for r in sel], float)
    y = [np.log2([fb.samples_to_99(i[key]) for i in r['instances']]) for r in sel]
    est = [np.polyfit(n, [np.median(v) for v in y], 1)[0]]
    est += [np.polyfit(n, [np.median(rng.choice(v, len(v))) for v in y], 1)[0] for _ in range(1000)]
    return [float(est[0]), float(np.quantile(est[1:], .025)), float(np.quantile(est[1:], .975))]


# ---- report -----------------------------------------------------------------------------------------------------------------------

ORDER = ['random bits', 'random feasible', 'QAOA-X fixed p=1', 'QAOA-X fixed p=2', 'QAOA-X fixed p=3', 'QAOA-X fixed p=2, library penalty',
         'QAOA-X fixed p=2, 1000 tuning trials', 'QAOA-X trained p=2', 'QAOA-XY fixed p=1', 'QAOA-XY fixed p=2', 'QAOA-XY fixed p=3',
         'QAOA-XY fixed p=2, 1000 tuning trials', 'QAOA-XY trained p=2',
         'ablation: QAOA-XY random angles', 'control A: phases of another instance',
         'control A2: another instance, labels shuffled', 'SA library default', 'SA-flip tuned',
         'SA-flip tuned, library penalty', 'SA-flip tuned, 1000 tuning trials', 'SA-moves tuned',
         'SA-moves tuned, 1000 tuning trials', 'flip descent, restarts', 'randomised greedy tuned',
         'randomised greedy tuned, a plan priced as a shot', 'constructive greedy (one plan)']


def ptext(p):
    return '%.4f' % p if p >= 0.001 else '<0.001'


def ci(r, k=2):
    return '%+.*f [%+.*f, %+.*f]' % (k, r['effect'], k, r['low'], k, r['high'])


def to_markdown(R):
    fams = list(PRIMARY)

    def ms_text(f): return '%s: %s' % (f, ', '.join('%s %.2f' % (k, v) for k, v in R['milliseconds'][f].items() if v is not None))
    L = ['# QAOA on robot problems at an equal budget (simulated)', '',
         'Produced by `python benchmarks/qaoa_evaluation_choices_benchmark.py`; protocol in `paper/protocols/`. Noiseless simulation '
         'unless stated, %d instances per problem, budget %d evaluated candidates (shots) per decision, training shots included. '
         'All sizes can be enumerated classically; nothing here bears on asymptotic advantage.' % (R['n_instances'], BUDGET), '',
         '## Success and loss at the primary budget', '',
         'Probability of returning an exact optimum / expected loss (0 optimum, 1 worst feasible plan or no feasible plan).', '',
         '| Solver | ' + ' | '.join(fams) + ' |', '|---|' + '---|' * len(fams)]
    for name in ORDER:
        L.append('| %s | ' % name + ' | '.join('%.2f / %.3f' % tuple(R['summary'][f][name][str(BUDGET)]) for f in fams) + ' |')
    L.append('| branch and bound: nodes to a proven optimum, median (max) | '
             + ' | '.join('%d (%d)' % (R['nodes'][f]['median'], R['nodes'][f]['max']) for f in fams) + ' |')
    for j, what in enumerate(('proven', 'held')):
        L.append('| branch and bound: share of instances with the optimum %s after B = %d / %d nodes | ' % (what, BUDGET, TIGHT)
                 + ' | '.join('%.2f / %.2f' % (R['bnb'][f][str(BUDGET)][j], R['bnb'][f][str(TIGHT)][j]) for f in fams) + ' |')
    L.append('| feasible plans | ' + ' | '.join('%d' % R['plans'][f] for f in fams) + ' |')
    for title, rows in (('## Primary tests at B = %d' % BUDGET, R['primary']),
                        ('## The same comparisons at B = %d, everything tuned for it (secondary, deviation D1)' % TIGHT, R['tight'])):
        if rows is R['tight']:
            L += ['', title, '', '| Solver | ' + ' | '.join(fams) + ' |', '|---|' + '---|' * len(fams)]
            for name in ORDER:
                if str(TIGHT) in R['summary'][fams[0]][name]:
                    L.append('| %s | ' % name + ' | '.join('%.2f / %.3f' % tuple(R['summary'][f][name][str(TIGHT)])
                                                          if str(TIGHT) in R['summary'][f][name] else '–' for f in fams) + ' |')
        else:
            L += ['', title]
        L += ['', 'Success, paired over instances, Holm over %d.' % len(rows), '',
              '| Problem | Comparison | Difference [95 %] | p (Holm) | Loss difference [95 %] |', '|---|---|---|---|---|']
        for r in rows:
            L.append('| %s | %s minus %s | %s | %s | %s |' % (r['family'], r['a'], r['b'], ci(r), ptext(r['p_holm']),
                                                              ci(r['loss_difference'], 3)))
    L += ['', '## Post hoc comparisons (deviations D5, D6)', '', 'Success, Holm over %d.' % len(R['post_hoc']), '',
          '| Problem | B | Comparison | Difference [95 %] | p (Holm) |', '|---|---|---|---|---|']
    for r in R['post_hoc']:
        L.append('| %s | %d | %s minus %s | %s | %s |' % (r['family'], r['budget'], r['a'], r['b'], ci(r), ptext(r['p_holm'])))
    L += ['', 'The price of a candidate matters. Median effort to reach the optimum with 99 % probability (branch and bound: to prove '
          'it), counted in candidates and in cost coefficients read (QAOA-XY: every cost term in each of its two layers, per shot; '
          'randomised greedy: every marginal cost it examines; branch and bound: at most n per node):', '',
          '| Problem | QAOA-XY shots | coefficients | randomised greedy plans | coefficients | branch-and-bound nodes | coefficients |',
          '|---|---|---|---|---|---|---|']
    for f in fams:
        L.append('| %s | ' % f + ' | '.join('%.0f' % v for v in R['price'][f]) + ' |')
    L += ['', '## Evaluation choices: change of the apparent result', '',
          'Positive = the choice flatters QAOA. Success-probability scale, except C5 (loss) and C7 (ratio). * = Holm p < 0.05 over %d.'
          % len(R['choices']), '',
          '| Choice | ' + ' | '.join(fams) + ' |', '|---|' + '---|' * len(fams)]
    for c in dict.fromkeys(r['choice'] for r in R['choices']):
        L.append('| %s | ' % c + ' | '.join(ci(r) + ('*' if r['p_holm'] < 0.05 else '') for r in R['choices'] if r['choice'] == c) + ' |')
    L += ['', 'Approximation ratio on the penalised range: QAOA-X / uniform random bits: '
          + ', '.join('%s %.3f / %.3f' % (f, R['ratios'][f]['qaoa'], R['ratios'][f]['uniform']) for f in fams) + '.',
          'Feasible-only reporting of QAOA-X with 32 shots changes the loss by '
          + ', '.join('%s %s' % (f, ci(R['feasible_only_32'][f])) for f in fams) + '.', '',
          'Feasible-only reporting of the loss of a single shot (post hoc): '
          + ', '.join('%s %s' % (f, ci(R['feasible_only_shot'][f])) for f in fams) + '.', '',
          '## One shot', '', 'Feasible fraction / probability of an optimum of a single sample.', '',
          '| Sampler | ' + ' | '.join(fams) + ' |', '|---|' + '---|' * len(fams)]
    for name in R['single'][fams[0]]:
        L.append('| %s | ' % name + ' | '.join('%.4f / %.5f' % tuple(R['single'][f][name][:2]) for f in fams) + ' |')
    L += ['', '## Budget sweep: success / expected loss', '']
    for f in fams:
        L += ['### %s' % f, '', '| Solver | ' + ' | '.join('B = %d' % B for B in SWEEP) + ' |', '|---|' + '---|' * len(SWEEP)]
        for name in ORDER:
            v = R['summary'][f][name]
            if any(str(B) in v for B in SWEEP if B != BUDGET):
                L.append('| %s | ' % name + ' | '.join('%.2f / %.3f' % tuple(v[str(B)]) if str(B) in v else '–' for B in SWEEP) + ' |')
        L.append('')
    L += ['## Decision quality in the robot\'s units at B = %d' % BUDGET, '',
          'Mean extra cost over the exact optimum of the solver\'s own objective.', '',
          '| Solver | ' + ' | '.join('%s (%s)' % (f, UNITS[f]) for f in fams) + ' |', '|---|' + '---|' * len(fams)]
    for name in ORDER:
        L.append('| %s | ' % name + ' | '.join('%.3f' % R['raw_regret'][f][name] for f in fams) + ' |')
    L += ['', 'Sensor schedules under the exact Kalman model, weighted RMS position standard deviation (m), mean of %d missions: '
          'exact optimum %.3f, optimum of the quadratic model %.3f, uniform spacing %.3f.' % (R['metres_n'], *R['metres'][:3]), '',
          '| Budget | random feasible | QAOA-XY fixed p=2 | SA-moves tuned |', '|---|---|---|---|']
    for j, B in enumerate(R['metres_budgets']):
        L.append('| %d | %.3f | %.3f | %.3f |' % (B, *R['metres'][3 + 3 * j:6 + 3 * j]))
    L += ['', 'Median milliseconds per decision on the machine used (Python, one thread; no quantum run time is estimated): '
          + '; '.join(ms_text(f) for f in fams) + '.', '',
          '## Controls', '',
          'Control A (phases of another instance) minus random feasible sampling, success: '
          + ', '.join('%s %s' % (f, ci(R['control_a'][f])) for f in fams) + '.', '',
          'Control A2 (the same with labels shuffled, post hoc): '
          + ', '.join('%s %s' % (f, ci(R['control_a2'][f])) for f in fams) + '.', '',
          'Relative change of the single-shot probability of an optimum: ' + '; '.join('%s %s' % (k.split(':')[0], ', '.join(
              '%s %s' % (f, ci(R['control_a_shot'][f][k])) for f in fams)) for k in R['control_a_shot'][fams[0]]) + '.', '',
          'Control B (separable allocation): constructive greedy with 18 evaluations %.2f; with 18 shots QAOA-XY %.2f, random '
          'feasible %.2f, SA-moves %.2f; with 256: %.2f, %.2f, %.2f.' % tuple(R['control_b']), '',
          '## Noise proxy: success of fixed p = 2 circuits at B = 256 (1 % readout error)', '',
          '| Problem | two-qubit gates X / XY | error 0 | 0.001 | 0.005 | 0.01 | random bits | random feasible |',
          '|---|---|---|---|---|---|---|---|']
    for f in fams:
        L.append('| %s | %d / %d | ' % (f, R['gates'][f]['x'], R['gates'][f]['xy'])
                 + ' | '.join('%.2f / %.2f' % tuple(v) for v in R['noise'][f]['success'])
                 + ' | %.2f | %.2f |' % tuple(R['summary'][f][k][str(BUDGET)][0] for k in ('random bits', 'random feasible')))
    L += ['', '## Sizes', '', 'Medians over %d instances. Samples to 99 %% for samplers; success at B = %d; nodes for branch and bound.'
          % (R['n_scaling'], BUDGET), '',
          '| Problem | qubits | plans | random bits | QAOA-X | random feasible | QAOA-XY | XY gain over random feasible '
          '| success: random feasible / QAOA-XY / SA-moves | B&B nodes |', '|---|---|---|---|---|---|---|---|---|---|']
    for r in R['scaling']:
        I = r['instances']
        def med(k): return np.median([fb.samples_to_99(i[k]) for i in I]) if k in I[0] else None
        def num(v): return '–' if v is None else ('%.0f' % v if v < 1e5 else '%.1e' % v)
        L.append('| %s %dx%d | %d | %d | %s | %s | %s | %s | %.1f | %.2f / %.2f / %.2f | %d |' % (
            r['family'], *r['shape'], r['qubits'], I[0]['plans'],
            *[num(med(k)) for k in ('random_bits', 'x', 'random_feasible', 'xy')],
            np.median([i['xy'] / i['random_feasible'] for i in I]),
            *[np.mean([i[k] for i in I]) for k in ('random_success', 'xy_success', 'sa_success')],
            np.median([i['nodes'] for i in I])))
    L += ['', 'Growth of log2(samples to 99 %) per qubit over these sizes (descriptive, bootstrap interval over instances; not an '
          'asymptotic exponent):', '']
    for f in fams:
        L.append('* %s: ' % f + ', '.join('%s %.2f [%.2f, %.2f]' % (k.replace('_', ' '), *v) for k, v in R['slopes'][f].items() if v))
    return '\n'.join(L) + '\n'


def run_family(fam, tuned, n_inst, n_scale, n_metres, quick):
    """Everything reported for one problem, as plain lists and dictionaries."""
    t0 = time.time()
    insts, data, single, extra = study_family(fam, tuned, n_inst, 50 if quick else 200, 1 if quick else 4)
    print('%s solvers %.0f s' % (fam, time.time() - t0), flush=True)
    scaling = scaling_family(fam, tuned, n_scale)
    span = np.array([np.ptp(i.cost) for i in insts])
    P = dict(scaling=scaling, summary={}, per_instance={}, plans=insts[0].size)
    for (name, B), v in data.items():
        P['summary'].setdefault(name, {})[str(B)] = v.mean(0).tolist()
        P['per_instance'].setdefault(name, {})[str(B)] = v.tolist()
    P['raw_regret'] = {k: float((data[(k, BUDGET)][:, 1] * span).mean()) for k in ORDER}
    P['single'] = {k: v.mean(0).tolist() for k, v in single.items()}
    P['nodes'] = {'values': extra['nodes'].tolist(), 'median': float(np.median(extra['nodes'])), 'max': float(extra['nodes'].max())}
    P['ratios'] = dict(qaoa=float(extra['ratio_library'].mean()), uniform=float(extra['ratio_uniform'].mean()))
    P['feasible_only_32'] = paired(extra['loss_32'] - extra['feasible_only_32'])
    P['trained_p_opt'] = float(extra['train_p'].mean())
    P['gates'] = dict(zip(('x', 'xy'), np.median(extra['gates'], 0).tolist()))
    P['noise'] = dict(errors=[0, 0.001, 0.005, 0.01], success=extra['noise'].mean(0).tolist())
    P['control_a'] = paired(data[('control A: phases of another instance', BUDGET)][:, 0] - data[('random feasible', BUDGET)][:, 0])
    p1 = {k: v[:, 1] for k, v in single.items()}
    P['control_a_shot'] = {k: paired((p1[k] - p1['random feasible']) / p1['random feasible'], span=1000.0) for k in p1 if 'control' in k}
    P['control_a2'] = paired(data[('control A2: another instance, labels shuffled', BUDGET)][:, 0]
                             - data[('random feasible', BUDGET)][:, 0])
    x = single['QAOA-X fixed p=2']
    P['feasible_only_shot'] = paired(x[:, 2] - (x[:, 2] - (1 - x[:, 0])) / x[:, 0])
    P['slopes'] = {k: slope(scaling, k) for k in ('random_bits', 'x', 'random_feasible', 'xy')}
    P['milliseconds'] = timings(insts)
    P['primary'] = primary_tests(fam, data)
    P['tight'] = primary_tests(fam, data, TIGHT)
    P['choices'] = choice_effects(fam, data, single, extra, scaling)
    if fam == 'sensor':
        P['metres'] = sensor_metres(insts, tuned, METRES_BUDGETS, n_metres).mean(0).tolist()
    return P


def cost_terms(inst):
    """Non-zero coefficients of the cost: read once per circuit layer by the phases of QAOA-XY."""
    return int(np.count_nonzero(np.abs(inst.linear) > 1e-12) + np.count_nonzero(np.abs(np.triu(inst.pair, 1)) > 1e-12))


def post_hoc(R, tuned):
    """Deviations D5c and D6: more rivals for QAOA-XY, and prices in cost coefficients instead of candidates."""
    qxy, greedy_plan = 'QAOA-XY fixed p=2', 'randomised greedy tuned, a plan priced as a shot'
    R['post_hoc'], R['bnb'], R['price'] = [], {}, {}
    for fam, shape in PRIMARY.items():
        rows, found, nodes = [], [], []
        th = tuned[tuned_key(fam, shape, 'xy')]['theta']
        temperature = 10 ** tuned[tuned_key(fam, shape, 'greedy_plan')]['theta'][0]
        for i in range(R['n_instances']):
            inst = fb.make_instance(fam, shape, 1000 + i)
            _, n, f = fb.branch_and_bound(inst)
            nodes.append(n)
            found.append(f)
            p = fb.qaoa_xy_probabilities(inst, *angles(inst, 'xy', th, 2))[inst.optimal].sum()
            plan = fb.randomised_greedy(inst, 1, temperature, runs=20000, seed=i, price=1)
            per_plan = fb.constructive_greedy(inst)[1]
            rows.append([fb.samples_to_99(p), fb.samples_to_99(p) * 2 * cost_terms(inst), fb.samples_to_99((plan == 0).mean()),
                         fb.samples_to_99((plan == 0).mean()) * per_plan, n, n * inst.n])
        nodes, found = np.array(nodes), np.array(found)
        R['bnb'][fam] = {str(B): [float((nodes <= B).mean()), float((found <= B).mean())] for B in (BUDGET, TIGHT)}
        R['price'][fam] = np.median(rows, 0).tolist()
        for B in (BUDGET, TIGHT):
            q = np.array(R['per_instance'][fam][qxy][str(B)])[:, 0]
            for b, v in ((greedy_plan, np.array(R['per_instance'][fam][greedy_plan][str(B)])[:, 0]),
                         ('branch and bound, optimum held after B nodes', (found <= B).astype(float))):
                R['post_hoc'].append(dict(family=fam, a=qxy, b=b, budget=B, **paired(q - v)))
        x, more = 'QAOA-X fixed p=2', 'QAOA-X fixed p=2, 1000 tuning trials'
        for a, b in ((x, 'random feasible'), (more, 'random feasible'), (more, x)):
            u, v = (np.array(R['per_instance'][fam][k][str(BUDGET)])[:, 0] for k in (a, b))
            R['post_hoc'].append(dict(family=fam, a=a, b=b, budget=BUDGET, **paired(u - v)))
    add_holm(R['post_hoc'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='few instances, for a check that everything runs')
    ap.add_argument('--retune', action='store_true', help='recompute missing tuned parameters (delete the file to redo all)')
    ap.add_argument('--tune-only', action='store_true')
    ap.add_argument('--report', action='store_true', help='recompute only the post hoc part and the tables from results.json')
    ap.add_argument('--resume', action='store_true', help='reuse the problems finished by an interrupted run')
    ap.add_argument('--out', default=str(HERE / 'results' / 'qaoa_evaluation_choices'))
    args = ap.parse_args()
    t0 = time.time()
    tuned = load_or_tune(args.retune)
    if args.report:
        path = Path(args.out) / 'results.json'
        R = json.loads(path.read_text())
        post_hoc(R, tuned)
        path.write_text(json.dumps(R, indent=1, default=float))
        (path.parent / 'README.md').write_text(to_markdown(R))
        return
    if args.tune_only:
        return
    n_inst, n_scale, n_metres = (4, 3, 2) if args.quick else (30, 10, 10)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    R = dict(budget=BUDGET, n_instances=n_inst, n_scaling=n_scale, primary=[], tight=[], choices=[], scaling=[],
             metres_n=n_metres, metres_budgets=METRES_BUDGETS)
    for fam in PRIMARY:                                                # one checkpoint per problem; --resume reuses finished ones
        part = out / ('stage_%s.json' % fam)
        if args.resume and part.exists():
            P = json.loads(part.read_text())
        else:
            P = run_family(fam, tuned, n_inst, n_scale, n_metres, args.quick)
            part.write_text(json.dumps(P, default=float))
        for k, v in P.items():
            if isinstance(v, list) and k in R:
                R[k] += v
            elif k == 'metres':
                R[k] = v
            else:
                R.setdefault(k, {})[fam] = v
        print('%s done after %.0f s' % (fam, time.time() - t0), flush=True)
    add_holm(R['primary'])
    add_holm(R['tight'])
    add_holm(R['choices'])
    post_hoc(R, tuned)
    R['control_b'] = control_b(tuned, n_inst)
    R['seconds'] = time.time() - t0
    (out / 'results.json').write_text(json.dumps(R, indent=1, default=float))
    (out / 'README.md').write_text(to_markdown(R))
    for fam in PRIMARY:
        (out / ('stage_%s.json' % fam)).unlink()
    print('written to %s in %.0f s' % (out, R['seconds']))


if __name__ == '__main__':
    main()
