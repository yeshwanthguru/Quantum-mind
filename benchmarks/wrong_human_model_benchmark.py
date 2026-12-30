"""What does a robot lose by planning its questions with the wrong model of the person?

Protocol: ``paper/protocols/wrong_human_model.md``. Real data: 940 people who judged guilt 1 to 12 times (Yearsley & Pothos, 2016; CC0). They
were not talking to a robot: the robot task is laid over their answers.

Stages (``--stage``, each writes its own JSON; run all, then ``--stage report``):

* ``fits``: planners fitted to both experiments and to 60 bootstrap samples of each (resumes if interrupted).
* ``matrix`` (simulated people, parameters from the real fits): regret of every planner for every kind of person; controls; bound.
* ``real``: commitments, predictions and choice of schedule for held-out real people.
* ``learning`` (simulated): how regret falls with the number of people the planner was fitted to.
* ``stress`` (simulated, hand-set parameters): people whom asking changes more than the data suggest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np  # noqa: E402

from quantum_mind.applications.ask_planning import (ASK, COMMIT_YES, Costs, DephasedQubit, HistoryTree, disagreement, expected_cost,  # noqa: E402
                                                    largest_tv, plan, regret_bound, rule_policy)
from quantum_mind.data.zeno_judgements import EVIDENCE_STRENGTH, ZENO_CITATION, load_zeno_judgements, path_counts  # noqa: E402
from quantum_mind.evaluation import holm_bonferroni, paired_bootstrap_difference, paired_permutation_test  # noqa: E402
from quantum_mind.families.dynamics.paths import (CommitmentAccumulator, MarkovSwitching, ResetChain, WeakMeasurementQubit,  # noqa: E402
                                                  all_paths, fit_paths, simulate_paths)

OUT = Path(__file__).parent / 'results' / 'wrong_human_model'
#: name: (class, discount, fixed parameters); the first four also play the person.
FAMILIES = {'qubit': (WeakMeasurementQubit, True, None), 'reset chain': (ResetChain, True, None), 'Markov': (MarkovSwitching, False, None),
            'commitment': (CommitmentAccumulator, False, None), 'qubit, no coherence': (DephasedQubit, True, None),
            'chain, no reset': (ResetChain, False, {'shape': 1.0})}
HUMANS = tuple(FAMILIES)[:4]
PLANNERS = (*FAMILIES, 'equal average', 'Akaike average', 'model-free rule', 'ask once halfway', 'never ask')
LATE, BEST_RULE = 'ask once late *', 'best rule in the class *'  # added after the first run, exploratory; simulated people only
TIMES, JS = (2, 4, 6, 8, 10), (1, 2, 3, 4, 6, 12)
COSTS = Costs.grid([(1, 0.25), (1, 1), (0.25, 1)], (0, 0.01, 0.03, 0.1), (0, 0.05, 0.15, 0.4))
SAMPLES, THRESHOLD = 60, 0.02
SPAN = 1 + 11 * 0.1 + 0.4                               # largest possible cost, to scale costs into [0, 1] for the paired tests
FREE = HistoryTree(TIMES)


# ---------------------------------------------------------------- fitting

#: Starting points of the optimiser. Too few of them left some fits at local optima in a first run (see the protocol).
STARTS = {'qubit': [dict(theta=1.0, spread=0.3, eps=0.02), dict(theta=0.8, spread=0.9, eps=0.03), dict(theta=1.0, spread=0.3, eps=0.2),
                    dict(theta=0.6, spread=1.4, eps=0.01)],
          'reset chain': [dict(rate=0.8, shape=k, back=0.05) for k in (1.0, 2.0, 3.0)]}
STARTS['qubit, no coherence'] = STARTS['qubit']
# saved with the fits, so that checkpoints from other settings, evidence weights or answers are not reused
SETTINGS = json.dumps([STARTS, SAMPLES, 600, 'full data from all starts', {e: list(map(float, w)) for e, w in EVIDENCE_STRENGTH.items()},
                       hashlib.sha256(repr(load_zeno_judgements()).encode()).hexdigest()], sort_keys=True)


def fit(name, counts, w, starts=()):
    """``dict(params, aic)`` of a planner's model; ``starts`` are tried with the default ones."""
    M, disc, fixed = FAMILIES[name]
    grid = 60 if name == 'commitment' else 100
    starts = [*starts, *STARTS.get(name, [])] or [{}]
    f = fit_paths(M, counts, w, discount=disc, starts=starts, maxiter=300 if name == 'commitment' else 600, grid=grid, fixed=fixed)
    return dict(params=f.model.params, aic=f.aic)


def build(name, params):
    return FAMILIES[name][0](discount=FAMILIES[name][1], grid=60 if name == 'commitment' else 100, **params)


def bootstrap_counts(records, e, sample):
    """People of one experiment resampled within each arm."""
    rng, out = np.random.default_rng([20, e, sample]), Counter()
    for J in JS:
        arm = [r['answers'] for r in records if r['experiment'] == e and r['judgements'] == J]
        out.update((J, arm[i]) for i in rng.integers(0, len(arm), len(arm)))
    return dict(out)


def fits():
    recs, path = load_zeno_judgements(), OUT / 'fits.json'
    out = json.loads(path.read_text()) if path.exists() else {}
    if out.get('settings') != SETTINGS:
        out = {'settings': SETTINGS}
    for e in (1, 2):
        full = out.setdefault('%d/full' % e, {})
        if not full:
            for m, (M, disc, fixed) in FAMILIES.items():
                c = path_counts(recs, e)
                f = fit_paths(M, c, EVIDENCE_STRENGTH[e], discount=disc, grid=60 if m == 'commitment' else 100, fixed=fixed)
                full[m] = fit(m, c, EVIDENCE_STRENGTH[e], [f.model.params])
        for b in range(SAMPLES):
            key = '%d/%d' % (e, b)
            if key not in out:
                c = bootstrap_counts(recs, e, b)
                out[key] = {m: fit(m, c, EVIDENCE_STRENGTH[e], [full[m]['params']]) for m in FAMILIES}
                if b % 10 == 9:
                    path.write_text(json.dumps(out) + '\n')
                    print('fits', key, flush=True)
    return out


# ---------------------------------------------------------------- planners

RULES = [(1, 0, 'no'), (1, 0, 'yes')] + [(J, m, k) for J in JS[1:] for m in range(1, J) for k in ('last', 'first yes') if m > 1 or k == 'last']


def rule_outcome(m, kind, answers):
    """``(false yes, false no, questions, share of evidence at commitment)`` of a rule on one real or simulated answer sequence."""
    J, last = len(answers), answers[-1]
    if m == 0:
        yes, n = kind == 'yes', 0
    elif kind == 'last':
        yes, n = answers[m - 1] == 1, m
    else:
        n = answers[:m].index(1) + 1 if 1 in answers[:m] else m
        yes = answers[n - 1] == 1
    return float(yes and not last), float(not yes and last), n, n / J


def rule_cost(rule, answers):
    a, b, n, s = rule_outcome(rule[1], rule[2], answers)
    return a * COSTS.false_yes + b * COSTS.false_no + n * COSTS.ask + s * COSTS.delay


def learn_rule(counts, rules):
    """Index of the rule with the lowest cost on the training people, in each situation."""
    out = []
    for r in rules:
        arm = [(a, n) for (J, a), n in counts.items() if J == r[0]]
        out.append(sum(n * rule_cost(r, a) for a, n in arm) / sum(n for _, n in arm))
    return np.argmin(out, axis=0)


def averages(joints, aics):
    """Equal and Akaike-weight mixtures of the four models."""
    a = np.array(aics)
    w = np.exp(-(a - a.min()) / 2)
    return [[sum(x * j[i] for x, j in zip(v, joints)) for i in range(len(joints[0]))] for v in (np.full(len(a), 1 / len(a)), w / w.sum())]


FREE_RULES = [r for r in RULES if r[0] in (1, 2, 3, 6)]


def free_policies(f, counts, w, planners=PLANNERS):
    """``{planner: policy}`` on the robot's own tree, and the joint tables of the models."""
    joints = {m: FREE.joint(build(m, f[m]['params']), w) for m in f}
    if 'equal average' in planners:
        joints['equal average'], joints['Akaike average'] = averages([joints[m] for m in HUMANS], [f[m]['aic'] for m in HUMANS])
    pol = {m: plan(FREE, j, COSTS)[0] for m, j in joints.items()}
    each = [rule_policy(FREE, [t * 12 // J for t in range(1, m + 1)], 'last' if m == 0 else k, int(k == 'yes')) for J, m, k in FREE_RULES]

    def pick(idx):
        return [np.stack([each[r][i][:, 0] for r in idx], axis=1) for i in range(len(TIMES) + 1)]
    pol['model-free rule'] = pick(learn_rule(counts, FREE_RULES))
    pol['ask once halfway'] = pick([FREE_RULES.index((2, 1, 'last'))] * len(COSTS))
    pol['never ask'] = pick(learn_rule(counts, FREE_RULES[:2]))
    pol[LATE] = [np.repeat(x, len(COSTS), axis=1) for x in rule_policy(FREE, TIMES[-1:])]
    return pol, joints


def best_rule_cost(truth):
    """Lowest cost that the class of the model-free rule can reach for a known person."""
    each = [rule_policy(FREE, [t * 12 // J for t in range(1, m + 1)], 'last' if m == 0 else k, int(k == 'yes')) for J, m, k in FREE_RULES]
    return np.min([expected_cost(FREE, [np.repeat(x, len(COSTS), axis=1) for x in p], truth, COSTS) for p in each], axis=0)


# ---------------------------------------------------------------- simulated people

def _interval(x):
    return [float(v) for v in np.quantile(x, [0.05, 0.95])]


def _verdict(x):
    lo, hi = _interval(x)
    return 'no practical loss' if hi < THRESHOLD else 'practical loss' if lo > THRESHOLD else 'unclear'


def matrix(F):
    recs, rows = load_zeno_judgements(), (*PLANNERS, LATE, BEST_RULE)
    R: dict = {h: {p: [] for p in rows} for h in HUMANS}                              # regret, samples by situations
    D: dict = {h: {p: [] for p in rows} for h in HUMANS}
    active, value, tv, bound, asks, never_gain = ({h: [] for h in HUMANS} for _ in range(6))
    violations, checked, control = 0, 0, 0.0
    for e in (1, 2):
        w = EVIDENCE_STRENGTH[e]
        for b in range(SAMPLES):
            other = (b + 1) % SAMPLES                                                    # the planner sees a different sample
            pol, joints = free_policies(F['%d/%d' % (e, other)], bootstrap_counts(recs, e, other), w)
            for h in HUMANS:
                truth = FREE.joint(build(h, F['%d/%d' % (e, b)][h]['params']), w)
                best, v = plan(FREE, truth, COSTS)
                value[h].append(v)
                active[h].append(sum((reach & (code == ASK)).any(0) for _, reach, code in FREE.walk(best)) > 0)
                asks[h].append(sum(np.where(reach & (code == ASK), truth[i].sum(1)[:, None], 0).sum(0) for i, reach, code in FREE.walk(best)))
                never_gain[h].append(np.minimum(truth[0][0, 0] * COSTS.false_yes, truth[0][0, 1] * COSTS.false_no) - v)
                tv[h].append([largest_tv(FREE, truth, joints[m]) for m in joints])
                R[h][BEST_RULE].append(best_rule_cost(truth) - v)
                D[h][BEST_RULE].append(np.zeros(len(COSTS)))
                for p in rows[:-1]:
                    r = expected_cost(FREE, pol[p], truth, COSTS) - v
                    R[h][p].append(r)
                    D[h][p].append(disagreement(FREE, pol[p], best, truth))
                    if p in joints:
                        B = regret_bound(FREE, pol[p], best, truth, joints[p], COSTS)
                        violations += int(np.sum(r > B + 1e-9))
                        checked += len(B)
                        bound[h].append((list(joints).index(p), float(r.mean()), float(B.mean())))
            q = dict(F['%d/%d' % (e, b)]['qubit']['params'], eps=0.0)                     # control: identical predictions
            a, z = (FREE.joint(M(discount=True, **q), w) for M in (WeakMeasurementQubit, DephasedQubit))
            control = max(control, float(np.max(np.abs(expected_cost(FREE, plan(FREE, z, COSTS)[0], a, COSTS) - plan(FREE, a, COSTS)[1]))))
    out: dict = {'samples': 2 * SAMPLES, 'situations': len(COSTS), 'threshold': THRESHOLD, 'control_eps0_max_regret': control,
                 'bound': dict(checked=checked, violations=violations), 'cells': {k: getattr(COSTS, k).tolist() for k in ('false_yes', 'false_no', 'ask', 'delay')},
                 'truth': {}}
    names = list(joints)
    pairs, ps = [], []
    for h in HUMANS:
        act = np.array(active[h])
        T = dict(oracle_cost=float(np.mean(value[h])), oracle_questions=float(np.mean(asks[h])), active_share=float(act.mean()),
                 gain_over_not_asking=float(np.mean(never_gain[h])), gain_over_not_asking_active=float(np.mean(np.array(never_gain[h])[act])), planners={})
        own = np.array(R[h][h])
        for p in rows:
            r = np.array(R[h][p])
            on = np.where(act, r, 0).sum(1) / np.maximum(act.sum(1), 1)
            row = dict(mean=float(r.mean()), interval=_interval(r.mean(1)), verdict=_verdict(r.mean(1)), active_mean=float(on.mean()),
                       active_interval=_interval(on), active_verdict=_verdict(on), worst_cell=float(r.mean(0).max()), worst_cell_index=int(r.mean(0).argmax()),
                       cells_mean_above=int(np.sum(r.mean(0) > THRESHOLD)),
                       cells_above=float(np.mean(r > THRESHOLD)), disagreement=float(np.mean(D[h][p])), by_cell=r.mean(0).tolist())
            if p in names:
                b = np.array([x[1:] for x in bound[h] if x[0] == names.index(p)])
                row.update(largest_tv=float(np.mean([t[names.index(p)] for t in tv[h]])), bound=float(b[:, 1].mean()))
            if p != h and p in FAMILIES:
                d = r.mean(1) - own.mean(1)
                pv = min(1.0, 2 * (1 + min(np.sum(d <= 0), np.sum(d >= 0))) / (len(d) + 1))
                row['excess'] = dict(mean=float(d.mean()), interval=[float(x) for x in np.quantile(d, [0.025, 0.975])], p=float(pv))
                pairs.append(row['excess'])
                ps.append(pv)
            T['planners'][p] = row
        out['truth'][h] = T
    for x, a in zip(pairs, holm_bonferroni(ps)['adjusted_p_values']):
        x['holm_p'] = float(a)
    return out


# ---------------------------------------------------------------- real people

def forced_policies(J, f, counts, w, joint=None):
    """Policies and joint tables when the person is asked ``J`` times whatever happens and the robot chooses when to commit."""
    tree = HistoryTree([12 // J * m for m in range(1, J)], forced=True)
    joints = {m: tree.joint(build(m, f[m]['params']), w) for m in f}
    joints['equal average'], joints['Akaike average'] = averages([joints[m] for m in HUMANS], [f[m]['aic'] for m in HUMANS])
    planned = {m: plan(tree, j, COSTS) for m, j in joints.items()}
    return tree, joints, {m: x[0] for m, x in planned.items()}, {m: x[1] for m, x in planned.items()}


def follow(tree, policy, answers):
    """Cost in every situation of a policy on one person's recorded answers."""
    cost, open_, h, cells = np.zeros(len(COSTS)), np.ones(len(COSTS), bool), 0, np.arange(len(COSTS))
    for i, code in enumerate(policy):
        c = code[h, cells]
        stop = open_ & (c <= COMMIT_YES)
        wrong = np.where(c == COMMIT_YES, COSTS.false_yes * (answers[-1] == 0), COSTS.false_no * (answers[-1] == 1))
        cost += np.where(stop, wrong + i * COSTS.ask + tree.share[i] * COSTS.delay, 0)
        open_ &= ~stop
        if i + 1 < len(policy):
            h = 2 * h + answers[i]
    return cost


def commitments(f, counts, people, w):
    """``{planner: (people, situations)}`` costs of commitments for real people asked at least twice, models from ``f``."""
    cost: dict = {p: np.empty((len(people), len(COSTS))) for p in PLANNERS}
    for J in JS[1:]:
        tree, _, pol, _ = forced_policies(J, f, counts, w)
        rules = [(J, 0, 'no'), (J, 0, 'yes')] + [r for r in RULES if r[0] == J]
        learnt, const = learn_rule(counts, rules), learn_rule(counts, rules[:2])
        cache = {}
        for i, a in enumerate(people):
            if len(a) != J:
                continue
            if a not in cache:
                R = np.array([rule_cost(r, a) for r in rules])
                c = {m: follow(tree, q, a) for m, q in pol.items()}
                c['model-free rule'], c['never ask'] = R[learnt, np.arange(len(COSTS))], R[const, np.arange(len(COSTS))]
                c['ask once halfway'] = R[rules.index((J, J // 2, 'last'))]
                cache[a] = c
            for p in PLANNERS:
                cost[p][i] = cache[a][p]
    return cost


def predictions(f, counts, people, w):
    """Per-person mean log loss and Brier score of the next and last answer from every prefix."""
    out: dict = {}
    for J in JS[1:]:
        tree = HistoryTree([12 // J * m for m in range(1, J)], forced=True)
        full = {}
        for m in f:
            pr = build(m, f[m]['params']).path_probs(all_paths(J), w)
            full[m] = np.array([pr[k] for k in all_paths(J)]).reshape((2,) * J)
        a = np.array([f[m]['aic'] for m in HUMANS])
        aw = np.exp(-(a - a.min()) / 2)
        full['equal average'] = sum(full[m] for m in HUMANS) / len(HUMANS)
        full['Akaike average'] = sum(x * full[m] for x, m in zip(aw / aw.sum(), HUMANS))
        table = {}                                                                       # model-free: rates after the last answer
        for m in range(1, J):
            for last in (0, 1):
                n = {k: v for k, v in counts.items() if k[0] == J and k[1][m - 1] == last}
                table[m, last] = [(0.5 + sum(v for k, v in n.items() if k[1][j])) / (1 + sum(n.values())) for j in (m, J - 1)]
        for i, ans in enumerate(people):
            if len(ans) != J:
                continue
            for name in [*full, 'model-free rule']:
                loss = np.zeros(4)
                for m in range(1, J):
                    if name == 'model-free rule':
                        nxt, end = table[m, ans[m - 1]]
                    else:
                        g = full[name][ans[:m]]
                        t = g.sum()
                        nxt, end = (g[1].sum() / t, g[..., 1].sum() / t) if t > 0 else (0.5, 0.5)
                    for k, (p, y) in enumerate(((nxt, ans[m]), (end, ans[-1]))):
                        p = np.clip(p, 1e-6, 1 - 1e-6)
                        loss[2 * k:2 * k + 2] += -np.log(p if y else 1 - p), (p - y) ** 2
                out.setdefault(name, np.empty((len(people), 4)))[i] = loss / (J - 1)
        assert tree.times
    return out


def _mean(_, x):
    return float(np.mean(x))


def _tests(columns, reference, scale):
    """Paired tests of per-person losses against a reference planner, Holm-corrected."""
    out, ref = {}, columns[reference] / scale
    y = np.ones(len(ref))
    for m, x in columns.items():
        if m == reference:
            continue
        x = x / scale
        t = paired_permutation_test(y, x, ref, _mean, n_permutations=10000, rng=0)
        ci = [paired_bootstrap_difference(y, x, ref, _mean, n_boot=4000, confidence=c, rng=0) for c in (0.9, 0.95)]
        out[m] = dict(difference=t['difference'] * scale, p=t['p_value'], ci90=[ci[0]['ci_low'] * scale, ci[0]['ci_high'] * scale],
                      ci95=[ci[1]['ci_low'] * scale, ci[1]['ci_high'] * scale])
    for v, h in zip(out.values(), holm_bonferroni([v['p'] for v in out.values()])['adjusted_p_values']):
        v['holm_p'] = float(h)
    return out


def real(F):
    recs = load_zeno_judgements()
    counts = {e: path_counts(recs, e) for e in (1, 2)}
    people = {e: [r['answers'] for r in recs if r['experiment'] == e and r['judgements'] > 1] for e in (1, 2)}
    held = [(3 - e, e) for e in (1, 2)]                                                  # (fitted to, tested on)
    parts = [commitments(F['%d/full' % a], counts[a], people[b], EVIDENCE_STRENGTH[b]) for a, b in held]
    cost = {p: np.concatenate([x[p] for x in parts]) for p in PLANNERS}
    other = [commitments(F['%d/full' % a], counts[a], people[b], EVIDENCE_STRENGTH[a]) for a, b in held]  # sensitivity: ratings of the training experiment
    out: dict = {'source': ZENO_CITATION, 'people': len(cost['qubit']), 'threshold': THRESHOLD, 'cost': {p: float(v.mean()) for p, v in cost.items()},
                 'cost_with_training_ratings': {p: float(np.concatenate([x[p] for x in other]).mean()) for p in PLANNERS},
                 'cost_by_experiment': {p: [float(x[p].mean()) for x in parts] for p in PLANNERS},
                 'tests': _tests({p: v.mean(1) for p, v in cost.items()}, 'reset chain', SPAN)}
    for p, t in out['tests'].items():
        d = cost[p] - cost['reset chain']
        t.update(equivalent=bool(-THRESHOLD < t['ci90'][0] and t['ci90'][1] < THRESHOLD), by_cell=d.mean(0).tolist(),
                 choices_changed=float(np.mean(np.abs(d) > 1e-12)))
    draws: dict = {p: [] for p in PLANNERS}                                              # the fitting data and the people both resampled
    rng = np.random.default_rng(3)
    for b in range(SAMPLES):
        x = [commitments(F['%d/%d' % (a, b)], bootstrap_counts(recs, a, b), people[t], EVIDENCE_STRENGTH[t]) for a, t in held]
        mean = {p: np.concatenate([v[p] for v in x]).mean(1) for p in PLANNERS}
        n = len(mean['qubit'])
        idx = rng.integers(0, n, (50, n))
        for p in PLANNERS:
            draws[p] += (mean[p] - mean['reset chain'])[idx].mean(1).tolist()
    for p, t in out['tests'].items():
        t['ci95_with_fitting'] = [float(v) for v in np.quantile(draws[p], [0.025, 0.975])]
        t['ci90_with_fitting'] = _interval(draws[p])
    q = [predictions(F['%d/full' % a], counts[a], people[b], EVIDENCE_STRENGTH[b]) for a, b in held]
    pred = {m: np.concatenate([x[m] for x in q]) for m in q[0]}
    out['prediction'] = {}
    for k, name in enumerate(('next answer, log loss', 'next answer, Brier', 'last answer, log loss', 'last answer, Brier')):
        col = {m: v[:, k] for m, v in pred.items()}
        out['prediction'][name] = dict(mean={m: float(v.mean()) for m, v in col.items()}, tests=_tests(col, 'reset chain', 14.0))
    out['schedule'] = _schedule_choice(F, recs, counts, held)
    return out


def _schedule_choice(F, recs, counts, held, boots=2000):
    """The planner also chooses the number of questions; its cost is the mean cost of the people randomised to that number."""
    total: dict = {p: [] for p in PLANNERS}
    chosen: dict = {p: Counter() for p in PLANNERS}
    rng = np.random.default_rng(4)
    for a, b in held:
        w, f = EVIDENCE_STRENGTH[b], F['%d/full' % a]
        arms = {J: [r['answers'] for r in recs if r['experiment'] == b and r['judgements'] == J] for J in JS}
        val: dict = {p: [] for p in PLANNERS}
        cost: dict = {p: [] for p in PLANNERS}
        for J in JS:
            tree, _, pol, v = forced_policies(J, f, counts[a], w)
            for p in pol:
                val[p].append(v[p])
                cost[p].append(np.array([follow(tree, pol[p], x) for x in arms[J]]))
        learnt = learn_rule(counts[a], RULES)
        cells = np.arange(len(COSTS))
        choice = {p: np.argmin(val[p], axis=0) for p in PLANNERS if val[p]}
        idx = [rng.integers(0, len(arms[J]), (boots, len(arms[J]))) for J in JS]

        def score(per_arm, arm):
            point = np.array([per_arm[j][:, c].mean() for c, j in zip(cells, arm)]).mean()
            boot = np.mean([per_arm[j][idx[j], c].mean(1) for c, j in zip(cells, arm)], axis=0)
            return np.r_[point, boot]
        for p, j in choice.items():
            total[p].append(score(cost[p], j))
            chosen[p].update(JS[x] for x in j)
        for p, pick in (('model-free rule', learnt), ('ask once halfway', [RULES.index((2, 1, 'last'))] * len(COSTS)), ('never ask', learn_rule(counts[a], RULES[:2]))):
            j = [JS.index(RULES[r][0]) for r in pick]
            per = [np.zeros((len(arms[J]), len(COSTS))) for J in JS]
            for c, r in enumerate(pick):
                per[j[c]][:, c] = [rule_cost(RULES[r], x)[c] for x in arms[RULES[r][0]]]
            total[p].append(score(per, j))
            chosen[p].update(JS[x] for x in j)
    mean = {p: np.mean(v, axis=0) for p, v in total.items()}
    return {p: dict(cost=float(v[0]), difference=float(v[0] - mean['reset chain'][0]),
                    ci95=[float(x) for x in np.quantile(v[1:] - mean['reset chain'][1:], [0.025, 0.975])],
                    questions_chosen={str(k): chosen[p][k] for k in JS if chosen[p][k]}) for p, v in mean.items()}


# ---------------------------------------------------------------- secondary simulations

SHORT = ('qubit', 'reset chain', 'Markov')


def learning(F, repeats=20):
    w, out = EVIDENCE_STRENGTH[2], []
    for h in ('qubit', 'reset chain'):
        person = build(h, F['2/full'][h]['params'])
        truth = FREE.joint(person, w)
        v = plan(FREE, truth, COSTS)[1]
        for n in (30, 100, 300, 1000):
            got: dict = {}
            for s in range(repeats):
                c = simulate_paths(person, {J: n // 6 + (i < n % 6) for i, J in enumerate(JS)}, w, np.random.default_rng([30, s, n, HUMANS.index(h)]))
                pol, _ = free_policies({m: fit(m, c, w) for m in SHORT}, c, w, SHORT)
                for p, q in pol.items():
                    got.setdefault(p, []).append(float((expected_cost(FREE, q, truth, COSTS) - v).mean()))
            out.append(dict(truth=h, people=n, regret={p: dict(mean=float(np.mean(x)), se=float(np.std(x, ddof=1) / np.sqrt(len(x)))) for p, x in got.items()}))
            print('learning', h, n, flush=True)
    return dict(repeats=repeats, rows=out)


def stress(F):
    w, out = EVIDENCE_STRENGTH[2], []
    chain, q = F['2/full']['reset chain']['params'], F['2/full']['qubit']['params']
    people = [('reset chain, shape %g' % k, ResetChain(discount=True, **dict(chain, shape=k))) for k in (1, 1.5, 2, 3, 4)]
    people.append(('projective qubit', WeakMeasurementQubit(discount=True, **dict(q, eps=0.0))))
    for name, m in people:
        expected = {}
        for J in JS:                                                                     # a very large study: expected counts
            expected.update({k: 1000 * v for k, v in m.path_probs(all_paths(J), w).items() if v > 1e-12})
        truth = FREE.joint(m, w)
        best, v = plan(FREE, truth, COSTS)
        pol, joints = free_policies({x: fit(x, expected, w) for x in SHORT}, expected, w, SHORT)
        once = m.path_probs([(1, (1,)), *((12, k[1]) for k in all_paths(12) if k[1][-1])], w)
        row = dict(person=name, yes_asked_once=float(once[1, (1,)]), yes_asked_12=float(sum(x for k, x in once.items() if k[0] == 12)), regret={}, largest={})
        for p, x in pol.items():
            r = expected_cost(FREE, x, truth, COSTS) - v
            row['regret'][p], row['largest'][p] = float(r.mean()), float(r.max())
        out.append(row)
    return out


# ---------------------------------------------------------------- report

def _table(head, rows):
    return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows] + ['']


def _cell(i):
    return 'false yes %g, false no %g, question %g, delay %g' % tuple(getattr(COSTS, k)[i] for k in ('false_yes', 'false_no', 'ask', 'delay'))


def report():
    R = {k: json.loads((OUT / (k + '.json')).read_text()) for k in ('matrix', 'real', 'learning', 'stress')}
    M, T, r = R['matrix'], R['matrix']['truth'], R['real']
    L = ['# What a robot loses by planning with the wrong human model', '',
         'Produced by `python benchmarks/wrong_human_model_benchmark.py`; protocol in `paper/protocols/wrong_human_model.md`. Costs are in units of the '
         'worst wrong commitment. Practical threshold, set in the protocol: %g. %d cost situations.' % (THRESHOLD, M['situations']), '']
    for key, title in (('', 'Regret, all situations (simulated people, parameters fitted to real people)'), ('active_', 'Regret, situations where the oracle asks (simulated people)')):
        L += ['## ' + title, '', 'Mean and 5th to 95th percentile over %d bootstrap samples. Rows: planner. Columns: how people really are.' % M['samples'], '']
        L += _table(['planner', *HUMANS], [[p] + ['%.4f (%.4f to %.4f), %s' % (x[key + 'mean'], *x[key + 'interval'], x[key + 'verdict'])
                                                  for x in (T[h]['planners'][p] for h in HUMANS)] for p in T['qubit']['planners']])
        L += ['\\* Exploratory, added after the first run. The last row knows the person and shows what the class of simple rules can reach.', '']
    L += ['## In which situations? (simulated)', '', 'Mean regret by error costs and delay cost, averaged over the four question costs; in brackets the right '
          'family with estimated parameters.', '']
    lines = []
    for h, p in (('qubit', 'reset chain'), ('reset chain', 'qubit'), ('qubit', 'Markov'), ('reset chain', 'Markov')):
        x, y = (np.array(T[h]['planners'][m]['by_cell']) for m in (p, h))
        for fy, fn in ((1, 0.25), (1, 1), (0.25, 1)):
            sel = [(COSTS.false_yes == fy) & (COSTS.false_no == fn) & (COSTS.delay == d) for d in np.unique(COSTS.delay)]
            lines.append([h, p, '%g / %g' % (fy, fn)] + ['%.4f (%.4f)' % (x[c].mean(), y[c].mean()) for c in sel])
    L += _table(['people', 'planner', 'false yes / false no', *('delay %g' % d for d in np.unique(COSTS.delay))], lines)
    L += ['## The largest situation, how often regret is above the threshold, and how often decisions differ (simulated)', '']
    L += _table(['people', 'planner', 'largest mean regret', 'in the situation', 'situations with mean above threshold', 'sample-situations above threshold', 'chance of a different decision', 'largest TV', 'mean bound'],
                [[h, p, '%.4f' % x['worst_cell'], _cell(x['worst_cell_index']), '%d of %d' % (x['cells_mean_above'], len(COSTS)), '%.1f%%' % (100 * x['cells_above']), '%.1f%%' % (100 * x['disagreement']),
                  '%.3f' % x['largest_tv'] if 'bound' in x else '', '%.3f' % x['bound'] if 'bound' in x else ''] for h in HUMANS for p, x in T[h]['planners'].items()])
    L += ['## Excess regret over the right family with estimated parameters (simulated)', '']
    L += _table(['people', 'planner', 'excess', '95% interval', 'p', 'Holm p'],
                [[h, p, '%+.4f' % x['excess']['mean'], '%+.4f to %+.4f' % tuple(x['excess']['interval']), '%.3f' % x['excess']['p'], '%.3f' % x['excess']['holm_p']]
                 for h in HUMANS for p, x in T[h]['planners'].items() if 'excess' in x])
    L += ['## The oracle (simulated)', '']
    L += _table(['people', 'cost', 'questions', 'situations where it asks', 'gain over never asking', 'same, where it asks'],
                [[h, '%.3f' % x['oracle_cost'], '%.2f' % x['oracle_questions'], '%.0f%%' % (100 * x['active_share']), '%.3f' % x['gain_over_not_asking'],
                  '%.3f' % x['gain_over_not_asking_active']] for h, x in T.items()])
    L += ['Control, two models with identical predictions: largest regret %.1e. Bound: %d of %d checks violated.' % (M['control_eps0_max_regret'], M['bound']['violations'], M['bound']['checked']), '']
    L += ['## Commitments for held-out real people (real answers, robot costs laid over them)', '', '%d people asked at least twice; models fitted to the other experiment; differences from the '
          'reset chain, negative is better. %s' % (r['people'], r['source']), '']
    L += _table(['planner', 'cost', 'difference', '95% interval', 'with refitting', 'p', 'Holm p', 'equivalent within %g' % THRESHOLD, 'costs changed', 'range over situations'],
                [[p, '%.4f' % r['cost'][p]] + (['', '', '', '', '', '', '', ''] if p == 'reset chain' else
                 ['%+.4f' % t['difference'], '%+.4f to %+.4f' % tuple(t['ci95']), '%+.4f to %+.4f' % tuple(t['ci95_with_fitting']), '%.4f' % t['p'], '%.4f' % t['holm_p'],
                  'yes' if t['equivalent'] else 'not shown', '%.1f%%' % (100 * t['choices_changed']), '%+.3f to %+.3f' % (min(t['by_cell']), max(t['by_cell']))])
                 for p in PLANNERS for t in [r['tests'].get(p)]])
    L += ['## Predictions for the same people (real)', '', 'Mean per person; in brackets the Holm-adjusted p value against the reset chain.', '']
    P = r['prediction']
    L += _table(['planner', *P], [[m] + ['%.4f' % P[k]['mean'][m] + ('' if m == 'reset chain' else ' (%.3f)' % P[k]['tests'][m]['holm_p']) for k in P]
                                  for m in next(iter(P.values()))['mean']])
    L += ['## The robot also chooses the number of questions (real, by randomised arm)', '']
    L += _table(['planner', 'cost', 'difference', '95% interval', 'questions chosen: situations'],
                [[p, '%.4f' % x['cost'], '%+.4f' % x['difference'], '%+.4f to %+.4f' % tuple(x['ci95']), ', '.join('%s: %d' % kv for kv in x['questions_chosen'].items())]
                 for p, x in r['schedule'].items()])
    rows = R['learning']['rows']
    cols = list(rows[0]['regret'])
    L += ['## Regret against the number of people the planner learnt from (simulated)', '', 'Mean (standard error) over %d repeats, all situations.' % R['learning']['repeats'], '']
    L += _table(['people are', 'people in the study', *cols], [[x['truth'], x['people']] + ['%.4f (%.4f)' % (x['regret'][p]['mean'], x['regret'][p]['se']) for p in cols] for x in rows])
    L += ['## If asking changed people more (simulated, hand-set parameters, not estimates of real people)', '', 'Planners refitted to a very large study. Mean regret, with the largest situation in brackets.', '']
    L += _table(['person', '"yes" if asked once', '"yes" if asked 12 times', *cols],
                [[x['person'], '%.2f' % x['yes_asked_once'], '%.2f' % x['yes_asked_12']] + ['%.4f (%.3f)' % (x['regret'][p], x['largest'][p]) for p in cols] for x in R['stress']])
    (OUT / 'results.md').write_text('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['all', 'fits', 'matrix', 'real', 'learning', 'stress', 'report'], default='all')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage in ('all', 'fits'):
        (OUT / 'fits.json').write_text(json.dumps(fits()) + '\n')
    for name, f in (('matrix', matrix), ('real', real), ('learning', learning), ('stress', stress)):
        if a.stage in ('all', name):
            (OUT / (name + '.json')).write_text(json.dumps(f(json.loads((OUT / 'fits.json').read_text())), indent=1, default=float) + '\n')
            print('done', name, flush=True)
    if a.stage in ('all', 'report'):
        report()


if __name__ == '__main__':
    main()
