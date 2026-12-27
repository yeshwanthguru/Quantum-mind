"""Task-phase timing in a real human-robot collaboration study (Drapebot phase annotations, Zenodo 8224067, CC BY 4.0).

Issue 20. Every 60 Hz motion-capture frame of 20 workers is labelled with a task phase (transport: pick, transport, drop,
return; draping: approach, draping, return). :func:`quantum_mind.data.drapebot.load_drapebot_phases` turns the labels into
segments and :func:`~quantum_mind.data.drapebot.trials` into per-trial phase durations.

Analyses (classical only; the data hold no repeated trust ratings, so no trust-dynamics model can be fitted):
* manipulation check: transport-trial duration, fast versus slow robot (exact permutation test);
* how much of each phase the robot paces: between-trial coefficient of variation of each phase;
* the human-paced draping phase: speed group (exact permutation), the person's draping trust score (Spearman, permutation),
  and learning across trials (each person's slope over trial number; exact sign-flip test). Holm over these three.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from quantum_mind.data.drapebot import DRAPEBOT_CITATION, PHASES, load_drapebot_phases, load_drapebot_trust, trials
from quantum_mind.evaluation import holm_bonferroni

sys.path.insert(0, str(Path(__file__).parent))
from drapebot_trust_benchmark import exact_permutation, exact_sign_flip  # noqa: E402

OUT = Path(__file__).parent / 'results' / 'drapebot_phases'


def spearman_perm(x, y, n_perm=100000, seed=0):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    obs = np.corrcoef(rx, ry)[0, 1]
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(rng.permutation(rx), ry)[0, 1] for _ in range(n_perm)])
    return float(obs), float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (n_perm + 1))


def run(trust_path=None, transport_path=None, draping_path=None):
    trust = load_drapebot_trust(trust_path)
    speed = {r['subject']: r['speed'] for r in trust}
    score = {(r['subject'], r['task']): r['score'] for r in trust}
    out = {'source': DRAPEBOT_CITATION, 'tasks': {}}
    tr = {}
    for task, path in (('Transport', transport_path), ('Draping', draping_path)):
        tr[task] = {s: trials(v, task) for s, v in load_drapebot_phases(task, path).items()}
        res = {'trials': int(sum(len(v) for v in tr[task].values())),
               'incomplete_trials': int(sum(any(np.isnan(t[p]) for p in PHASES[task]) for v in tr[task].values() for t in v)),
               'phases': {}}
        for p in PHASES[task]:
            med = {s: float(np.nanmedian([t[p] for t in v])) for s, v in tr[task].items()}
            cv = [float(np.nanstd([t[p] for t in v]) / np.nanmedian([t[p] for t in v])) for v in tr[task].values()]
            res['phases'][p] = {'median_s_fast': float(np.median([m for s, m in med.items() if speed[s] == 'Fast'])),
                                'median_s_slow': float(np.median([m for s, m in med.items() if speed[s] == 'Slow'])),
                                'median_within_person_cv': float(np.median(cv))}
        out['tasks'][task] = res
    tot = {s: float(np.median([t['total_s'] for t in v])) for s, v in tr['Transport'].items()}
    fast = np.array([v for s, v in tot.items() if speed[s] == 'Fast'])
    slow = np.array([v for s, v in tot.items() if speed[s] == 'Slow'])
    out['manipulation_check'] = {'transport_trial_s_fast': float(np.median(fast)), 'transport_trial_s_slow': float(np.median(slow)),
                                 'overlap': bool(fast.max() >= slow.min()), 'p_exact': exact_permutation(fast, slow)}
    people = sorted(tr['Draping'])
    drape = np.array([np.nanmedian([t['draping'] for t in tr['Draping'][s]]) for s in people])
    is_fast = np.array([speed[s] == 'Fast' for s in people])
    slopes = []
    for s in people:
        y = np.array([t['draping'] for t in tr['Draping'][s]])
        k = ~np.isnan(y)
        slopes.append(float(np.polyfit(np.arange(len(y))[k], y[k], 1)[0]))
    slopes = np.array(slopes)
    rho, p_rho = spearman_perm(drape, np.array([score[(s, 'Draping')] for s in people]))
    d = {'median_draping_s_fast': float(np.median(drape[is_fast])), 'median_draping_s_slow': float(np.median(drape[~is_fast])),
         'p_speed': exact_permutation(drape[is_fast], drape[~is_fast]),
         'spearman_draping_time_vs_trust': rho, 'p_trust': p_rho,
         'median_slope_s_per_trial': float(np.median(slopes)), 'people_getting_faster': int(np.sum(slopes < 0)),
         'p_learning': exact_sign_flip(slopes)}
    for k, h in zip(('p_speed', 'p_trust', 'p_learning'), holm_bonferroni([d['p_speed'], d['p_trust'], d['p_learning']])['adjusted_p_values']):
        d['holm_' + k] = float(h)
    out['draping'] = d
    return out


def to_markdown(o):
    L = ['# Task-phase timing in a real human-robot collaboration study (Drapebot)', '',
         'Produced by `python benchmarks/drapebot_phases_benchmark.py`. Real data: %s. 20 workers, phase labels for every '
         'motion-capture frame (60 Hz).' % o['source'], '',
         '| Task | Phase | Median duration, fast robot (s) | Median duration, slow robot (s) | Median within-person CV |', '|---|---|---|---|---|']
    for task, r in o['tasks'].items():
        for p, v in r['phases'].items():
            L.append('| %s | %s | %.2f | %.2f | %.3f |' % (task, p, v['median_s_fast'], v['median_s_slow'], v['median_within_person_cv']))
    L += ['', 'Trials: %s.' % ', '.join('%s %d (%d incomplete)' % (t, r['trials'], r['incomplete_trials']) for t, r in o['tasks'].items()), '']
    m = o['manipulation_check']
    L += ['Manipulation check: median transport trial %.1f s with the fast robot and %.1f s with the slow one; the groups %s; '
          'exact p = %.1e.' % (m['transport_trial_s_fast'], m['transport_trial_s_slow'], 'overlap' if m['overlap'] else 'do not overlap',
                               m['p_exact']), '']
    d = o['draping']
    L += ['| Draping phase (human-paced) | Estimate | p (exact or permutation) | Holm p |', '|---|---|---|---|',
          '| fast vs slow robot (median per person) | %.1f s vs %.1f s | %.3f | %.3f |' % (
              d['median_draping_s_fast'], d['median_draping_s_slow'], d['p_speed'], d['holm_p_speed']),
          '| draping time vs draping trust (Spearman) | %+.2f | %.3f | %.3f |' % (d['spearman_draping_time_vs_trust'], d['p_trust'], d['holm_p_trust']),
          '| learning: slope over trials (median per person) | %+.3f s per trial; %d of 20 got faster | %.2g | %.2g |' % (
              d['median_slope_s_per_trial'], d['people_getting_faster'], d['p_learning'], d['holm_p_learning']),
          '', '## Reading', '',
          '* In the transport task every phase is paced by the robot (within-person variation near zero apart from the return), so '
          'these logs only confirm the speed manipulation; they carry no information about the worker.',
          '* In draping, approach and return are robot-paced and the draping itself is done by the worker. Workers got faster at '
          'it over the session (%d of 20; Holm p = %.2g), while draping time showed no relation to robot speed (Holm p = %.2f) or '
          'to the worker\'s draping trust rating (Holm p = %.2f). With 20 people only large between-person effects are '
          'detectable.' % (d['people_getting_faster'], d['holm_p_learning'], d['holm_p_speed'], d['holm_p_trust']),
          '* There is one trust rating per task, so trust cannot be followed over trials and no trust-dynamics model (quantum-like '
          'or classical) can be fitted. The motion-capture recordings themselves (about 19 GB) are not loaded.', '']
    return '\n'.join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--trust', help='local trustscores.xlsx')
    ap.add_argument('--transport', help='local sorted_transport.xlsx')
    ap.add_argument('--draping', help='local sorted_draping.xlsx')
    a = ap.parse_args(argv)
    o = run(a.trust, a.transport, a.draping)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'results.json').write_text(json.dumps(o, indent=1))
    (OUT / 'README.md').write_text(to_markdown(o))
    print(to_markdown(o))


if __name__ == '__main__':
    main()
