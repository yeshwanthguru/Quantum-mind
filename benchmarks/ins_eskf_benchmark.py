"""3D strapdown INS with an error-state Kalman filter (simulated data).

Ten simulated 60 s trajectories. Filters: free strapdown (no fixes), the 15-state ESKF with position fixes, and the ESKF
without bias states (ablation). Sensors: a MEMS-grade accelerometer (initial bias 0.05 m/s^2, walk 1e-3) and a low-drift
accelerometer standing in for a cold-atom device (initial bias 1e-4, walk 1e-6; illustrative assumption, simulated). Fix gaps
of 1, 5 and 20 s. With 1 s fixes the fixes dominate and the sensor should matter little (control). Paired sign-flip tests on
per-trajectory RMS position error, Holm-corrected.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from quantum_mind.evaluation import holm_bonferroni
from quantum_mind.sensing.ins import navigate, simulate_imu

OUT = Path(__file__).parent / 'results' / 'ins_eskf'
SENSORS = {'MEMS': dict(accel_bias=0.05, accel_walk=1e-3), 'low-drift (simulated cold-atom stand-in)': dict(accel_bias=1e-4, accel_walk=1e-6)}


def sign_flip_p(diff, n_perm=4000, seed=0):
    diff = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    return float((np.sum(np.abs((signs * diff).mean(axis=1)) >= abs(diff.mean()) - 1e-15) + 1) / (n_perm + 1))


def run(n=10, gaps=(1.0, 5.0, 20.0)):
    res = {}
    for sname, skw in SENSORS.items():
        for s in range(n):
            d = simulate_imu(seed=s, **skw)
            fk = dict(accel_bias=max(skw['accel_bias'], 1e-4), accel_walk=skw['accel_walk'])
            res.setdefault((sname, 'free strapdown', None), []).append(navigate(d, filter_kw=fk)['rms'])
            for g in gaps:
                res.setdefault((sname, 'ESKF', g), []).append(navigate(d, g, filter_kw=fk, seed=s)['rms'])
                res.setdefault((sname, 'ESKF without bias states', g), []).append(
                    navigate(d, g, filter_kw=dict(fk, estimate_biases=False), seed=s)['rms'])
    rows = [dict(sensor=k[0], filter=k[1], fix_gap_s=k[2], rms_mean=float(np.mean(v)), rms_std=float(np.std(v)), rms=v)
            for k, v in res.items()]
    tests, pv = [], []
    for g in gaps:
        m, q = res[('MEMS', 'ESKF', g)], res[('low-drift (simulated cold-atom stand-in)', 'ESKF', g)]
        tests.append(dict(comparison='ESKF: low-drift minus MEMS', fix_gap_s=g, diff=float(np.mean(np.subtract(q, m)))))
        pv.append(sign_flip_p(np.subtract(q, m)))
        a, b = res[('MEMS', 'ESKF', g)], res[('MEMS', 'ESKF without bias states', g)]
        tests.append(dict(comparison='MEMS: ESKF minus no-bias ablation', fix_gap_s=g, diff=float(np.mean(np.subtract(a, b)))))
        pv.append(sign_flip_p(np.subtract(a, b)))
    for t, p, h in zip(tests, pv, holm_bonferroni(pv)['adjusted_p_values']):
        t['p'], t['holm_p'] = p, float(h)
    return dict(rows=rows, tests=tests, trajectories=n)


def to_markdown(out):
    L = ['# 3D strapdown INS with an error-state Kalman filter (simulated data)', '',
         'Produced by `python benchmarks/ins_eskf_benchmark.py`. %d simulated 60 s trajectories; RMS position error in metres '
         '(mean ± std over trajectories). The low-drift accelerometer is an illustrative stand-in for a cold-atom device.'
         % out['trajectories'], '', '| Sensor | Filter | Fix gap (s) | RMS error (m) |', '|---|---|---|---|']
    for r in out['rows']:
        L.append('| %s | %s | %s | %.3f ± %.3f |' % (r['sensor'], r['filter'], '–' if r['fix_gap_s'] is None else '%g' % r['fix_gap_s'],
                                                      r['rms_mean'], r['rms_std']))
    L += ['', '| Comparison | Fix gap (s) | Mean difference (m) | Holm p |', '|---|---|---|---|']
    for t in out['tests']:
        L.append('| %s | %g | %+.3f | %.4f |' % (t['comparison'], t['fix_gap_s'], t['diff'], t['holm_p']))
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    o = run()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'results.json').write_text(json.dumps(o, indent=1))
    (OUT / 'README.md').write_text(to_markdown(o))
    print(to_markdown(o))
