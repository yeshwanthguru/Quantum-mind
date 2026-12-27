"""Can public smartphone IMU recordings calibrate the sensor models? Allan deviation on resting segments of UCI HAR.

Issue 23. Real data (UCI HAR, CC BY 4.0). Windows of people lying down are stitched back into continuous recordings
(:func:`quantum_mind.data.uci_har.continuous_segments`), the overlapping Allan deviation is pooled over recordings, and the
standard noise terms are fitted (:func:`quantum_mind.sensing.allan.fit_allan`). For a still sensor the Allan deviation of white
noise falls as 1/sqrt(tau); the comparison is the MEMS preset of :func:`quantum_mind.sensing.mems_accelerometer`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from quantum_mind.data.uci_har import HAR_CITATION, continuous_segments, load_uci_har
from quantum_mind.sensing.allan import allan_deviation, fit_allan

OUT = Path(__file__).parent / 'results' / 'uci_har_imu'
G = 9.80665
TAUS = np.array([0.02, 0.04, 0.1, 0.2, 0.4, 1.0, 2.0])


def pooled_adev(segments, scale):
    num, den = np.zeros(len(TAUS)), np.zeros(len(TAUS))
    for _, sig in segments:
        for axis in range(sig.shape[1]):
            if len(sig) < 10 * 50:
                continue
            t, ad, n = allan_deviation(sig[:, axis] * scale, 50.0, taus=TAUS)
            m = np.searchsorted(TAUS, t - 1e-9)
            num[m] += ad ** 2 * n
            den[m] += n
    return np.sqrt(num / np.maximum(den, 1))


def run(path=None):
    out = {'source': HAR_CITATION, 'taus_s': TAUS.tolist(), 'signals': {}}
    for split in ('train', 'test'):
        d = load_uci_har(split, path=path, signals=('total_acc', 'body_gyro'))
        for sig, scale, unit in (('total_acc', G, 'm/s^2'), ('body_gyro', 1.0, 'rad/s')):
            segs = continuous_segments(d, 'LAYING', signal=sig)
            r = out['signals'].setdefault(sig, {'unit': unit, 'segments': 0, 'seconds': 0.0, 'adev': []})
            r['segments'] += len(segs)
            r['seconds'] += float(sum(len(x) for _, x in segs) / 50.0)
            r['adev'].append(pooled_adev(segs, scale).tolist())
    for sig, r in out['signals'].items():
        adev = np.mean(np.array(r['adev']), axis=0)
        r['adev'] = adev.tolist()
        f = fit_allan(TAUS, adev, terms=('N', 'B', 'K'))
        r['fit'] = {k: f[k] for k in 'NBK'}
        r['slope_short_tau'] = float(np.polyfit(np.log(TAUS[:4]), np.log(adev[:4]), 1)[0])
    out['mems_preset_N'] = 100e-6 * G
    acc = np.array(out['signals']['total_acc']['adev'])
    out['ratio_to_mems_white_noise'] = (acc / (out['mems_preset_N'] / np.sqrt(TAUS))).tolist()
    return out


def to_markdown(o):
    L = ['# Allan deviation of resting smartphone IMU recordings (UCI HAR)', '',
         'Produced by `python benchmarks/uci_har_imu_benchmark.py`. Real data: %s. Recordings of people lying down, stitched from '
         'overlapping windows and pooled over axes and recordings.' % o['source'], '',
         '| Signal | Recordings | Seconds | ' + ' | '.join('tau %g s' % t for t in o['taus_s']) + ' | log-log slope (short tau) |',
         '|---|---|---|' + '---|' * len(o['taus_s']) + '---|']
    for sig, r in o['signals'].items():
        L.append('| %s (%s) | %d | %.0f | %s | %+.2f |' % (sig, r['unit'], r['segments'], r['seconds'],
                                                         ' | '.join('%.4f' % v for v in r['adev']), r['slope_short_tau']))
    L += ['', 'Ratio of the accelerometer Allan deviation to the white-noise line of the MEMS preset (%.1e (m/s^2)/sqrt(Hz)): %s.'
          % (o['mems_preset_N'], ', '.join('%.0f' % v for v in o['ratio_to_mems_white_noise'])), '', '## Reading', '',
          '* For a still sensor, white noise gives a slope of -0.5. Here the Allan deviation **rises** with tau (slope above zero) and is '
          '7 to about 300 times the MEMS noise line (rising with tau): the signal is the body moving (breathing, small shifts) and the low-pass '
          'filters the data set applied, not the sensor\'s noise. The noise-term fit therefore puts everything into bias instability '
          'and rate random walk.',
          '* Conclusion: this public activity data set cannot calibrate the sensor models. That needs a static IMU log of an hour or '
          'more, recorded unfiltered on a vibration-isolated table (a task for a person with the hardware).']
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--path', help='the downloaded UCI HAR archive (default: download into the cache)')
    a = ap.parse_args(argv)
    o = run(a.path)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'results.json').write_text(json.dumps(o, indent=1))
    (OUT / 'README.md').write_text(to_markdown(o))
    print(to_markdown(o))


if __name__ == '__main__':
    main()
