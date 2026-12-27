"""Smartphone IMU recordings from the UCI Human Activity Recognition data set (real data, CC BY 4.0, not bundled).

Reyes-Ortiz, Anguita, Ghio, Oneto and Parra recorded 30 people wearing a Samsung Galaxy S II on the waist while walking,
climbing stairs, sitting, standing and lying, at 50 Hz. The published signals were noise-filtered (median filter and a 20 Hz
low-pass) and cut into 2.56 s windows with 50% overlap. :func:`load_uci_har` downloads the archive from the UCI repository
into a cache (pinned checksum) and returns the raw inertial windows; :func:`continuous_segments` stitches consecutive windows
of one person and activity back into continuous recordings, checking that their overlaps agree.

Limits that matter here: the filters remove the sensor's own high-frequency noise, and even lying still a person breathes,
so these recordings do not characterise IMU noise (see ``benchmarks/results/uci_har_imu/``). Use them for motion, not for
Allan-variance calibration.

Citation: Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). Human Activity Recognition Using
Smartphones [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K (CC BY 4.0).
Data card: ``docs/help/data_sources.md``.
"""
from __future__ import annotations

import hashlib
import io
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

__all__ = ['HAR_URL', 'HAR_SHA256', 'HAR_CITATION', 'ACTIVITIES', 'SIGNALS', 'load_uci_har', 'continuous_segments']

HAR_URL = 'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip'
HAR_SHA256 = 'c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031'
HAR_CITATION = ('Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). Human Activity Recognition Using '
                'Smartphones [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K (CC BY 4.0)')
ACTIVITIES = {1: 'WALKING', 2: 'WALKING_UPSTAIRS', 3: 'WALKING_DOWNSTAIRS', 4: 'SITTING', 5: 'STANDING', 6: 'LAYING'}
#: Signal groups: total acceleration (g), body acceleration (g, gravity removed by a 0.3 Hz filter), angular rate (rad/s).
SIGNALS = ('total_acc', 'body_acc', 'body_gyro')
RATE_HZ = 50.0


def _archive(path, cache_dir, download, verify):
    if path is None:
        root = Path(cache_dir) if cache_dir is not None else \
            Path(os.environ.get('QUANTUM_MIND_DATA', Path.home() / '.cache' / 'quantum_mind')) / 'uci_har'
        path = root / 'har.zip'
        if not path.exists():
            if not download:
                raise FileNotFoundError('%s is missing and download=False' % path)
            root.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(HAR_URL, timeout=600) as r:
                data = r.read()
            if verify and hashlib.sha256(data).hexdigest() != HAR_SHA256:
                raise ValueError('downloaded archive does not match the pinned checksum')
            path.write_bytes(data)
    path = Path(path)
    if verify:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        if h.hexdigest() != HAR_SHA256:
            raise ValueError('%s does not match the pinned checksum (pass verify=False for another copy)' % path)
    return path


def load_uci_har(split='train', path=None, cache_dir=None, download=True, verify=True, signals=SIGNALS):
    """Raw inertial windows of one split.

    Parameters
    ----------
    split : {'train', 'test'}
    path : str or pathlib.Path, optional
        The downloaded archive (outer zip). If omitted, the cache is used and the archive is downloaded if missing.
    signals : tuple of str, optional
        Which of :data:`SIGNALS` to load.

    Returns
    -------
    dict
        ``{signal: array (windows, 128, 3)}`` for each requested signal, ``activity`` (windows,) codes of :data:`ACTIVITIES`,
        ``subject`` (windows,), and ``rate_hz``.
    """
    if split not in ('train', 'test'):
        raise ValueError("split must be 'train' or 'test'")
    outer = zipfile.ZipFile(_archive(path, cache_dir, download, verify))
    names = outer.namelist()
    inner = zipfile.ZipFile(io.BytesIO(outer.read('UCI HAR Dataset.zip'))) if 'UCI HAR Dataset.zip' in names else outer
    base = 'UCI HAR Dataset/%s/' % split

    def table(name):
        return np.loadtxt(io.BytesIO(inner.read(base + name)), ndmin=2)

    out = {'activity': table('y_%s.txt' % split)[:, 0].astype(int), 'subject': table('subject_%s.txt' % split)[:, 0].astype(int),
           'rate_hz': RATE_HZ}
    for sig in signals:
        if sig not in SIGNALS:
            raise ValueError('unknown signal %r' % sig)
        out[sig] = np.stack([table('Inertial Signals/%s_%s_%s.txt' % (sig, ax, split)) for ax in 'xyz'], axis=-1)
    return out


def continuous_segments(data, activity, signal='body_gyro', min_windows=2, atol=1e-6):
    """Stitch 50%-overlapping windows of one person and activity into continuous recordings.

    Two neighbouring windows are joined only if they belong to the same person and activity and the second half of the first
    equals the first half of the second (within ``atol``).

    Returns
    -------
    list of (subject, numpy.ndarray)
        Each recording has shape (samples, 3).
    """
    code = activity if isinstance(activity, (int, np.integer)) else {v: k for k, v in ACTIVITIES.items()}[activity]
    x, y, s = data[signal], data['activity'], data['subject']
    half = x.shape[1] // 2
    segs, cur = [], [0]
    for k in range(len(x) - 1):
        joined = y[k] == y[k + 1] and s[k] == s[k + 1] and np.allclose(x[k, half:], x[k + 1, :half], atol=atol)
        if joined:
            cur.append(k + 1)
        else:
            segs.append(cur)
            cur = [k + 1]
    segs.append(cur)
    out = []
    for c in segs:
        if y[c[0]] == code and len(c) >= min_windows:
            out.append((int(s[c[0]]), np.concatenate([x[c[0]]] + [x[k, half:] for k in c[1:]], axis=0)))
    return out
