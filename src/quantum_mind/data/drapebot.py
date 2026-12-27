"""Trust ratings from the Drapebot human-robot collaboration study (real data, CC BY 4.0, not bundled).

Rehm and Hald (2023) asked 20 workers to collaborate with a large industrial manipulator in two tasks (transport and
draping, counterbalanced) at one of two robot speeds (between subjects), and gave the 14-item Trust Perception Scale-HRI
(Schaefer, 2016; each item "what % of the time does the robot ...", 0 to 1) after each task. :func:`load_drapebot_trust`
downloads ``trustscores.xlsx`` from Zenodo (record 8224067, pinned checksum) into a cache and reads it with the standard
library.

What the file does **not** contain: which task each person did first, any repeated rating within a task, or binary
answers. The library's question-order, QQ-equality and trust-dynamics models therefore cannot be tested on it; it supports
classical comparisons (speed between subjects, task within subjects) and checks of the trust scale itself.

Data card: ``docs/help/data_sources.md``. Citation: Rehm, M., & Hald, K. (2023). Benchmark movement data set for trust
assessment in human robot collaboration [Data set]. Zenodo. https://doi.org/10.5281/zenodo.8224067
"""
from __future__ import annotations

import hashlib
import os
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

__all__ = ['DRAPEBOT_URL', 'DRAPEBOT_SHA256', 'DRAPEBOT_CITATION', 'TPS_ITEMS', 'REVERSED_ITEMS', 'read_xlsx',
           'reverse_scored', 'load_drapebot_trust']

DRAPEBOT_URL = 'https://zenodo.org/records/8224067/files/trustscores.xlsx?download=1'
DRAPEBOT_SHA256 = 'eb9c1188f190fae983292c35b555e629643026a35664a475dffc97d1a85f59d1'
DRAPEBOT_CITATION = ('Rehm, M., & Hald, K. (2023). Benchmark movement data set for trust assessment in human robot '
                     'collaboration [Data set]. Zenodo. https://doi.org/10.5281/zenodo.8224067 (CC BY 4.0)')
#: The 14 items of the Trust Perception Scale-HRI, in file order.
TPS_ITEMS = ('Function successfully', 'Act consistently', 'Communicate with people', 'Provide feedback', 'Malfunction',
             'Follow directions', 'Meet the needs of the mission', 'Perform exactly as instructed', 'Have errors',
             'Provide appropriate information', 'Unresponsive', 'Dependable', 'Reliable', 'Predictable')
#: Items scored in reverse when the scale total is computed (Schaefer, 2016).
REVERSED_ITEMS = ('Malfunction', 'Have errors', 'Unresponsive')
_NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def _col(ref):
    n = 0
    for ch in re.match(r'[A-Z]+', ref).group(0):
        n = 26 * n + ord(ch) - 64
    return n - 1


def read_xlsx(path, sheet=1):
    """Rows of one worksheet of an .xlsx file as lists of strings (``None`` for empty cells), standard library only."""
    with zipfile.ZipFile(path) as z:
        strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si', _NS):
                strings.append(''.join(t.text or '' for t in si.iter('{%s}t' % _NS['m'])))
        root = ET.fromstring(z.read('xl/worksheets/sheet%d.xml' % sheet))
    rows = []
    for r in root.findall('.//m:row', _NS):
        cells = {}
        for c in r.findall('m:c', _NS):
            v = c.find('m:v', _NS)
            if v is None:
                inline = c.find('m:is', _NS)
                val = None if inline is None else ''.join(t.text or '' for t in inline.iter('{%s}t' % _NS['m']))
            else:
                val = strings[int(v.text)] if c.get('t') == 's' else v.text
            cells[_col(c.get('r'))] = val
        rows.append([cells.get(i) for i in range(max(cells) + 1)] if cells else [])
    return rows


def reverse_scored(items):
    """Scale total with :data:`REVERSED_ITEMS` reversed (``1 - x``), the scoring of Schaefer (2016)."""
    items = np.asarray(items, float)
    rev = np.array([k in REVERSED_ITEMS for k in TPS_ITEMS])
    return float(np.where(rev, 1 - items, items).mean())


def _cache(cache_dir):
    if cache_dir is not None:
        return Path(cache_dir)
    return Path(os.environ.get('QUANTUM_MIND_DATA', Path.home() / '.cache' / 'quantum_mind')) / 'drapebot'


def load_drapebot_trust(path=None, cache_dir=None, download=True, verify=True):
    """Per-person, per-task trust ratings.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        A local copy of ``trustscores.xlsx``. If omitted, the cache is used and the file is downloaded if missing.
    cache_dir : str or pathlib.Path, optional
    download : bool, optional
    verify : bool, optional
        Check the SHA-256 of the file against :data:`DRAPEBOT_SHA256`.

    Returns
    -------
    list of dict
        One record per person and task: ``subject``, ``task`` ('Transport' or 'Draping'), ``speed`` ('Fast' or 'Slow'),
        ``items`` (array of the 14 item scores in :data:`TPS_ITEMS` order), ``score`` (the
        file's own trust score: the plain mean of the 14 items, with no item reversed), ``score_reverse_scored`` (the
        mean after reversing :data:`REVERSED_ITEMS`, as Schaefer, 2016, specifies) and ``age``, ``gender``.
    """
    if path is None:
        path = _cache(cache_dir) / 'trustscores.xlsx'
        if not path.exists():
            if not download:
                raise FileNotFoundError('%s is missing and download=False' % path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(DRAPEBOT_URL, timeout=120) as r:
                data = r.read()
            if verify and hashlib.sha256(data).hexdigest() != DRAPEBOT_SHA256:
                raise ValueError('downloaded file does not match the pinned checksum')
            path.write_bytes(data)
    path = Path(path)
    if verify and hashlib.sha256(path.read_bytes()).hexdigest() != DRAPEBOT_SHA256:
        raise ValueError('%s does not match the pinned checksum (pass verify=False for a modified copy)' % path)
    rows = read_xlsx(path, 1)
    header = [h.strip() if h else h for h in rows[0]]
    idx = {h: i for i, h in enumerate(header) if h}
    missing = [k for k in ('Subject', 'Transport.Speed', 'TrustScore', 'Task', *TPS_ITEMS) if k not in idx]
    if missing:
        raise ValueError('unexpected file layout, missing columns: %s' % missing)
    out = []
    for r in rows[1:]:
        if not r or r[idx['Subject']] in (None, ''):
            continue
        items = np.array([float(r[idx[k]]) for k in TPS_ITEMS])
        out.append(dict(subject=int(float(r[idx['Subject']])), task=str(r[idx['Task']]), speed=str(r[idx['Transport.Speed']]),
                        items=items, score=float(r[idx['TrustScore']]), score_reverse_scored=reverse_scored(items),
                        age=float(r[idx['Age']]) if 'Age' in idx else None,
                        gender=r[idx['Gender']] if 'Gender' in idx else None))
    return out
