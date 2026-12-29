"""Repeated guilt judgements from Yearsley and Pothos (2016), "Zeno's paradox in decision making" (real data, CC0).

940 online participants (424 and 516 in two experiments) read a crime story, judged the defendant innocent, then saw 12 pieces of
evidence that pointed increasingly to guilt. Between subjects, they were asked for a guilt judgement 1, 2, 3, 4, 6 or 12
times at equal spacing, the last after all the evidence. The quantum Zeno prediction is that more frequent judgements make
the switch to "guilty" less likely.

The data are in the public domain (CC0), so a derived table of one row per participant (experiment, number of judgements,
final judgement, whether all six comprehension questions were answered correctly, and every answer in order) is bundled
with the package, with the participants' mean rating of the strength of each piece of evidence (:data:`EVIDENCE_STRENGTH`).
:func:`load_zeno_judgements` reads it, or re-derives it from the original spreadsheets (pinned checksums), which
:func:`download_zeno_judgements` fetches from Zenodo.

Citation: Yearsley, J. M., & Pothos, E. M. (2016). Zeno's paradox in decision-making. Proceedings of the Royal Society B,
283, 20160291. https://doi.org/10.1098/rspb.2016.0291. Data: https://doi.org/10.5061/dryad.n0k69 (Zenodo record 5008603).
"""
from __future__ import annotations

import csv
import hashlib
import io
import os
import urllib.request
from pathlib import Path

import numpy as np

from .drapebot import read_xlsx

__all__ = ['ZENO_CITATION', 'ZENO_FILES', 'COMPREHENSION_KEY', 'load_zeno_judgements', 'derive_from_xlsx',
           'download_zeno_judgements', 'switch_counts', 'EVIDENCE_STRENGTH', 'EVIDENCE_RATING',
           'EVIDENCE_BLOCKS', 'path_counts', 'evidence_strength']

ZENO_CITATION = ("Yearsley, J. M., & Pothos, E. M. (2016). Zeno's paradox in decision-making. Proc. R. Soc. B, 283, 20160291. "
                 'Data: https://doi.org/10.5061/dryad.n0k69 (CC0)')
#: Original files on Zenodo (record 5008603) with their SHA-256.
ZENO_FILES = {
    1: ('https://zenodo.org/records/5008603/files/Experiment%201%20Data%20Set.xlsx?download=1',
        '82affdd40e263eaf0b8a858e856c6d61144165af0de417c0f581e54ead03d882'),
    2: ('https://zenodo.org/records/5008603/files/Experiment%202%20Data%20Set.xlsx?download=1',
        '2bc9965ffb1241fddbdcaa3ef7d0e32ac60fd08feffe2675d13e11093466cbd4'),
}
#: Correct answers to comprehension questions C1-C6, from the data set's read-me.
COMPREHENSION_KEY = ('2', '1', '1', '2', '1', '1')
#: Mean rated strength of the 12 pieces of evidence by spreadsheet column, D_1 to D_12. **The columns are in alphabetical order of the
#: evidence, not in the order in which people read it**; for the reading order use :data:`EVIDENCE_STRENGTH`.
EVIDENCE_RATING = {
    1: (3.6344, 4.0920, 4.5660, 4.5590, 4.6108, 4.3797, 6.1038, 5.6274, 6.0189, 4.8632, 4.4693, 6.4623),
    2: (3.3256, 3.9283, 4.4360, 4.1996, 4.3508, 4.2810, 5.9264, 5.4302, 5.7752, 4.7500, 4.3236, 6.0988),
}
#: Columns D_n of the four blocks in reading order (Table S1 of the article). The order within a block was random and was not recorded.
EVIDENCE_BLOCKS = ((5, 2, 3), (4, 8, 6), (7, 1, 9), (10, 11, 12))
#: Mean rated strength of the evidence in reading order: each piece has the mean of its block, as in the article.
EVIDENCE_STRENGTH = {e: tuple(sum(r[c - 1] for c in b) / 3 for b in EVIDENCE_BLOCKS for _ in b) for e, r in EVIDENCE_RATING.items()}
_BUNDLED = Path(__file__).with_name('zeno_judgements.csv')


def derive_from_xlsx(path, experiment):
    """One record per participant from an original spreadsheet.

    Returns
    -------
    list of dict
        ``experiment``, ``judgements`` (1, 2, 3, 4, 6 or 12), ``guilty`` (final judgement, 1 = guilty),
        ``comprehension`` (1 if all six comprehension answers are correct) and ``answers`` (tuple of all judgements in
        order, 1 = guilty).
    """
    rows = read_xlsx(path, 1)
    head = rows[0]
    J, F = head.index('Judgments'), head.index('Final J I')
    C = [head.index('C%d' % i) for i in range(1, 7)]
    G = [head.index('EG%d' % i) for i in range(1, 12)] + [F]
    out = []
    for r in rows[2:]:                                  # the second row repeats the question texts
        if r[J] is None or r[F] is None:
            continue
        step = 12 // int(float(r[J]))
        cells = [r[G[t - 1]] for t in range(step, 13, step)]
        if any(c is None for c in cells):
            raise ValueError('a participant has a missing judgement')
        out.append(dict(experiment=int(experiment), judgements=int(float(r[J])), guilty=int(str(r[F]).strip() == '1'),
                        comprehension=int(all(str(r[c]).strip() == k for c, k in zip(C, COMPREHENSION_KEY))),
                        answers=tuple(int(str(c).strip() == '1') for c in cells)))
    return out


def evidence_strength(path):
    """Mean rating of each of the 12 pieces of evidence in an original spreadsheet, by column (see :data:`EVIDENCE_RATING`)."""
    rows = read_xlsx(path, 1)
    cols = [i for i, h in enumerate(rows[0]) if h and str(h).replace('-', '_').startswith('D_')]
    keep = [r for r in rows[2:] if r[rows[0].index('Judgments')] is not None and r[rows[0].index('Final J I')] is not None]
    return tuple(float(np.mean([float(r[c]) for r in keep if r[c] is not None])) for c in cols)


def download_zeno_judgements(cache_dir=None, verify=True):
    """Download the two original spreadsheets into the cache and return their paths ``{experiment: path}``."""
    root = Path(cache_dir) if cache_dir is not None else \
        Path(os.environ.get('QUANTUM_MIND_DATA', Path.home() / '.cache' / 'quantum_mind')) / 'zeno_judgements'
    root.mkdir(parents=True, exist_ok=True)
    paths = {}
    for e, (url, sha) in ZENO_FILES.items():
        p = root / ('experiment_%d.xlsx' % e)
        if not p.exists():
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            if verify and hashlib.sha256(data).hexdigest() != sha:
                raise ValueError('experiment %d: downloaded file does not match the pinned checksum' % e)
            p.write_bytes(data)
        paths[e] = p
    return paths


def load_zeno_judgements(paths=None, comprehension_only=False, verify=True):
    """Participant records, from the bundled table or from the original spreadsheets.

    Parameters
    ----------
    paths : dict, optional
        ``{experiment: path to the original .xlsx}``; if omitted, the bundled table is read.
    comprehension_only : bool, optional
        Keep only participants who answered all comprehension questions correctly.
    verify : bool, optional
        Check the original files against :data:`ZENO_FILES`.

    Returns
    -------
    list of dict
        See :func:`derive_from_xlsx`.
    """
    if paths is None:
        with open(_BUNDLED, newline='') as f:
            recs = [{k: tuple(map(int, v)) if k == 'answers' else int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    else:
        recs = []
        for e, p in sorted(paths.items()):
            if verify and hashlib.sha256(Path(p).read_bytes()).hexdigest() != ZENO_FILES[int(e)][1]:
                raise ValueError('%s does not match the pinned checksum of experiment %s' % (p, e))
            recs += derive_from_xlsx(p, e)
    return [r for r in recs if r['comprehension']] if comprehension_only else recs


def switch_counts(records, experiment=None):
    """``{'J=<n>': [guilty, innocent]}`` counts, the data format of the judgement models in the dynamics family."""
    out: dict = {}
    for r in records:
        if experiment is not None and r['experiment'] != experiment:
            continue
        c = out.setdefault('J=%d' % r['judgements'], np.zeros(2))
        c[0 if r['guilty'] else 1] += 1
    return dict(sorted(out.items(), key=lambda kv: int(kv[0][2:])))


def path_counts(records, experiment=None):
    """``{(J, answers): number of people}``, the data format of :mod:`quantum_mind.families.dynamics.paths`."""
    out: dict = {}
    for r in records:
        if experiment is None or r['experiment'] == experiment:
            k = (r['judgements'], r['answers'])
            out[k] = out.get(k, 0) + 1
    return out


def to_csv(records):
    """The bundled table's text for a list of records."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=['experiment', 'judgements', 'guilty', 'comprehension', 'answers'], lineterminator='\n')
    w.writeheader()
    w.writerows(dict(r, answers=''.join(map(str, r['answers']))) for r in records)
    return buf.getvalue()
