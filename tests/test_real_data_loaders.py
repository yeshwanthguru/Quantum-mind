"""Drapebot trust and UCI HAR loaders, offline, on small files in the published formats."""
import io
import zipfile

import numpy as np
import pytest

from quantum_mind.data import drapebot, uci_har

NS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'


def _xlsx(path, rows):
    strings = sorted({v for r in rows for v in r if isinstance(v, str)})
    sst = ''.join('<si><t>%s</t></si>' % s for s in strings)
    body = []
    for i, r in enumerate(rows, 1):
        cells = []
        for j, v in enumerate(r):
            ref = '%s%d' % (chr(65 + j) if j < 26 else 'A' + chr(65 + j - 26), i)
            if isinstance(v, str):
                cells.append('<c r="%s" t="s"><v>%d</v></c>' % (ref, strings.index(v)))
            else:
                cells.append('<c r="%s"><v>%s</v></c>' % (ref, v))
        body.append('<row r="%d">%s</row>' % (i, ''.join(cells)))
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('xl/sharedStrings.xml', '<sst xmlns="%s">%s</sst>' % (NS, sst))
        z.writestr('xl/worksheets/sheet1.xml', '<worksheet xmlns="%s"><sheetData>%s</sheetData></worksheet>' % (NS, ''.join(body)))


def test_drapebot_loader_reads_the_published_layout_and_scores(tmp_path):
    header = ['Subject', 'Transport.Speed', 'Age', 'Gender', 'DominantHand', 'Height', *drapebot.TPS_ITEMS, 'TrustScore', 'Task']
    items = [1.0] * 14
    items[drapebot.TPS_ITEMS.index('Malfunction')] = 0.0
    rows = [header, [1, 'Slow', 20, 'Male', 'Left', 1.78, *items, float(np.mean(items)), 'Draping'],
            [1, 'Slow', 20, 'Male', 'Left', 1.78, *[0.5] * 14, 0.5, 'Transport']]
    p = tmp_path / 'trustscores.xlsx'
    _xlsx(p, rows)
    with pytest.raises(ValueError):
        drapebot.load_drapebot_trust(p)                     # checksum is pinned to the published file
    d = drapebot.load_drapebot_trust(p, verify=False)
    assert len(d) == 2 and d[0]['task'] == 'Draping' and d[0]['speed'] == 'Slow' and d[0]['items'].shape == (14,)
    # plain mean counts "Malfunction = 0" as low trust; reverse scoring counts it as full trust
    assert d[0]['score'] == pytest.approx(13 / 14)
    # reversed: Malfunction 0 -> 1, Have errors 1 -> 0, Unresponsive 1 -> 0, so 12 of 14
    assert d[0]['score_reverse_scored'] == pytest.approx(12 / 14)
    assert drapebot.reverse_scored([0.0 if k in drapebot.REVERSED_ITEMS else 1.0 for k in drapebot.TPS_ITEMS]) == 1.0
    with pytest.raises(FileNotFoundError):
        drapebot.load_drapebot_trust(cache_dir=tmp_path / 'empty', download=False)


def _har_zip(path, n=6):
    rng = np.random.default_rng(0)
    stream = rng.standard_normal(64 * (n + 1))
    windows = np.array([stream[64 * k:64 * k + 128] for k in range(n)])
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, 'w') as z:
        for split in ('train', 'test'):
            base = 'UCI HAR Dataset/%s/' % split
            z.writestr(base + 'y_%s.txt' % split, '\n'.join(['6'] * (n - 2) + ['1', '1']))
            z.writestr(base + 'subject_%s.txt' % split, '\n'.join(['1'] * n))
            for sig in uci_har.SIGNALS:
                for ax in 'xyz':
                    z.writestr(base + 'Inertial Signals/%s_%s_%s.txt' % (sig, ax, split),
                               '\n'.join(' '.join('%.8e' % v for v in w) for w in windows))
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('UCI HAR Dataset.zip', inner.getvalue())
    return stream


def test_uci_har_loader_and_stitching(tmp_path):
    p = tmp_path / 'har.zip'
    stream = _har_zip(p)
    d = uci_har.load_uci_har('train', path=p, verify=False)
    assert d['body_gyro'].shape == (6, 128, 3) and d['activity'].tolist() == [6, 6, 6, 6, 1, 1]
    segs = uci_har.continuous_segments(d, 'LAYING')
    assert len(segs) == 1 and segs[0][0] == 1
    assert np.allclose(segs[0][1][:, 0], stream[:64 * 5], atol=1e-6)     # four windows -> 5 x 64 samples, in order
    with pytest.raises(ValueError):
        uci_har.load_uci_har('val', path=p, verify=False)
    with pytest.raises(ValueError):
        uci_har.load_uci_har('train', path=p)                           # checksum is pinned


def test_drapebot_phase_annotations_become_trials(tmp_path):
    # frame, P01, P02 (P02's recording is shorter); P01 has a stray 'drop' before its first trial
    lab1 = ['drop'] * 2 + ['pick'] * 3 + ['transport'] * 2 + ['drop'] * 1 + ['return'] * 2 + ['pick'] * 2 + [None] * 2
    lab2 = ['pick'] * 4 + ['transport'] * 4 + ['drop'] * 2 + ['return'] * 2 + [None] * 2
    rows = [['Frame', 'P01', 'P02']] + [[k, a, b] for k, (a, b) in enumerate(zip(lab1, lab2))]
    rows = [[v for v in r if v is not None] if r[2] is None and r[1] is None else r for r in rows]
    p = tmp_path / 'sorted_transport.xlsx'
    _xlsx(p, [[c if c is not None else '' for c in r] for r in rows])
    with pytest.raises(ValueError):
        drapebot.load_drapebot_phases('Transport', p)                 # checksum is pinned
    with pytest.raises(ValueError):
        drapebot.load_drapebot_phases('Welding', p, verify=False)
    seg = drapebot.load_drapebot_phases('Transport', p, verify=False)
    assert seg[1][:2] == [('drop', 0, 1), ('pick', 2, 4)] and seg[2][0] == ('pick', 0, 3)
    tr = drapebot.trials(seg[1], 'Transport')
    assert len(tr) == 2                                                   # the stray 'drop' is not a trial
    assert tr[0]['pick'] == pytest.approx(3 / 60) and tr[0]['return'] == pytest.approx(2 / 60)
    assert tr[0]['total_s'] == pytest.approx(8 / 60) and np.isnan(tr[1]['transport'])    # the last trial is incomplete
    assert all(ph for ph, _, _ in seg[1] + seg[2])                        # empty cells are not phases
    assert seg[1][-1] == ('pick', 10, 11)
