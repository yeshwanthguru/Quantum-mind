"""MultiWOZ loader and intent sequences (offline: a tiny fixture in the MultiWOZ 2.2 format)."""
import json
from pathlib import Path

import numpy as np
import pytest

from quantum_mind.data import multiwoz
from quantum_mind.data.multiwoz import TurnFeaturizer, intent_sequences, load_multiwoz

FIX = Path(__file__).parent / 'fixtures' / 'multiwoz'


def test_loader_keeps_user_turns_and_active_intents():
    d = load_multiwoz('train', path=FIX)
    assert len(d) == 3 and [len(x) for x in d] == [2, 3, 2]
    assert d[0][1]['intents'] == {'restaurant': 'book_restaurant'} and d[1][2]['intents'] == {}
    with pytest.raises(ValueError):
        load_multiwoz('validation', path=FIX)


def test_sequences_are_padded_and_labelled_by_the_last_turn():
    d = load_multiwoz('train', path=FIX)
    fz = TurnFeaturizer(n_features=2, n_hash=64).fit([u['utterance'] for x in d for u in x])
    x, y = intent_sequences(d, fz, T=3)
    assert x.shape == (6, 3, 2)                       # the 'thanks bye' turn has no intent and is skipped
    assert y.tolist() == [0, 0, 1, 1, 2, 2]
    assert np.all(x[0, :2] == 0) and np.any(x[0, 2] != 0)     # first turn: zero padding before it
    # the same words get the same features wherever they occur
    assert np.allclose(fz.transform(['yes please book it for two']), fz.transform(['yes please book it for two']))
    xs, _ = intent_sequences(d, fz, T=3, shuffle_context=True, rng=np.random.default_rng(0))
    assert np.allclose(xs[:, -1], x[:, -1])           # control keeps the last turn


def test_download_path_uses_the_cache(tmp_path, monkeypatch):
    calls = []

    class Resp:
        def __init__(self, data):
            self.data = data

        def read(self):
            return self.data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(url, timeout=0):
        calls.append(url)
        name = url.rsplit('/', 2)
        return Resp((FIX / name[-2] / name[-1]).read_bytes())

    monkeypatch.setattr(multiwoz.urllib.request, 'urlopen', fake_urlopen)
    d = load_multiwoz('test', cache_dir=tmp_path)
    assert len(calls) == 2 and multiwoz.MULTIWOZ_COMMIT in calls[0] and len(d) == 3
    load_multiwoz('test', cache_dir=tmp_path)
    assert len(calls) == 2                            # second call reads the cache
    with pytest.raises(FileNotFoundError):
        load_multiwoz('dev', cache_dir=tmp_path, download=False)
    json.loads((tmp_path / 'test' / 'dialogues_001.json').read_text())


def test_dialogue_benchmark_runs_on_the_fixture():
    import importlib.util
    spec = importlib.util.spec_from_file_location('dib', Path(__file__).parents[1] / 'benchmarks' / 'dialogue_intent_benchmark.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = mod.main(['--multiwoz', str(FIX), '--quick'])
    for cond in ('task', 'control'):
        rows = res[cond]['models']
        assert set(rows) >= {'COBRA', 'Bayes filter', 'Logistic reg. (flattened)'} and 'holm_p' in rows['Bayes filter']
