"""MultiWOZ 2.2 task-oriented dialogues as intent sequences for belief filters (real data, not bundled).

MultiWOZ (Budzianowski et al., 2018; version 2.2 by Zang et al., 2020) is a corpus of about 10,000 written
dialogues between a tourist and a clerk in Cambridge, annotated with the user's active intent per service
(restaurant, hotel, train, ...). Licence: MIT (https://github.com/budzianowski/multiwoz). The corpus is not
bundled with this package; :func:`load_multiwoz` reads a local clone or downloads the JSON files of one split
from GitHub at a pinned commit into a cache directory.

:func:`intent_sequences` turns the user turns into the input of :class:`~quantum_mind.belief.COBRA`: each user
turn becomes a short feature vector (hashed bag of words, TF-IDF weighted and reduced by an SVD fitted on the
training turns), a sequence holds the last ``T`` user turns, and the label is the service of the last turn's
active intent. Many turns ("yes, please book it for 4 people") only make sense in context, which is the kind of
effect COBRA is meant to capture.

Data card: ``docs/data/multiwoz.md``.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path

import numpy as np

__all__ = ['MULTIWOZ_COMMIT', 'MULTIWOZ_CITATION', 'load_multiwoz', 'intent_sequences', 'TurnFeaturizer']

#: Commit of https://github.com/budzianowski/multiwoz that the loader downloads from.
MULTIWOZ_COMMIT = 'fe0c8e65cfcd8462bd33c86e35f21addc84ca82b'
MULTIWOZ_CITATION = ('Budzianowski, P., Wen, T.-H., Tseng, B.-H., Casanueva, I., Ultes, S., Ramadan, O., & Gasic, M. '
                     '(2018). MultiWOZ: A large-scale multi-domain Wizard-of-Oz dataset for task-oriented dialogue '
                     'modelling. EMNLP. Zang, X., Rastogi, A., Sunkara, S., Gupta, R., Zhang, J., & Chen, J. (2020). '
                     'MultiWOZ 2.2: A dialogue dataset with additional annotation corrections and state tracking '
                     'baselines. NLP for ConvAI workshop, ACL.')
_N_FILES = {'train': 17, 'dev': 2, 'test': 2}
_RAW = 'https://raw.githubusercontent.com/budzianowski/multiwoz/{commit}/data/MultiWOZ_2.2/{split}/dialogues_{i:03d}.json'


def _cache_dir(cache_dir):
    if cache_dir is not None:
        return Path(cache_dir)
    return Path(os.environ.get('QUANTUM_MIND_DATA', Path.home() / '.cache' / 'quantum_mind')) / 'multiwoz_2.2'


def load_multiwoz(split='train', path=None, cache_dir=None, download=True):
    """User turns of one MultiWOZ 2.2 split.

    Parameters
    ----------
    split : {'train', 'dev', 'test'}
    path : str or pathlib.Path, optional
        ``data/MultiWOZ_2.2`` of a local clone. If omitted, the cache is used and missing files are downloaded.
    cache_dir : str or pathlib.Path, optional
        Default ``$QUANTUM_MIND_DATA/multiwoz_2.2`` or ``~/.cache/quantum_mind/multiwoz_2.2``.
    download : bool, optional
        Download missing files from GitHub (pinned to :data:`MULTIWOZ_COMMIT`).

    Returns
    -------
    list of list of dict
        One list per dialogue of its user turns: ``{'utterance': str, 'intents': {service: active intent}}``.
    """
    if split not in _N_FILES:
        raise ValueError('split must be train, dev or test')
    files = []
    for i in range(1, _N_FILES[split] + 1):
        if path is not None:
            f = Path(path) / split / f'dialogues_{i:03d}.json'
        else:
            f = _cache_dir(cache_dir) / split / f'dialogues_{i:03d}.json'
            if not f.exists():
                if not download:
                    raise FileNotFoundError(f'{f} is missing and download=False')
                f.parent.mkdir(parents=True, exist_ok=True)
                url = _RAW.format(commit=MULTIWOZ_COMMIT, split=split, i=i)
                with urllib.request.urlopen(url, timeout=120) as r:
                    data = r.read()
                json.loads(data)                      # refuse to cache anything that is not JSON
                f.write_bytes(data)
        files.append(f)
    out = []
    for f in files:
        for dlg in json.loads(Path(f).read_text(encoding='utf-8')):
            turns = []
            for t in dlg['turns']:
                if t['speaker'] != 'USER':
                    continue
                intents = {fr['service']: fr['state']['active_intent'] for fr in t.get('frames', [])
                           if fr.get('state', {}).get('active_intent', 'NONE') != 'NONE'}
                turns.append({'utterance': t['utterance'], 'intents': intents})
            out.append(turns)
    return out


_TOKEN = re.compile(r"[a-z]+")


class TurnFeaturizer:
    """Hashed bag of words with TF-IDF weights, reduced to ``n_features`` dimensions by an SVD.

    Fitted on training utterances only; :meth:`transform` then maps any utterance to a vector whose components
    are standardised on the training set.
    """

    def __init__(self, n_features=4, n_hash=2048, seed=0):
        self.n_features, self.n_hash, self.seed = int(n_features), int(n_hash), int(seed)

    def _counts(self, texts):
        x = np.zeros((len(texts), self.n_hash))
        for i, t in enumerate(texts):
            for w in _TOKEN.findall(t.lower()):
                x[i, _stable_hash(w, self.n_hash)] += 1.0
        return x

    def fit(self, texts):
        x = self._counts(texts)
        df = (x > 0).sum(axis=0)
        self.idf = np.log((1 + len(texts)) / (1 + df)) + 1.0
        z = self._tfidf(x)
        self.mean = z.mean(axis=0)
        zc = z - self.mean
        evals, evecs = np.linalg.eigh(zc.T @ zc)              # principal axes (an SVD of zc, much faster here)
        self.components = evecs[:, ::-1][:, :self.n_features].T
        proj = (z - self.mean) @ self.components.T
        self.scale = proj.std(axis=0) + 1e-9
        return self

    def _tfidf(self, x):
        z = np.log1p(x) * self.idf
        return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)

    def transform(self, texts):
        z = self._tfidf(self._counts(texts))
        return ((z - self.mean) @ self.components.T) / self.scale


def _stable_hash(word, n):
    """Deterministic string hash (Python's own hash is salted per process)."""
    h = 2166136261
    for ch in word.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h % n


def intent_sequences(dialogues, featurizer, services=('restaurant', 'hotel', 'train', 'attraction'), T=4,
                     shuffle_context=False, rng=None):
    """Sequences of the last ``T`` user turns and the service of the last turn's active intent.

    Only turns whose active intents fall in exactly one of ``services`` are used as targets. Earlier turns are
    zero-padded at the start of a dialogue.

    Parameters
    ----------
    dialogues : list
        Output of :func:`load_multiwoz`.
    featurizer : TurnFeaturizer
        Fitted featurizer.
    services : tuple of str, optional
        Label set (the label is the index in this tuple).
    T : int, optional
        Turns per sequence.
    shuffle_context : bool, optional
        Control condition: replace the ``T - 1`` earlier turns with turns drawn at random from other sequences,
        which destroys the context while keeping the marginal distribution of the turns.
    rng : numpy.random.Generator, optional

    Returns
    -------
    x : numpy.ndarray
        Shape (N, T, n_features).
    y : numpy.ndarray
        Labels, shape (N,).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    feats = [featurizer.transform([t['utterance'] for t in d]) if d else np.zeros((0, featurizer.n_features))
             for d in dialogues]
    xs, ys = [], []
    for d, f in zip(dialogues, feats):
        for t, turn in enumerate(d):
            hit = [s for s in services if s in turn['intents']]
            if len(hit) != 1:
                continue
            seq = np.zeros((T, featurizer.n_features))
            lo = max(0, t - T + 1)
            seq[T - (t - lo + 1):] = f[lo:t + 1]
            xs.append(seq)
            ys.append(services.index(hit[0]))
    x, y = np.array(xs), np.array(ys, int)
    if shuffle_context and len(x):
        donors = rng.integers(0, len(x), size=(len(x), T - 1))
        x[:, :-1] = x[donors, np.arange(T - 1)[None, :]]
    return x, y
