r"""Pilot-study tooling: from a CSV of answers to a Markdown report in one command.

The pilot study of the validation page (``docs/help/validation.md``) has two blocks per participant:

* **trust**: a robot hands over six objects with the fixed outcomes of
  :data:`~quantum_mind.applications.robotics.TRUST_PROTOCOL`; the participant is asked "Do you trust the robot?"
  only at the end (``end_only``) or also half-way (``also_midway``), between subjects;
* **order**: the two clarification questions of one :data:`~quantum_mind.applications.robotics.HRI_DOMAINS`
  domain in one of the two orders (``AB`` or ``BA``), counterbalanced.

CSV schema (one row per participant and block; see :data:`COLUMNS`)::

    participant_id,block,condition,domain,answer_1,answer_2,simulated
    p01,trust,also_midway,,1,0,false
    p01,order,AB,object_clarification,1,1,false

``answer_1`` and ``answer_2`` are 1 (yes) or 0 (no) in the order asked. For ``trust``, ``answer_1`` is the
half-way answer (empty for ``end_only``) and ``answer_2`` the final answer. For ``order``, ``answer_1``
answers the question asked first. ``simulated`` marks rows produced by :func:`simulate_pilot`; a report on
any simulated row says so in its title.

* :func:`load_pilot_csv` validates every row and reports *all* problems with their line numbers.
* :func:`analyse` fits the trust models (:class:`~quantum_mind.families.dynamics.OpenSystemBelief` against
  :class:`~quantum_mind.families.dynamics.MarkovBelief`) and the order models (quantum-like, Bayesian,
  anchoring), runs :func:`~quantum_mind.families.order_effects.qq_test`, estimates the question effect and the
  order effect with confidence intervals and permutation tests, compares cross-validated predictions of the
  quantum-like and classical models with paired permutation tests, and Holm-corrects all tests together.
* :func:`report_markdown` turns the results into a report; ``python -m quantum_mind.study report answers.csv``
  (or the ``quantum-mind-pilot`` command) does everything at once.
* :mod:`quantum_mind.study.console` is a local Wizard-of-Oz operator console that steps through the protocol,
  logs every event and writes answers in this schema (``quantum-mind-pilot console``).
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ['COLUMNS', 'PilotData', 'PilotDataError', 'load_pilot_csv', 'simulate_pilot', 'write_pilot_csv', 'analyse',
           'report_markdown']

#: Column name -> description of the pilot-study CSV.
COLUMNS = {
    'participant_id': 'non-identifying code, for example p01 (never a name or e-mail address)',
    'block': "'trust' or 'order'",
    'condition': "trust: 'end_only' or 'also_midway'; order: 'AB' or 'BA' (the order asked)",
    'domain': 'order: a key of HRI_DOMAINS; trust: empty',
    'answer_1': 'trust: half-way answer (empty for end_only); order: answer to the question asked first (1 yes, 0 no)',
    'answer_2': 'trust: final answer; order: answer to the question asked second (1 yes, 0 no)',
    'simulated': "'true' for simulated rows, 'false' for answers from people (optional, default false)",
}
REQUIRED = ('participant_id', 'block', 'condition', 'domain', 'answer_1', 'answer_2')
TRUST_CONDITIONS = ('end_only', 'also_midway')
ORDERS = ('AB', 'BA')


class PilotDataError(ValueError):
    """Raised when a pilot-study CSV does not follow the schema; ``problems`` lists every issue."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__('invalid pilot-study data:\n' + '\n'.join('  - ' + p for p in self.problems))


@dataclass
class PilotData:
    """Validated pilot-study answers.

    Attributes
    ----------
    trust : list of tuple
        ``(participant_id, condition, midway answer or None, final answer)``.
    order : list of tuple
        ``(participant_id, domain, order, first answer, second answer)``.
    simulated : bool
        True if any row is marked simulated.
    """
    trust: list = field(default_factory=list)
    order: list = field(default_factory=list)
    simulated: bool = False

    @property
    def participants(self):
        """Sorted participant codes."""
        return sorted({r[0] for r in self.trust} | {r[0] for r in self.order})

    def trust_counts(self):
        """Counts in the design format of the trust models: ``{'end_only': [yes, no], 'also_midway': [yy, yn, ny, nn]}``."""
        out = {'end_only': np.zeros(2, int), 'also_midway': np.zeros(4, int)}
        for _, cond, mid, end in self.trust:
            if cond == 'end_only':
                out[cond][1 - end] += 1
            else:
                out[cond][2 * (1 - mid) + (1 - end)] += 1
        return {k: v for k, v in out.items() if v.sum()}

    def domains(self):
        """Domains with order-block answers."""
        return sorted({r[1] for r in self.order})

    def order_counts(self, domain):
        """``{'AB': [yy, yn, ny, nn], 'BA': [...]}`` for one domain (answers in the order asked)."""
        out = {o: np.zeros(4, int) for o in ORDERS}
        for _, dom, order, a1, a2 in self.order:
            if dom == domain:
                out[order][2 * (1 - a1) + (1 - a2)] += 1
        return out


def _answer(value, line, name, problems, allow_empty=False):
    value = (value or '').strip()
    if value == '' and allow_empty:
        return None
    if value not in ('0', '1'):
        problems.append(f'line {line}: {name} must be 0 or 1, got {value!r}')
        return None
    return int(value)


def load_pilot_csv(path):
    """Read and validate a pilot-study CSV.

    Parameters
    ----------
    path : str or pathlib.Path

    Returns
    -------
    PilotData

    Raises
    ------
    PilotDataError
        Listing every problem found (missing columns, unknown values, missing or extra answers, duplicate
        blocks, a participant with more than one trust block).
    """
    from ..applications.robotics import HRI_DOMAINS
    problems, data, seen = [], PilotData(), set()
    with open(path, newline='', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise PilotDataError([f'missing column(s): {", ".join(missing)}'])
        for line, row in enumerate(reader, start=2):
            pid = (row['participant_id'] or '').strip()
            block, cond, dom = (row['block'] or '').strip(), (row['condition'] or '').strip(), (row['domain'] or '').strip()
            sim = (row.get('simulated') or 'false').strip().lower()
            if sim not in ('true', 'false'):
                problems.append(f'line {line}: simulated must be true or false, got {sim!r}')
            data.simulated |= sim == 'true'
            if not pid:
                problems.append(f'line {line}: participant_id is empty')
            elif '@' in pid or ' ' in pid:
                problems.append(f'line {line}: participant_id {pid!r} looks identifying; use a code such as p01')
            key = (pid, block, dom)
            if key in seen:
                problems.append(f'line {line}: duplicate {block} block for {pid}' + (f' in {dom}' if dom else ''))
            seen.add(key)
            if block == 'trust':
                if any(k[0] == pid and k[1] == 'trust' and k != key for k in seen):
                    problems.append(f'line {line}: {pid} has more than one trust block')
                if cond not in TRUST_CONDITIONS:
                    problems.append(f'line {line}: trust condition must be one of {TRUST_CONDITIONS}, got {cond!r}')
                    continue
                if dom:
                    problems.append(f'line {line}: domain must be empty for a trust block')
                mid = _answer(row['answer_1'], line, 'answer_1', problems, allow_empty=True)
                end = _answer(row['answer_2'], line, 'answer_2', problems)
                if cond == 'end_only' and mid is not None:
                    problems.append(f'line {line}: end_only has no half-way answer; leave answer_1 empty')
                if cond == 'also_midway' and mid is None and (row['answer_1'] or '').strip() == '':
                    problems.append(f'line {line}: also_midway needs the half-way answer in answer_1')
                if end is not None and (cond == 'end_only' or mid is not None):
                    data.trust.append((pid, cond, mid, end))
            elif block == 'order':
                if cond not in ORDERS:
                    problems.append(f'line {line}: order condition must be AB or BA, got {cond!r}')
                if dom not in HRI_DOMAINS:
                    problems.append(f'line {line}: unknown domain {dom!r} (one of {", ".join(HRI_DOMAINS)})')
                a1 = _answer(row['answer_1'], line, 'answer_1', problems)
                a2 = _answer(row['answer_2'], line, 'answer_2', problems)
                if cond in ORDERS and dom in HRI_DOMAINS and a1 is not None and a2 is not None:
                    data.order.append((pid, dom, cond, a1, a2))
            else:
                problems.append(f"line {line}: block must be 'trust' or 'order', got {block!r}")
    if problems:
        raise PilotDataError(problems)
    if not data.trust and not data.order:
        raise PilotDataError(['the file has no answers'])
    return data


def write_pilot_csv(rows, path):
    """Write rows (dicts with the :data:`COLUMNS` keys) as a pilot-study CSV."""
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(COLUMNS))
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in COLUMNS})


def simulate_pilot(n_participants=48, seed=0, trust_model=None, domains=None):
    """Simulated answers in the pilot-study schema (every row is marked ``simulated=true``).

    Trust answers come from ``trust_model`` (default: the open-system model of
    :data:`~quantum_mind.applications.robotics.TRUST_MODELS`); order answers from the quantum-like population of
    each domain (:func:`~quantum_mind.applications.robotics.domain_models`). Conditions and domains are
    assigned in rotation so the design is balanced.

    Returns
    -------
    list of dict
    """
    from ..applications.robotics import HRI_DOMAINS, TRUST_MODELS, TRUST_PROTOCOL, domain_models
    rng = np.random.default_rng(seed)
    trust_model = TRUST_MODELS['open_system'] if trust_model is None else trust_model
    domains = list(HRI_DOMAINS) if domains is None else list(domains)
    order_models = {d: domain_models(d)['QL'] for d in domains}
    rows = []
    for i in range(n_participants):
        pid = f'sim{i + 1:03d}'
        cond = TRUST_CONDITIONS[i % 2]
        p = trust_model.predict({cond: TRUST_PROTOCOL[cond]})[cond]
        k = rng.choice(len(p), p=p / p.sum())
        if cond == 'end_only':
            rows.append(dict(participant_id=pid, block='trust', condition=cond, domain='', answer_1='',
                             answer_2=int(k == 0), simulated='true'))
        else:
            rows.append(dict(participant_id=pid, block='trust', condition=cond, domain='', answer_1=int(k < 2),
                             answer_2=int(k % 2 == 0), simulated='true'))
        dom = domains[(i // 2) % len(domains)]
        order = ORDERS[(i // (2 * len(domains))) % 2]
        q = order_models[dom].predict([order])[order]
        k = rng.choice(4, p=q / q.sum())
        rows.append(dict(participant_id=pid, block='order', condition=order, domain=dom, answer_1=int(k < 2),
                         answer_2=int(k % 2 == 0), simulated='true'))
    return rows


# --------------------------------------------------------------------------------------------- analysis
def _two_proportions(y1, y0, n_perm=10000, rng=None):
    """Difference in yes rates with a Wald 95% CI and a permutation p-value."""
    y1, y0 = np.asarray(y1, float), np.asarray(y0, float)
    if len(y1) == 0 or len(y0) == 0:
        return None
    d = y1.mean() - y0.mean()
    se = math.sqrt(y1.mean() * (1 - y1.mean()) / len(y1) + y0.mean() * (1 - y0.mean()) / len(y0))
    rng = np.random.default_rng(0) if rng is None else rng
    pooled = np.concatenate([y1, y0])
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        hits += abs(pooled[:len(y1)].mean() - pooled[len(y1):].mean()) >= abs(d) - 1e-12
    return {'difference': float(d), 'ci95': (float(d - 1.96 * se), float(d + 1.96 * se)),
            'p_value': float((hits + 1) / (n_perm + 1)), 'n': (int(len(y1)), int(len(y0)))}


def _cv_probs(items, fit_fn, prob_fn, folds=5, seed=0):
    """Cross-validated predicted probabilities: fit on the other folds, predict each held-out item."""
    idx = np.random.default_rng(seed).permutation(len(items))
    out = np.empty(len(items))
    for f in range(folds):
        test = idx[f::folds]
        train = [items[i] for i in np.setdiff1d(idx, test)]
        model = fit_fn(train)
        for i in test:
            out[i] = prob_fn(model, items[i])
    return np.clip(out, 1e-6, 1 - 1e-6)


def _log_loss(y, p):
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def analyse(data, restarts=6, seed=0):
    """Fit the models, run the tests and correct for multiplicity.

    Parameters
    ----------
    data : PilotData
    restarts : int, optional
        Restarts per model fit.
    seed : int, optional

    Returns
    -------
    dict
        ``trust`` and ``order`` sections (fits, effects, tests) and ``tests`` (every p-value with its Holm-adjusted value).
    """
    from ..applications.robotics import TRUST_PROTOCOL
    from ..core import compare, fit
    from ..evaluation import holm_bonferroni, paired_permutation_test
    from ..families.dynamics import MarkovBelief, OpenSystemBelief
    from ..families.order_effects import AnchoringOrderModel, BayesOrderModel, QuantumOrderModel, RANK_STRUCTURES, qq_test
    rng = np.random.default_rng(seed)
    res, tests = {'n_participants': len(data.participants), 'simulated': data.simulated}, []
    # ---------------- trust block
    counts = data.trust_counts()
    if counts:
        design = {c: TRUST_PROTOCOL[c] for c in counts}
        fits = compare([OpenSystemBelief, MarkovBelief], counts, design, restarts=restarts, rng=rng)
        res['trust'] = {'counts': {k: v.tolist() for k, v in counts.items()},
                        'fits': [dict(model=type(f.model).__name__, loglik=f.loglik, k=f.k, bic=f.bic,
                                      params={k: round(v, 4) for k, v in f.model.params.items()}) for f in fits]}
        end = {c: [r[3] for r in data.trust if r[1] == c] for c in TRUST_CONDITIONS}
        eff = _two_proportions(end['also_midway'], end['end_only'], rng=rng)
        if eff:
            res['trust']['question_effect'] = eff
            tests.append(('trust: asking half-way changes the final answer', eff['p_value']))
        if len(data.trust) >= 10 and len(counts) == 2:
            items = [(r[1], r[2], r[3]) for r in data.trust]

            def fit_fn(cls):
                def f(train):
                    c = {'end_only': np.zeros(2), 'also_midway': np.zeros(4)}
                    for cond, mid, e in train:
                        c[cond][(1 - e) if cond == 'end_only' else 2 * (1 - mid) + (1 - e)] += 1
                    return fit(cls, c, design, restarts=restarts, rng=np.random.default_rng(seed)).model
                return f

            def prob(model, item):                    # P(final yes | condition, half-way answer)
                cond, mid, _ = item
                p = model.predict({cond: TRUST_PROTOCOL[cond]})[cond]
                if cond == 'end_only':
                    return p[0]
                pair = p[:2] if mid == 1 else p[2:]
                return pair[0] / max(pair.sum(), 1e-12)

            y = np.array([it[2] for it in items], float)
            pq = _cv_probs(items, fit_fn(OpenSystemBelief), prob, seed=seed)
            pc = _cv_probs(items, fit_fn(MarkovBelief), prob, seed=seed)
            t = paired_permutation_test(y, pq, pc, lambda yy, pp: float(np.mean(_log_loss(yy, pp))), rng=seed)
            res['trust']['cv_log_loss'] = {'OpenSystemBelief': float(_log_loss(y, pq).mean()),
                                           'MarkovBelief': float(_log_loss(y, pc).mean()), 'paired_test': t}
            tests.append(('trust: cross-validated log loss, open-system vs Markov', t['p_value']))
    # ---------------- order block
    res['order'] = {}
    for dom in data.domains():
        c = data.order_counts(dom)
        if min(c['AB'].sum(), c['BA'].sum()) == 0:
            res['order'][dom] = {'counts': {k: v.tolist() for k, v in c.items()}, 'note': 'both orders are needed'}
            continue
        q, z, p = qq_test(c)
        fits = compare([(QuantumOrderModel, {'structures': RANK_STRUCTURES}), BayesOrderModel, AnchoringOrderModel],
                       c, None, restarts=restarts, rng=rng)
        rows = [r for r in data.order if r[1] == dom]
        first_a = [r[3] for r in rows if r[2] == 'AB']          # A asked first
        second_a = [r[4] for r in rows if r[2] == 'BA']         # A asked second
        eff = _two_proportions(first_a, second_a, rng=rng)
        res['order'][dom] = {'counts': {k: v.tolist() for k, v in c.items()}, 'qq': {'q': q, 'z': z, 'p_value': p},
                             'fits': [dict(model=type(f.model).__name__, loglik=f.loglik, k=f.k, bic=f.bic) for f in fits],
                             'order_effect_A': eff}
        tests.append((f'order ({dom}): QQ equality', p))
        if eff:
            tests.append((f'order ({dom}): yes rate of A first vs second', eff['p_value']))
    if tests:
        adj = holm_bonferroni([t[1] for t in tests])['adjusted_p_values']
        res['tests'] = [{'hypothesis': h, 'p_value': float(p), 'holm_p': float(a)} for (h, p), a in zip(tests, adj)]
    else:
        res['tests'] = []
    return res


def _fmt(x, d=3):
    return f'{x:.{d}f}'


def report_markdown(res, source='answers'):
    """Markdown report of :func:`analyse` results."""
    title = '# Pilot-study report' + (' (SIMULATED DATA, not a study with people)' if res['simulated'] else '')
    L = [title, '', f'Source: `{source}` · participants: {res["n_participants"]}', '']
    if res['simulated']:
        L += ['> Every number below comes from simulated answers. It checks the pipeline; it is not evidence about people.', '']
    if 'trust' in res:
        t = res['trust']
        L += ['## Trust block', '', 'Counts (answers in the order asked, yes first): ' +
              '; '.join(f'{k} {v}' for k, v in t['counts'].items()), '',
              '| Model | log-likelihood | parameters | BIC |', '|---|---|---|---|']
        L += [f'| {f["model"]} | {_fmt(f["loglik"], 2)} | {f["k"]} | {_fmt(f["bic"], 2)} |' for f in t['fits']]
        if 'question_effect' in t:
            e = t['question_effect']
            L += ['', f'Question effect (final "yes" rate when also asked half-way minus end only): {_fmt(e["difference"])} '
                  f'(95% CI {_fmt(e["ci95"][0])} to {_fmt(e["ci95"][1])}; permutation p = {_fmt(e["p_value"], 4)}; '
                  f'n = {e["n"][0]} and {e["n"][1]}).']
        if 'cv_log_loss' in t:
            c = t['cv_log_loss']
            L += ['', f'Cross-validated log loss of the final answer: open-system {_fmt(c["OpenSystemBelief"])}, Markov '
                  f'{_fmt(c["MarkovBelief"])} (paired permutation p = {_fmt(c["paired_test"]["p_value"], 4)}).']
        L.append('')
    if res['order']:
        L += ['## Order block', '']
        for dom, o in res['order'].items():
            L += [f'### {dom}', '', 'Counts [yy, yn, ny, nn] in the order asked: ' +
                  '; '.join(f'{k} {v}' for k, v in o['counts'].items()), '']
            if 'note' in o:
                L += [o['note'], '']
                continue
            L += [f'QQ test: q = {_fmt(o["qq"]["q"])}, z = {_fmt(o["qq"]["z"], 2)}, p = {_fmt(o["qq"]["p_value"], 4)} '
                  '(a small p rejects every projective quantum-like model).', '',
                  '| Model | log-likelihood | parameters | BIC |', '|---|---|---|---|']
            L += [f'| {f["model"]} | {_fmt(f["loglik"], 2)} | {f["k"]} | {_fmt(f["bic"], 2)} |' for f in o['fits']]
            e = o['order_effect_A']
            if e:
                L += ['', f'Order effect on question A (yes rate asked first minus asked second): {_fmt(e["difference"])} '
                      f'(95% CI {_fmt(e["ci95"][0])} to {_fmt(e["ci95"][1])}; permutation p = {_fmt(e["p_value"], 4)}).']
            L.append('')
    L += ['## All tests, Holm-corrected', '', '| Hypothesis | p | Holm p |', '|---|---|---|']
    L += [f'| {t["hypothesis"]} | {_fmt(t["p_value"], 4)} | {_fmt(t["holm_p"], 4)} |' for t in res['tests']]
    L += ['', 'Report every result, including null results. A lower BIC or log loss for a quantum-like model is a '
          'statement about this data set, not a claim of quantum advantage.', '']
    return '\n'.join(L)


def main(argv=None):
    """Command line: ``report answers.csv [-o report.md]``, ``simulate [-n 48] [-o answers.csv]`` or ``console``."""
    import argparse
    import json
    ap = argparse.ArgumentParser(prog='quantum-mind-pilot', description='Pilot-study tooling.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('report', help='validate a CSV of answers and write a Markdown report')
    r.add_argument('csv')
    r.add_argument('-o', '--out', help='report path (default: print)')
    r.add_argument('--json', help='also write the raw results as JSON')
    s = sub.add_parser('simulate', help='write simulated answers in the schema')
    s.add_argument('-n', type=int, default=48)
    s.add_argument('--seed', type=int, default=0)
    s.add_argument('-o', '--out', default='simulated_pilot.csv')
    c = sub.add_parser('console', help='run the local Wizard-of-Oz operator console')
    c.add_argument('--log-dir', default='pilot_runs')
    c.add_argument('--port', type=int, default=8766)
    args = ap.parse_args(argv)
    if args.cmd == 'console':
        from .console import serve
        try:
            serve(args.log_dir, port=args.port)
        except (OSError, OverflowError) as e:
            print(f'cannot start the console on port {args.port} ({e}); choose another one with --port')
            return 2
        return 0
    if args.cmd == 'simulate':
        write_pilot_csv(simulate_pilot(args.n, args.seed), args.out)
        print(f'wrote {args.out} ({args.n} simulated participants)')
        return 0
    try:
        data = load_pilot_csv(args.csv)
    except PilotDataError as e:
        print(e)
        return 2
    except (OSError, UnicodeDecodeError) as e:
        print(f'cannot read {args.csv}: {e}')
        return 2
    res = analyse(data)
    text = report_markdown(res, Path(args.csv).name)
    if args.out:
        Path(args.out).write_text(text, encoding='utf-8')
        print(f'wrote {args.out}')
    else:
        print(text)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, default=float), encoding='utf-8')
    return 0
