"""Wizard-of-Oz operator console: session logic, logging, export and the local HTTP server."""
import json
import threading
import urllib.request

import pytest

from quantum_mind.study import load_pilot_csv
from quantum_mind.study.console import WizardSession, assign, make_server


def _run(session, trust=(1, 0), answers=(1, 0)):
    trust = list(trust)
    while session.current():
        step = session.current()
        if step['kind'] == 'handover':
            session.record()
        elif step['kind'] == 'trust':
            session.record(trust.pop(0) if session.condition == 'also_midway' or step['which'] == 'final' and len(trust) == 1
                           else trust.pop())
        else:
            session.record(answers[step['position'] - 1])


def test_session_follows_the_protocol_and_logs_every_event(tmp_path):
    log = tmp_path / 'events.jsonl'
    s = WizardSession('p01', 'also_midway', 'trust_handover', 'BA', log_path=log, clock=lambda: 0.0)
    kinds = [st['kind'] for st in s.steps]
    assert kinds == ['handover'] * 3 + ['trust'] + ['handover'] * 3 + ['trust', 'question', 'question']
    assert [st['outcome'] for st in s.steps if st['kind'] == 'handover'] == ['success', 'success', 'failure',
                                                                              'success', 'failure', 'success']
    assert s.steps[-2]['question'] == 'B'                     # BA: question B first
    with pytest.raises(ValueError):
        s.record(1)                                            # a hand-over takes no answer
    _run(s, trust=(1, 0), answers=(0, 1))
    assert s.done and s.current() is None
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e['event'] for e in events].count('handover') == 6 and events[-1]['event'] == 'finish'
    rows = s.to_rows()
    assert rows[0]['answer_1'] == 1 and rows[0]['answer_2'] == 0
    assert rows[1]['condition'] == 'BA' and (rows[1]['answer_1'], rows[1]['answer_2']) == (0, 1)
    with pytest.raises(RuntimeError):
        s.record()


def test_export_matches_the_pilot_schema(tmp_path):
    out = tmp_path / 'answers.csv'
    for i, cond in enumerate(('end_only', 'also_midway')):
        s = WizardSession(f'p0{i}', cond, 'object_clarification', 'AB')
        _run(s, trust=(1, 1))
        s.export(out)
    data = load_pilot_csv(out)
    assert len(data.participants) == 2 and not data.simulated
    assert data.trust_counts()['end_only'].tolist() == [1, 0]


def test_abort_note_and_validation(tmp_path):
    s = WizardSession('p09', 'end_only', 'preference_elicitation', 'AB', log_path=tmp_path / 'e.jsonl')
    s.note('participant asked to pause')
    s.abort('fire alarm')
    assert s.current() is None and s.aborted == 'fire alarm'
    with pytest.raises(RuntimeError):
        s.to_rows()
    with pytest.raises(ValueError):
        WizardSession('jane doe', 'end_only', 'trust_handover', 'AB')
    with pytest.raises(ValueError):
        WizardSession('p1', 'never', 'trust_handover', 'AB')


def test_assignment_is_balanced():
    combos = [tuple(assign(i).values()) for i in range(12)]
    assert len(set(combos)) == 12


def test_server_is_local_only_and_runs_a_session(tmp_path):
    with pytest.raises(ValueError):
        make_server(tmp_path, host='0.0.0.0')
    server = make_server(tmp_path, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{port}'

    def call(path, body=None):
        req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())

    try:
        assert '<title>' in urllib.request.urlopen(base + '/').read().decode()
        sug = call('/api/suggest')
        st = call('/api/start', {'participant_id': sug['participant_id'], 'condition': 'end_only',
                                 'domain': sug['domain'], 'order': 'AB'})
        while st['current']:
            st = call('/api/record', {'answer': None if st['current']['kind'] == 'handover' else 1})
        assert st['done']
        assert load_pilot_csv(tmp_path / 'answers.csv').participants == [sug['participant_id']]
        with pytest.raises(urllib.error.HTTPError):            # same code twice is refused
            call('/api/start', {'participant_id': sug['participant_id'], 'condition': 'end_only',
                                'domain': sug['domain'], 'order': 'AB'})
    finally:
        server.shutdown()
        server.server_close()
