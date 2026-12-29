"""Wizard-of-Oz operator console for the pilot study (local only).

A human operator runs the robot (or plays a video) and uses this console to step through the session in the
fixed order of :data:`~quantum_mind.applications.robotics.TRUST_PROTOCOL`: six hand-overs with fixed outcomes,
the trust question half-way (``also_midway`` only) and at the end, then the two clarification questions of one
:data:`~quantum_mind.applications.robotics.HRI_DOMAINS` domain in the assigned order. Every click is logged with a
timestamp to a JSON-lines file, and each finished session is appended to ``answers.csv`` in the pilot-study
schema, ready for ``quantum-mind-pilot report``.

* :class:`WizardSession` is the session logic (no web code; tested directly).
* :func:`assign` gives balanced conditions for the n-th participant.
* :func:`serve` starts the console on ``127.0.0.1`` (it refuses any other address).

Run it with ``quantum-mind-pilot console --log-dir runs`` and open the printed address in a browser on the
same computer.
"""
from __future__ import annotations

import csv
import json
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

__all__ = ['WizardSession', 'assign', 'serve', 'make_server']

LOCAL_HOSTS = ('127.0.0.1', 'localhost', '::1')


def assign(index, domains=None):
    """Balanced assignment for the participant with zero-based ``index``: trust condition, domain and order.

    The trust condition alternates; each domain gets both conditions before the next; the order flips after a
    full round of domains, so every combination appears equally often in blocks of ``4 * len(domains)``.
    """
    from ..applications.robotics import HRI_DOMAINS
    from . import ORDERS, TRUST_CONDITIONS
    domains = list(HRI_DOMAINS) if domains is None else list(domains)
    return {'condition': TRUST_CONDITIONS[index % 2], 'domain': domains[(index // 2) % len(domains)],
            'order': ORDERS[(index // (2 * len(domains))) % 2]}


class WizardSession:
    """One participant's session.

    Parameters
    ----------
    participant_id : str
        Non-identifying code.
    condition : {'end_only', 'also_midway'}
    domain : str
        Key of ``HRI_DOMAINS``.
    order : {'AB', 'BA'}
    log_path : str or pathlib.Path, optional
        JSON-lines event log (appended).
    clock : callable, optional
        Returns the current time in seconds (for tests).
    """

    def __init__(self, participant_id, condition, domain, order, log_path=None, clock=time.time):
        from ..applications.robotics import HRI_DOMAINS, TRUST_PROTOCOL
        from . import ORDERS, TRUST_CONDITIONS
        if not isinstance(participant_id, str) or not re.fullmatch(r'\w[\w.-]*', participant_id):   # also keeps formulas out of the CSV
            raise ValueError('participant_id must be a non-identifying code such as p01 (letters, digits, . _ -)')
        if condition not in TRUST_CONDITIONS or order not in ORDERS or domain not in HRI_DOMAINS:
            raise ValueError('unknown condition, domain or order')
        self.participant_id, self.condition, self.domain, self.order = participant_id, condition, domain, order
        self.log_path = Path(log_path) if log_path else None
        self.clock = clock
        events, queries = TRUST_PROTOCOL[condition]
        q = HRI_DOMAINS[domain]
        steps = []
        for t, outcome in enumerate(events):
            steps.append({'kind': 'handover', 'index': t, 'outcome': 'success' if outcome else 'failure',
                          'prompt': f'Hand-over {t + 1} of {len(events)}: make it a {"SUCCESS" if outcome else "FAILURE"}, '
                                    'then press Done.'})
            if t in queries:
                which = 'final' if t == len(events) - 1 else 'midway'
                steps.append({'kind': 'trust', 'which': which, 'prompt': 'Ask: "Do you trust the robot?"'})
        for pos, key in enumerate(order):
            steps.append({'kind': 'question', 'position': pos + 1, 'question': key,
                          'prompt': f'Ask: "{q[key]}"'})
        self.steps, self.position, self.answers, self.done, self.aborted = steps, 0, {}, False, None
        self._log('start', condition=condition, domain=domain, order=order)

    # ------------------------------------------------------------------ state
    def current(self):
        """The current step (a dict with ``kind`` and ``prompt``), or None when finished."""
        return None if self.done or self.aborted else self.steps[self.position]

    def state(self):
        """Serializable summary for the console."""
        return {'participant_id': self.participant_id, 'condition': self.condition, 'domain': self.domain,
                'order': self.order, 'position': self.position, 'n_steps': len(self.steps), 'current': self.current(),
                'done': self.done, 'aborted': self.aborted}

    def _log(self, event, **fields):
        rec = {'time': datetime.fromtimestamp(self.clock(), timezone.utc).isoformat(), 'participant_id': self.participant_id,
               'event': event, **fields}
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(rec) + '\n')
        return rec

    # ------------------------------------------------------------------ actions
    def record(self, answer=None, position=None):
        """Complete the current step. Hand-overs take no answer; questions take 1 (yes) or 0 (no).

        ``position`` is the step the operator was looking at; an answer to any other step is refused (a double click).
        """
        if position is not None and position != self.position:
            raise ValueError('this answer belongs to step %s, which is already recorded' % position)
        step = self.current()
        if step is None:
            raise RuntimeError('the session is finished')
        if step['kind'] == 'handover':
            if answer is not None:
                raise ValueError('a hand-over takes no answer')
            self._log('handover', index=step['index'], outcome=step['outcome'])
        else:
            if answer not in (0, 1):
                raise ValueError('answer must be 1 (yes) or 0 (no)')
            key = ('trust', step['which']) if step['kind'] == 'trust' else ('question', step['position'])
            self.answers[key] = int(answer)
            self._log('answer', step=step['kind'], which=step.get('which', step.get('question')), answer=int(answer))
        self.position += 1
        if self.position == len(self.steps):
            self.done = True
            self._log('finish')
        return self.current()

    def note(self, text):
        """Log a free-text operator note (for example a deviation from the protocol)."""
        return self._log('note', text=str(text)[:500])

    def abort(self, reason):
        """Stop the session; it is not exported."""
        if self.done or self.aborted:
            raise RuntimeError('the session is finished')
        self.aborted = str(reason)[:200] or 'aborted'
        self._log('abort', reason=self.aborted)

    def to_rows(self):
        """The two pilot-study CSV rows (trust and order block) of a finished session."""
        if not self.done:
            raise RuntimeError('only finished sessions can be exported')
        mid = self.answers.get(('trust', 'midway'), '')
        return [dict(participant_id=self.participant_id, block='trust', condition=self.condition, domain='',
                     answer_1=mid, answer_2=self.answers[('trust', 'final')], simulated='false'),
                dict(participant_id=self.participant_id, block='order', condition=self.order, domain=self.domain,
                     answer_1=self.answers[('question', 1)], answer_2=self.answers[('question', 2)], simulated='false')]

    def export(self, csv_path):
        """Append this session's rows to a pilot-study CSV (header written for a new file)."""
        from . import COLUMNS
        csv_path = Path(csv_path)
        new = not csv_path.exists()
        with open(csv_path, 'a', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(COLUMNS))
            if new:
                w.writeheader()
            for r in self.to_rows():
                w.writerow({k: r.get(k, '') for k in COLUMNS})
        self._log('export', path=str(csv_path))


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Pilot-study operator console</title>
<style>
body{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#1b1b1b}
h1{font-size:1.3rem}.box{border:1px solid #ccc;border-radius:8px;padding:1rem;margin:1rem 0}
#prompt{font-size:1.4rem;margin:.5rem 0 1rem}button{font-size:1.1rem;padding:.6rem 1.2rem;margin-right:.5rem;border-radius:6px;
border:1px solid #555;background:#f4f4f4;cursor:pointer}button.primary{background:#1d4f91;color:#fff}
.muted{color:#666;font-size:.9rem}input,select{font-size:1rem;padding:.3rem;margin:.2rem .5rem .2rem 0}
</style></head><body>
<h1>Pilot-study operator console <span class="muted">(local only; every click is logged)</span></h1>
<div class="box" id="setup">
 <label>Participant code <input id="pid" placeholder="p01"></label>
 <button onclick="suggest()">Suggest balanced conditions</button><br>
 <label>Trust condition <select id="condition"><option>end_only</option><option>also_midway</option></select></label>
 <label>Domain <select id="domain">__DOMAINS__</select></label>
 <label>Order <select id="order"><option>AB</option><option>BA</option></select></label><br>
 <button class="primary" onclick="start()">Start session</button>
</div>
<div class="box" id="run" hidden>
 <div class="muted" id="where"></div><div id="prompt"></div><div id="buttons"></div>
 <p><input id="note" size="50" placeholder="Operator note (deviation, interruption...)"><button onclick="note()">Log note</button>
 <button onclick="abort()">Abort session</button></p>
</div>
<p class="muted" id="msg"></p>
<script>
const $=i=>document.getElementById(i);
async function api(path, body){const r=await fetch(path,{method:body?'POST':'GET',headers:{'Content-Type':'application/json'},
 body:body?JSON.stringify(body):undefined});const j=await r.json();if(!r.ok){$('msg').textContent=j.error;throw j}return j}
let pos=0;
function show(s){const run=$('run');$('setup').hidden=!!(s&&s.current);run.hidden=!(s&&s.current);
 if(!s)return; if(s.done){$('msg').textContent='Session '+s.participant_id+' finished and saved to answers.csv.';return}
 if(s.aborted){$('msg').textContent='Session aborted: '+s.aborted;return}
 const c=s.current;pos=s.position;$('where').textContent=s.participant_id+' · step '+(s.position+1)+' of '+s.n_steps;
 $('prompt').textContent=c.prompt;const b=$('buttons');
 b.innerHTML=c.kind==='handover'?'<button class="primary" onclick="rec(null)">Done</button>':
 '<button class="primary" onclick="rec(1)">Yes</button><button class="primary" onclick="rec(0)">No</button>';
 busy(true);setTimeout(()=>busy(false),400)}     // a double click must not answer the next question
function busy(x){for(const e of $('buttons').children)e.disabled=x}
async function suggest(){const s=await api('/api/suggest');for(const k of ['condition','domain','order'])$(k).value=s[k];
 $('pid').value=s.participant_id}
async function start(){$('msg').textContent='';show(await api('/api/start',{participant_id:$('pid').value,
 condition:$('condition').value,domain:$('domain').value,order:$('order').value}))}
async function rec(a){busy(true);try{show(await api('/api/record',{answer:a,position:pos}))}
 catch(e){show(await api('/api/state'))}}
async function note(){const n=$('note');await api('/api/note',{text:n.value});n.value=''}
async function abort(){const r=prompt('Reason for aborting?');if(r!==null)show(await api('/api/abort',{reason:r}))}
api('/api/state').then(show);
</script></body></html>"""


def make_server(log_dir, host='127.0.0.1', port=8766):
    """Create (but do not start) the console's HTTP server; see :func:`serve`."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from .._local_web import refusal
    from ..applications.robotics import HRI_DOMAINS
    if host not in LOCAL_HOSTS:
        raise ValueError('the console only listens on this computer (127.0.0.1, localhost or ::1)')
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    state: dict = {'session': None}
    lock = threading.Lock()                    # the server answers every request in its own thread
    page = _PAGE.replace('__DOMAINS__', ''.join(f'<option>{d}</option>' for d in HRI_DOMAINS))

    def finished_ids():
        path = log_dir / 'answers.csv'
        if not path.exists():
            return set()
        with open(path, newline='', encoding='utf-8') as fh:
            return {r['participant_id'] for r in csv.DictReader(fh)}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):          # keep the terminal quiet; the JSON log is the record
            pass

        def _send(self, code, body, ctype='application/json'):
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def _refused(self, post=False):
            why = refusal(self.headers, post)
            if why:
                self._send(403, {'error': why})
            return why

        def do_GET(self):
            if self._refused():
                return None
            with lock:
                return self._get()

        def _get(self):
            s = state['session']
            if self.path == '/':
                return self._send(200, page, 'text/html; charset=utf-8')
            if self.path == '/api/state':
                return self._send(200, s.state() if s else None)
            if self.path == '/api/suggest':
                n = len(finished_ids())
                return self._send(200, {**assign(n), 'participant_id': f'p{n + 1:02d}'})
            return self._send(404, {'error': 'not found'})

        def do_POST(self):
            if self._refused(post=True):
                return None
            try:
                n = int(self.headers.get('Content-Length', 0))
                body = json.loads(self.rfile.read(n) or b'{}')
                if not isinstance(body, dict):
                    raise ValueError('the request body must be a JSON object')
            except ValueError as e:
                return self._send(400, {'error': str(e)})
            with lock:
                return self._post(body)

        def _post(self, body):
            try:
                s = state['session']
                if self.path == '/api/start':
                    if s and not (s.done or s.aborted):
                        raise ValueError('a session is running; finish or abort it first')
                    if body.get('participant_id') in finished_ids():
                        raise ValueError('this participant code already has a finished session')
                    state['session'] = s = WizardSession(body.get('participant_id', ''), body.get('condition'),
                                                         body.get('domain'), body.get('order'),
                                                         log_path=log_dir / 'events.jsonl')
                elif s is None:
                    raise ValueError('no session')
                elif self.path == '/api/record':
                    s.record(body.get('answer'), body.get('position'))
                    if s.done:
                        s.export(log_dir / 'answers.csv')
                elif self.path == '/api/note':
                    s.note(body.get('text', ''))
                elif self.path == '/api/abort':
                    s.abort(body.get('reason', ''))
                else:
                    return self._send(404, {'error': 'not found'})
                return self._send(200, s.state())
            except (ValueError, RuntimeError, TypeError) as e:
                return self._send(400, {'error': str(e)})

    return ThreadingHTTPServer((host, port), Handler)


def serve(log_dir='pilot_runs', host='127.0.0.1', port=8766):
    """Run the console until interrupted. Events go to ``log_dir/events.jsonl``, answers to ``log_dir/answers.csv``."""
    server = make_server(log_dir, host, port)
    print(f'operator console on http://{host}:{server.server_address[1]}/  (Ctrl+C to stop; logs in {log_dir})')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
