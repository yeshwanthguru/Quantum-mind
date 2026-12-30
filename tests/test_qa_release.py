"""Defects found in the release check of 3.2.0. Each test reproduces one of them, or guards a line that no other test covered."""
import http.server
import importlib
import json
import signal
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from quantum_mind.applications.calibration import AdaptiveConformalSets
from quantum_mind.applications.questioning import IndependentAnswerModel, QuestionPlanner
from quantum_mind.applications.reactive_asking import ReactiveQuestion
from quantum_mind.belief import COBRA, GaussianBayesFilter, min_cost_action
from quantum_mind.chat import ChatError, ChatSession, OllamaBackend, ScriptedBackend
from quantum_mind.chat.cli import command, main as chat_main
from quantum_mind.core import fit
from quantum_mind.embodied import ControlRuntime, DynamixelMotor, SafetyLayer, SerialStandIn, SimulatedHardware
from quantum_mind.embodied import dynamixel
from quantum_mind.embodied.brain import Mode, ollama_generate
from quantum_mind.embodied.runtime import SafetyLimits
from quantum_mind.evaluation.metrics import brier_score
from quantum_mind.evaluation.statistics import holm_bonferroni, paired_permutation_test
from quantum_mind.families.order_effects import BayesOrderModel, qq_test
from quantum_mind.study import main as pilot_main
from quantum_mind.study.console import WizardSession, make_server

NAN = float('nan')
COST = [[0, 6, 10], [1.5, 0, 0], [.8, .8, .8]]                          # hand over, wait, ask


def pd(target, theta, omega):
    return float(np.clip(3.0 * (target - theta) - 0.8 * omega, -1, 1))


# ------------------------------------------------------------------------------------------------ stopping the motor
class HookedLine(SerialStandIn):
    """Calls ``hook`` just before (or just after) the n-th packet reaches the servo, as a signal handler could."""
    hook, at, after, count = None, None, False, 0

    def write(self, data):
        self.count += 1
        fire = self.hook is not None and self.count == self.at
        if fire and not self.after:
            hook, self.hook = self.hook, None
            hook()
        n = super().write(data)
        if fire and self.after:
            hook, self.hook = self.hook, None
            hook()
        return n


@pytest.mark.parametrize('after', [False, True])
@pytest.mark.parametrize('packet', range(1, 8))
def test_a_stop_inside_any_packet_of_the_start_up_wins(packet, after):
    port = HookedLine()
    motor = DynamixelMotor(port, accel=port.accel, timeout=0.002)
    port.hook, port.at, port.after = motor.stop, packet, after
    for _ in range(5):
        motor.write(0.5)
    assert port.regs['torque_enable'] == 0 and motor.halted and not motor.torque and motor.stop_confirmed
    assert motor.enable() and not motor.halted                         # a person can enable it again
    motor.write(0.5)
    assert port.regs['torque_enable'] == 1 and port.regs['goal_pwm'] > 0


def test_enable_refuses_when_the_motor_was_stopped_since():
    port = SerialStandIn()
    motor = DynamixelMotor(port, accel=port.accel)
    seen = motor.stop_count
    motor.stop()
    assert motor.enable(since=seen) is False and port.regs['torque_enable'] == 0


class SlowLine(SerialStandIn):
    def write(self, data):
        time.sleep(0.0005)
        return super().write(data)


def test_stop_from_another_thread_while_the_runtime_starts():
    for k in range(15):
        port = SlowLine()
        motor = DynamixelMotor(port, accel=port.accel)
        rt = ControlRuntime(motor, pd, dt=0.01, realtime=True)
        entered = threading.Event()
        read = motor.read
        motor.read = lambda read=read, entered=entered: (entered.set(), read())[1]
        t = threading.Thread(target=rt.run, args=(8, {0: 0.8}))
        t.start()
        assert entered.wait(5)
        time.sleep(k * 0.0004)
        motor.stop()
        time.sleep(0.015)
        driven = port.regs['torque_enable']
        t.join()
        assert not driven and rt.safety.latched and rt.mode == Mode.SAFE_STOP


@pytest.mark.skipif(not hasattr(signal, 'setitimer'), reason='needs POSIX timers')
def test_stop_from_a_signal_handler():
    old = signal.getsignal(signal.SIGALRM)
    try:
        for k in range(15):
            port = SlowLine()
            motor = DynamixelMotor(port, accel=port.accel, timeout=0.005)
            signal.signal(signal.SIGALRM, lambda *_, motor=motor: motor.stop())
            signal.setitimer(signal.ITIMER_REAL, 0.0005 + k * 0.0004)
            end = time.monotonic() + 0.02
            while time.monotonic() < end:
                motor.write(0.5)
            assert motor.stop_count == 1 and port.regs['torque_enable'] == 0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


class HalfDuplexLine(SerialStandIn):
    """One shared wire in simulated time: a reply comes 0.3 ms after its packet, and whatever is sent before it has arrived is lost.

    That collisions lose the packet is an assumption about the bus; it is the unfavourable case.
    """
    now, due, pending, collisions = 0.0, 0.0, b'', 0

    def monotonic(self):
        return self.now

    def _arrive(self):
        if self.pending and self.now >= self.due:
            self.out, self.pending = self.out + self.pending, b''

    def write(self, data):
        self._arrive()
        if self.pending:
            self.collisions += 1
            return len(data)
        before, self.out = self.out, bytearray()
        super().write(data)
        self.out, self.pending, self.due = before, bytes(self.out), self.now + 3e-4
        return len(data)

    def reset_input_buffer(self):
        self._arrive()
        super().reset_input_buffer()

    def read(self, n=1):
        self._arrive()
        if not self.out:
            self.now += 1e-4
        return super().read(n)


class InstantLine(HalfDuplexLine):
    """Replies at once, in simulated time."""

    def write(self, data):
        return SerialStandIn.write(self, data)


def stop_at_line(line, action, n, monkeypatch):
    """Run ``action`` and stop at its ``n``-th line in the driver (never if None). Returns the port, the motor and the number of lines.

    Pure functions on bytes are not entered: a stop inside them is the same as a stop at the line that calls them.
    """
    port = line()
    monkeypatch.setattr(dynamixel, 'time', port)                      # no wall clock: a slow computer cannot change the result
    motor = DynamixelMotor(port, accel=port.accel, timeout=0.005)
    if action != 'first write':
        motor.write(0.5)
        assert port.regs['torque_enable'] == 1
    if action == 'enable':
        motor.stop()
    lines = 0

    def trace(frame, event, arg):
        nonlocal lines
        code = frame.f_code
        if not code.co_filename.endswith('dynamixel.py') or code.co_name in ('crc16', '_stuff', '_unstuff', '_le'):
            return None
        if event == 'line':
            if lines == n:
                motor.stop()                                          # tracing is off inside the trace function, so this runs once
                assert motor.stop_confirmed and port.regs['torque_enable'] == 0, 'stop() returned with the torque on (line event %d)' % n
            lines += 1
        return trace

    old = sys.gettrace()
    sys.settrace(trace)
    try:
        dict(read=motor.read, enable=motor.enable).get(action, lambda: motor.write(0.5))()
    finally:
        sys.settrace(old)
    return port, motor, lines


@pytest.mark.parametrize('line', [InstantLine, HalfDuplexLine])
@pytest.mark.parametrize('action', ['first write', 'steady write', 'read', 'enable'])
def test_stop_at_every_line(line, action, monkeypatch):
    """A signal handler can run between any two lines. Stop at each line in turn that the action executes."""
    port, motor, total = stop_at_line(line, action, None, monkeypatch)
    assert total > 50 and port.regs['torque_enable'] == 1 and motor.errors == 0
    collisions = 0
    for n in range(action == 'enable', total):                        # before its first line, the stop simply came before enable()
        port, motor, lines = stop_at_line(line, action, n, monkeypatch)
        assert lines > n and motor.stop_count == (2 if action == 'enable' else 1), 'no stop at line event %d' % n
        motor.write(0.5)
        assert port.regs['torque_enable'] == 0, 'torque is on after a stop at line event %d' % n
        collisions += port.collisions
    assert (collisions > 0) == (line is HalfDuplexLine)


def test_a_late_reply_does_not_confirm_a_stop():
    """The torque-off packet is lost every time, and each time another packet's acknowledgement arrives instead."""
    class Deaf(SerialStandIn):
        deaf = False

        def write(self, data):
            if self.deaf:
                self._reply()
                return len(data)
            return super().write(data)

    port = Deaf()
    motor = DynamixelMotor(port, accel=port.accel)
    motor.write(0.5)
    port.deaf = True
    motor.stop()
    assert port.regs['torque_enable'] == 1 and not motor.stop_confirmed


@pytest.mark.parametrize('earlier', ['read of one byte', 'check of the last stop'])
def test_the_reply_to_an_earlier_read_does_not_confirm_a_stop(earlier):
    """All packets of the stop are lost, and an old reply that says 0 arrives again and again."""
    class Echo(SerialStandIn):
        old, seen = None, b''

        def write(self, data):
            if self.old is not None:
                self.out = bytearray(self.old)
                return len(data)
            n = super().write(data)
            if data[7] == dynamixel.READ:
                self.seen = bytes(self.out)
            return n

    port = Echo()
    motor = DynamixelMotor(port, accel=port.accel)
    if earlier == 'read of one byte':
        assert motor.read_register('hardware_error') == 0
    else:
        motor.stop()
        assert motor.stop_confirmed and motor.enable()
    motor.write(0.5)
    port.old = port.seen
    motor.stop()
    assert port.old and port.regs['torque_enable'] == 1 and not motor.stop_confirmed


def test_a_failed_enable_does_not_leave_the_motor_marked_as_on():
    port = SerialStandIn()
    motor = DynamixelMotor(port, accel=port.accel)
    motor.write(0.5)
    write, calls = port.write, []

    def fails_once(data):
        calls.append(data)
        if len(calls) == 3:
            raise OSError
        return write(data)
    port.write = fails_once
    with pytest.raises(OSError):
        motor.enable()
    assert port.regs['torque_enable'] == 0 and not motor.torque
    motor.write(0.5)                                                  # not stopped by anyone, so the next command switches it on again
    assert port.regs['torque_enable'] == 1 and port.regs['goal_pwm'] == 150


@pytest.mark.parametrize('kw', [dict(timeout=NAN), dict(timeout=float('inf')), dict(timeout=0), dict(dxl_id=254), dict(dxl_id=-1)])
def test_settings_with_which_a_stop_could_hang_or_go_astray_are_refused(kw):
    with pytest.raises(ValueError):
        DynamixelMotor(SerialStandIn(), **kw)


def test_a_port_that_blocks_forever_is_refused():
    port = SerialStandIn()
    port.timeout = None                                               # the default of pyserial
    with pytest.raises(ValueError, match='timeout'):
        DynamixelMotor(port)


@pytest.mark.parametrize('error', [KeyboardInterrupt, OSError])
def test_an_interrupt_or_a_port_failure_leaves_the_torque_off(error):
    class Fails(SerialStandIn):
        fail_at = None

        def write(self, data):
            n = super().write(data)
            if self.fail_at is not None:
                self.fail_at -= 1
                if self.fail_at < 0:
                    self.fail_at = None
                    raise error
            return n

        def reset_input_buffer(self):
            super().reset_input_buffer()
            if self.fail_at == 0 and self.in_stop:                    # before the torque-off packet is sent
                self.fail_at = None
                raise error
    Fails.in_stop = False

    for k in range(6):                                                # the first write: five settings, then torque on
        port = Fails()
        motor = DynamixelMotor(port, accel=port.accel)
        port.fail_at = k
        with pytest.raises(error):
            motor.write(0.5)
        assert port.regs['torque_enable'] == 0

    port = Fails()
    motor = DynamixelMotor(port, accel=port.accel)
    motor.write(0.5)
    port.fail_at, port.in_stop = 0, True
    if error is KeyboardInterrupt:
        with pytest.raises(error):
            motor.stop()
    else:
        motor.stop()
    assert port.regs['torque_enable'] == 0 and motor.stop_confirmed


def test_a_stop_from_outside_latches_the_runtime_until_a_person_releases_it():
    hw = SimulatedHardware()
    rt = ControlRuntime(hw, pd)
    rt.run(5, {0: 0.3}, hold=True)
    hw.stop()
    rt.step()
    assert rt.safety.latched and rt.mode == Mode.SAFE_STOP and hw.stopped
    assert rt.safety.release()
    rt.step()
    assert not hw.stopped


@pytest.mark.parametrize('servo', [True, False])
def test_a_second_runtime_on_the_same_hardware_moves_the_motor(servo):
    port = SerialStandIn()
    hw = DynamixelMotor(port, accel=port.accel) if servo else SimulatedHardware()
    position = (lambda: port.theta) if servo else (lambda: hw.position)
    ControlRuntime(hw, pd).run(80, {0: 0.4})
    assert abs(position() - 0.4) < 0.1
    ControlRuntime(hw, pd).run(120, {0: -0.4})
    assert abs(position() + 0.4) < 0.1


def test_the_run_reports_an_emergency_stop():
    pressed = [False]
    rt = ControlRuntime(SimulatedHardware(), pd, safety=SafetyLayer(estop=lambda: pressed[0]))
    assert rt.run(5, {0: 0.2}) != Mode.SAFE_STOP
    pressed[0] = True
    assert rt.run(5) == Mode.SAFE_STOP


@pytest.mark.parametrize('make', [
    lambda: SafetyLimits(u_max=NAN), lambda: SafetyLimits(u_max=1.5), lambda: SafetyLimits(slew=NAN), lambda: SafetyLimits(slew=0),
    lambda: SafetyLimits(soft_limit=NAN), lambda: SafetyLayer(watchdog=NAN), lambda: SafetyLayer(watchdog=0),
    lambda: ControlRuntime(SimulatedHardware(), pd, dt=0), lambda: ControlRuntime(SimulatedHardware(), pd, dt=-1),
    lambda: ControlRuntime(SimulatedHardware(), pd, dt=NAN), lambda: DynamixelMotor(SerialStandIn(), pwm_limit=5000),
    lambda: DynamixelMotor(SerialStandIn(), pwm_limit=0), lambda: DynamixelMotor(SerialStandIn(), half_range=NAN)])
def test_unsafe_settings_are_refused(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.parametrize('name', ['u_max', 'slew', 'soft_limit'])
def test_a_limit_that_becomes_nan_later_cannot_let_a_command_through(name):
    layer = SafetyLayer()
    setattr(layer.lim, name, NAN)
    assert layer.filter(1.0, 0.99) == 0.0


def test_the_soft_limit_also_uses_the_raw_encoder():
    layer = SafetyLayer()
    assert layer.filter(0.2, 0.0, 0.99) == 0.0 and layer.filter(-0.2, 0.0, -0.99) == 0.0 and layer.filter(0.2, 0.0, None) > 0
    hw = SimulatedHardware()
    seen = []
    rt = ControlRuntime(hw, lambda *_: 0.5)
    rt.step(0.0)
    rt.raw, rt.th = 0.99, 0.0                                              # the estimate is wrong, the encoder is right
    write, hw.write = hw.write, lambda u: (seen.append(u), write(u))
    rt.step()
    assert seen == [0.0]


# ------------------------------------------------------------------------------------- invalid numbers never mean "act"
def test_invalid_beliefs_and_costs_never_choose_an_action():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 60)
    x = rng.normal(size=(60, 4, 2)) + y[:, None, None]
    bad = x.copy()
    bad[0, 1, 1] = NAN
    bayes, cobra = GaussianBayesFilter(3).fit(x, y), COBRA(3, 2, restarts=1, steps=2).fit(x, y)
    planner = IndependentAnswerModel(['cup', 'bowl'], ['red?'], [[0.9], [0.1]])
    ask = ReactiveQuestion([[0, 4], [4, 0]])
    for call in (lambda: bayes.predict_proba(bad), lambda: cobra.predict_proba(bad), lambda: cobra.trace(bad),
                 lambda: GaussianBayesFilter(3).fit(bad, y), lambda: COBRA(3, 2, restarts=1, steps=1).fit(bad, y),
                 lambda: min_cost_action([[NAN] * 3], COST), lambda: min_cost_action([.9, .05, .05], [[0, NAN, 10]] + COST[1:]),
                 lambda: QuestionPlanner(planner, ask_cost=NAN), lambda: QuestionPlanner(planner, error_cost=NAN),
                 lambda: QuestionPlanner(planner, prior=[NAN, 1]), lambda: QuestionPlanner(planner, prior=[-1, 3]),
                 lambda: QuestionPlanner(planner, prior=[1, 1, 1]), lambda: QuestionPlanner(planner, ask_cost=-1),
                 lambda: IndependentAnswerModel(['cup', 'bowl'], ['red?'], [[NAN], [0.1]]),
                 lambda: ask.should_ask(NAN), lambda: ask.act(NAN), lambda: ask.act(1.5), lambda: ReactiveQuestion([[0, NAN], [4, 0]]),
                 lambda: ReactiveQuestion([[0, 4], [4, 0]], ask_cost=NAN),
                 lambda: AdaptiveConformalSets(calibration_scores=[0.1]).should_ask([NAN, .5]),
                 lambda: AdaptiveConformalSets(calibration_scores=[NAN])):
        with pytest.raises(ValueError):
            call()
    assert min_cost_action([.7, .2, .1], COST).tolist() == [2] and QuestionPlanner(planner).decide([])[0] == 'ask'


def test_impossible_counts_are_refused():
    for ab in ([0, 0, 0, 0], [1, 2, 3], [1, 2, -3, 4]):
        with pytest.raises(ValueError):
            qq_test({'AB': ab, 'BA': [1, 2, 3, 4]})
    for bad in (-5, NAN):
        with pytest.raises(ValueError):
            fit(BayesOrderModel, {'AB': [40, 10, bad, 40], 'BA': [40, 10, 10, 40]}, restarts=1)


# ------------------------------------------------------------------------------------------------- statistics and bits
def test_holm_multipliers():
    assert np.allclose(holm_bonferroni([0.01, 0.04, 0.03, 0.005])['adjusted_p_values'], [0.03, 0.06, 0.06, 0.02])


def test_a_permutation_p_value_is_never_zero():
    y = np.array([0, 1] * 30)
    good, poor = np.where(y == 1, 0.95, 0.05), np.where(y == 1, 0.05, 0.95)
    assert paired_permutation_test(y, good, poor, brier_score, n_permutations=200, rng=0)['p_value'] == pytest.approx(1 / 201)


def test_qaoa_bits_are_in_the_order_of_the_variables():
    pytest.importorskip('qiskit')
    from quantum_mind.computing.solvers import qaoa
    from quantum_mind.problems import Qubo
    q = Qubo(np.diag([-3.0, 1.0, 2.0]))                                    # the only optimum is x = (1, 0, 0)
    res = qaoa(q, depth=1, restarts=2, seed=0)
    assert res.x.tolist() == [1, 0, 0] and q.energy(res.x) == pytest.approx(res.energy)


# ------------------------------------------------------------------------------------------------------------- chat
@pytest.fixture()
def server():
    """An HTTP server that records the paths it is asked for and sends ``server.body``."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.server.seen.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(self.server.body)
        do_GET = lambda self: (self.server.seen.append(self.path), self.send_response(200), self.end_headers(),      # noqa: E731
                               self.wfile.write(self.server.body))
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    srv.seen, srv.body = [], b'{"message": {"content": "hi"}, "done": true}\n'
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def test_questions_to_a_local_model_do_not_go_through_a_proxy(server, monkeypatch):
    for name in ('no_proxy', 'NO_PROXY'):
        monkeypatch.delenv(name, raising=False)
    for name in ('http_proxy', 'HTTP_PROXY'):
        monkeypatch.setenv(name, 'http://127.0.0.1:%d' % server.server_address[1])
    with pytest.raises(ChatError):                                         # nothing listens on port 1
        ChatSession(OllamaBackend(host='http://127.0.0.1:1')).answer('my secret question')
    with pytest.raises(urllib.error.URLError):
        ollama_generate(host='http://127.0.0.1:1')('my secret question')
    assert server.seen == []
    with pytest.raises(ChatError):
        ollama_generate(host='http://example.com')


@pytest.mark.parametrize('body', [b'{"message": {"content": "hal', b'[1, 2]\n', b'<html>\n'])
def test_a_broken_answer_is_a_chat_error(server, body):
    server.body = body
    with pytest.raises(ChatError):
        OllamaBackend(host='http://127.0.0.1:%d' % server.server_address[1]).generate('hello')


def test_a_bad_file_name_or_a_busy_port_does_not_end_in_a_traceback(server, tmp_path, capsys):
    session = ChatSession(ScriptedBackend())
    session.answer('hello')

    class Out:
        text = ''

        def write(self, s):
            self.text += s
    out = Out()
    assert command(session, '/save %s' % (tmp_path / 'missing' / 'chat.txt'), out) and 'cannot save' in out.text and session.history
    port = str(server.server_address[1])
    assert chat_main(['--backend', 'demo', '--web', '--port', port], stdout=out) == 2 and '--port' in out.text
    assert pilot_main(['console', '--log-dir', str(tmp_path), '--port', port]) == 2 and '--port' in capsys.readouterr().out
    assert pilot_main(['report', str(tmp_path / 'missing.csv')]) == 2 and 'cannot read' in capsys.readouterr().out


# ----------------------------------------------------------------------------------------------------- study console
def _console(tmp_path):
    srv = make_server(tmp_path, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = 'http://127.0.0.1:%d' % srv.server_address[1]

    def post(path, body):
        req = urllib.request.Request(base + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    return srv, post


def test_a_double_click_answers_one_question_and_the_file_stays_intact(tmp_path):
    srv, post = _console(tmp_path)
    try:
        for trial in range(8):
            _, s = post('/api/start', dict(participant_id='p%02d' % trial, condition='end_only', domain='trust_handover', order='AB'))
            while s['position'] < s['n_steps'] - 1:
                body = dict(answer=None if s['current']['kind'] == 'handover' else 1, position=s['position'])
                code, new = post('/api/record', body)
                assert code == 200
                assert post('/api/record', body)[0] == 400                 # the second click of a double click
                s = new
            codes = []
            clicks = [threading.Thread(target=lambda s=s: codes.append(post('/api/record', dict(answer=0, position=s['position']))[0]))
                      for _ in range(4)]
            for c in clicks:
                c.start()
            for c in clicks:
                c.join()
            assert sorted(codes) == [200, 400, 400, 400]
            assert post('/api/abort', dict(reason='late'))[0] == 400       # a saved session cannot be aborted
    finally:
        srv.shutdown()
        srv.server_close()
    lines = (tmp_path / 'answers.csv').read_text().splitlines()
    assert len(lines) == 1 + 2 * 8 and lines[0].startswith('participant_id')
    assert all(',order,AB,trust_handover,1,0,false' in line for line in lines[2::2])


def test_the_session_refuses_an_answer_to_another_step():
    s = WizardSession('p01', 'end_only', 'trust_handover', 'AB')
    s.record(position=0)
    with pytest.raises(ValueError):
        s.record(position=0)
    assert s.position == 1


# ---------------------------------------------------------------------------------------------------- missing extras
@pytest.mark.parametrize('package, module, call', [
    ('matplotlib', 'themes', lambda m: m.use_mpl_style()), ('plotly', 'interactive', lambda m: m.bloch_figure([[0, 0, 1]]))])
def test_a_missing_viewer_package_names_the_extra(package, module, call, monkeypatch):
    m = importlib.import_module('quantum_mind.viz.' + module)
    for name in [n for n in sys.modules if n.split('.')[0] == package]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(ImportError, match=r'quantum-mind\[viz\]'):
        call(m)
