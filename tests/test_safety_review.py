"""Safety and input checks: each test reproduces a defect found in the review before the 3.2.0 release."""
import http.client
import importlib.util
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from quantum_mind.applications.calibration import AdaptiveConformalSets, IsotonicCalibration
from quantum_mind.applications.fusion import asr_likelihood, bayes_fusion, dempster_shafer_fusion, direction_likelihood
from quantum_mind.applications.orchestration import ConfidenceGate, Module
from quantum_mind.applications.robotics import HumanModelService, ask_or_act, risk_aware_ask_or_act
from quantum_mind.embodied import (BackgroundBrain, ControlRuntime, Decision, DynamixelMotor, Heartbeat, LocalLLMBrain, PerceptionSubAgent,
                                   SafetyLayer, SerialStandIn, SimulatedHardware, Supervisor)
from quantum_mind.embodied.dynamixel import (STATUS, DynamixelError, DynamixelHardwareFault, DynamixelRefused, _read_packet,
                                             make_packet)

NAN = float('nan')
ROS = Path(__file__).resolve().parents[1] / 'integrations/ros2/quantum_mind_ros/quantum_mind_ros'


def pd(target, theta, omega):
    return float(np.clip(3.0 * (target - theta) - 0.8 * omega, -1, 1))


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


# ------------------------------------------------------------------------------------------------ runtime
def test_a_finished_run_leaves_the_servo_without_torque_unless_told_to_hold():
    sim = SerialStandIn(theta0=-0.8)
    rt = ControlRuntime(DynamixelMotor(sim, accel=sim.accel), pd)
    rt.run(6, {0: 0.9})
    assert sim.regs['torque_enable'] == 0 and sim.regs['goal_pwm'] == 0 and not rt.safety.latched
    before = sim.theta
    rt.run(40, {0: 0.3}, hold=True)                              # a new run enables the motor again
    assert sim.theta > before and sim.regs['torque_enable'] == 1


@pytest.mark.parametrize('u, pos', [(NAN, 0.0), (float('inf'), 0.0), (0.5, NAN)])
def test_a_non_finite_command_or_position_latches(u, pos):
    s = SafetyLayer()
    assert s.filter(u, pos) == 0.0 and s.latched
    assert s.filter(0.1, 0.0) == 0.0
    s.release()
    assert s.filter(0.1, 0.0) == pytest.approx(0.1)              # the bad value left nothing behind


@pytest.mark.parametrize('field', ['enc', 'a_mems', 't'])
def test_a_non_finite_reading_stops_the_motor(field):
    class Bad(SimulatedHardware):
        n = 0

        def read(self):
            self.n += 1
            return dict(super().read(), **({field: NAN} if self.n > 5 else {}))
    hw = Bad()
    rt = ControlRuntime(hw, pd)
    for k in range(8):
        rt.step(0.5)
    assert rt.safety.latched and hw.stopped and rt.u == 0.0 and np.isfinite(rt.th)


def test_a_non_finite_target_is_refused():
    hw = SimulatedHardware()
    rt = ControlRuntime(hw, pd)
    with pytest.raises(ValueError):
        rt.step(NAN)
    assert hw.stopped and rt.safety.latched


def test_watchdog_trips_again_after_a_release_with_dead_telemetry():
    clock = Clock()
    s = SafetyLayer(watchdog=0.2, clock=clock)
    assert not s.check()                                         # arms even if no telemetry ever came
    clock.t = 0.3
    assert s.check()
    assert s.release() and not s.check()
    clock.t = 0.6
    assert s.check()


def test_a_pause_between_two_runs_is_not_a_loss_of_telemetry():
    clock = Clock()
    hw = SimulatedHardware()
    rt = ControlRuntime(hw, pd, safety=SafetyLayer(watchdog=0.2, clock=clock))
    rt.run(3, {0: 0.3})
    clock.t = 60.0
    rt.run(3)
    assert not rt.safety.latched
    hw.drop_at = 0.0                                             # but silence during the next run still trips it
    for _ in range(3):
        clock.t += 0.15
        rt.step()
    assert rt.safety.latched


def test_heartbeat_restarts_after_a_human_reset():
    sup = Supervisor(subagents=[Heartbeat(timeout=0.5)])
    for k in range(20):
        sup.observe(dict(t=0.1 * k, fresh=k < 5))
    assert sup.mode.value == 'safe_stop'
    sup.human_reset()
    for k in range(4):
        sup.observe(dict(t=0.1 * (k + 1), fresh=False))
    assert sup.mode.value != 'safe_stop'
    for k in range(4, 12):
        sup.observe(dict(t=0.1 * (k + 1), fresh=False))
    assert sup.mode.value == 'safe_stop'


def test_the_layer_latches_even_if_the_driver_cannot_stop_and_the_first_error_is_kept():
    class Broken(SimulatedHardware):
        def write(self, u):
            raise OSError('write failed')

        def stop(self):
            raise RuntimeError('stop failed')
    rt = ControlRuntime(Broken(), pd)
    with pytest.raises(OSError, match='write failed'):
        rt.step(0.5)
    assert rt.safety.latched and any('stop failed' in e for e in rt.safety.log)


def test_safe_stop_cuts_torque_in_the_same_period():
    hw = SimulatedHardware(drop_telemetry_at=1.0)
    rt = ControlRuntime(hw, pd)
    for k in range(60):
        rt.step(0.5)
        if rt.sup.mode.value == 'safe_stop':
            break
    assert rt.sup.mode.value == 'safe_stop' and hw.stopped and rt.safety.latched


def test_soft_limit_uses_the_raw_encoder_as_well_as_the_estimate():
    s = SafetyLayer()
    assert s.filter(0.2, 0.5, 0.99) == 0.0 and s.filter(-0.2, 0.5, 0.99) < 0


def test_a_slow_language_model_does_not_hold_up_the_loop():
    gate = threading.Event()

    def generate(prompt):
        gate.wait(5)
        return '{"action": "hold", "reason": "wait"}'
    hw = SimulatedHardware(theta0=-0.5)
    rt = ControlRuntime(hw, pd, brain=LocalLLMBrain(generate))
    assert isinstance(rt.sup.brain, BackgroundBrain)
    rt.sup.subs.append(PerceptionSubAgent())
    observe = rt.sup.observe
    rt.sup.observe = lambda ctx: observe(dict(ctx, ambiguous=ctx['t'] > 1.5))
    t0 = time.monotonic()
    rt.run(50, {0: 0.4}, hold=True)
    assert time.monotonic() - t0 < 4 and rt.sup.brain.stats['asked'] == 1 and rt.sup.mode.value == 'hold'
    gate.set()
    rt.sup.brain._thread.join(5)
    rt.step()
    assert rt.sup.brain.stats['used'] == 1 and rt.sup.decisions[-1][1:] == ('hold', 'llm')


def test_a_brain_cannot_resume_while_the_instruction_is_ambiguous():
    class Eager:
        def decide(self, mode, statuses, history=()):
            return Decision('resume' if mode.value == 'hold' else 'continue', 'go', 'llm')
    sup = Supervisor(subagents=[PerceptionSubAgent()], brain=Eager(), calibrate_steps=1)
    for k in range(6):
        sup.observe(dict(t=0.05 * k, ambiguous=k > 2))
        assert k <= 2 or (sup.mode.value == 'hold' and sup.limit(1.0) == 0.0)


def test_real_hardware_is_paced_and_watched_by_default():
    hw = SimulatedHardware()
    hw.realtime = True
    rt = ControlRuntime(hw, pd, dt=0.02)
    t0 = time.monotonic()
    rt.run(10, {0: 0.2})
    assert time.monotonic() - t0 >= 0.19 and rt.safety.watchdog == 0.5


# ------------------------------------------------------------------------------------------------ servo driver
def test_torque_off_is_sent_even_if_other_packets_fail():
    class Flaky(SerialStandIn):
        lose = 0

        def write(self, data):
            if self.lose > 0:
                self.lose -= 1
                return len(data)
            return super().write(data)
    sim = Flaky()
    m = DynamixelMotor(sim, accel=sim.accel, timeout=0.001)
    m.write(0.8)
    sim.lose = 2
    m.stop()
    assert sim.regs['torque_enable'] == 0 and m.stop_confirmed
    m.enable()
    sim.lose = 99
    m.stop()
    assert not m.stop_confirmed                                  # and says so if the servo never answered


def test_commands_after_a_stop_need_an_explicit_enable():
    sim = SerialStandIn()
    m = DynamixelMotor(sim, accel=sim.accel)
    m.write(0.5)
    m.stop()
    m.write(0.5)
    assert sim.regs['torque_enable'] == 0 and sim.regs['goal_pwm'] == 0
    m.enable()
    m.write(0.5)
    assert sim.regs['torque_enable'] == 1 and sim.regs['goal_pwm'] == 150


def test_a_late_reply_is_not_taken_for_the_next_answer():
    sim = SerialStandIn(theta0=0.25)
    m = DynamixelMotor(sim, accel=sim.accel)
    sim.out += make_packet(1, STATUS, bytes([0, 1, 2, 3, 4]))
    assert m.read()['enc'] == pytest.approx(0.25, abs=1e-3)


def test_a_short_reply_is_an_error():
    class Short(SerialStandIn):
        def _reply(self, params=b'', err=0):
            super()._reply(params[:1], err)
    with pytest.raises(DynamixelError, match='expected 4 bytes'):
        DynamixelMotor(Short()).read_register('present_position')


def test_a_noisy_line_cannot_hang_the_reader():
    class Noise:
        def read(self, n=1):
            return b'\x00'
    t0 = time.monotonic()
    with pytest.raises(DynamixelError, match='timeout'):
        _read_packet(Noise(), timeout=0.02)
    assert time.monotonic() - t0 < 1.0


def test_a_hardware_fault_stops_the_runtime():
    sim = SerialStandIn()
    rt = ControlRuntime(DynamixelMotor(sim, accel=sim.accel), pd)
    rt.step(0.5)
    sim.regs['hardware_error'] = 0x20                            # overload
    with pytest.raises(DynamixelHardwareFault, match='0x20'):
        rt.step()
    assert rt.safety.latched and sim.regs['torque_enable'] == 0


def test_bus_watchdog_is_armed_and_a_refused_command_is_reported():
    class Refusing(SerialStandIn):
        tripped = False

        def _reply(self, params=b'', err=0):
            super()._reply(params, 0x04 if self.tripped else err)
    sim = Refusing()
    m = DynamixelMotor(sim, accel=sim.accel)
    m.write(0.1)
    assert sim.regs['bus_watchdog'] == 25                        # units of 20 ms
    sim.tripped = True
    with pytest.raises(DynamixelRefused):
        m.write(0.1)
    with pytest.raises(ValueError):
        DynamixelMotor(sim, bus_watchdog=10)


# ------------------------------------------------------------------------------------------------ decisions
@pytest.mark.parametrize('kw', [dict(error_cost=NAN), dict(ask_cost=NAN), dict(error_cost=-1), dict(ask_cost=None),
                                dict(max_disagreement_bits=NAN), dict(uncertainty={'model_disagreement_bits': NAN})])
def test_ask_or_act_rejects_costs_that_are_not_numbers(kw):
    with pytest.raises(ValueError):
        ask_or_act(0.1, **kw)


@pytest.mark.parametrize('kw', [dict(hazard=NAN), dict(p_lower=NAN), dict(max_risk=NAN), dict(hazard=-3.0)])
def test_risk_aware_rule_rejects_values_that_are_not_numbers(kw):
    with pytest.raises(ValueError):
        risk_aware_ask_or_act(0.99, **kw)


def test_hand_over_and_gate_do_not_act_on_nan():
    from quantum_mind.applications.handover import TrustAwareHandover
    from quantum_mind.families.dynamics import OpenSystemBelief
    with pytest.raises(ValueError):
        TrustAwareHandover(OpenSystemBelief(phi0=0.6, a_pos=0.8, a_neg=1.2, gamma=0.3), fail_cost=NAN)
    pol = TrustAwareHandover(OpenSystemBelief(phi0=0.6, a_pos=0.8, a_neg=1.2, gamma=0.3))
    pol.rho = np.full((2, 2), NAN)
    with pytest.raises(ValueError):
        pol.decide()
    gate = ConfidenceGate([Module('a', 1.0), Module('b', 1.0)])
    with pytest.raises(ValueError):
        gate.select([0.9, NAN])


def test_isotonic_calibration_does_not_depend_on_the_order_of_ties():
    for y in ([0, 0, 1, 1], [1, 1, 0, 0], [0, 1, 0, 1]):
        assert IsotonicCalibration().fit([0.5] * 4, y).transform(0.5) == pytest.approx(0.5)


def test_an_empty_conformal_set_means_ask():
    ac = AdaptiveConformalSets(alpha=0.1)
    ac.alpha_t = 1.0
    ac.scores = [0.1]
    assert not ac.predict_set([0.5, 0.5]).any() and ac.should_ask([0.5, 0.5])


def test_fusion_reports_total_conflict_and_matches_whole_words():
    with pytest.raises(ValueError):
        bayes_fusion([[1, 0], [0, 1]])
    with pytest.raises(ValueError):
        dempster_shafer_fusion([[1, 0], [0, 1]], [1.0, 1.0])
    with pytest.raises(ValueError):
        direction_likelihood([0, 0, 0], {'a': [1, 0, 0]}, ['a'])
    kw, hyp = {'ring': ['ring'], 'cup': ['cup', 'red mug']}, ['ring', 'cup']
    assert np.argmax(asr_likelihood([('Bring me the cups, please', 1.0)], kw, hyp)) == 1
    assert np.argmax(asr_likelihood([('the red mug', 1.0)], kw, hyp)) == 1
    assert np.argmax(asr_likelihood([('that ring!', 1.0)], kw, hyp)) == 0


def test_sensing_rejects_invalid_input():
    from quantum_mind.sensing.allan import fit_allan
    with pytest.raises(ValueError):
        fit_allan([1.0, 2.0, 4.0], [0.0, 0.0, 0.0])
    from quantum_mind.sensing.ins import ErrorStateKF
    kf = ErrorStateKF(0.01)
    for z, std in (([NAN, 0, 0], 0.5), ([0, 0, 0], 0.0)):
        with pytest.raises(ValueError):
            kf.update_position(z, std)
    assert np.isfinite(kf.p).all()


@pytest.mark.parametrize('action', [-1, 99])
def test_environments_reject_invalid_actions(action):
    pytest.importorskip('gymnasium')
    from quantum_mind.envs import hri
    for cls in (c for n, c in vars(hri).items() if n.endswith('Env') and n != '_Base'):
        env = cls()
        env.reset(seed=0)
        with pytest.raises(ValueError):
            env.step(action)


# ------------------------------------------------------------------------------------------------ ROS logic and local pages
def _logic():
    spec = importlib.util.spec_from_file_location('interaction_logic', ROS / 'interaction_logic.py')
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules['interaction_logic'] = mod
    spec.loader.exec_module(mod)
    return mod


def test_an_old_grasp_message_does_not_release_the_object():
    state, moves = {'grasp': True}, []
    ex = _logic().HandOverExecutor(motion=lambda s: moves.append(s) or True, grasp_detected=lambda: state['grasp'], grasp_timeout_steps=3,
                                   start_grasp_wait=lambda: state.update(grasp=False))
    assert list(ex.run(0.9))[-1]['outcome'] == 'timeout' and 'release' not in moves


@pytest.mark.parametrize('goal, outcome', [(0.01, 'declined_ask_first'), (NAN, 'aborted'), (-1.0, 'aborted')])
def test_a_goal_cannot_lower_the_readiness_threshold(goal, outcome):
    ex = _logic().HandOverExecutor(motion=lambda s: True, grasp_detected=lambda: True, min_readiness=0.6)
    assert list(ex.run(0.3, goal))[-1]['outcome'] == outcome


def test_service_rejects_messages_that_are_not_objects():
    svc = HumanModelService()
    for bad in ([1, 2], 'text', 3):
        with pytest.raises(ValueError):
            svc.add_answer(bad)
        with pytest.raises(ValueError):
            svc.query(bad)


def _call(server, method, path, body=None, **headers):
    c = http.client.HTTPConnection('127.0.0.1', server.server_address[1], timeout=5)
    c.request(method, path, body, {'Content-Type': 'application/json', **headers})
    r = c.getresponse()
    return r.status, r.read().decode()


def test_local_pages_refuse_other_sites(tmp_path):
    from quantum_mind.chat.web import make_server as chat_server
    from quantum_mind.study.console import make_server as console_server

    class Session:
        resets = 0

        def reset(self):
            self.resets += 1

        def ask(self, message):
            yield 'hello'
    from quantum_mind.applications.robotics import HRI_DOMAINS
    session = Session()
    start = json.dumps(dict(participant_id='p01', condition='end_only', domain=list(HRI_DOMAINS)[0], order='AB'))
    for server, path, body in ((console_server(tmp_path, port=0), '/api/start', start), (chat_server(session, port=0), '/api/reset', '{}')):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            assert _call(server, 'POST', path, body, Origin='http://evil.example')[0] == 403
            assert _call(server, 'POST', path, body, Host='evil.example')[0] == 403
            assert _call(server, 'GET', '/', None, Host='evil.example')[0] == 403
            assert _call(server, 'POST', path, body, **{'Content-Type': 'text/plain'})[0] == 403
            assert session.resets == 0
            assert _call(server, 'POST', path, '[1]' if path == '/api/start' else body)[0] == (400 if path == '/api/start' else 200)
            own = 'http://127.0.0.1:%d' % server.server_address[1]
            if path == '/api/start':
                assert _call(server, 'POST', path, start.replace('p01', '=1+1'), Origin=own)[0] == 400
            assert _call(server, 'POST', path, body, Origin=own)[0] == 200
        finally:
            server.shutdown()
            server.server_close()
