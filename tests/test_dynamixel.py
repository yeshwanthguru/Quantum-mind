"""Dynamixel driver against a serial stand-in (simulated servo), and the safety layer's watchdog and emergency stop."""
import numpy as np
import pytest

from quantum_mind.embodied import ControlRuntime, DynamixelMotor, SafetyLayer, SerialStandIn, SimulatedHardware
from quantum_mind.embodied.dynamixel import DynamixelError, crc16, make_packet, parse_status


def pd(target, theta, omega):
    return float(np.clip(3.0 * (target - theta) - 0.8 * omega, -1, 1))


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_crc_and_packet_match_the_protocol_reference():
    # Ping to ID 1, from the Protocol 2.0 e-manual: FF FF FD 00 01 03 00 01 19 4E
    assert make_packet(1, 0x01) == bytes.fromhex('FFFFFD00010300 01 194E'.replace(' ', ''))
    assert crc16(b'') == 0
    # byte stuffing: a parameter run of FF FF FD gets an extra FD and is undone on reading
    sim = SerialStandIn()
    sim.out += make_packet(1, 0x55, bytes([0, 0xFF, 0xFF, 0xFD, 7]))
    assert parse_status(sim, 1) == bytes([0xFF, 0xFF, 0xFD, 7])


def test_driver_reads_position_and_drives_the_stand_in():
    sim = SerialStandIn(theta0=0.2)
    m = DynamixelMotor(sim, accel=sim.accel)
    assert m.ping() and abs(m.read()['enc'] - 0.2) < 1e-3
    for _ in range(20):
        m.write(0.5)
    assert sim.regs['operating_mode'] == 16 and sim.regs['torque_enable'] == 1 and sim.theta > 0.2
    m.stop()
    assert sim.regs['torque_enable'] == 0 and sim.regs['goal_pwm'] == 0
    m.stop()                                              # idempotent


def test_closed_loop_through_the_protocol_reaches_the_target():
    sim = SerialStandIn(theta0=-0.4)
    rt = ControlRuntime(DynamixelMotor(sim, accel=sim.accel), pd)
    rt.run(80, {0: 0.3})
    assert abs(sim.theta - 0.3) < 0.08 and not rt.safety.latched


def test_runtime_refuses_a_servo_without_accelerometer():
    with pytest.raises(RuntimeError):
        ControlRuntime(DynamixelMotor(SerialStandIn()), pd).step(0.3)


def test_bad_replies_are_detected():
    sim = SerialStandIn(corrupt_every=1)
    m = DynamixelMotor(sim, accel=sim.accel)
    with pytest.raises(DynamixelError):
        m.read_register('present_position')


def test_watchdog_stops_the_motor_when_the_servo_goes_silent():
    clock = Clock()
    sim = SerialStandIn(drop_after=30)
    hw = DynamixelMotor(sim, accel=sim.accel, clock=clock, timeout=0.001)
    rt = ControlRuntime(hw, pd, safety=SafetyLayer(watchdog=0.2, clock=clock))
    for k in range(40):
        clock.t = 0.05 * k
        rt.step(0.5)
    assert rt.safety.latched and any('watchdog' in e for e in rt.safety.log)


def test_emergency_stop_latches_and_blocks_release_while_pressed():
    pressed = {'v': False}
    hw = SimulatedHardware()
    rt = ControlRuntime(hw, pd, safety=SafetyLayer(estop=lambda: pressed['v']))
    rt.run(10, {0: 0.5}, hold=True)
    assert not rt.safety.latched and hw.stop_calls == 0
    pressed['v'] = True
    rt.step()
    assert rt.safety.latched and hw.stop_calls >= 1 and rt.u == 0.0
    assert not rt.safety.release()
    pressed['v'] = False
    assert rt.safety.release() and not rt.safety.latched
