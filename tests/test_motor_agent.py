"""Motor agent: joint-fit healing on pushes, and no false alarms on a healthy motor (simulation)."""
import numpy as np

from quantum_mind.embodied.agent import MotorAgent, run_fault_episode


def pd(target, theta, omega):
    return float(np.clip(3.0 * (target - theta) - 0.8 * omega, -1, 1))


PUSH = [dict(kind='push', t=1.5, mag=4.0)]


def test_joint_heal_reduces_push_error_and_keeps_healthy_motor_quiet():
    joint = [run_fault_episode(pd, np.random.default_rng(i), PUSH, 'agent')['error'] for i in range(12)]
    single = [run_fault_episode(pd, np.random.default_rng(i), PUSH, 'agent single-fault heal')['error'] for i in range(12)]
    raw = [run_fault_episode(pd, np.random.default_rng(i), PUSH, 'kalman')['error'] for i in range(12)]
    assert np.mean(joint) < np.mean(raw)
    assert np.mean(joint) <= np.mean(single) + 1e-9
    healthy = [run_fault_episode(pd, np.random.default_rng(100 + i), [], 'agent') for i in range(8)]
    assert sum(bool(r['events']) for r in healthy) <= 1


def test_joint_heal_flag():
    assert MotorAgent().joint_heal and not MotorAgent(joint_heal=False).joint_heal
