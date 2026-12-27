"""CCQDF decisions, the QPDM perception-dexterity classifier and the PID profile supervisor (ported prototypes)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from quantum_mind.applications.ccqdf import CCQDFModel, HandoverProfile
from quantum_mind.applications.perception_dexterity import QuantumPerceptionDexterityModel
from quantum_mind.embodied import (MotorContext, MotorSafetyLimits, OperatingEnvelope, PIDGains, PIDProfile,
                                   QuantumCognitivePIDSupervisor)

ROOT = Path(__file__).resolve().parents[1]


def test_ccqdf_decision_is_a_valid_distribution_and_respects_risk_limits():
    m = CCQDFModel()
    prof = HandoverProfile()
    d = m.decide({'person': [0.9, 0.8], 'object': [0.2, 0.1]}, utilities=prof.utility, risk_limits=prof.risk_limit)
    assert d.action in prof.actions
    assert abs(sum(d.probabilities.values()) - 1) < 1e-9
    for a in prof.actions:                       # an action whose risk exceeds its limit is never chosen
        if d.risk[a] > prof.risk_limit[prof.actions.index(a)]:
            assert d.action != a and d.scores[a] == float('-inf')


def test_ccqdf_falls_back_to_ask_when_everything_is_unsafe():
    m = CCQDFModel()
    d = m.decide([[1.0, -1.0]], risk_limits=[0.0, 0.0, 0.0, 0.0])
    assert d.action == 'ask' and 'exceeded' in d.reason


def test_ccqdf_order_of_context_channels_can_matter_and_reset_restores_state():
    a, b = CCQDFModel(seed=3), CCQDFModel(seed=3)
    ch = [[0.9, -0.4], [-0.7, 0.8]]
    pa = a.decide(ch).probabilities
    pb = b.decide(ch[::-1]).probabilities
    assert any(abs(pa[k] - pb[k]) > 1e-6 for k in pa)        # non-commuting context operators
    a.reset()
    assert a.decide(ch).probabilities == pytest.approx(CCQDFModel(seed=3).decide(ch).probabilities)


def test_ccqdf_validates_inputs():
    with pytest.raises(ValueError):
        CCQDFModel(actions=['only'])
    with pytest.raises(ValueError):
        CCQDFModel(decay=2.0)
    with pytest.raises(ValueError):
        CCQDFModel().decide([])
    with pytest.raises(ValueError):
        CCQDFModel().decide([[1.0]], utilities=[1.0])


def _ring(n, rng):
    x = rng.normal(size=(n, 2))
    y = (np.sqrt((x ** 2).sum(axis=1)) > 1.2).astype(int)
    return [{'a': float(r[0]), 'b': float(r[1])} for r in x], ['in', 'out'], y


@pytest.mark.parametrize('backend', ['classical', 'qiskit'])
def test_qpdm_learns_a_nonlinear_boundary(backend):
    if backend == 'qiskit':
        pytest.importorskip('qiskit')
    rng = np.random.default_rng(0)
    frames, labels, y = _ring(120, rng)
    m = QuantumPerceptionDexterityModel(labels=labels, mode='perception', backend=backend, n_qubits=2, epochs=60)
    m.fit(frames, [labels[i] for i in y])
    test, _, yt = _ring(80, rng)
    acc = np.mean([m.predict(f).label == labels[i] for f, i in zip(test, yt)])
    assert acc > 0.7
    p = m.predict_proba(test[0])
    assert set(p) == set(labels) and abs(sum(p.values()) - 1) < 1e-9


def test_qpdm_accepts_sequences_and_validates():
    m = QuantumPerceptionDexterityModel(labels=['pinch', 'power'], mode='dexterity', epochs=20)
    seqs = [[{'w': 20, 'f': 2}, {'w': 21, 'f': 2.2}], [{'w': 50, 'f': 8}, {'w': 52, 'f': 7.5}]] * 4
    m.fit(seqs, ['pinch', 'power'] * 4)
    assert m.predict([{'w': 19, 'f': 2.1}, {'w': 20, 'f': 2.0}]).label == 'pinch'
    with pytest.raises(RuntimeError):
        QuantumPerceptionDexterityModel(labels=['a', 'b'], mode='perception').predict({'x': 1})
    with pytest.raises(ValueError):
        QuantumPerceptionDexterityModel(labels=['a', 'b'], mode='other')
    with pytest.raises(ValueError):
        m.fit(seqs[:2], ['pinch', 'unknown'])


def _supervisor(**kw):
    env = OperatingEnvelope(max_abs_speed=10, max_current=5, max_temperature=80, max_abs_load=3)
    small = OperatingEnvelope(max_abs_speed=2, max_current=2, max_temperature=60, max_abs_load=1)
    profiles = [PIDProfile('gentle', PIDGains(1, 0.1, 0.05), env), PIDProfile('stiff', PIDGains(4, 0.5, 0.2), small)]
    scales = dict(error=1, error_rate=1, speed=5, load=1, current=2, temperature=50)
    return QuantumCognitivePIDSupervisor(profiles, safe_profile='gentle', hard_limits=MotorSafetyLimits(12, 6, 90),
                                         feature_scales=scales, **kw)


def ctx(**kw):
    base = dict(error=0.2, error_rate=0.0, speed=1.0, load=0.5, current=1.0, temperature=40.0)
    base.update(kw)
    return MotorContext(**base)


def test_pid_supervisor_stops_on_hard_limits_and_respects_envelopes():
    s = _supervisor()
    r = s.recommend(ctx(current=7.0), now_s=0.0)
    assert r.emergency_stop and r.profile_name == 'gentle'
    r = s.recommend(ctx(speed=5.0), now_s=0.1)          # only the gentle profile's envelope contains this point
    assert not r.emergency_stop and r.profile_name == 'gentle' and r.eligible_profiles == ('gentle',)
    r = s.recommend(ctx(), now_s=0.2)                    # both eligible: CCQDF chooses
    assert r.profile_name in ('gentle', 'stiff') and r.uncertainty is not None
    with pytest.raises(ValueError):
        s.recommend(ctx(), now_s=0.1)                    # time must not go backwards


def test_pid_supervisor_holds_a_profile_for_the_minimum_dwell_time():
    s = _supervisor(minimum_dwell_s=10.0)
    first = s.recommend(ctx(), now_s=0.0).profile_name
    names = {s.recommend(ctx(error=e, error_rate=-e), now_s=0.5 + i * 0.1).profile_name
             for i, e in enumerate(np.linspace(-1, 1, 15))}
    assert names == {first}


def test_pid_supervisor_validates_configuration():
    with pytest.raises(ValueError):
        _supervisor(temperature=0.0)
    with pytest.raises(ValueError):
        PIDGains(-1, 0, 0)
    with pytest.raises(ValueError):
        MotorContext(0, 0, 0, 0, -1, 0)


def test_ccqdf_qpdm_benchmark_quick_runs_and_reports_controls():
    sys.path.insert(0, str(ROOT / 'benchmarks'))
    import ccqdf_qpdm_benchmark as b
    res = b.main(['--quick'])
    c = res['ccqdf']['control']
    assert c['classical expected cost']['mean_cost'] < c['oracle']['mean_cost'] + 0.15   # little to gain from context
    assert c['CCQDF']['mean_cost'] > c['oracle']['mean_cost']
    assert res['qpdm']['task']['QPDM classical features']['accuracy'] > 0.6
