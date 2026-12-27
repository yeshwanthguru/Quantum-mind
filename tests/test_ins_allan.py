"""3D strapdown INS, error-state Kalman filter and Allan-variance fitting (simulated data)."""
import numpy as np

from quantum_mind.sensing import ErrorStateKF, allan_deviation, fit_allan, navigate, simulate_imu, simulate_imu_noise
from quantum_mind.sensing.ins import quat_exp, quat_mul, quat_to_rot


def test_quaternion_helpers():
    q = quat_exp(np.array([0, 0, np.pi / 2]))
    assert np.allclose(quat_to_rot(q) @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(quat_mul(q, quat_exp(np.array([0, 0, -np.pi / 2]))), [1, 0, 0, 0])


def test_perfect_imu_reproduces_the_trajectory():
    d = simulate_imu(duration=10, perfect=True)
    r = navigate(d)
    assert r['final'] < 1e-9 and r['att_err_deg'] < 1e-6


def test_eskf_with_fixes_bounds_drift_and_estimates_biases():
    d = simulate_imu(duration=30, seed=1)
    free, eskf = navigate(d), navigate(d, fix_period=1.0)
    nobias = navigate(d, fix_period=1.0, filter_kw=dict(estimate_biases=False))
    assert eskf['rms'] < 1.0 < free['rms'] and eskf['rms'] < nobias['rms']
    assert np.linalg.norm(eskf['ba'] - d.ba[-1]) < 0.5 * np.linalg.norm(d.ba[-1])
    kf = ErrorStateKF(0.01)
    assert np.allclose(kf.P, kf.P.T) and kf.P.shape == (15, 15)


def test_allan_fit_recovers_white_noise_and_random_walk():
    x = simulate_imu_noise(200000, 100.0, N=2e-3, K=2e-5, rng=np.random.default_rng(4))
    t, a, n = allan_deviation(x, 100.0)
    f = fit_allan(t, a, terms=('N', 'K'), weights=n)
    assert abs(f['N'] / 2e-3 - 1) < 0.05 and 0.3 < f['K'] / 2e-5 < 3
    full = fit_allan(t, a)
    assert set('QNBK') <= set(full) and np.all(np.isfinite(full['model']))
    t2, a2, _ = allan_deviation(simulate_imu_noise(20000, 100.0, N=1e-3), 100.0, taus=[0.01, 0.1, 1.0])
    assert np.allclose(a2 * np.sqrt(t2), 1e-3, rtol=0.2)               # white noise: adev = N / sqrt(tau)
