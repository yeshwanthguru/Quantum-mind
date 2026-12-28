r"""Three-dimensional strapdown inertial navigation with an error-state Kalman filter (classical; simulated data).

* :func:`strapdown_step` integrates one IMU sample (body-frame angular rate and specific force) into position, velocity
  and attitude (unit quaternion, body to navigation frame; navigation frame z up, gravity ``(0, 0, -g)``).
* :func:`simulate_imu` makes a smooth 3D trajectory and the IMU samples it produces, with biases, bias random walks and
  white noise (simulated; the trajectory is generated with the same integrator, so a perfect IMU reproduces it exactly).
* :class:`ErrorStateKF` is the standard 15-state error-state (indirect) Kalman filter: errors in position, velocity,
  attitude (small angle), accelerometer bias and gyroscope bias, propagated with the linearised strapdown equations and
  corrected by position fixes (GNSS, a motion-capture system, a map match), followed by error injection and reset.

Error dynamics (continuous time, :math:`R` body-to-navigation rotation, :math:`\tilde a, \tilde\omega` measurements):

.. math::

    \delta\dot p = \delta v,\quad \delta\dot v = -R[\tilde a - b_a]_\times \delta\theta - R\,\delta b_a,\quad
    \delta\dot\theta = -[\tilde\omega - b_g]_\times \delta\theta - \delta b_g,\quad \delta\dot b_a = w_a,\quad \delta\dot b_g = w_g.

This follows Solà (2017), *Quaternion kinematics for the error-state Kalman filter*, arXiv:1711.02508. The quantum
accelerometers elsewhere in :mod:`quantum_mind.sensing` enter here only as a smaller accelerometer bias walk.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ['quat_mul', 'quat_exp', 'quat_to_rot', 'strapdown_step', 'IMUData', 'simulate_imu', 'ErrorStateKF', 'navigate']

G = 9.80665
GRAVITY = np.array([0.0, 0.0, -G])


def quat_mul(p, q):
    """Hamilton product of quaternions ``(w, x, y, z)``."""
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return np.array([pw * qw - px * qx - py * qy - pz * qz, pw * qx + px * qw + py * qz - pz * qy,
                     pw * qy - px * qz + py * qw + pz * qx, pw * qz + px * qy - py * qx + pz * qw])


def quat_exp(phi):
    """Quaternion of the rotation vector ``phi`` (radians)."""
    a = float(np.linalg.norm(phi))
    if a < 1e-12:
        return np.array([1.0, *(0.5 * np.asarray(phi))]) / np.sqrt(1 + 0.25 * a * a)
    return np.array([np.cos(a / 2), *(np.sin(a / 2) * np.asarray(phi) / a)])


def quat_to_rot(q):
    """Rotation matrix of a unit quaternion."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def strapdown_step(p, v, q, gyro, accel, dt):
    """One strapdown update. Returns the new ``(p, v, q)``."""
    a_nav = quat_to_rot(q) @ accel + GRAVITY
    p = p + v * dt + 0.5 * a_nav * dt * dt
    v = v + a_nav * dt
    q = quat_mul(q, quat_exp(gyro * dt))
    return p, v, q / np.linalg.norm(q)


@dataclass
class IMUData:
    """Simulated IMU record. ``t`` (T,), ``gyro`` and ``accel`` (T, 3) measurements, truth ``p``, ``v`` (T+1, 3) and ``q``
    (T+1, 4), and the true biases ``ba``, ``bg`` (T, 3)."""
    t: np.ndarray
    dt: float
    gyro: np.ndarray
    accel: np.ndarray
    p: np.ndarray
    v: np.ndarray
    q: np.ndarray
    ba: np.ndarray
    bg: np.ndarray


def simulate_imu(duration=60.0, rate_hz=100.0, accel_noise=0.02, gyro_noise=1e-3, accel_bias=0.05, gyro_bias=2e-3,
                 accel_walk=1e-3, gyro_walk=1e-5, perfect=False, seed=0):
    """A smooth 3D trajectory (a vehicle or arm moving through space) and its IMU samples (simulated data).

    Noise values are per-sample white-noise standard deviations (m/s^2, rad/s), bias values are initial bias spreads,
    walks are random-walk densities per root second. ``perfect=True`` gives noise- and bias-free samples.

    Returns
    -------
    IMUData
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / rate_hz
    T = int(round(duration * rate_hz))
    t = np.arange(T) * dt
    f = rng.uniform(0.05, 0.3, (2, 3))
    ph = rng.uniform(0, 2 * np.pi, (2, 3))
    w_true = 0.3 * np.sin(2 * np.pi * f[0] * t[:, None] + ph[0])                         # body rates, rad/s
    a_nav_wanted = 1.0 * np.sin(2 * np.pi * f[1] * t[:, None] + ph[1])                   # navigation-frame acceleration
    p, v, q = np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0])
    P, V, Q = [p], [v], [q]
    f_true = np.zeros((T, 3))
    for k in range(T):
        f_true[k] = quat_to_rot(q).T @ (a_nav_wanted[k] - GRAVITY)                       # specific force in the body
        p, v, q = strapdown_step(p, v, q, w_true[k], f_true[k], dt)
        P.append(p)
        V.append(v)
        Q.append(q)
    if perfect:
        ba = bg = np.zeros((T, 3))
        return IMUData(t, dt, w_true, f_true, np.array(P), np.array(V), np.array(Q), ba, bg)
    ba = accel_bias * rng.standard_normal(3) + np.cumsum(accel_walk * np.sqrt(dt) * rng.standard_normal((T, 3)), axis=0)
    bg = gyro_bias * rng.standard_normal(3) + np.cumsum(gyro_walk * np.sqrt(dt) * rng.standard_normal((T, 3)), axis=0)
    gyro = w_true + bg + gyro_noise * rng.standard_normal((T, 3))
    accel = f_true + ba + accel_noise * rng.standard_normal((T, 3))
    return IMUData(t, dt, gyro, accel, np.array(P), np.array(V), np.array(Q), ba, bg)


class ErrorStateKF:
    """15-state error-state Kalman filter for strapdown navigation with position fixes.

    Parameters
    ----------
    dt : float
        IMU period.
    accel_noise, gyro_noise : float
        Per-sample white-noise standard deviations of the IMU.
    accel_walk, gyro_walk : float
        Bias random-walk densities.
    accel_bias, gyro_bias : float
        Initial bias uncertainty (standard deviation).
    estimate_biases : bool
        False freezes the bias states (ablation: an INS filter that ignores sensor bias).
    """

    def __init__(self, dt, accel_noise=0.02, gyro_noise=1e-3, accel_walk=1e-3, gyro_walk=1e-5, accel_bias=0.05,
                 gyro_bias=2e-3, estimate_biases=True, p0=None, v0=None, q0=None):
        self.dt = dt
        self.p = np.zeros(3) if p0 is None else np.array(p0, float)
        self.v = np.zeros(3) if v0 is None else np.array(v0, float)
        self.q = np.array([1.0, 0, 0, 0]) if q0 is None else np.array(q0, float)
        self.ba, self.bg = np.zeros(3), np.zeros(3)
        self.est_b = estimate_biases
        sb = (accel_bias, gyro_bias) if estimate_biases else (0.0, 0.0)
        self.P = np.diag([1e-4] * 3 + [1e-4] * 3 + [1e-4] * 3 + [sb[0] ** 2] * 3 + [sb[1] ** 2] * 3)
        # discrete process noise: per-sample white noise sigma gives velocity / angle increments of sigma*dt per step;
        # bias random walks of density w give w^2 dt per step (frozen when the biases are not estimated)
        walk = (accel_walk ** 2 * dt, gyro_walk ** 2 * dt) if estimate_biases else (0.0, 0.0)
        self.Qn = np.diag([(accel_noise * dt) ** 2] * 3 + [(gyro_noise * dt) ** 2] * 3 + [walk[0]] * 3 + [walk[1]] * 3)

    def propagate(self, gyro, accel):
        """Strapdown with bias-corrected samples, and covariance propagation."""
        a, w = accel - self.ba, gyro - self.bg
        R = quat_to_rot(self.q)
        self.p, self.v, self.q = strapdown_step(self.p, self.v, self.q, w, a, self.dt)
        F = np.eye(15)
        dt = self.dt
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -R @ _skew(a) * dt
        F[6:9, 6:9] = quat_to_rot(quat_exp(-w * dt))
        if self.est_b:
            F[3:6, 9:12] = -R * dt
            F[6:9, 12:15] = -np.eye(3) * dt
        G_ = np.zeros((15, 12))
        G_[3:6, 0:3], G_[6:9, 3:6], G_[9:12, 6:9], G_[12:15, 9:12] = R, np.eye(3), np.eye(3), np.eye(3)
        Qc = self.Qn
        self.P = F @ self.P @ F.T + G_ @ Qc @ G_.T

    def update_position(self, z, std):
        """Correct with a position fix ``z`` (navigation frame) of standard deviation ``std``."""
        if not (np.isfinite(z).all() and np.isfinite(std) and std > 0):
            raise ValueError('a position fix must be finite, with a positive standard deviation')
        H = np.zeros((3, 15))
        H[:, 0:3] = np.eye(3)
        S = H @ self.P @ H.T + std ** 2 * np.eye(3)
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ (np.asarray(z) - self.p)
        I_KH = np.eye(15) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ (std ** 2 * np.eye(3)) @ K.T            # Joseph form
        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        self.q = quat_mul(self.q, quat_exp(dx[6:9]))
        self.q /= np.linalg.norm(self.q)
        if self.est_b:
            self.ba = self.ba + dx[9:12]
            self.bg = self.bg + dx[12:15]


def navigate(data, fix_period=None, fix_std=0.5, filter_kw=None, seed=0):
    """Run strapdown navigation (``fix_period=None``) or the error-state filter with position fixes on ``data``.

    Fixes are the true position plus Gaussian noise of ``fix_std`` every ``fix_period`` seconds (simulated).

    Returns
    -------
    dict
        ``p`` (T+1, 3) estimated positions, ``err`` (T+1,) position error norm, ``rms`` and ``final`` errors,
        ``att_err_deg`` final attitude error, and the final bias estimates.
    """
    rng = np.random.default_rng(seed)
    kf = ErrorStateKF(data.dt, p0=data.p[0], v0=data.v[0], q0=data.q[0], **(filter_kw or {}))
    every = None if fix_period is None else max(1, int(round(fix_period / data.dt)))
    P = [kf.p.copy()]
    for k in range(len(data.t)):
        kf.propagate(data.gyro[k], data.accel[k])
        if every and (k + 1) % every == 0:
            kf.update_position(data.p[k + 1] + fix_std * rng.standard_normal(3), fix_std)
        P.append(kf.p.copy())
    err = np.linalg.norm(np.array(P) - data.p, axis=1)
    dq = quat_mul(np.array([data.q[-1][0], *(-data.q[-1][1:])]), kf.q)
    att = float(np.degrees(2 * np.arctan2(np.linalg.norm(dq[1:]), abs(dq[0]))))   # accurate near zero, unlike arccos
    return dict(p=P, err=err, rms=float(np.sqrt(np.mean(err ** 2))), final=float(err[-1]), att_err_deg=att,
                ba=kf.ba.copy(), bg=kf.bg.copy())
