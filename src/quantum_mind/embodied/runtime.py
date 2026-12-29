"""Running the system on a robot: a hardware interface, an independent safety filter and a fixed-rate control loop.

Nothing in this module has been run on real hardware. :class:`SimulatedHardware` implements the interface on the simulator so
the loop, the safety filter and the failure handling are tested; a dev-kit driver has to implement :class:`MotorHardware` (three
methods) and be validated on the bench.

The safety filter (:class:`SafetyLayer`) sits between every command and the motor and does **not** depend on the learned model,
the agent, the supervisor or a language model: it clamps the command, limits its rate of change, refuses to drive past soft
position limits (judged by the raw encoder as well as by the estimate), and latches a stop that only a human releases. A command
or reading that is not a finite number latches it. If the loop raises for any reason the runtime latches and calls
``hardware.stop()`` before the exception leaves it, and :meth:`ControlRuntime.run` always ends with the motor stopped unless told
to hold.

Sensors the agent needs: a position encoder (workspace units, -1..1) and an accelerometer on the moving part (``a_mems``,
m/s^2). A drive with an encoder only cannot run :class:`~quantum_mind.embodied.agent.MotorAgent` as it is;
:class:`ControlRuntime` refuses to start rather than run degraded without saying so. The quantum accelerometer (``a_q``) is
optional, and no quantum accelerometer exists on a dev kit: it is simulated.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .agent import MotorAgent
from .brain import BackgroundBrain, LocalLLMBrain, Mode, Supervisor
from .state import SensedMotor


class MotorHardware(Protocol):
    """What a dev-kit driver must provide."""

    def read(self) -> dict:
        """``{'t': seconds, 'enc': position in -1..1 or None, 'a_mems': m/s^2 or None, 'a_q': m/s^2 or None}`` (latest values)."""

    def write(self, u: float) -> None:
        """Send a normalised command in [-1, 1] (the driver maps it to voltage, PWM or current)."""

    def stop(self) -> None:
        """Cut torque / apply the brake. Must be safe to call at any time, repeatedly.

        After ``stop`` the driver must ignore commands until its optional ``enable()`` is called; the runtime calls it when
        motion is allowed again. A driver may set ``realtime = True`` to have the runtime keep wall-clock time.

        A driver that counts its stops in ``stop_count`` and accepts ``enable(since=count)`` lets the runtime notice a ``stop``
        that came from somewhere else (another thread, a signal handler) and latch, instead of enabling the motor again.
        """


class SimulatedHardware:
    """The simulator behind the :class:`MotorHardware` interface."""

    def __init__(self, faults=(), seed=0, theta0=0.0, drop_telemetry_at=None, **kw):
        self.sm = SensedMotor(faults=faults, **kw)
        self.rng = np.random.default_rng(seed)
        self.sm.reset(theta0, self.rng)
        self._last = dict(t=0.0, enc=float(theta0), a_mems=0.0, a_q=None)
        self.stopped, self.drop_at, self._u = False, drop_telemetry_at, 0.0
        self.stop_calls = 0

    @property
    def stop_count(self):
        return self.stop_calls

    def read(self):
        return dict(self._last)

    def write(self, u):
        self._u = 0.0 if self.stopped else float(u)
        m = self.sm.step(self._u)
        if self.drop_at is None or self.sm.t < self.drop_at:
            self._last = dict(t=self.sm.t, enc=m['enc'], a_mems=m['a_mems'], a_q=m['a_q'])

    def stop(self):
        self.stopped = True
        self.stop_calls += 1

    def enable(self, since=None):
        if since is not None and since != self.stop_calls:
            return False
        self.stopped = False
        return True

    @property
    def position(self):
        return self.sm.m.theta


@dataclass
class SafetyLimits:
    u_max: float = 0.8                 # fraction of full command allowed
    slew: float = 0.25                 # largest change of command per control step
    soft_limit: float = 0.95           # workspace position beyond which outward commands are refused

    def __post_init__(self):
        if not 0 <= self.u_max <= 1:
            raise ValueError('u_max must be between 0 and 1')
        if not self.slew > 0 or not self.soft_limit > 0:               # also refuses NaN, which would switch the guard off
            raise ValueError('slew and soft_limit must be positive numbers')


class SafetyLayer:
    """Last line of defence between any command and the motor; independent of the AI.

    Parameters
    ----------
    limits : SafetyLimits, optional
    estop : callable, optional
        Emergency-stop input: returns True while the stop button is pressed (for example a GPIO read). A press latches
        the layer at the next :meth:`check`; :meth:`release` is refused while it is still pressed.
    watchdog : float, optional
        Seconds without a :meth:`kick` (fresh telemetry from the drive) after which :meth:`check` latches the layer. The time
        also runs from the first :meth:`check` and from a :meth:`release`, so telemetry that never arrives is caught.
    clock : callable, optional
        Time source for the watchdog (default :func:`time.monotonic`).

    This software layer does not replace a hardware emergency stop that cuts motor power on its own.
    """

    def __init__(self, limits=None, estop=None, watchdog=None, clock=time.monotonic):
        self.lim, self.u_prev, self.latched, self.log = limits or SafetyLimits(), 0.0, False, []
        if watchdog is not None and not 0 < watchdog < math.inf:
            raise ValueError('watchdog must be a positive number of seconds, or None')
        self.estop, self.watchdog, self.clock = estop, watchdog, clock
        self.last_kick = None

    def kick(self):
        """Fresh telemetry arrived: reset the watchdog."""
        self.last_kick = self.clock()

    def check(self):
        """Poll the emergency stop and the watchdog; latch if either trips. Returns True if the layer is latched."""
        if not self.latched:
            if self.estop is not None and self.estop():
                self.latch('emergency stop')
            elif self.watchdog is not None:
                if self.last_kick is None:
                    self.kick()
                elif not self.clock() - self.last_kick <= self.watchdog:
                    self.latch('watchdog: no telemetry for %.3f s' % (self.clock() - self.last_kick))
        return self.latched

    def filter(self, u, *positions):
        """Safe version of command ``u``. ``positions`` are readings or estimates of the position (None if unknown); an outward
        command is refused if any of them is past the soft limit."""
        known = [p for p in positions if p is not None]
        if not self.latched and not all(math.isfinite(v) for v in (u, *known)):
            self.latch('command or position is not a finite number')
        if self.latched:
            self.u_prev = 0.0
            return 0.0
        u = float(np.clip(u, -self.lim.u_max, self.lim.u_max))
        u = float(np.clip(u, self.u_prev - self.lim.slew, self.u_prev + self.lim.slew))
        if not math.isfinite(u):                                       # a limit was set to NaN after construction
            self.latch('safety limits are not finite numbers')
            self.u_prev = 0.0
            return 0.0
        if any((not p <= self.lim.soft_limit and u > 0) or (not p >= -self.lim.soft_limit and u < 0) for p in known):
            self.log.append('soft limit')
            u = 0.0
        self.u_prev = u
        return u

    def latch(self, reason):
        self.latched = True
        self.log.append('latched: ' + reason)

    def release(self):
        """Human action only. Refused (returns False) while the emergency stop is pressed."""
        if self.estop is not None and self.estop():
            self.log.append('release refused: emergency stop pressed')
            return False
        self.latched, self.u_prev = False, 0.0
        self.kick()                                                    # the watchdog keeps running: dead telemetry latches again
        return True


class ControlRuntime:
    """Control loop: read, estimate, control, supervise, filter for safety, write. One :meth:`step` is one control period.

    Parameters
    ----------
    hardware : MotorHardware
    act : callable
        ``act(target, theta, omega) -> command``.
    brain : optional
        Brain of the :class:`~quantum_mind.embodied.brain.Supervisor`. A
        :class:`~quantum_mind.embodied.brain.LocalLLMBrain` is run in the background, so that a slow language model cannot
        hold up the loop, the emergency stop or the watchdog.
    safety : SafetyLayer, optional
        Default: standard limits, with a 0.5 s watchdog when the loop runs in real time.
    dt : float
        Control period in seconds.
    realtime : bool, optional
        Keep wall-clock time: :meth:`run` waits for the next period and the heartbeat uses measured time. By default this is
        what the hardware asks for (``hardware.realtime``); the simulator runs as fast as it can. A caller that uses
        :meth:`step` directly has to keep the period itself.
    """

    def __init__(self, hardware, act, brain=None, safety=None, heal=True, dt=0.05, realtime=None):
        if not 0 < dt < math.inf:
            raise ValueError('dt must be a positive number of seconds')
        self.hw, self.act, self.dt = hardware, act, dt
        self.realtime = bool(getattr(hardware, 'realtime', False)) if realtime is None else bool(realtime)
        if isinstance(brain, LocalLLMBrain):
            brain = BackgroundBrain(brain)
        self.agent, self.sup = MotorAgent(heal=heal, dt=dt), Supervisor(brain=brain, dt=dt)
        self.safety = safety or SafetyLayer(watchdog=0.5 if self.realtime else None)
        self.target, self.th, self.om, self.u, self.started = 0.0, 0.0, 0.0, 0.0, False
        self.raw: float | None = None                                  # last encoder reading, before any estimation
        self._t_prev, self._t0, self._halted = -math.inf, time.monotonic(), True
        self._stops: int | None = None                                 # stops of the driver that this runtime knows about

    @property
    def mode(self):
        """Mode of the supervisor, or SAFE_STOP while the safety layer is latched."""
        return Mode.SAFE_STOP if self.safety.latched else self.sup.mode

    def _note_stops(self):
        self._stops = getattr(self.hw, 'stop_count', None)

    def _stopped_elsewhere(self):
        return self._stops is not None and self.hw.stop_count != self._stops

    def _enable(self):
        enable = getattr(self.hw, 'enable', None)
        if enable is None:
            return True
        if self._stops is None:
            enable()
            return True
        return enable(since=self._stops) is not False

    def start(self):
        m = self.hw.read()
        if m.get('enc') is None or m.get('a_mems') is None:
            raise RuntimeError('the motor agent needs a position encoder and an accelerometer on the moving part; this hardware reports '
                               'enc=%r, a_mems=%r' % (m.get('enc'), m.get('a_mems')))
        if not self._finite(m):
            raise RuntimeError('the first reading is not a finite number: %r' % (m,))
        self.agent.reset(m['enc'])
        self._t_prev = m['t']
        self.th, self.om, self.raw, self.started = m['enc'], 0.0, m['enc'], True
        self.safety.kick()

    @staticmethod
    def _finite(m):
        return all(m.get(k) is None or math.isfinite(m[k]) for k in ('t', 'enc', 'a_mems', 'a_q'))

    def _halt(self, reason=None):
        """Latch first, so that nothing can drive the motor even if the driver fails to stop it."""
        if reason is not None and not self.safety.latched:
            self.safety.latch(reason)
        self._halted, self.u = True, 0.0
        self.hw.stop()
        self._note_stops()

    def step(self, target=None):
        if target is not None:
            if not math.isfinite(target):
                self._halt('target is not a finite number')
                raise ValueError('target must be a finite number')
            self.target = target
        try:
            if self._stops is None:
                self._note_stops()
            if not self.started:
                self.start()
            u = 0.0
            if self._stopped_elsewhere() and not self.safety.latched:
                self._halt('the motor was stopped from outside the runtime')
            if not self.safety.check():                                # emergency stop and watchdog
                u = self.sup.limit(self.agent.control(float(self.act(self.target, self.th, self.om))))
                u = self.safety.filter(u, self.th, self.raw)
            if self.sup.mode == Mode.SAFE_STOP:
                self._halt('supervisor safe stop')
            if self.safety.latched:
                u = 0.0
                self._halt()                                           # keep torque off while latched (stop is idempotent)
            else:
                if self._halted:                                       # a person released the latch, or a new run begins
                    self._halted = not self._enable()
                if self._halted:
                    self._halt('the motor was stopped from outside the runtime')
                    u = 0.0
                else:
                    self.hw.write(u)
            m = self.hw.read()
            if not self._finite(m):
                self._halt('reading is not a finite number')
                return self.mode
            fresh = m['t'] > self._t_prev
            self._t_prev = m['t']
            if fresh:
                self.safety.kick()
                if m['enc'] is not None:
                    self.raw = m['enc']
                self.th, self.om = self.agent.step(dict(enc=m['enc'], a_mems=m['a_mems'], a_q=m['a_q']), u)
            t = time.monotonic() - self._t0 if self.realtime else self.sup.k * self.dt + self.dt
            self.sup.observe(dict(t=t, agent=self.agent, a_q=m['a_q'], fresh=fresh))
            self.u = u
            if self.sup.mode == Mode.SAFE_STOP:                        # decided just now: do not wait for the next period
                self._halt('supervisor safe stop')
        except BaseException:
            if not self.safety.latched:
                self.safety.latch('exception in the control loop')
            try:
                self._halt()
            except Exception as e:                                     # keep the original exception
                self.safety.log.append('stop failed: %r' % e)
            raise
        return self.mode

    def run(self, steps, schedule=None, hold=False):
        """Run ``steps`` periods; ``schedule`` maps a step index to a new target.

        The motor is stopped when the run ends, for whatever reason. With ``hold=True`` a run that ends normally leaves the last
        command active: only for a caller that goes straight on with :meth:`step`, because nothing polls the emergency stop
        in between.

        Returns :attr:`mode`: ``SAFE_STOP`` if the safety layer latched. A stop of the motor from outside during the run also
        latches it, so that only ``safety.release()`` allows motion again.
        """
        schedule = schedule or {}
        done = False
        if not self.safety.latched:
            self.safety.kick()                                         # the time since the last run was not a loss of telemetry
            self._note_stops()                                         # stops before this run do not count against it
        due = time.monotonic()
        try:
            for k in range(steps):
                self.step(schedule.get(k))
                if self.realtime:
                    due += self.dt
                    wait = due - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                    else:
                        due = time.monotonic()                         # late: do not catch up with a burst of steps
            done = True
        finally:
            if not (done and hold):
                self._halt()
        return self.mode
