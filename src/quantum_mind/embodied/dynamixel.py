"""Driver for one Dynamixel X-series servo (Protocol 2.0) behind :class:`~quantum_mind.embodied.runtime.MotorHardware`.

Not validated on a real servo. The packet format, CRC and control-table addresses follow the published Protocol 2.0 and
X-series (XM430/XL430) e-manuals; :class:`SerialStandIn` is a simulated servo that speaks the same protocol over a fake serial
port, so the driver, the runtime and the safety layer can be tested end to end without hardware (hardware-in-the-loop with a
stand-in). Before use on a real servo: check the addresses against your model's control table, set the servo to PWM control
mode (operating mode 16) with the Dynamixel Wizard, start with a low ``pwm_limit``, and keep a hardware emergency stop that
cuts power independently of this code.

A Dynamixel has a position encoder but no accelerometer. :class:`~quantum_mind.embodied.agent.MotorAgent` needs one on the
moving part, so pass a callable ``accel()`` that returns m/s^2 from an IMU mounted on the horn, or the runtime refuses to start.

Usage with pyserial (not a dependency of this package)::

    import serial
    port = serial.Serial('/dev/ttyUSB0', 57600, timeout=0.02)
    motor = DynamixelMotor(port, dxl_id=1, accel=imu.read_x)
"""
from __future__ import annotations

import threading
import time

import numpy as np

__all__ = ['crc16', 'make_packet', 'parse_status', 'DynamixelError', 'DynamixelHardwareFault', 'DynamixelRefused',
           'DynamixelMotor', 'SerialStandIn', 'ADDR']

#: X-series control-table addresses (address, size in bytes).
ADDR = {'operating_mode': (11, 1), 'torque_enable': (64, 1), 'hardware_error': (70, 1), 'bus_watchdog': (98, 1), 'goal_pwm': (100, 2),
        'present_velocity': (128, 4), 'present_position': (132, 4)}
PING, READ, WRITE, STATUS = 0x01, 0x02, 0x03, 0x55
HEADER = bytes([0xFF, 0xFF, 0xFD, 0x00])
PWM_MODE = 16


class DynamixelError(RuntimeError):
    """Bad packet, timeout or an error reported by the servo."""


class DynamixelHardwareFault(DynamixelError):
    """The servo reports a hardware fault (overload, overheating, voltage, encoder or electrical shock)."""


class DynamixelRefused(DynamixelError):
    """The servo received the instruction and refused it (for example goal PWM after its own bus watchdog has tripped)."""


def crc16(data: bytes) -> int:
    """CRC-16 of Protocol 2.0 (polynomial 0x8005, initial value 0, not reflected)."""
    crc = 0
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x8005) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def _stuff(body: bytes) -> bytes:
    """Byte stuffing: 0xFF 0xFF 0xFD inside a packet gets an extra 0xFD."""
    out, i = bytearray(), 0
    while i < len(body):
        out.append(body[i])
        if body[i:i + 3] == b'\xff\xff\xfd':
            out += b'\xff\xfd'
            out.append(0xFD)
            i += 3
            continue
        i += 1
    return bytes(out)


def _unstuff(body: bytes) -> bytes:
    return body.replace(b'\xff\xff\xfd\xfd', b'\xff\xff\xfd')


def make_packet(dxl_id: int, instruction: int, params: bytes = b'') -> bytes:
    """Instruction (or status) packet: header, id, length, instruction, stuffed parameters, CRC."""
    params = _stuff(bytes(params))
    length = len(params) + 3                                          # instruction + 2 CRC bytes
    body = HEADER + bytes([dxl_id, length & 0xFF, length >> 8, instruction]) + params
    c = crc16(body)
    return body + bytes([c & 0xFF, c >> 8])


def _read_packet(port, timeout=0.05):
    """Read one packet from ``port``; returns ``(id, instruction, params)``."""
    buf, t0 = bytearray(), time.monotonic()
    while True:
        if not time.monotonic() - t0 <= timeout:                    # also when a noisy line keeps sending bytes, or timeout is NaN
            raise DynamixelError('timeout waiting for a packet')
        chunk = port.read(1)
        if chunk:
            buf += chunk
            while buf and buf[:4] != HEADER[:len(buf[:4])]:          # resynchronise on the header
                del buf[0]
            if len(buf) >= 7:
                need = 7 + (buf[5] | buf[6] << 8)
                if len(buf) >= need:
                    break
    pkt = bytes(buf)
    if crc16(pkt[:-2]) != (pkt[-2] | pkt[-1] << 8):
        raise DynamixelError('CRC mismatch')
    return pkt[4], pkt[7], _unstuff(pkt[8:-2])


def _read_status(port, dxl_id, timeout=0.05):
    """``(alert, parameters)`` of a status packet; the alert bit says that the servo has a hardware fault."""
    pid, inst, params = _read_packet(port, timeout)
    if inst != STATUS or pid != dxl_id:
        raise DynamixelError('unexpected packet (id %d, instruction 0x%02x)' % (pid, inst))
    if not params:
        raise DynamixelError('status packet without an error byte')
    code = params[0] & 0x7F
    if code:                                                        # 0x03: our packet arrived damaged, which a retry can cure
        raise (DynamixelError if code == 0x03 else DynamixelRefused)('servo reported error 0x%02x' % params[0])
    return bool(params[0] & 0x80), params[1:]


def parse_status(port, dxl_id, timeout=0.05):
    """Read a status packet from servo ``dxl_id``; returns its parameters or raises on a reported error."""
    return _read_status(port, dxl_id, timeout)[1]


def _le(value, size):
    return int(value).to_bytes(size, 'little', signed=value < 0)


class DynamixelMotor:
    """One Dynamixel servo in PWM mode as :class:`~quantum_mind.embodied.runtime.MotorHardware`.

    Parameters
    ----------
    port
        Any object with ``write(bytes)`` and ``read(n) -> bytes`` (for example ``serial.Serial``). ``read`` must return after a short
        time without data: a pyserial port needs a ``timeout``, and one without it is refused, because :meth:`stop` could wait forever.
    dxl_id : int
        Servo ID (0 to 252).
    accel : callable, optional
        Returns the acceleration of the moving part in m/s^2 (an IMU on the horn); without it ``a_mems`` is None.
    center, half_range : int
        Encoder ticks of workspace 0 and of one workspace unit (X-series: 4096 ticks per turn).
    pwm_limit : int
        Goal PWM sent for a command of 1 (1 to 885, the X-series maximum; start low).
    clock : callable
        Time source for the ``t`` field (default :func:`time.monotonic`).
    bus_watchdog : float or None
        Seconds without any packet after which the **servo itself** stops (register 98, firmware 38 or later), so that a
        killed program or a pulled cable cannot leave the motor running. None switches it off.
    timeout : float
        Seconds to wait for each reply (finite and positive).

    Attributes
    ----------
    stop_confirmed : bool
        Whether the torque was read back as off after the last :meth:`stop`. If False, use the hardware emergency stop.
    stop_count : int
        Number of calls of :meth:`stop`. It lets a caller see that somebody else stopped the motor.

    :meth:`stop` may be called from another thread or from a signal handler: it also cancels an :meth:`enable` in progress.
    """

    def __init__(self, port, dxl_id=1, accel=None, center=2048, half_range=1024, pwm_limit=300, clock=time.monotonic,
                 timeout=0.05, bus_watchdog=0.5):
        self.port, self.id, self.accel, self.clock, self.timeout = port, int(dxl_id), accel, clock, timeout
        if not 0 <= self.id <= 252:
            raise ValueError('dxl_id must be between 0 and 252')
        if not 0 < timeout < np.inf:                                # stop() could wait forever
            raise ValueError('timeout must be finite and positive')
        if getattr(port, 'timeout', 0) is None:
            raise ValueError('the port blocks until data arrive, so stop() could wait forever: open it with a timeout, for example 0.02 s')
        self.center, self.half_range, self.pwm_limit = int(center), float(half_range), int(pwm_limit)
        if not 1 <= self.pwm_limit <= 885:
            raise ValueError('pwm_limit must be between 1 and 885')
        if not 0 < self.half_range < np.inf:
            raise ValueError('half_range must be positive')
        if bus_watchdog is not None and not 0.02 <= bus_watchdog <= 2.54:
            raise ValueError('bus_watchdog must be between 0.02 and 2.54 seconds')
        self.bus_watchdog = bus_watchdog
        self.errors, self.alert, self.stop_confirmed = 0, False, False
        self._lock = threading.RLock()                              # one transaction at a time on the bus
        # "Allowed" and "torque on" are stored as the stop count they belong to, so a stop() at any moment ends both at once
        self.stop_count = 0
        self._allowed_at, self._torque_at, self._checks = 0, -1, 0
        self.realtime = not getattr(port, 'simulated', False)
        self._last = dict(t=-1.0, enc=None, a_mems=None, a_q=None)

    @property
    def halted(self):
        """bool: stopped; commands are ignored until :meth:`enable`."""
        return self._allowed_at != self.stop_count

    @property
    def torque(self):
        """bool: torque was enabled and not stopped since."""
        return self._torque_at == self.stop_count

    def _txn(self, instruction, params=b''):
        with self._lock:
            flush = getattr(self.port, 'reset_input_buffer', None)
            if flush is not None:                                   # drop late replies, or every later answer is off by one
                flush()
            self.port.write(make_packet(self.id, instruction, params))
            self.alert, data = _read_status(self.port, self.id, self.timeout)
            return data

    def write_register(self, name, value):
        addr, size = ADDR[name]
        self._txn(WRITE, _le(addr, 2) + _le(value, size))

    def read_register(self, name):
        addr, size = ADDR[name]
        data = self._txn(READ, _le(addr, 2) + _le(size, 2))
        if len(data) != size:
            raise DynamixelError('expected %d bytes for %s, got %d' % (size, name, len(data)))
        return int.from_bytes(data, 'little', signed=True)

    def ping(self):
        """True if the servo answers."""
        try:
            self._txn(PING)
            return True
        except DynamixelError:
            return False

    def enable(self, since=None):
        """Put the servo in PWM mode with a goal of 0 and enable torque. Needed after :meth:`stop` before it moves again.

        Returns True when the servo is enabled. A :meth:`stop` that arrives meanwhile wins: torque is off and the result is
        False. ``since`` is the :attr:`stop_count` the caller last saw; if the motor was stopped after that, nothing is sent.
        """
        stops = self.stop_count if since is None else since
        if self.stop_count != stops:
            return False
        self.stop_confirmed, self._torque_at = False, -1            # until the last packet of this method is acknowledged
        setup = [('torque_enable', 0),                              # the mode can only change with torque off
                 ('operating_mode', PWM_MODE), ('bus_watchdog', 0),  # 0 clears an earlier watchdog stop
                 ('goal_pwm', 0)]
        if self.bus_watchdog is not None:
            setup.append(('bus_watchdog', int(round(self.bus_watchdog / 0.02))))
        try:
            for name, value in setup + [('torque_enable', 1)]:
                with self._lock:
                    if self.stop_count != stops:
                        return False
                    self.write_register(name, value)
            self._allowed_at = self._torque_at = stops
        except DynamixelError:                                      # a lost reply: the goal is still 0 and the caller may try again
            if self.stop_count == stops:                            # otherwise the stop took the reply, and it wins
                raise
        except BaseException:                                       # the port failed or the program is being interrupted
            self._torque_off()
            raise
        finally:
            if self.stop_count != stops:                            # stopped by a signal handler inside the last packet
                self._torque_off()
        return not self.halted

    def read(self):
        """Latest telemetry. If the servo does not answer, the previous reading is returned with its old time stamp, so
        the runtime sees stale telemetry and the safety watchdog can trip. A hardware fault reported by the servo raises
        :class:`DynamixelHardwareFault`, which makes the runtime stop."""
        try:
            pos = self.read_register('present_position')
            fault = self.read_register('hardware_error') & 0xFF if self.alert else 0
        except DynamixelError:
            self.errors += 1
            return dict(self._last)
        if fault:
            raise DynamixelHardwareFault('hardware error status 0x%02x' % fault)
        self._last = dict(t=float(self.clock()), enc=float((pos - self.center) / self.half_range),
                          a_mems=None if self.accel is None else float(self.accel()), a_q=None)
        return dict(self._last)

    def write(self, u):
        """Send the command as goal PWM. A lost or corrupt reply is counted, not raised: one bad packet must not end the
        loop, and persistent loss shows up as stale telemetry, which the safety watchdog catches. A command
        that the servo refuses is raised. Ignored after :meth:`stop` until :meth:`enable`."""
        if not np.isfinite(u):
            raise ValueError('the command must be a finite number')
        stops = self.stop_count
        if self._allowed_at != stops:
            return
        try:
            if not self.torque and not self.enable(since=stops):
                return
            with self._lock:
                if self.stop_count == stops:
                    self.write_register('goal_pwm', int(round(float(np.clip(u, -1, 1)) * self.pwm_limit)))
        except DynamixelRefused:
            raise
        except DynamixelError:
            self.errors += 1

    def stop(self):
        """Torque off, then goal 0, each tried up to three times. Communication failures are counted, not raised.
        :attr:`stop_confirmed` says whether the torque was read back as off, and a hardware e-stop must cover the case that it was not.
        An interrupt (a second Ctrl-C) in the middle starts the stop once more and is then passed on.

        The first torque-off packet is sent at once. If the servo is silent, the call returns after nine waits for a reply, each about
        ``timeout`` or the timeout of the port, whichever is longer: keep both short."""
        self.stop_count += 1                                        # before anything else: cancels enable() and write()
        try:
            self._torque_off()
        except BaseException:
            self._torque_off()
            raise

    def _torque_off(self):
        self.stop_confirmed = False
        self._checks += 1
        size = 5 + self._checks % 8                                 # see _torque_is_off
        self.stop_confirmed = any(self._torque_is_off(size) for _ in range(3))  # first, and whatever happens to the other write
        self._try_write('goal_pwm', 0)

    def _torque_is_off(self, size):
        """Switch the torque off and read it back. An acknowledgement alone proves nothing: if this runs in the middle of another
        transaction, it can be the late reply to the interrupted packet while our own packet was lost.

        ``size`` bytes are read from the torque register on: 5 to 12, changing with every stop. A reply has that length, so
        a late or repeated reply to another read of this driver (1 or 4 bytes), or to the check of an earlier stop, does not pass for it."""
        self._try_write('torque_enable', 0, tries=1)
        try:
            data = self._txn(READ, _le(ADDR['torque_enable'][0], 2) + _le(size, 2))
        except Exception:                                           # noqa: BLE001 - as in _try_write
            self.errors += 1
            return False
        return len(data) == size and data[0] == 0

    def _try_write(self, name, value, tries=3):
        for _ in range(tries):
            try:
                self.write_register(name, value)
                return True
            except Exception:                                       # noqa: BLE001 - stop must be safe to call at any time
                self.errors += 1
        return False


class SerialStandIn:
    """A simulated X-series servo on a fake serial port (for tests without hardware; simulated physics).

    It parses instruction packets written to it, applies them to a :class:`~quantum_mind.embodied.state.SensedMotor` (goal PWM
    becomes the normalised command, one control period per goal-PWM write) and queues status packets for :meth:`read`.
    ``accel()`` gives the simulated accelerometer of the horn. ``drop_after`` stops answering after that many packets
    (a cable pulled out); ``corrupt_every`` flips one byte of every n-th reply.
    """

    simulated = True                                                  # no wall-clock time to keep

    def __init__(self, dxl_id=1, pwm_limit=300, center=2048, half_range=1024, seed=0, theta0=0.0, drop_after=None,
                 corrupt_every=None, **motor_kw):
        from .state import SensedMotor
        self.id, self.pwm_limit, self.center, self.half_range = dxl_id, pwm_limit, center, half_range
        self.sm = SensedMotor(**motor_kw)
        self.sm.reset(theta0, np.random.default_rng(seed))
        self.regs = {'operating_mode': 3, 'torque_enable': 0, 'hardware_error': 0, 'goal_pwm': 0, 'bus_watchdog': 0}
        self.out, self.inbuf, self.n_packets, self.drop_after, self.corrupt_every = bytearray(), bytearray(), 0, drop_after, corrupt_every
        self._a, self.writes = 0.0, []

    @property
    def theta(self):
        return self.sm.m.theta

    def accel(self):
        return self._a

    def write(self, data):
        # The bytes are parsed in a local buffer: a signal handler may call stop(), and so write(), in the middle of this.
        buf, self.inbuf = self.inbuf + data, bytearray()
        while len(buf) >= 10:
            if buf[:4] != HEADER:
                del buf[0]
                continue
            need = 7 + (buf[5] | buf[6] << 8)
            if len(buf) < need:
                break
            pkt, buf = bytes(buf[:need]), buf[need:]
            self._handle(pkt)
        self.inbuf = buf + self.inbuf
        return len(data)

    def reset_input_buffer(self):
        self.out = bytearray()

    def read(self, n=1):
        chunk, self.out = bytes(self.out[:n]), self.out[n:]
        return chunk

    def _reply(self, params=b'', err=0):
        self.n_packets += 1
        if self.drop_after is not None and self.n_packets > self.drop_after:
            return
        err |= 0x80 if self.regs['hardware_error'] else 0
        pkt = bytearray(make_packet(self.id, STATUS, bytes([err]) + params))
        if self.corrupt_every and self.n_packets % self.corrupt_every == 0:
            pkt[-3] ^= 0x01
        self.out += pkt

    def _handle(self, pkt):
        if crc16(pkt[:-2]) != (pkt[-2] | pkt[-1] << 8) or pkt[4] != self.id:
            return                                                    # a real servo ignores these silently
        inst, params = pkt[7], _unstuff(pkt[8:-2])
        if inst == PING:
            self._reply(bytes([0x06, 0x04, 0x26]))                    # model number and firmware (illustrative)
        elif inst == READ:
            addr, size = params[0] | params[1] << 8, params[2] | params[3] << 8
            if addr == ADDR['present_position'][0]:
                val = int(round(self.center + self.theta * self.half_range))
            elif addr == ADDR['present_velocity'][0]:
                val = int(round(self.sm.m.omega * self.half_range / 4096 * 60 / 0.229))
            else:
                val = next((self.regs[k] for k, (a, _) in ADDR.items() if a == addr and k in self.regs), 0)
            self._reply(_le(val, size))
        elif inst == WRITE:
            addr = params[0] | params[1] << 8
            name = next(k for k, (a, _) in ADDR.items() if a == addr)
            size = ADDR[name][1]
            val = int.from_bytes(params[2:2 + size], 'little', signed=True)
            if name == 'operating_mode' and self.regs['torque_enable']:
                self._reply(err=0x07)                                 # access error: mode change needs torque off
                return
            self.regs[name] = val
            if name == 'goal_pwm':
                on = self.regs['torque_enable'] and self.regs['operating_mode'] == PWM_MODE
                u = val / self.pwm_limit if on else 0.0
                self.writes.append(u)
                self._a = float(self.sm.step(u)['a_mems'])
            self._reply()
