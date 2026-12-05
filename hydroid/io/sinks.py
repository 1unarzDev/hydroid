"""Where hydroid's commands go: the sink, chosen by the sidecar's ``io.sink`` (default ``twist``).

A sink has ``send_body(e6)`` (FRD effort in [-1, 1]), ``send_thrusters(a)``, ``stop()``, ``close()`` and ``caps``
(the subset of {'body', 'thrusters'} it can take). ``hydroid.ros.vehicle.RosVehicle`` composes one with the
odometry source, so plans, drive and verify never see which one it is.

    twist      io.command Twist (FLU), plus io.thrusters_out when set        the contract (the vehicle mixes)
    thrusters  io.thrusters_out Float64MultiArray only                       hydroid mixes body effort
    tether     a tether pin group (io.tether: {group: thrusters})            hydroid mixes; bare vehicle, no driver
    mavros_rc  mavros_msgs/OverrideRCIn (io.rc)                              an ArduSub-style autopilot mixes

This module is pure (no ROS, no tether): validation, the RC channel map, and the per-thruster base that owns a
mixer. Optional packages are imported inside the sink that needs them, never at import time.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from .. import yamlio as Y
from ..model.actuators import AXES, PLANAR, VERTICAL, Mixer
from .pwm import PwmMap

SINKS = ('twist', 'thrusters', 'tether', 'mavros_rc')
IO_KEYS = ('command', 'odom', 'thrusters', 'thrusters_out', 'observed', 'imu', 'depth', 'battery', 'steer',
           'steer_out', 'surfaces', 'surfaces_out', 'sink', 'tether',
           'rc')
SUB_KEYS = {'thrusters': ('topic', 'type', 'neutral', 'span', 'reversed'), 'thrusters_out': ('topic',),
            'depth': ('topic', 'type')}
TETHER_KEYS = ('group', 'map')
RC_KEYS = ('channels', 'neutral', 'span', 'topic', 'reversed')

# ArduSub's default RC input map (RCMAP_*): https://www.ardusub.com/developers/rc-input-and-output.html
# (1 pitch, 2 roll, 3 throttle, 4 yaw, 5 forward, 6 lateral). Neutral 1500 and +-400 us are what ArduSub's own
# joystick path writes (ArduSub/joystick.cpp: rpyCenter 1500, rpyScale 0.4 * 1000, overrides clamped 1100..1900).
RC_DEFAULT = dict(channels=dict(pitch=1, roll=2, heave=3, yaw=4, surge=5, sway=6), neutral=1500, span=400,
                  topic='/mavros/rc/override', reversed=[])
# Above neutral means, per channel (ArduPilot's RC convention, body FRD except throttle): forward, right, UP,
# roll right (starboard down), nose up, yaw right (clockwise from above). FRD effort Z is down, so heave is the one
# axis that flips. Sources: ArduSub/joystick.cpp (forward/lateral follow MANUAL_CONTROL x/y; pitch trim = -x, i.e.
# nose down to go forward; roll trim = +y) and ArduSub's althold (throttle above mid climbs). io.rc.reversed flips
# axes for an autopilot that differs.
RC_SIGN = dict(surge=1.0, sway=1.0, heave=-1.0, roll=1.0, pitch=1.0, yaw=1.0)
RC_N = 18                  # OverrideRCIn.channels is uint16[18]
RC_RELEASE = 0             # OverrideRCIn.CHAN_RELEASE: the channel goes back to the pilot/RC
RC_NOCHANGE = 65535        # OverrideRCIn.CHAN_NOCHANGE: leave whatever the channel has

DEADMAN = 0.5              # s without a command before a sink that owns the outputs goes safe on its own


# ---------------------------------------------------------------------------------------------- validation
def kind(io, observe=False):
    """Which sink a vehicle opened with this io: block gets ('none' when only watching)."""
    return 'none' if observe else (io or {}).get('sink', 'twist')


def check_io(io, what='io'):
    """Strict checks of the sidecar's io: block (file:line errors). Topics needed only to drive are checked when
    the vehicle is opened, so a watch-only description stays valid."""
    if io is None:
        return
    Y.check_keys(io, IO_KEYS, what)
    for k, keys in SUB_KEYS.items():
        if isinstance(io.get(k), dict):
            Y.check_keys(io[k], keys, f'{what}.{k}')
    sink = io.get('sink', 'twist')
    if sink not in SINKS:
        raise Y.ConfigError(f'{Y.where(io)}: io.sink must be one of {", ".join(SINKS)} (got {sink!r})')
    for key, owner in (('tether', 'tether'), ('rc', 'mavros_rc')):
        if key in io and sink != owner:
            raise Y.ConfigError(f'{Y.where(io)}: io.{key} is set but io.sink is {sink}; add sink: {owner}')
    if sink == 'thrusters' and not io.get('thrusters_out'):
        raise Y.ConfigError(f'{Y.where(io)}: io.sink thrusters needs io.thrusters_out (the per-thruster topic)')
    if sink == 'tether':
        t = io.get('tether')
        if not isinstance(t, dict) or not t.get('group'):
            raise Y.ConfigError(f'{Y.where(io)}: io.sink tether needs io.tether: {{group: NAME}} '
                                '(the pin group, one pin per thruster in the sidecar order)')
        Y.check_keys(t, TETHER_KEYS, f'{what}.tether')
    if sink == 'mavros_rc':
        rc_config(io.get('rc'), Y.where(io.get('rc') if 'rc' in io else io))


def rc_config(rc=None, where='io.rc'):
    """io.rc merged over the ArduSub defaults, checked."""
    rc = {} if rc is None else rc
    Y.check_keys(rc, RC_KEYS, 'io.rc')
    out = dict(RC_DEFAULT, **{k: v for k, v in rc.items()})
    ch = out['channels']
    if not isinstance(ch, dict):
        raise Y.ConfigError(f'{where}: io.rc.channels must map axis -> channel number')
    bad = [k for k in ch if k not in AXES]
    if bad:
        raise Y.ConfigError(f'{where}: io.rc.channels: unknown axis {bad[0]!r}; axes: {", ".join(AXES)}')
    nums = list(ch.values())
    if any(not isinstance(c, int) or not 1 <= c <= RC_N for c in nums) or len(set(nums)) != len(nums):
        raise Y.ConfigError(f'{where}: io.rc.channels must be distinct channel numbers 1..{RC_N}')
    rev = out['reversed'] or []
    if any(r not in ch for r in rev):
        raise Y.ConfigError(f'{where}: io.rc.reversed names an axis without a channel')
    if not (800 <= float(out['neutral']) <= 2200 and 0 < float(out['span']) <= 1000):
        raise Y.ConfigError(f'{where}: io.rc neutral/span out of range (us)')
    return out


# ---------------------------------------------------------------------------------------------- RC mapping
def rc_pwm(e, rc=None):
    """FRD body effort (6,) in [-1, 1] -> OverrideRCIn channels (18 x uint16): mapped channels get
    neutral + sign * span * effort, the rest CHAN_NOCHANGE. ``rc`` is what rc_config() returns."""
    rc = rc_config() if rc is None else rc
    e = np.clip(np.nan_to_num(np.asarray(e, float)), -1.0, 1.0)
    out = [RC_NOCHANGE] * RC_N
    m = PwmMap(float(rc['neutral']), float(rc['span']))
    for axis, ch in rc['channels'].items():
        s = RC_SIGN[axis] * (-1.0 if axis in (rc['reversed'] or []) else 1.0)
        out[ch - 1] = int(round(float(m.to_pwm([s * e[AXES.index(axis)]])[0])))
    return out


def rc_release(rc):
    """Every mapped channel CHAN_RELEASE (back to the pilot), the rest untouched."""
    out = [RC_NOCHANGE] * RC_N
    for ch in rc['channels'].values():
        out[ch - 1] = RC_RELEASE
    return out


# ---------------------------------------------------------------------------------------------- sinks
class Ticker:
    """A daemon thread calling ``fn()`` every ``period`` s of wall time until ``stop()`` (wall, not node time: a
    paused sim clock must not stop a deadman or an RC refresh)."""

    def __init__(self, fn, period):
        self.fn, self.period = fn, period
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self._stop.wait(self.period):
            try:
                self.fn()
            except Exception:          # a failing write must not kill the deadman; the next tick tries again
                pass

    def stop(self):
        self._stop.set()
        if self.thread is not threading.current_thread():
            self.thread.join(timeout=1.0)


class Sink:
    caps = frozenset()
    meta = {}

    def send_body(self, e):
        raise RuntimeError(f'io.sink {self.name} cannot take body effort')

    def send_thrusters(self, a):
        raise RuntimeError(f'io.sink {self.name} has no per-thruster output: set io.thrusters_out in hydroid.yaml')

    def stop(self):
        pass

    def close(self):
        pass

    def sample(self):
        """Streams the sink knows exactly (a mixing sink: the per-thruster commands it wrote)."""
        return {}


class NullSink(Sink):
    """Observe-only (watch): never publishes; send_body is ignored as before."""
    name = 'none'

    def send_body(self, e):
        pass


def own_mixer(spec):
    """hydroid's own mixer for a vehicle that has none (thrust space, the nominal geometry from the description)."""
    nom = spec.actuators()
    axes = PLANAR + (VERTICAL if spec.submerged else ())
    return Mixer(nom.A, (nom.kf + nom.kr) / 2, axes=tuple(sorted(axes)))


class MixingSink(Sink):
    """A per-thruster sink: body effort goes through hydroid's own Mixer, and the log meta says so (the fit and the
    derive step then use this mixer exactly instead of identifying an unknown one). Subclasses write ``_write(a)``.
    """
    caps = frozenset({'body', 'thrusters'})

    def __init__(self, spec):
        self.spec = spec
        self.mixer = own_mixer(spec)
        self._lock = threading.Lock()
        self._a = None
        self.meta = dict(mixer=dict(owner='hydroid', space='thrust', axes=list(self.mixer.axes),
                                    A=self.mixer.A.tolist(), k=np.asarray(self.mixer.k).tolist()))

    def _write(self, a):
        raise NotImplementedError

    def send_thrusters(self, a):
        a = np.clip(np.nan_to_num(np.asarray(a, float)), -1.0, 1.0)
        if a.shape != (self.spec.n,):
            raise ValueError(f'{self.spec.n} thruster commands expected, got {a.shape}')
        with self._lock:
            self._write(a)
            self._a = a

    def send_body(self, e):
        self.send_thrusters(self.mixer(np.clip(np.nan_to_num(np.asarray(e, float)), -1.0, 1.0)))

    def stop(self):
        self.send_thrusters(np.zeros(self.spec.n))

    def sample(self):
        with self._lock:
            return {} if self._a is None else {'thrusters': {'a': self._a.copy()}}


class TetherSink(MixingSink):
    """A bare vehicle's thruster pins through tether. tether has no deadman, so this sink keeps one: a watchdog
    thread makes the pins safe after DEADMAN s without a command, and close() (safe, then released) always runs:
    at exit and on SIGTERM/SIGHUP as well as from the caller."""
    name = 'tether'

    def __init__(self, spec, cfg, deadman=DEADMAN):
        super().__init__(spec)
        try:
            from tether import claim, pinmap
        except ImportError:
            raise ValueError('io.sink tether needs the tether package (pip install it or source its workspace)') \
                from None
        self.group_name = cfg['group']
        try:
            self.pins = claim.claim(pinmap.load(cfg.get('map')), [self.group_name])
        except (OSError, RuntimeError, KeyError, ValueError) as e:     # no map, a busy pin, no such group
            raise ValueError(f'io.sink tether: {e}') from None
        self.group = self.pins.group(self.group_name)
        if len(self.group.members) != spec.n:
            n = len(self.group.members)
            self.pins.close()
            raise ValueError(f'tether group {self.group_name} has {n} pins; the description has {spec.n} thrusters')
        self.deadman, self._last, self._safe, self._closed = deadman, time.monotonic(), True, False
        self.meta = dict(self.meta, tether_group=self.group_name,
                         tether_pins=[m.name for m in self.group.members])
        self._hooks()
        self._dog = Ticker(self._watch, 0.05)

    def _write(self, a):
        if self._closed:
            return
        self.group.effort([float(x) for x in a])
        self._last, self._safe = time.monotonic(), False

    def _watch(self):
        with self._lock:
            if not self._safe and not self._closed and time.monotonic() - self._last > self.deadman:
                self.group.safe()
                self._safe = True

    def _hooks(self):
        import atexit
        import signal
        atexit.register(self.close)
        self._prev = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGHUP):
                self._prev[sig] = signal.signal(sig, self._on_signal)

    def _on_signal(self, sig, frame):
        import os
        import signal
        self.close()
        prev = self._prev.get(sig)
        if callable(prev):
            prev(sig, frame)
        elif prev != signal.SIG_IGN:
            signal.signal(sig, signal.SIG_DFL)
            os.kill(os.getpid(), sig)

    def close(self):
        import atexit
        import signal
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._dog.stop()
        atexit.unregister(self.close)
        if threading.current_thread() is threading.main_thread():
            for sig, prev in self._prev.items():
                if signal.getsignal(sig) == self._on_signal:
                    signal.signal(sig, prev)
        self.pins.close()                       # power off, then every member safe and released
