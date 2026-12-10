"""What a vehicle's sensors report about the hidden truth: the sensing half of the simulated world.

Frames: body FRD at the body origin (base_link), world NED (x north, y east, z down), quaternions (w, x, y, z)
body -> world, as in hydroid.log. Every sensor has a mount (lever arm from the body origin, rotation sensor -> body).
The *nominal* mount is what the vehicle description says; the *true* mount adds an assembly error (random, or a
fault given explicitly). The stack (world.odometry) uses the nominal mount, so a mount error shows up as data that
disagree with the EKF (owner #4: "lidar or camera angles are physically off what the ekf says").

Errors are never white-only: each channel has a session-to-session turn-on bias, a bias random walk, optional
Gauss-Markov coloured noise, a scale-factor error, white noise, quantization and saturation (owner #5: "be careful
with how you are designing the 'error' in sensors"). Every constant carries a source string; 'ASSUMED' ones carry
a suggested sweep range.

The truth record (world/README.md "Truth record", written by the plant): t, position NED, quaternion, body velocity,
body acceleration, specific force, thrusts, battery, contact, depth. ``as_truth`` accepts that record as a dict of
arrays, a list of per-step dicts/objects, or anything with those attributes, under a few spellings.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

G = 9.80665                       # m/s^2, standard gravity (ISO 80000-3)
D2R = np.pi / 180.0


# ----------------------------------------------------------------------------- rotations (vectorised)
def rpy_to_R(rpy):
    """ZYX Euler (roll, pitch, yaw) -> R (body -> world). (3,) -> (3,3) or (N,3) -> (N,3,3)."""
    a = np.asarray(rpy, float)
    one = a.ndim == 1
    a = np.atleast_2d(a)
    cr, sr = np.cos(a[:, 0]), np.sin(a[:, 0])
    cp, sp = np.cos(a[:, 1]), np.sin(a[:, 1])
    cy, sy = np.cos(a[:, 2]), np.sin(a[:, 2])
    R = np.empty((len(a), 3, 3))
    R[:, 0, 0] = cy * cp
    R[:, 0, 1] = cy * sp * sr - sy * cr
    R[:, 0, 2] = cy * sp * cr + sy * sr
    R[:, 1, 0] = sy * cp
    R[:, 1, 1] = sy * sp * sr + cy * cr
    R[:, 1, 2] = sy * sp * cr - cy * sr
    R[:, 2, 0] = -sp
    R[:, 2, 1] = cp * sr
    R[:, 2, 2] = cp * cr
    return R[0] if one else R


def R_to_rpy(R):
    R = np.asarray(R, float)
    one = R.ndim == 2
    R = R.reshape(-1, 3, 3)
    out = np.column_stack([np.arctan2(R[:, 2, 1], R[:, 2, 2]),
                           -np.arcsin(np.clip(R[:, 2, 0], -1, 1)),
                           np.arctan2(R[:, 1, 0], R[:, 0, 0])])
    return out[0] if one else out


def quat_to_R(q):
    q = np.asarray(q, float)
    one = q.ndim == 1
    q = np.atleast_2d(q)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R[0] if one else R


def R_to_quat(R):
    R = np.asarray(R, float)
    one = R.ndim == 2
    R = R.reshape(-1, 3, 3)
    q = np.empty((len(R), 4))
    for i, M in enumerate(R):
        tr = M[0, 0] + M[1, 1] + M[2, 2]
        if tr > 0:
            s = 2 * np.sqrt(tr + 1)
            q[i] = [0.25 * s, (M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s]
        elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
            s = 2 * np.sqrt(1 + M[0, 0] - M[1, 1] - M[2, 2])
            q[i] = [(M[2, 1] - M[1, 2]) / s, 0.25 * s, (M[0, 1] + M[1, 0]) / s, (M[0, 2] + M[2, 0]) / s]
        elif M[1, 1] > M[2, 2]:
            s = 2 * np.sqrt(1 + M[1, 1] - M[0, 0] - M[2, 2])
            q[i] = [(M[0, 2] - M[2, 0]) / s, (M[0, 1] + M[1, 0]) / s, 0.25 * s, (M[1, 2] + M[2, 1]) / s]
        else:
            s = 2 * np.sqrt(1 + M[2, 2] - M[0, 0] - M[1, 1])
            q[i] = [(M[1, 0] - M[0, 1]) / s, (M[0, 2] + M[2, 0]) / s, (M[1, 2] + M[2, 1]) / s, 0.25 * s]
    q *= np.where(q[:, :1] < 0, -1.0, 1.0)
    return q[0] if one else q


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def rotvec_to_R(phi):
    phi = np.asarray(phi, float)
    a = np.linalg.norm(phi)
    K = skew(phi)
    if a < 1e-9:
        return np.eye(3) + K
    return np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K


def R_to_rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-9:
        return 0.5 * v
    return a / (2 * np.sin(a)) * v


def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


def _cross(a, b):
    """np.cross for (..., 3) operands (the same multiply/subtract sequence, without its per-call overhead)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                     a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def _bmv(R, v):
    """Batched R @ v: (N,3,3), (N,3) -> (N,3)."""
    return np.einsum('nij,nj->ni', R, v)


def _bmtv(R, v):
    """Batched R^T @ v."""
    return np.einsum('nji,nj->ni', R, v)


# ----------------------------------------------------------------------------- truth record
@dataclass
class TruthState:
    pos: np.ndarray      # (N,3) world NED of the body origin
    R: np.ndarray        # (N,3,3) body -> world
    v: np.ndarray        # (N,3) body linear velocity
    w: np.ndarray        # (N,3) body angular velocity
    wd: np.ndarray       # (N,3) body angular acceleration
    f: np.ndarray        # (N,3) specific force at the body origin, body frame (a - g)
    load: np.ndarray     # (N,) total |thrust| (or battery current) / session max (0..1): vibration, motor field
    volt: np.ndarray     # (N,) battery voltage or NaN
    surface_z: np.ndarray  # (N,) NED z of the local free surface (0 when the record has none)
    altitude: np.ndarray   # (N,) floor depth - body-origin depth, NaN when unknown
    wall_dist: np.ndarray  # (N,) horizontal distance to the nearest wall, NaN when unknown


_ALIASES = {
    't': ('t', 'time', 'tau'),
    'pos': ('pos', 'position', 'p', 'p_ned', 'pos_ned'),
    'q': ('q', 'quat', 'quaternion', 'q_wxyz', 'att'),
    'q_xyzw': ('q_xyzw', 'quat_xyzw'),
    'nu': ('nu', 'body_vel', 'vel_body', 'twist'),
    'v': ('v', 'v_body', 'lin', 'vel'),
    'w': ('w', 'omega', 'ang', 'w_body'),
    'nud': ('nud', 'nu_dot', 'body_acc', 'acc_body', 'accel'),
    'f': ('f', 'specific_force', 'sf', 'f_body'),
    'thrust': ('thrust', 'thrusts', 'T'),
    'volt': ('volt', 'battery', 'v_batt', 'voltage', 'vbat'),
    'contact': ('contact',),
    'depth': ('depth',),
    'surface_z': ('surface_z',),
    'altitude': ('altitude',),
    'wall_dist': ('wall_dist',),
    'current': ('current',),
    'vel_n': ('vel_n',),
}


def _get(rec, key):
    for k in _ALIASES[key]:
        if isinstance(rec, dict):
            if k in rec and rec[k] is not None:
                return rec[k]
        elif hasattr(rec, k) and getattr(rec, k) is not None:
            return getattr(rec, k)
    return None


def _stack(records, key):
    vals = [_get(r, key) for r in records]
    if any(v is None for v in vals):
        return None
    return np.array([np.asarray(v, float) for v in vals])


class Truth:
    """Hidden truth, interpolated at arbitrary true times (linear; quaternions sign-aligned and renormalised)."""

    def __init__(self, t, pos, q, v, w, wd=None, f=None, vd=None, thrust=None, volt=None, contact=None, depth=None,
                 surface_z=None, altitude=None, wall_dist=None, current=None):
        self.t = np.asarray(t, float)
        self.pos = np.asarray(pos, float).reshape(-1, 3)
        q = np.asarray(q, float).reshape(-1, 4)
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        for i in range(1, len(q)):                     # sign continuity for interpolation
            if np.dot(q[i], q[i - 1]) < 0:
                q[i] = -q[i]
        self.q = q
        self.v = np.asarray(v, float).reshape(-1, 3)
        self.w = np.asarray(w, float).reshape(-1, 3)
        self.wd = (np.gradient(self.w, self.t, axis=0) if wd is None else np.asarray(wd, float).reshape(-1, 3))
        if f is None:
            vd = np.gradient(self.v, self.t, axis=0) if vd is None else np.asarray(vd, float).reshape(-1, 3)
            R = quat_to_R(self.q)
            f = vd + np.cross(self.w, self.v) - _bmtv(R, np.tile([0.0, 0.0, G], (len(self.t), 1)))
        self.f = np.asarray(f, float).reshape(-1, 3)
        if current is not None or thrust is not None:
            # motor load from thrust (battery current includes the hotel load, which made an idle session read
            # full vibration and motor field); current above its floor when no thrust record exists
            if thrust is not None:
                s = np.abs(np.asarray(thrust, float).reshape(len(self.t), -1)).sum(axis=1)
            else:
                s = np.abs(np.asarray(current, float).reshape(len(self.t), -1)).sum(axis=1)
                s = s - s.min()
            self.load = s / s.max() if s.max() > 0 else np.zeros(len(self.t))
        else:
            self.load = np.zeros(len(self.t))
        self.volt = np.full(len(self.t), np.nan) if volt is None else np.asarray(volt, float).reshape(-1)
        self.contact = None if contact is None else np.asarray(contact, float)
        self.depth = None if depth is None else np.asarray(depth, float)
        opt = lambda x, d: np.full(len(self.t), d) if x is None else np.asarray(x, float).reshape(-1)
        self.surface_z = opt(surface_z, 0.0)
        self.altitude = opt(altitude, np.nan)
        self.wall_dist = opt(wall_dist, np.nan)

    @property
    def span(self):
        return float(self.t[0]), float(self.t[-1])

    def _lerp(self, y, tau):
        tau = np.clip(np.asarray(tau, float), self.t[0], self.t[-1])
        i = np.clip(np.searchsorted(self.t, tau, side='right') - 1, 0, len(self.t) - 2)
        a = (tau - self.t[i]) / np.maximum(self.t[i + 1] - self.t[i], 1e-12)
        a = a.reshape((-1,) + (1,) * (y.ndim - 1))
        return y[i] * (1 - a) + y[i + 1] * a

    def at(self, tau) -> TruthState:
        q = self._lerp(self.q, tau)
        return TruthState(self._lerp(self.pos, tau), quat_to_R(q).reshape(-1, 3, 3), self._lerp(self.v, tau),
                          self._lerp(self.w, tau), self._lerp(self.wd, tau), self._lerp(self.f, tau),
                          self._lerp(self.load, tau), self._lerp(self.volt, tau), self._lerp(self.surface_z, tau),
                          self._lerp(self.altitude, tau), self._lerp(self.wall_dist, tau))


def as_truth(rec) -> Truth:
    """A Truth from the plant's record: dict of arrays, list of per-step records, or an object with attributes."""
    if isinstance(rec, Truth):
        return rec
    if isinstance(rec, (list, tuple)):
        get = lambda k: _stack(rec, k)
    else:
        get = lambda k: (None if _get(rec, k) is None else np.asarray(_get(rec, k), float))
    t = get('t')
    pos = get('pos')
    q = get('q')
    if q is None and get('q_xyzw') is not None:
        q = get('q_xyzw')[:, [3, 0, 1, 2]]
    nu, v, w, nud = get('nu'), get('v'), get('w'), get('nud')
    if v is None and get('vel_n') is not None and w is not None:      # NED velocity only
        v = np.einsum('nji,nj->ni', quat_to_R(q), get('vel_n'))
    if nu is not None and nu.shape[-1] == 6:
        v, w = nu[:, :3], nu[:, 3:]
    vd = wd = None
    if nud is not None and nud.shape[-1] == 6:
        vd, wd = nud[:, :3], nud[:, 3:]
    elif nud is not None:
        vd = nud
    if t is None or pos is None or q is None or v is None or w is None:
        raise ValueError('truth record needs t, position, quaternion, body linear and angular velocity')
    return Truth(t, pos, q, v, w, wd=wd, f=get('f'), vd=vd, thrust=get('thrust'), volt=get('volt'),
                 contact=get('contact'), depth=get('depth'), surface_z=get('surface_z'), altitude=get('altitude'),
                 wall_dist=get('wall_dist'), current=get('current'))


# ----------------------------------------------------------------------------- error model
@dataclass
class Channel:
    """Error model of one (vector) measurement, all per axis. Turn-on bias drawn once per session (= per log)."""
    sigma: float | tuple = 0.0      # white noise sd per sample at the native rate
    bias: float | tuple = 0.0       # fixed bias (a known fault, e.g. a mis-zeroed sensor)
    bias_sd: float | tuple = 0.0    # session-to-session turn-on bias sd
    rw: float | tuple = 0.0         # bias random walk, unit / sqrt(s)
    gm_sd: float | tuple = 0.0      # first-order Gauss-Markov coloured noise, stationary sd
    gm_tau: float = 1.0             # its correlation time (s)
    scale_sd: float = 0.0           # scale-factor error sd (fraction)
    quant: float = 0.0              # resolution (0 = none)
    sat: float | None = None        # |y| <= sat
    src: str = 'ASSUMED'

    def apply(self, x, t, rng, info=None, name=''):
        x = np.asarray(x, float)
        one = x.ndim == 1
        X = x.reshape(len(t), -1)
        n, k = X.shape
        b0 = np.broadcast_to(np.asarray(self.bias, float), (k,)) + \
            np.broadcast_to(np.asarray(self.bias_sd, float), (k,)) * rng.standard_normal(k)
        sc = 1.0 + self.scale_sd * rng.standard_normal(k)
        y = X * sc + b0
        dt = np.diff(t, prepend=t[0] if n else 0.0) if n else np.zeros(0)
        rw = np.broadcast_to(np.asarray(self.rw, float), (k,))
        if n and np.any(rw > 0):
            y = y + np.cumsum(rw * np.sqrt(np.maximum(dt, 0))[:, None] * rng.standard_normal((n, k)), axis=0)
        gsd = np.broadcast_to(np.asarray(self.gm_sd, float), (k,))
        if n and np.any(gsd > 0):
            phi = np.exp(-np.maximum(dt, 0) / self.gm_tau)
            e = rng.standard_normal((n, k))
            g = np.empty((n, k))
            g[0] = gsd * e[0]
            for i in range(1, n):
                g[i] = phi[i] * g[i - 1] + gsd * np.sqrt(1 - phi[i] ** 2) * e[i]
            y = y + g
        y = y + np.broadcast_to(np.asarray(self.sigma, float), (k,)) * rng.standard_normal((n, k))
        if self.quant:
            y = np.round(y / self.quant) * self.quant
        if self.sat is not None:
            y = np.clip(y, -self.sat, self.sat)
        if info is not None:
            info[name + 'bias0'] = b0.tolist()
            info[name + 'scale'] = sc.tolist()
        return y[:, 0] if one else y


@dataclass
class Mount:
    lever: tuple = (0.0, 0.0, 0.0)  # m, body FRD from the body origin
    rpy: tuple = (0.0, 0.0, 0.0)    # rad, sensor -> body rotation

    @property
    def R(self):
        return rpy_to_R(self.rpy)

    def plus(self, err: 'Mount'):
        """This mount with an error applied (lever added; rotation composed on the sensor side)."""
        return Mount(tuple(np.add(self.lever, err.lever)), tuple(R_to_rpy(self.R @ err.R)))


# assembly tolerance of a hand-built vehicle (owner: "our assembly is crappy"): ASSUMED, sweep 0-0.03 m / 0-3 deg
MOUNT_LEVER_SD = 0.01
MOUNT_ANGLE_SD = 1.0 * D2R


@dataclass
class _Sensor:
    mount: Mount = field(default_factory=Mount)
    mount_err: Mount | None = None              # explicit (fault); None = drawn from mount_sd
    mount_sd: tuple = (MOUNT_LEVER_SD, MOUNT_ANGLE_SD)
    mount_off: Mount | None = None              # fixed offset of the true mount, matched to data and unknown to the
                                                # stack; composed with the drawn/explicit error (rng use unchanged)

    def true_mount(self, rng, info):
        if self.mount_err is None:
            e = Mount(tuple(self.mount_sd[0] * rng.standard_normal(3)),
                      tuple(self.mount_sd[1] * rng.standard_normal(3)))
        else:
            e = self.mount_err
        if self.mount_off is not None:
            e = self.mount_off.plus(e)
        info['mount_err'] = {'lever': list(map(float, e.lever)), 'rpy': list(map(float, e.rpy))}
        return self.mount.plus(e)

    def describe(self):
        return {'kind': type(self).__name__, 'lever': list(map(float, self.mount.lever)),
                'rpy': list(map(float, self.mount.rpy))}


def _point(s: TruthState, r):
    """World position and body-frame velocity of a body point r."""
    p = s.pos + _bmv(s.R, np.broadcast_to(r, s.pos.shape))
    vb = s.v + _cross(s.w, r)
    return p, vb


# ----------------------------------------------------------------------------- IMU
@dataclass
class IMU(_Sensor):
    """Gyro (rad/s) and accelerometer specific force (m/s^2, a - g: reads -9.81 on z when level at rest) in the
    sensor frame, at the true mount: f_imu = f_o + wd x r + w x (w x r) (protocol.md: "IMU acceleration includes
    tangential and centripetal acceleration at the IMU mount")."""
    gyro: Channel = field(default_factory=lambda: Channel(
        sigma=0.003, quant=0.0002, bias_sd=0.005, rw=1e-4, scale_sd=0.005, sat=8.7,
        src='sigma/quant: owner boat sensor_resolution.csv IMU wz; bias_sd ASSUMED (sweep 0.0015-0.07 rad/s, '
            'lab/est/logsim.py DEFECT_MODEL D1/D2); rw ASSUMED (sweep 1e-5-1e-3 rad/s/sqrt(s)); '
            'sat 500 deg/s typical MEMS range'))
    acc: Channel = field(default_factory=lambda: Channel(
        sigma=0.012, quant=0.001, bias_sd=0.03, rw=5e-4, scale_sd=0.005, sat=156.0,
        src='sigma/quant: owner boat sensor_resolution.csv IMU ax/ay; bias_sd ASSUMED residual after calibration '
            '(sweep 0.01-0.2 m/s^2); rw ASSUMED (sweep 1e-4-3e-3); sat 16 g'))
    vib: float = 0.05     # m/s^2 extra white accel sd at full thrust (motor vibration). ASSUMED, sweep 0-0.3

    def measure(self, truth: Truth, tau, rng):
        info = {}
        m = self.true_mount(rng, info)
        s = truth.at(tau)
        r = np.asarray(m.lever, float)
        Rm = m.R
        f_r = s.f + _cross(s.wd, r) + _cross(s.w, _cross(s.w, r))
        f_s = f_r @ Rm                      # = (Rm^T f^T)^T
        w_s = s.w @ Rm
        f_s = f_s + self.vib * s.load[:, None] * rng.standard_normal(f_s.shape)
        gy = self.gyro.apply(w_s, tau, rng, info, 'gyro_')
        ac = self.acc.apply(f_s, tau, rng, info, 'acc_')
        return {'acc': ac, 'gyro': gy}, np.ones(len(tau), bool), info


# ----------------------------------------------------------------------------- pressure / depth
@dataclass
class Pressure(_Sensor):
    """Depth (m, positive down) at the sensor port, as the stack converts pressure with its configured density."""
    ch: Channel = field(default_factory=lambda: Channel(
        sigma=0.003, quant=0.002, bias_sd=0.01, rw=2e-4,
        src='quant 0.2 mbar = 2 mm: Blue Robotics Bar30 (MS5837-30BA) product page; sigma ASSUMED (sweep 1-10 mm); '
            'bias_sd ASSUMED surface-zero error (sweep 0-0.05 m); rw ASSUMED thermal drift (sweep 0-1e-3 m/sqrt(s))'))
    rho_true: float = 997.0       # kg/m^3 fresh pool water (ITTC fresh water tables)
    rho_stack: float = 997.0      # density the stack converts with (1025 = salt default: -2.7 % depth scale fault)
    wave_amp: float = 0.005       # m, surface pressure fluctuation at z=0. ASSUMED, sweep 0-0.03 m (pool chop/wake)
    wave_len: float = 1.0         # m, its wavelength (decay exp(-2 pi z / L)). ASSUMED, sweep 0.3-3 m
    min_depth: float = -0.05      # above this (out of water) the port reads atmosphere
    wave: tuple | None = None     # explicit ((T1, T2, T3) s, (phase1..3) rad) of the surface fluctuation; None =
    #                               drawn per measure call (world.online fixes it once per session)

    def measure(self, truth, tau, rng):
        info = {}
        m = self.true_mount(rng, info)
        s = truth.at(tau)
        p, _ = _point(s, np.asarray(m.lever, float))
        z = p[:, 2] - s.surface_z                      # below the local (possibly wavy) free surface
        k = 2 * np.pi / self.wave_len
        if self.wave is None:
            T = rng.uniform(1.0, 3.0, 3)
            ph = rng.uniform(0, 2 * np.pi, 3)
        else:
            T, ph = (np.asarray(x, float) for x in self.wave)
        wave = sum(np.sin(2 * np.pi * tau / T[i] + ph[i]) for i in range(3)) / np.sqrt(1.5) * self.wave_amp
        zz = np.maximum(z, 0.0)
        d = zz * self.rho_true / self.rho_stack + wave * np.exp(-k * zz) * (z > self.min_depth)
        y = self.ch.apply(d, tau, rng, info)
        return {'z': y}, np.ones(len(tau), bool), info


# ----------------------------------------------------------------------------- magnetometer / compass
MU0_4PI_UT = 0.1                   # mu0 / 4 pi in uT * m / (A m^2)
# earth field, world NED (uT): ASSUMED mid-latitude US (NOAA WMM2025 order: H ~ 20-24 uT, inclination ~ 60-65 deg);
# sweep H 15-30 uT, Z 35-55 uT, declination -15..+15 deg (the stack's configured declination may be wrong)
EARTH_FIELD = (21.0, -2.0, 45.0)


@dataclass
class PoolDistortion:
    """Static magnetic distortion of a pool: a set of dipoles (rebar, pumps, ladders) in world NED. ArduSub
    troubleshooting reports 41-45 deg heading bias near pool rebar (docs/REALITY.md); the owner's pool doubled the
    field magnitude."""
    dipoles: list = field(default_factory=list)      # [(pos (3) NED m, moment (3) A m^2), ...]

    def field(self, p):
        p = np.atleast_2d(np.asarray(p, float))
        B = np.zeros_like(p)
        for c, m in self.dipoles:
            r = p - np.asarray(c, float)
            d = np.linalg.norm(r, axis=1, keepdims=True)
            rh = r / d
            B += MU0_4PI_UT * (3 * rh * (rh @ np.asarray(m, float))[:, None] - np.asarray(m, float)) / d ** 3
        return B

    @classmethod
    def at(cls, where, bias_deg, field_ratio=1.0, earth=EARTH_FIELD, below=1.5):
        """A dipole ``below`` m under ``where`` sized so a level compass at ``where`` reads heading error
        ``bias_deg`` (measured - true) and a horizontal field ``field_ratio`` x the earth's."""
        He = np.asarray(earth[:2], float)
        d = -bias_deg * D2R                                 # the field turns opposite to the heading error
        Ht = field_ratio * np.array([He[0] * np.cos(d) - He[1] * np.sin(d), He[0] * np.sin(d) + He[1] * np.cos(d)])
        dH = np.append(Ht - He, 0.0)
        m = -dH * below ** 3 / MU0_4PI_UT                   # directly above a horizontal dipole B = -k m / d^3
        return cls([(tuple(np.asarray(where, float) + [0, 0, below]), tuple(m))])

    def add(self, other: 'PoolDistortion'):
        return PoolDistortion(list(self.dipoles) + list(other.dipoles))


def compass_heading(m_body, rpy, declination=0.0):
    """Tilt-compensated heading (rad) from a body-frame field and roll/pitch (what a stack computes)."""
    m = np.atleast_2d(m_body)
    a = np.atleast_2d(rpy)
    R = rpy_to_R(np.column_stack([a[:, 0], a[:, 1], np.zeros(len(a))]))
    h = _bmv(R, m)                                         # levelled
    return wrap(np.arctan2(-h[:, 1], h[:, 0]) + declination)


@dataclass
class Compass(_Sensor):
    """Three-axis field (uT) in the sensor frame: S (R^T (B_earth + B_pool(p))) + hard iron + motor interference."""
    ch: Channel = field(default_factory=lambda: Channel(
        sigma=0.3, quant=0.1, rw=0.002,
        src='sigma/quant ASSUMED (IST8310/LIS3MDL-class, sweep 0.1-1 uT); rw ASSUMED thermal (sweep 0-0.01)'))
    earth: tuple = EARTH_FIELD
    hard_sd: float = 2.0          # uT residual hard iron after the team's calibration. ASSUMED, sweep 0-10
    soft_sd: float = 0.02         # soft-iron matrix entry sd. ASSUMED, sweep 0-0.1
    hard: tuple | None = None     # explicit hard iron (fault)
    motor: float = 5.0            # uT at full thrust along a fixed body direction (ArduPilot 'compassmot'). ASSUMED,
    #                               sweep 0-30
    pool: PoolDistortion = field(default_factory=PoolDistortion)
    soft: tuple | None = None     # explicit 3x3 soft-iron matrix; None = drawn per measure call
    motor_dir: tuple | None = None  # explicit unit direction of the motor field; None = drawn per measure call

    def measure(self, truth, tau, rng):
        info = {}
        m = self.true_mount(rng, info)
        s = truth.at(tau)
        p, _ = _point(s, np.asarray(m.lever, float))
        Bw = np.asarray(self.earth, float) + self.pool.field(p)
        Bb = _bmtv(s.R, Bw)
        if self.soft is None:
            S = np.eye(3) + self.soft_sd * rng.standard_normal((3, 3))
            S = 0.5 * (S + S.T)
        else:
            S = np.asarray(self.soft, float)
        h = rng.normal(0, self.hard_sd, 3) if self.hard is None else np.asarray(self.hard, float)
        if self.motor_dir is None:
            md = rng.standard_normal(3)
            md /= np.linalg.norm(md)
        else:
            md = np.asarray(self.motor_dir, float)
        Bb = Bb @ S.T + h + self.motor * s.load[:, None] * md
        y = self.ch.apply(Bb @ m.R, tau, rng, info)
        info.update(hard=h.tolist(), soft=S.tolist())
        return {'m': y}, np.ones(len(tau), bool), info


# ----------------------------------------------------------------------------- GNSS (surface vehicles)
@dataclass
class GNSS(_Sensor):
    """Antenna position (local NED, m) and velocity (NED, m/s), lever arm and rotation included (protocol.md:
    "GNSS positions and velocities include the rotated antenna lever arm and angular velocity contribution")."""
    pos: Channel = field(default_factory=lambda: Channel(
        sigma=(0.08, 0.08, 0.16), quant=0.01, gm_sd=(0.05, 0.05, 0.1), gm_tau=60.0,
        src='sigma/quant: owner boat sensor_resolution.csv GNSS gps_x/y (z 2x ASSUMED); Gauss-Markov wander '
            'ASSUMED (sweep 0.02-1 m, tau 10-300 s; RTK low, standalone high)'))
    vel: Channel = field(default_factory=lambda: Channel(
        sigma=(0.025, 0.025, 0.05), quant=0.005, src='owner boat sensor_resolution.csv GNSS gvx/gvy (z 2x ASSUMED)'))
    multipath_per_min: float = 0.3      # ASSUMED, sweep 0-3 /min (poolside buildings, trees)
    jump: tuple = (0.3, 2.0)            # m. ASSUMED, sweep 0.1-5
    jump_s: tuple = (2.0, 15.0)         # s. ASSUMED
    max_z: float = -0.02                # antenna must be above water (NED z < this) for a fix
    events: list | None = None          # explicit multipath events [(t0 true s, duration s, offset (3) m)]; None =
    #                                     drawn per measure call (world.online draws them once per session)

    def measure(self, truth, tau, rng):
        info = {}
        m = self.true_mount(rng, info)
        s = truth.at(tau)
        r = np.asarray(m.lever, float)
        p, vb = _point(s, r)
        vw = _bmv(s.R, vb)
        n = len(tau)
        jumps = np.zeros((n, 3))
        if self.events is not None:
            for a, dur, d in self.events:
                jumps[(tau >= a) & (tau < a + dur)] += np.asarray(d, float)
            nj = len(self.events)
        else:
            nj = rng.poisson(self.multipath_per_min * (tau[-1] - tau[0]) / 60.0) if n > 1 else 0
            for a in rng.uniform(tau[0], tau[-1], nj) if n > 1 else []:
                d = rng.standard_normal(3) * [1, 1, 1.5]
                d *= rng.uniform(*self.jump) / np.linalg.norm(d[:2])
                jumps[(tau >= a) & (tau < a + rng.uniform(*self.jump_s))] += d
        info['multipath_events'] = int(nj)
        y = self.pos.apply(p + jumps, tau, rng, info, 'pos_')
        yv = self.vel.apply(vw, tau, rng, info, 'vel_')
        return {'pos': y, 'vel': yv}, p[:, 2] - s.surface_z < self.max_z, info


# ----------------------------------------------------------------------------- mocap / optical tracking
@dataclass
class Mocap(_Sensor):
    """Rigid-body pose from optical tracking: position of the rigid-body pivot (the mount lever) and orientation of
    the rigid-body frame (the mount rotation, i.e. the alignment made when the body was defined), in the mocap world
    (the pool frame, optionally yawed by a calibration error). Samples outside the camera volume are missing."""
    pos: Channel = field(default_factory=lambda: Channel(
        sigma=0.003, quant=0.0005, src='owner Epsilon configs.csv pose_position_sigma_m 0.003 (REALITY.md: 1-4 mm); '
                                       'quant owner boat sensor_resolution.csv TRUTH'))
    ang: Channel = field(default_factory=lambda: Channel(
        sigma=0.004, quant=0.0002, src='owner Epsilon configs.csv pose_angle_sigma_rad; quant boat TRUTH yaw'))
    volume: tuple | None = None         # ((xlo, ylo, zlo), (xhi, yhi, zhi)) NED coverage box
    world_yaw_err: float = 0.0          # rad, mocap world vs pool frame (calibration). ASSUMED, sweep 0-2 deg
    planar: bool = False                # boat optical truth logs x, y, yaw only

    def measure(self, truth, tau, rng):
        info = {}
        m = self.true_mount(rng, info)
        s = truth.at(tau)
        p, _ = _point(s, np.asarray(m.lever, float))
        Rw = rpy_to_R([0.0, 0.0, self.world_yaw_err])
        p = p @ Rw.T
        Rb = np.einsum('ij,njk,kl->nil', Rw, s.R, m.R)
        rpy = R_to_rpy(Rb)
        y = self.pos.apply(p, tau, rng, info, 'pos_')
        a = self.ang.apply(rpy, tau, rng, info, 'ang_')
        a[:, 2] = wrap(a[:, 2])
        ok = np.ones(len(tau), bool)
        if self.volume is not None:
            lo, hi = np.asarray(self.volume[0]), np.asarray(self.volume[1])
            ok = np.all((p >= lo) & (p <= hi), axis=1)
        if self.planar:
            y[:, 2] = 0.0
            a[:, :2] = 0.0
        return {'pos': y, 'rpy': a}, ok, info


# ----------------------------------------------------------------------------- pool geometry (for DVL / USBL)
@dataclass
class PoolBox:
    """Axis-aligned pool in world NED: x in [x0, x1], y in [y0, y1], surface z=0, floor z=depth."""
    x: tuple = (-10.0, 10.0)
    y: tuple = (-6.0, 6.0)
    depth: float = 4.0


def as_pool(p):
    if p is None or isinstance(p, PoolBox):
        return p
    g = (lambda k, d=None: p.get(k, d)) if isinstance(p, dict) else (lambda k, d=None: getattr(p, k, d))
    if g('x') is not None:
        return PoolBox(tuple(g('x')), tuple(g('y')), float(g('depth')))
    poly = next((g(k) for k in ('poly', 'polygon', 'vertices') if g(k) is not None), None)
    if poly is not None:                                  # convex polygon pool: its bounding box (approximation)
        v = np.asarray(poly, float)
        return PoolBox((v[:, 0].min(), v[:, 0].max()), (v[:, 1].min(), v[:, 1].max()), float(g('depth')))
    L, W, D = float(g('length')), float(g('width')), float(g('depth'))
    c = g('center', (0.0, 0.0)) or (0.0, 0.0)
    return PoolBox((c[0] - L / 2, c[0] + L / 2), (c[1] - W / 2, c[1] + W / 2), D)


# ----------------------------------------------------------------------------- DVL
@dataclass
class DVL(_Sensor):
    """Bottom-track velocity of the DVL point in the sensor frame (m/s) and altitude (m). No lock below the minimum
    altitude, or when beams hit a wall; pool multipath gives valid-flagged outliers."""
    vel: Channel = field(default_factory=lambda: Channel(
        sigma=0.003, bias_sd=0.001, scale_sd=0.005,
        src='ASSUMED from Water Linked DVL A50 class (sweep sigma 1-10 mm/s, scale 0.1-1 %)'))
    min_alt: float = 0.05               # m: Water Linked A50 minimum altitude (REALITY.md: 5-20 cm)
    max_alt: float = 50.0
    beam_deg: float = 22.5              # beam tilt (Water Linked A50 / Teledyne-style Janus). ASSUMED
    wall_margin: float = 0.2            # m. ASSUMED, sweep 0-1
    outlier_p: float = 0.02             # pool multipath outliers. ASSUMED, sweep 0-0.2 (SOLAQUA/Heriot-Watt traces)
    outlier_sd: float = 0.15            # m/s. ASSUMED
    pool: PoolBox | None = None

    def measure(self, truth, tau, rng):
        info = {}
        m = self.true_mount(rng, info)
        s = truth.at(tau)
        r = np.asarray(m.lever, float)
        p, vb = _point(s, r)
        v_s = vb @ m.R
        y = self.vel.apply(v_s, tau, rng, info)
        n = len(tau)
        out = rng.random(n) < self.outlier_p
        y[out] += self.outlier_sd * rng.standard_normal((out.sum(), 3))
        pool = as_pool(self.pool)
        rz = p[:, 2] - s.pos[:, 2]
        if np.isfinite(s.altitude).all():                 # the plant knows the real floor
            alt = s.altitude - rz
        else:
            alt = (pool.depth if pool else 1e3) - p[:, 2]
        ok = (alt >= self.min_alt) & (alt <= self.max_alt) & (p[:, 2] > s.surface_z)
        if np.isfinite(s.wall_dist).all():
            ok &= s.wall_dist > alt * np.tan(self.beam_deg * D2R) + self.wall_margin
        elif pool:
            reach = alt * np.tan(self.beam_deg * D2R) + self.wall_margin
            ok &= (p[:, 0] - pool.x[0] > reach) & (pool.x[1] - p[:, 0] > reach)
            ok &= (p[:, 1] - pool.y[0] > reach) & (pool.y[1] - p[:, 1] > reach)
        info['outliers'] = int(out.sum())
        return {'vel': y, 'alt': alt + 0.01 * rng.standard_normal(n)}, ok, info


# ----------------------------------------------------------------------------- USBL / SBL
@dataclass
class USBL(_Sensor):
    """Acoustic position fix of the vehicle transponder (mount lever) from a topside transducer, NED (m). Noise
    grows with range; in pools, wall echoes give fixes at the mirrored position (REALITY.md: echoes ~0.25 s, Water
    Linked: poor/no performance inside pools/tanks)."""
    base: tuple = (0.0, 0.0, 0.3)       # transducer position NED
    range_sd: float = 0.02              # m + rel_sd * range. ASSUMED, sweep 0.01-0.1 m
    rel_sd: float = 0.01                # ASSUMED (1 % of slant range, typical USBL spec), sweep 0.005-0.03
    bearing_sd: float = 1.0 * D2R       # ASSUMED, sweep 0.5-5 deg
    echo_p: float = 0.25                # ASSUMED, sweep 0-0.6 in pools
    fail_p: float = 0.2                 # no fix. ASSUMED, sweep 0-0.6
    pool: PoolBox | None = None

    def measure(self, truth, tau, rng):
        info = {}
        m = self.true_mount(rng, info)
        s = truth.at(tau)
        p, _ = _point(s, np.asarray(m.lever, float))
        n = len(tau)
        pool = as_pool(self.pool)
        echo = rng.random(n) < self.echo_p if pool else np.zeros(n, bool)
        q = p.copy()
        for i in np.flatnonzero(echo):                     # mirror across a random wall or the surface
            k = rng.integers(5)
            if k == 0:
                q[i, 0] = 2 * pool.x[0] - q[i, 0]
            elif k == 1:
                q[i, 0] = 2 * pool.x[1] - q[i, 0]
            elif k == 2:
                q[i, 1] = 2 * pool.y[0] - q[i, 1]
            elif k == 3:
                q[i, 1] = 2 * pool.y[1] - q[i, 1]
            else:
                q[i, 2] = -q[i, 2]
        d = q - np.asarray(self.base, float)
        rng_ = np.linalg.norm(d, axis=1)
        u = d / np.maximum(rng_[:, None], 1e-6)
        rr = rng_ + (self.range_sd + self.rel_sd * rng_) * rng.standard_normal(n)
        perp = rng.standard_normal((n, 3))
        perp -= (perp * u).sum(1, keepdims=True) * u
        u2 = u + self.bearing_sd * perp
        u2 /= np.linalg.norm(u2, axis=1, keepdims=True)
        y = np.asarray(self.base, float) + rr[:, None] * u2
        info['echoes'] = int(echo.sum())
        return {'pos': y}, rng.random(n) >= self.fail_p, info


# ----------------------------------------------------------------------------- visual / lidar odometry
@dataclass
class VisualOdometry(_Sensor):
    """Twist from camera or lidar odometry in the sensor frame: linear (m/s) and angular (rad/s) velocity at the
    sensor, with a scale error (monocular/feature-poor water) and noise. Feature loss shows as dropout bursts in the
    stream config. A mount yaw error rotates the measured velocity against the body (owner #4)."""
    lin: Channel = field(default_factory=lambda: Channel(
        sigma=0.01, scale_sd=0.02, gm_sd=0.005, gm_tau=5.0,
        src='ASSUMED (sweep sigma 0.005-0.05 m/s, scale 0-5 %); boat ODL drift up to 11 m (REALITY.md)'))
    ang: Channel = field(default_factory=lambda: Channel(sigma=0.004, bias_sd=0.002, src='ASSUMED (sweep 0-0.01)'))

    def measure(self, truth, tau, rng):
        info = {}
        m = self.true_mount(rng, info)
        s = truth.at(tau)
        _, vb = _point(s, np.asarray(m.lever, float))
        y = self.lin.apply(vb @ m.R, tau, rng, info, 'lin_')
        a = self.ang.apply(s.w @ m.R, tau, rng, info, 'ang_')
        return {'lin': y, 'ang': a}, np.ones(len(tau), bool), info


# ----------------------------------------------------------------------------- battery voltage
@dataclass
class BatterySensor(_Sensor):
    ch: Channel = field(default_factory=lambda: Channel(
        sigma=0.02, quant=0.01, bias_sd=0.05,
        src='ASSUMED power-sense ADC (sweep sigma 0.005-0.1 V, bias 0-0.2 V)'))

    def measure(self, truth, tau, rng):
        info = {}
        s = truth.at(tau)
        ok = np.isfinite(s.volt)
        y = self.ch.apply(np.nan_to_num(s.volt), tau, rng, info)
        return {'v': y}, ok, info

    def describe(self):
        return {'kind': 'BatterySensor'}


def with_mount_error(sensor, lever=(0, 0, 0), rpy=(0, 0, 0)):
    """A copy of ``sensor`` with an explicit mount error (a fault the tool should detect)."""
    return replace(sensor, mount_err=Mount(tuple(lever), tuple(rpy)))
