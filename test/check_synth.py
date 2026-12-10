"""Synthetic logs for the hydroid.check tests: a small rigid-body vehicle (diagonal inertia, linear + quadratic
damping, roll/pitch restoring), per-thruster commands with a true allocation that may differ from the description
(faults), a delay and a first-order thrust lag, sampled as an IMU (100 Hz, noise) and an odometry pose (50 Hz).
Not a benchmark world (that is world/): a fast, exactly known plant for unit tests."""
import numpy as np

from hydroid.describe.spec import Thruster, VehicleSpec
from hydroid.log import Log, Stream

G = 9.80665


def boat_spec():
    """4 thrusters in a 45 deg X, surface hull (rows X, Y, N)."""
    thr = []
    for name, x, y, dx, dy in (('FL', 0.3, -0.3, -1, -1), ('FR', 0.3, 0.3, -1, 1), ('RR', -0.3, 0.3, 1, 1),
                               ('RL', -0.3, -0.3, 1, -1)):
        d = np.array([dx, dy, 0.0]) / np.sqrt(2)
        thr.append(Thruster(name, np.array([x, y, 0.1]), d, 50.0, 40.0, 0.0))
    return VehicleSpec('xboat', 'surface', 30.0, np.diag([2.0, 3.0, 4.0]), thr, cg_urdf=np.zeros(3))


def sub_spec():
    """6 thrusters: 4 vectored horizontal + 2 vertical at +-y (rows X Y Z K N; pitch unactuated, still measured)."""
    thr = []
    for name, x, y, dx, dy in (('H1', 0.2, -0.15, 1, 1), ('H2', 0.2, 0.15, 1, -1), ('H3', -0.2, -0.15, -1, 1),
                               ('H4', -0.2, 0.15, -1, -1)):
        thr.append(Thruster(name, np.array([x, y, 0.0]), np.array([dx, dy, 0.0]) / np.sqrt(2), 30.0, 24.0, 0.0))
    thr.append(Thruster('VL', np.array([0.0, -0.2, 0.0]), np.array([0.0, 0.0, -1.0]), 30.0, 24.0, 0.0))
    thr.append(Thruster('VR', np.array([0.0, 0.2, 0.0]), np.array([0.0, 0.0, -1.0]), 30.0, 24.0, 0.0))
    return VehicleSpec('sub6', 'submerged', 12.0, np.diag([0.3, 0.5, 0.5]), thr, cg_urdf=np.zeros(3))


def rotvec(rv):
    rv = np.asarray(rv, float)
    th = np.linalg.norm(rv)
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def true_allocation(spec, sign=None, perm=None, gain=None, rot=None):
    """(6, n) true wrench per newton of *channel* thrust: channel c drives physical slot perm[c]."""
    n = spec.n
    A = np.zeros((6, n))
    for c in range(n):
        i = c if perm is None else perm[c]
        t = spec.thrusters[i]
        d = np.asarray(t.dir, float)
        if rot and i in rot:
            d = rotvec(rot[i]) @ d
        g = (gain or {}).get(i, 1.0) * (sign or {}).get(i, 1.0)
        A[:3, c] = g * d
        A[3:, c] = g * np.cross(t.pos, d)
    return A


def pulses(n, amp=0.6, on=2.0, off=2.0, reps=2, dt=0.02):
    per = 2 * (on + off)
    T = n * per * reps + 2.0
    t = np.arange(0, T, dt)
    a = np.zeros((len(t), n))
    for k, tt in enumerate(t):
        kk = int(tt // per)
        j = kk % n
        ph = tt - kk * per
        if tt < n * per * reps:
            if ph < on:
                a[k, j] = amp
            elif on + off <= ph < 2 * on + off:
                a[k, j] = -amp
    return t, a


def mixed(spec, T=120.0, dt=0.02, seed=0, axes=None, level=0.4):
    """Manual-like random wrench steps through the description's pseudo-inverse allocation -> commands."""
    rng = np.random.default_rng(seed)
    axes = axes or ((0, 1, 5) if spec.hull == 'surface' else (0, 1, 2, 3, 5))
    A = spec.allocation()[list(axes)]
    Ap = np.linalg.pinv(A)
    kf = np.array([t.kf for t in spec.thrusters])
    t = np.arange(0, T, dt)
    a = np.zeros((len(t), spec.n))
    w = np.zeros(len(axes))
    tn = 0.0
    reach = np.abs(A) @ kf
    for k, tt in enumerate(t):
        if tt >= tn:
            w = rng.uniform(-level, level, len(axes)) * reach * (rng.random(len(axes)) < 0.7)
            tn = tt + rng.uniform(1.0, 3.0)
        Tq = Ap @ w
        x = np.clip(np.abs(Tq) / kf, 0, 1)
        a[k] = np.sign(Tq) * np.sqrt(x)                  # the stack inverts the quadratic law
    return t, a


def simulate(spec, t, a, A_true=None, delay=0.2, lag=0.1, seed=0, drop=None, gain_t=None, imu_rate=100.0,
             odom_rate=50.0, imu_noise=(0.01, 0.002), mount_R=None, lever=(0.0, 0.0, 0.0), pose_shift=0.0,
             mocap=False, heading_bump=None, mass_scale=1.6, inflow_v0=None, vel_yaw_err=0.0, ext_force=None):
    """Log of the synthetic vehicle. ``drop``: [(t0, t1)] windows where no thrust is produced; ``gain_t(t) -> (n,)``
    time-varying per-channel gain; ``mount_R`` sensor->body rotation actually installed (described: identity);
    ``lever`` true IMU lever arm (described: zero unless set in the meta by the caller); ``pose_shift`` s added to the
    pose stamps (clock offset); ``heading_bump(x, y) -> rad`` added to the odometry yaw (compass distortion);
    ``inflow_v0`` (fwd, rev) m/s: thrust loss T - sqrt(|T| T_max) V_a / V_0 with the axial inflow V_a at each
    thruster (linear K_T(J)); ``vel_yaw_err`` rad (or f(t)): the odometry body velocity rotated by a heading error;
    ``ext_force(pos, R) -> (3,)`` a pool-fixed force (world NED, N) at the CG (tether, wall, current)."""
    rng = np.random.default_rng(seed)
    n = spec.n
    A_true = spec.allocation() if A_true is None else A_true
    dt = t[1] - t[0]
    h = dt
    M = np.r_[np.full(3, spec.mass), np.diag(spec.inertia)] * mass_scale       # rigid + "added" mass
    Dl = 0.8 * M * np.array([1.0, 1.0, 1.0, 2.0, 2.0, 1.0])
    Dq = 0.5 * M
    kf = np.array([x.kf for x in spec.thrusters])
    kr = np.array([x.kr for x in spec.thrusters])
    surface = spec.hull == 'surface'
    # physical position / axis behind each channel (from the true allocation's force column and the description)
    D_ = [A_true[:3, c] / max(np.linalg.norm(A_true[:3, c]), 1e-12) for c in range(n)]
    P_ = [spec.thrusters[int(np.argmax([abs(A_true[:, c] @ spec.allocation()[:, i]) for i in range(n)]))].pos
          for c in range(n)]
    nu = np.zeros(6)
    pos = np.array([5.0, 5.0, 0.0 if surface else 1.0])
    R = np.eye(3)
    T_act = np.zeros(n)
    rec = {k: [] for k in ('t', 'pos', 'R', 'nu', 'nud', 'f')}
    tt = 0.0
    for k in range(len(t)):
        tt = k * h
        if np.ndim(delay):                                # per-channel dead time (mixed thruster classes)
            ii = np.floor((tt - np.asarray(delay, float)) / dt).astype(int)
            ac = np.array([a[i_, c] if 0 <= i_ < len(a) else 0.0 for c, i_ in enumerate(ii)])
        else:
            idx = int(np.floor((tt - delay) / dt))
            ac = a[idx] if 0 <= idx < len(a) else np.zeros(n)
        Tc = np.where(ac >= 0, kf, kr) * ac * np.abs(ac)
        if gain_t is not None:
            Tc = Tc * gain_t(tt)
        if inflow_v0 is not None:                         # axial inflow at each channel's physical thruster
            Va = np.array([(nu[:3] + np.cross(nu[3:], P_[c])) @ D_[c] for c in range(n)])
            tm = np.where(Tc >= 0, kf, kr)
            Te = Tc - np.sqrt(np.abs(Tc) * tm) * Va / np.where(Tc >= 0, inflow_v0[0], inflow_v0[1])
            Tc = np.where(Tc >= 0, np.maximum(Te, 0.0), np.minimum(Te, 0.0))
        if drop and any(w0 <= tt - np.max(delay) < w1 for w0, w1 in drop):
            Tc = np.zeros(n)
        T_act += (Tc - T_act) * (1 - np.exp(-h / lag))
        tau = A_true @ T_act
        if ext_force is not None:
            tau = tau + np.r_[R.T @ np.asarray(ext_force(pos, R), float), np.zeros(3)]
        rpy = _rpy(R)
        rest = np.zeros(6)
        if surface:
            rest[2] = -M[2] * 4.0 * nu[2]
        rest[3] = -M[3] * 6.0 * rpy[0]
        rest[4] = -M[4] * 6.0 * rpy[1]
        nud = (tau - Dl * nu - Dq * nu * np.abs(nu) + rest) / M
        if surface:
            nud[2] = nud[3] = nud[4] = 0.0
        v, w = nu[:3], nu[3:]
        f = nud[:3] + np.cross(w, v) - R.T @ np.array([0, 0, G])
        if True:
            rec['t'].append(tt)
            rec['pos'].append(pos.copy())
            rec['R'].append(R.copy())
            rec['nu'].append(nu.copy())
            rec['nud'].append(nud.copy())
            rec['f'].append(f.copy())
        nu_new = nu + h * nud
        nm = 0.5 * (nu + nu_new)                          # trapezoid: pose and rates stay time-consistent
        nu = nu_new
        pos = pos + h * (R @ nm[:3])
        R = R @ rotvec(h * nm[3:])
        if surface:
            R = rotvec([0, 0, _rpy(R)[2]])
            nu[2:5] = 0.0
    tr = {k: np.array(v) for k, v in rec.items()}
    tr['rpy'] = np.array([_rpy(r) for r in tr['R']])
    # IMU
    ti = np.arange(t[0], t[-1], 1.0 / imu_rate)
    lev = np.asarray(lever, float)
    Rm = np.eye(3) if mount_R is None else mount_R
    w = _lerp(tr['t'], tr['nu'][:, 3:], ti)
    wd = _lerp(tr['t'], tr['nud'][:, 3:], ti)
    f = _lerp(tr['t'], tr['f'], ti) + np.cross(wd, lev) + np.cross(w, np.cross(w, lev))
    gyro = w @ Rm + imu_noise[1] * rng.standard_normal(w.shape)
    acc = f @ Rm + imu_noise[0] * rng.standard_normal(f.shape)
    if surface:
        acc[:, 2] = -G
    # odometry pose
    to = np.arange(t[0], t[-1], 1.0 / odom_rate)
    p = _lerp(tr['t'], tr['pos'], to) + 0.002 * rng.standard_normal((len(to), 3))
    e = _lerp(tr['t'], np.unwrap(tr['rpy'], axis=0), to) + 0.001 * rng.standard_normal((len(to), 3))
    if heading_bump is not None:
        e[:, 2] += heading_bump(p[:, 0], p[:, 1])
    lin = _lerp(tr['t'], tr['nu'][:, :3], to)
    if callable(vel_yaw_err) or vel_yaw_err:
        e_ = vel_yaw_err(to) if callable(vel_yaw_err) else vel_yaw_err
        c_, s_ = np.cos(e_), np.sin(e_)
        lin = np.column_stack([c_ * lin[:, 0] - s_ * lin[:, 1], s_ * lin[:, 0] + c_ * lin[:, 1], lin[:, 2]])
    ang = _lerp(tr['t'], tr['nu'][:, 3:], to)
    streams = {
        'imu': Stream(ti, {'acc': acc, 'gyro': gyro}),
        'odom': Stream(to + pose_shift, {'pos': p, 'rpy': e, 'lin': lin, 'ang': ang}),
        'thrusters': Stream(t, {'a': np.round(a * 400) / 400}),
    }
    if mocap:
        streams['mocap'] = Stream(to + pose_shift, {'pos': p, 'rpy': e})
    meta = {'sensors': {'imu': {'lever': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]}}}
    return Log(meta, streams), tr


def _lerp(ts, y, t):
    return np.column_stack([np.interp(t, ts, y[:, j]) for j in range(y.shape[1])])


def _rpy(R):
    return np.array([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])
