"""Closed-loop output error (CLOE), stage 3 of the fit (docs/SYSTEM.md §3.3).

When the log carries the controller's setpoint stream and the team hands over its controller card, the candidate
6-DOF card (hydroid.model.six) is put in a loop with a replica of that controller and fed the logged setpoint; the
closed loop must reproduce the measured trajectory (pose stream) and the logged commands. This is nonlinear CLOE
(Landau & Karimi 1997; Landau, Anderson & De Bruyne 2001), the same idea as DIDIM for robot arms (Gautier, Janot &
Vandanjon 2013): the simulated loop is driven by the setpoint only, so disturbances that the controller turned into
commands do not enter the regressors (consistent under feedback when the replica is exact), and the loss is the
closed-loop behaviour the controller will experience.

Pieces
* ``ControllerSpec``: the controller card (type 'pid' | 'lqr' | 'velocity_pid'; gains per axis, rate, delay, effort
  conversion, wrench scale, effort limit, integral clamp, anti-windup by clamping + conditional integration, constant
  feed-forward). ``ControllerSpec.of(obj)`` reads any object/dict with these field names.
* ``StackSpec``: how the stack turns a normalised body effort into per-thruster commands (geometry pseudoinverse on
  the allocated rows, zero-wrench common-mode offset for unequal forward/reverse limits when the null space is one-
  dimensional, common-peak reduction, inversion of its own datasheet thrust law, PWM map with or without deadband
  compensation). The logged per-thruster command is a = (pwm - 1500) / 400 as everywhere in hydroid.
* ``replica_check``: replay the logged setpoint and the odometry the controller had (latest message received by each
  tick, from ``t_rx``) through the card and compare its commands with the logged ones. A wrong controller shows up as
  plant bias in CLOE, so ``fit`` refuses (or, with ``force``, flags) when the replica is wrong.
* ``fit``: windows of ``h`` s starting every ``stride`` s; each starts from the odometry state, the replayed integral
  state and the logged command history (delay/lag pipeline warm); the controller sees the simulated state after the
  log's odometry age; the objective is the Gaussian NLL of the simulated pose at checkpoints every ``every`` s and of
  the block-mean commands (learned scales), plus the card's prior, optionally plus ``w_ol`` x the open-loop
  multi-step term of a hydroid.est.pem Model. L-BFGS-B in prior-whitened coordinates, as pem.fit.
* ``closed_loop_errors``: held-out closed-loop prediction error of any card (the same windows, no fitting).

jax is imported lazily (optional dependency, as hydroid.est.pem).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, fields

import numpy as np

from ..model import six as SX

AX = ('x', 'y', 'z', 'roll', 'pitch', 'yaw')
AXI = {a: i for i, a in enumerate(AX)}
NOISE_KEYS = ('logR_', 'logQ_', 'ba', 'logS_ms')
# replica-check thresholds on the normalised RMS command mismatch per controlled axis (ASSUMED; the world replays at
# ~1e-3 with the right card, and a 30 % gain error gives 0.2-0.3; reported with every check)
OK_NRMSE, WRONG_NRMSE = 0.05, 0.12
SLOPE_TOL = 0.08          # |least-squares gain of logged on replayed commands - 1| above this is a gain mismatch


def _jax():
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    return jax, jnp


# ================================================================================================ the cards
@dataclass
class ControllerSpec:
    """The team's controller as they describe it (errors body frame m / rad; PID output x conv = normalised effort,
    clipped per axis to effort_limit; LQR K on [pose errors, velocity errors] -> wrench (N, N m) / wrench_scale)."""
    name: str = 'controller'
    type: str = 'pid'
    axes: tuple = ('x', 'y', 'yaw')
    kp: dict = field(default_factory=dict)
    ki: dict = field(default_factory=dict)
    kd: dict = field(default_factory=dict)
    K: list | None = None
    rate: float = 50.0
    delay: float = 0.0
    conv: dict = field(default_factory=dict)
    wrench_scale: tuple = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    effort_limit: float = 1.0
    i_limit: float = 1.0
    anti_windup: str = 'clamp+conditional'
    alloc_rows: tuple = (0, 1, 5)
    ff: dict = field(default_factory=dict)
    estimate: str = 'odom'
    fins: bool = False
    depth_via_pitch: tuple | None = None

    @classmethod
    def of(cls, card):
        if isinstance(card, cls):
            return card
        names = [f.name for f in fields(cls)]
        if isinstance(card, dict):
            kw = {k: v for k, v in card.items() if k in names}
        else:
            kw = {k: getattr(card, k) for k in names if hasattr(card, k)}
        return cls(**kw)

    def unsupported(self):
        """Reasons the replica cannot represent this controller (empty = supported)."""
        out = []
        if self.type not in ('pid', 'lqr', 'velocity_pid'):
            out.append(f'controller type {self.type!r}')
        if self.fins:
            out.append('control surfaces (fin allocation at the estimated speed) not replicated')
        if self.depth_via_pitch is not None:
            out.append('depth-via-pitch cascade not replicated')
        return out


@dataclass
class StackSpec:
    """Effort -> per-thruster command as the team's stack does it. Arrays are per thruster (n,)."""
    thrust_law: str = 'linear'           # the law the stack inverts: 'quadratic' (T = k a|a|) | 'linear' (T = k a)
    deadband_comp: bool = False          # non-zero commands start at the configured deadband edge
    db_lo: np.ndarray = None
    db_hi: np.ndarray = None
    pwm_min: np.ndarray = None
    pwm_max: np.ndarray = None

    @classmethod
    def of(cls, obj, spec):
        """From any object with the PwmMap field names (n_thr, db_lo, ...), or None (linear 1100-1900 us)."""
        n = spec.n
        if isinstance(obj, cls):
            return obj
        if obj is None:
            return cls('linear', False, np.full(n, 1500.0), np.full(n, 1500.0), np.full(n, 1100.0),
                       np.full(n, 1900.0))
        g = (lambda k: obj[k]) if isinstance(obj, dict) else (lambda k: getattr(obj, k))     # noqa: E731
        arr = lambda k: np.asarray(g(k), float)[:n]                                            # noqa: E731
        return cls(str(g('thrust_law')), bool(g('deadband_comp')), arr('db_lo'), arr('db_hi'), arr('pwm_min'),
                   arr('pwm_max'))


# ================================================================================ controller and allocator laws
@dataclass
class _Law:
    idx: tuple                  # controlled axis indices (into X Y Z K M N)
    typ: str
    kp: np.ndarray
    ki: np.ndarray
    kd: np.ndarray
    conv: np.ndarray
    scale: np.ndarray           # wrench scale on idx
    K: np.ndarray | None
    ff: np.ndarray              # feed-forward effort on idx
    lim: float
    ilim: float
    cond: bool
    P: np.ndarray               # (6, m) scatter of idx


def make_law(C: ControllerSpec, idx):
    idx = tuple(int(i) for i in idx)
    names = [AX[i] for i in idx]
    scale6 = np.asarray(C.wrench_scale, float)
    g = lambda d: np.array([float(d.get(a, 0.0)) for a in names])                            # noqa: E731
    conv = np.array([float(C.conv.get(a, 1.0 / scale6[AXI[a]])) for a in names])
    K = None
    if C.type == 'lqr':
        K = np.asarray(C.K, float)
        if names != list(C.axes):
            m_, ks = len(C.axes), [list(C.axes).index(a) for a in names]
            K = K[np.ix_(ks, ks + [m_ + j for j in ks])]
    P = np.zeros((6, len(idx)))
    P[list(idx), np.arange(len(idx))] = 1.0
    return _Law(idx, C.type, g(C.kp), g(C.ki), g(C.kd), conv, scale6[list(idx)], K,
                g(C.ff) / scale6[list(idx)], float(C.effort_limit), float(C.i_limit), 'conditional' in C.anti_windup,
                P)


def _wrap(xp, a):
    return xp.arctan2(xp.sin(a), xp.cos(a))


def control(xp, law: _Law, I, lastv, first, sp, spm, od, dt):
    """One controller tick. sp (12,) pos, rpy (world), lin, ang (body reference velocity) with NaN set to 0; spm (6,)
    1 where the pose axis is regulated; od (12,) the odometry the controller has. Returns (e6, I, lastv)."""
    R = SX.rotation(xp, od[3:6])
    ep = R.T @ (spm[:3] * (sp[:3] - od[:3]))
    ea = _wrap(xp, spm[3:] * (sp[3:6] - od[3:6]))
    err = xp.concatenate([ep, ea])
    verr = sp[6:12] - od[6:12]
    ix = np.array(law.idx)
    if law.typ == 'lqr':
        x = xp.concatenate([err[ix], verr[ix]])
        u = (law.K @ x + law.ki * I) / law.scale
        pe = err[ix]
    else:
        if law.typ == 'velocity_pid':
            pe = verr[ix]
            de = xp.where(first, 0.0, (verr - lastv)[ix] / dt)
        else:
            pe, de = err[ix], verr[ix]
        u = law.conv * (law.kp * pe + law.ki * I + law.kd * de)
    sat = xp.abs(u) >= law.lim
    hold = sat & (xp.sign(pe) == xp.sign(u)) if law.cond else xp.zeros_like(sat)
    I = xp.where(hold, I, xp.clip(I + pe * dt, -law.ilim, law.ilim))
    u = u + law.ff
    e = law.P @ xp.clip(u, -law.lim, law.lim)
    return e, I, verr


@dataclass
class _Alloc:
    rows: np.ndarray
    Ap: np.ndarray
    null: np.ndarray | None
    kf: np.ndarray
    kr: np.ndarray
    scale: np.ndarray
    S: StackSpec


def make_alloc(spec, C: ControllerSpec, S: StackSpec):
    A = spec.allocation()
    rows = np.array(C.alloc_rows)
    Ar = A[rows]
    Ap = np.linalg.pinv(Ar)
    ns = np.linalg.svd(Ar)[2][np.linalg.matrix_rank(Ar):]
    return _Alloc(rows, Ap, ns[0] if len(ns) == 1 else None, np.array([t.kf for t in spec.thrusters], float),
                  np.array([t.kr for t in spec.thrusters], float), np.asarray(C.wrench_scale, float), S)


def _ssqrt(xp, x, eps=1e-6):
    """sqrt with a finite slope through 0 (the quadratic-law inversion; d sqrt/dx is infinite at 0)."""
    xs = xp.maximum(x, eps)
    return xp.where(x > eps, xp.sqrt(xs), x / np.sqrt(eps))


def allocate(xp, al: _Alloc, e6, quantize=False):
    """Normalised body effort (6,) -> logged per-thruster command a = (pwm - 1500) / 400 (n,)."""
    w = e6 * al.scale
    T = al.Ap @ w[al.rows]
    kf, kr = al.kf, al.kr
    if al.null is not None:
        n_ = al.null
        sl = np.concatenate([n_ / kf, -n_ / kr])
        ic = xp.concatenate([T / kf, -T / kr])
        dS = sl[:, None] - sl[None, :]
        ok = np.abs(dS) > 1e-12
        c = xp.where(ok, (ic[None, :] - ic[:, None]) / np.where(ok, dS, 1.0), 0.0).reshape(-1)
        c = xp.concatenate([xp.zeros(1), c])
        peak = xp.max(ic[None, :] + c[:, None] * sl[None, :], axis=1)
        T = T + c[xp.argmin(peak)] * n_
    util = xp.where(T >= 0, T / kf, -T / kr)
    T = T / xp.maximum(xp.max(util), 1.0)
    k = xp.where(T >= 0, kf, kr)
    x = xp.abs(T) / k
    a = _ssqrt(xp, x) if al.S.thrust_law == 'quadratic' else x
    a = xp.clip(xp.sign(T) * a, -1.0, 1.0)
    S = al.S
    if S.deadband_comp:
        up = S.db_hi + a * (S.pwm_max - S.db_hi)
        dn = S.db_lo + a * (S.db_lo - S.pwm_min)
        pwm = xp.where(a > 0, up, xp.where(a < 0, dn, 1500.0))
    else:
        pwm = 1500.0 + 400.0 * a
    if quantize:
        pwm = xp.rint(pwm)
    return (pwm - 1500.0) / 400.0


# ================================================================================================ the log side
@dataclass
class Ticks:
    """The controller's ticks on a uniform grid, with what the log says about each."""
    t: np.ndarray                # (N,) tick times (setpoint stamps where present)
    dt: float
    sp: np.ndarray               # (N, 12) pos, rpy, lin, ang (NaN -> 0)
    spm: np.ndarray              # (N, 6) regulated pose axes
    closed: np.ndarray           # (N,) any axis regulated
    e_log: np.ndarray            # (N, 6) logged body effort (NaN where no sample)
    a_log: np.ndarray            # (N, n) logged per-thruster command (zero-order hold)
    odom: np.ndarray             # (N, 12) odometry state interpolated at the tick by stamp
    odom_ok: np.ndarray          # (N,) an odometry sample within 0.15 s


def _obs(P, t, angle_cols=(3, 4, 5)):
    """(len(t), 12) odometry state at times t: pos, rpy (unwrapped then interpolated), lin, ang."""
    cols = []
    for k in ('pos', 'rpy', 'lin', 'ang'):
        v = np.asarray(P[k], float) if k in P.data else np.zeros((len(P.t), 3))
        if k == 'rpy':
            v = np.unwrap(v, axis=0)
        cols.append(np.column_stack([np.interp(t, P.t, v[:, j]) for j in range(3)]))
    return np.concatenate(cols, axis=1)


def ticks(log, spec, t0=None, t1=None):
    """Uniform tick grid over the setpoint stream (snapped to its stamps), with the setpoint, logged commands and
    odometry on it."""
    S = log['setpoint']
    ts = np.asarray(S.t, float)
    dt = float(np.median(np.diff(ts)))
    a0 = ts[0] if t0 is None else max(ts[0], t0)
    b0 = ts[-1] if t1 is None else min(ts[-1], t1)
    N = int(np.floor((b0 - a0) / dt + 1e-9)) + 1
    t = a0 + dt * np.arange(N)
    j = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
    j = np.where(np.abs(ts[j - 1] - t) < np.abs(ts[j] - t), j - 1, j)
    near = np.abs(ts[j] - t) < 0.25 * dt
    t = np.where(near, ts[j], t)
    jz = np.clip(np.searchsorted(ts, t + 0.25 * dt, side='right') - 1, 0, len(ts) - 1)
    raw = np.concatenate([np.asarray(S[k], float).reshape(len(ts), -1)[jz] for k in ('pos', 'rpy', 'lin', 'ang')],
                         axis=1)
    spm = np.isfinite(raw[:, :6]).astype(float)
    sp = np.nan_to_num(raw)
    n = spec.n
    e_log = np.full((N, 6), np.nan)
    if 'body' in log:
        B = log['body']
        tb = np.asarray(B.t, float)
        k = np.clip(np.searchsorted(tb, t), 1, max(len(tb) - 1, 1))
        k = np.where(np.abs(tb[k - 1] - t) < np.abs(tb[k] - t), k - 1, k)
        okb = np.abs(tb[k] - t) < 0.25 * dt
        E = np.asarray(B['e'], float).reshape(len(tb), -1)
        e_log[okb, :E.shape[1]] = E[k[okb]]
    a_log = np.zeros((N, n))
    if 'thrusters' in log:
        Th = log['thrusters']
        ta = np.asarray(Th.t, float)
        ja = np.searchsorted(ta, t + 0.25 * dt, side='right') - 1
        A = np.asarray(Th['a'], float)[:, :n]
        a_log = np.where((ja >= 0)[:, None], A[np.clip(ja, 0, len(ta) - 1)], 0.0)
    P = log['odom']
    od = _obs(P, t)
    tp = np.asarray(P.t, float)
    kk = np.clip(np.searchsorted(tp, t), 1, len(tp) - 1)
    gap = np.minimum(np.abs(tp[kk] - t), np.abs(tp[kk - 1] - t))
    return Ticks(t, dt, sp, spm, spm.any(axis=1), e_log, a_log, od, gap < 0.15)


@dataclass
class Replay:
    tk: Ticks
    e: np.ndarray                # (N, 6) replica effort
    a: np.ndarray                # (N, n) replica per-thruster command, after the card's output delay
    I: np.ndarray                # (N, m) integral state BEFORE each tick
    lastv: np.ndarray            # (N, 6) velocity error of the previous tick (velocity_pid)
    first: np.ndarray            # (N,) bool: first tick after a reset
    idx: tuple                   # controlled axis indices (the most common regulated set)
    age: np.ndarray              # (N,) tick time - stamp of the odometry message the controller had
    seen: np.ndarray             # (N,) bool: a message had arrived


def _tick_offset(log, tick_latency=None):
    """Receipt-clock time of a controller tick = its stamp + offset. With receipt times on the setpoint stream the
    offset is median(t_rx - t) minus the stream's nominal latency (``tick_latency``, else log meta), which removes a
    constant offset between a logger's stamp and receipt clocks (real logs: ~0.9 s on one corpus); else 0."""
    S = log['setpoint']
    if 't_rx' not in S.data:
        return 0.0
    lat = tick_latency
    if lat is None:
        lat = ((log.meta.get('streams') or {}).get('setpoint') or {}).get('latency_s')
    if lat is None:
        return 0.0
    return float(np.median(np.asarray(S['t_rx'], float) - S.t) - lat)


def replay(log, spec, controller, stack=None, t0=None, t1=None, age=None, tick_latency=None):
    """Run the controller card on the log: at every tick the latest odometry message received by then (``t_rx``,
    compared with the tick in the receipt clock, see ``_tick_offset``; or stamp + ``age`` when the stream has no
    receipt times) and the logged setpoint. The integral resets when the set of regulated axes changes (as a
    controller node does when its mode changes)."""
    C = ControllerSpec.of(controller)
    S = StackSpec.of(stack, spec)
    tk = ticks(log, spec, t0, t1)
    N = len(tk.t)
    P = log['odom']
    tp = np.asarray(P.t, float)
    if 't_rx' in P.data:
        trx = np.maximum.accumulate(np.asarray(P['t_rx'], float))
    else:
        trx = tp + (float(age) if age is not None else 0.0)
    raw = np.concatenate([np.asarray(P[k], float) if k in P.data else np.zeros((len(tp), 3))
                          for k in ('pos', 'rpy', 'lin', 'ang')], axis=1)
    off = _tick_offset(log, tick_latency) if 't_rx' in P.data else 0.0
    j = np.searchsorted(trx, tk.t + off, side='right') - 1
    seen = j >= 0
    sets = [tuple(np.flatnonzero(m)) for m in tk.spm]
    keys = [s for s in sets if s]
    idx = max(set(keys), key=keys.count) if keys else tuple(AXI[a] for a in C.axes)
    laws = {}
    al = make_alloc(spec, C, S)
    nd = int(round(C.delay / tk.dt))
    m = len(idx)
    E = np.zeros((N, 6))
    Aq = np.zeros((N, spec.n))
    Is = np.zeros((N, m))
    LV = np.zeros((N, 6))
    FI = np.zeros(N, bool)
    I = np.zeros(m)
    lastv = np.zeros(6)
    first = True
    active = None
    for k in range(N):
        s = sets[k]
        if s != active:
            active = s
            I = np.zeros(len(s))
            first = True
        if s == idx:
            Is[k], LV[k], FI[k] = I, lastv, first
        if not s or not seen[k]:
            Aq[k] = allocate(np, al, np.zeros(6), quantize=True)
            continue
        if s not in laws:
            laws[s] = make_law(C, s)
        od = raw[j[k]]
        e, I, lastv = control(np, laws[s], I, lastv, first, tk.sp[k], tk.spm[k], od, tk.dt)
        first = False
        E[k] = e
        Aq[k] = allocate(np, al, e, quantize=True)
    if nd > 0:
        Aq = np.vstack([tk.a_log[:nd], Aq[:-nd]])
    ages = np.where(seen, tk.t - tp[np.clip(j, 0, len(tp) - 1)], np.nan)     # stamp clock: tick - message stamp
    return Replay(tk, E, Aq, Is, LV, FI, idx, ages, seen)


@dataclass
class Check:
    verdict: str                 # 'ok' | 'degraded' | 'wrong' | 'unsupported' | 'no data'
    axes: dict                   # axis -> dict(nrmse, slope, corr, lag_ticks, rms_log)
    thr_nrmse: float             # per-thruster command mismatch (normalised RMS over all thrusters)
    reasons: list
    age_s: float                 # mean odometry age at the controller
    n: int                       # ticks compared
    rep: Replay = None

    def summary(self):
        ax = ', '.join(f'{a}: nrmse {v["nrmse"]:.3f} gain {v["slope"]:.2f} lag {v["lag_ticks"]:+d}'
                       for a, v in self.axes.items())
        return f'replica {self.verdict} ({ax}; thrusters nrmse {self.thr_nrmse:.3f}; age {self.age_s:.3f} s)' + \
            (f' -- {"; ".join(self.reasons)}' if self.reasons else '')


def replica_check(log, spec, controller, stack=None, t0=None, t1=None, age=None, max_lag=10, tick_latency=None):
    """Replay the logged setpoint through the controller card and compare its commands with the logged ones (body
    effort when logged, else per-thruster commands). Per controlled axis: normalised RMS mismatch, least-squares gain
    of logged on replayed effort (1 = right gains), correlation, best lag in ticks (0 = right timing). Verdict: 'ok'
    below OK_NRMSE on every axis with a gain within SLOPE_TOL, 'wrong' above WRONG_NRMSE or with a gain error,
    'degraded' between."""
    C = ControllerSpec.of(controller)
    uns = C.unsupported()
    if uns:
        return Check('unsupported', {}, np.nan, uns, np.nan, 0)
    if 'setpoint' not in log or 'odom' not in log:
        return Check('no data', {}, np.nan, ['no setpoint stream' if 'setpoint' not in log else 'no odometry'],
                     np.nan, 0)
    rep = replay(log, spec, C, stack, t0, t1, age, tick_latency)
    tk = rep.tk
    use = np.array([tuple(np.flatnonzero(m)) == rep.idx for m in tk.spm]) & rep.seen
    reasons = []
    axes = {}
    has_body = np.isfinite(tk.e_log).any()
    if has_body:
        okb = use & np.isfinite(tk.e_log).all(axis=1)
        for i in rep.idx:
            y, x = tk.e_log[okb, i], rep.e[okb, i]
            ry = float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
            den = max(ry, 1e-3)
            nr = float(np.sqrt(np.mean((y - x) ** 2)) / den) if len(y) else np.nan
            slope = float(x @ y / max(x @ x, 1e-12)) if len(y) else np.nan
            corr = float(np.corrcoef(x, y)[0, 1]) if len(y) > 2 and x.std() > 0 and y.std() > 0 else np.nan
            best, lag = np.inf, 0
            ix = np.flatnonzero(okb)
            for L in range(-max_lag, max_lag + 1):
                jj = ix + L
                g = (jj >= 0) & (jj < len(tk.t))
                g[g] &= okb[jj[g]]
                if g.sum() < 10:
                    continue
                v = np.mean((tk.e_log[ix[g], i] - rep.e[jj[g], i]) ** 2)
                if v < best:
                    best, lag = v, L
            axes[AX[i]] = dict(nrmse=nr, slope=slope, corr=corr, lag_ticks=int(lag), rms_log=ry)   # logged[t] ~ replica[t + lag]
    oka = use.copy()
    nd = int(round(C.delay / tk.dt))
    oka[:nd] = False
    da = tk.a_log[oka] - rep.a[oka]
    thr = float(np.sqrt(np.mean(da ** 2)) / max(np.sqrt(np.mean(tk.a_log[oka] ** 2)), 1e-3)) if oka.any() else np.nan
    if not has_body:
        axes['thrusters'] = dict(nrmse=thr, slope=np.nan, corr=np.nan, lag_ticks=0, rms_log=np.nan)
    worst = max([v['nrmse'] for v in axes.values() if np.isfinite(v['nrmse'])] + ([thr] if np.isfinite(thr) else [])
                or [np.nan])
    gains = [v['slope'] for v in axes.values() if np.isfinite(v['slope']) and v['rms_log'] > 0.02]
    gain_bad = any(abs(s - 1) > SLOPE_TOL for s in gains)
    if not np.isfinite(worst):
        verdict = 'no data'
        reasons.append('no overlapping logged commands')
    elif worst > WRONG_NRMSE or gain_bad:
        verdict = 'wrong'
    elif worst > OK_NRMSE:
        verdict = 'degraded'
    else:
        verdict = 'ok'
    for a, v in axes.items():
        if v['nrmse'] > OK_NRMSE:
            r = f'{a}: commands differ by {100 * v["nrmse"]:.0f} % RMS'
            if np.isfinite(v['slope']) and abs(v['slope'] - 1) > SLOPE_TOL:
                r += f', logged/replica gain {v["slope"]:.2f}'
            if v['lag_ticks']:
                r += f', best match at {v["lag_ticks"]:+d} ticks'
            reasons.append(r)
    if has_body and np.isfinite(thr) and thr > OK_NRMSE:
        reasons.append(f'per-thruster commands differ by {100 * thr:.0f} % RMS (output delay, allocation or PWM map)')
    if C.estimate != 'odom':
        reasons.append(f'controller acts on the {C.estimate!r} estimate, the log has the odometry topic only')
    return Check(verdict, axes, thr, reasons, float(np.nanmean(rep.age[use])) if use.any() else np.nan,
                 int(use.sum()), rep)


# ================================================================================================ windows
@dataclass
class Windows:
    dt: float
    H: int                       # steps per window
    every: int                   # steps per checkpoint block
    chk: np.ndarray              # (C,) checkpoint step indices (pose at the end of each block)
    k0: np.ndarray               # (W,) start ticks
    t0: np.ndarray               # (W,) start times
    x0: np.ndarray               # (W, 2 na)
    I0: np.ndarray               # (W, m)
    lv0: np.ndarray              # (W, 6)
    first0: np.ndarray           # (W,)
    obuf: np.ndarray             # (W, nA, 12) odometry states before the start (controller's view history)
    qbuf: np.ndarray             # (W, nq, n) logged applied commands for the first nd ticks
    pre: np.ndarray              # (W, Np, n) logged applied commands before the start
    sp: np.ndarray               # (W, H, 12)
    spm: np.ndarray              # (6,) regulated axes (fixed per fit)
    y: np.ndarray                # (W, C, na) measured pose at the checkpoints
    my: np.ndarray               # (W, C)
    ebar: np.ndarray             # (W, C, m) logged effort, block means
    me: np.ndarray               # (W, C)
    b: np.ndarray                # (W, na) disturbance acceleration held over the window (default 0)
    age: float
    nd: int
    idx: tuple
    dofs: tuple


NB = 40         # command history kept in the loop (s = NB dt covers the model delay; 0.8 s at 50 Hz)
NP = 100        # pre-window command history for the lag state (2 s at 50 Hz)


def windows(rep: Replay, dofs, h=10.0, stride=2.0, every=0.5, segments=None, age=None, delay=0.0):
    """Closed-loop windows: start every ``stride`` s where the whole window (and NP ticks before it) has the fixed set
    of regulated axes, odometry and logged commands."""
    tk = rep.tk
    dt = tk.dt
    H = int(round(h / dt))
    ev = max(1, int(round(every / dt)))
    H = (H // ev) * ev
    chk = np.arange(ev, H + 1, ev) - 1                         # pose after the block's last step
    st = max(1, int(round(stride / dt)))
    age = float(np.nanmean(rep.age)) if age is None else float(age)
    nA = int(np.ceil(age / dt)) + 2
    nd = int(round(delay / dt))
    N = len(tk.t)
    good = np.array([tuple(np.flatnonzero(m)) == rep.idx for m in tk.spm]) & tk.odom_ok & rep.seen
    if segments is not None:
        ins = np.zeros(N, bool)
        for a, b in segments:
            ins |= (tk.t >= a) & (tk.t <= b)
        good &= ins
    # cumulative count for window validity
    cs = np.r_[0, np.cumsum(good)]
    pad = max(NP, nA, NB)
    k0s = [k for k in range(pad, N - H, st) if cs[k + H] - cs[k - pad] == H + pad]
    dofs = tuple(dofs)
    na = len(dofs)
    idx = rep.idx
    pose_cols = [d if d < 3 else d for d in dofs]                 # pos (0..2) then rpy (3..5) in the 12-vector
    vel_cols = [6 + d for d in dofs]
    W = len(k0s)
    C = len(chk)
    out = Windows(dt, H, ev, chk, np.array(k0s, int), tk.t[k0s] if W else np.zeros(0),
                  np.zeros((W, 2 * na)), np.zeros((W, len(idx))), np.zeros((W, 6)), np.zeros(W, bool),
                  np.zeros((W, nA, 12)), np.zeros((W, max(nd, 1), tk.a_log.shape[1])),
                  np.zeros((W, NP, tk.a_log.shape[1])), np.zeros((W, H, 12)), tk.spm[k0s[0]] if W else np.zeros(6),
                  np.zeros((W, C, na)), np.zeros((W, C), bool), np.zeros((W, C, len(idx))), np.zeros((W, C), bool),
                  np.zeros((W, na)), age, nd, idx, dofs)
    for w, k in enumerate(k0s):
        out.x0[w] = np.r_[tk.odom[k, pose_cols], tk.odom[k, vel_cols]]
        out.I0[w], out.lv0[w], out.first0[w] = rep.I[k], rep.lastv[k], rep.first[k]
        out.obuf[w] = tk.odom[k - nA:k]
        if nd:
            out.qbuf[w] = tk.a_log[k:k + nd]
        out.pre[w] = tk.a_log[k - NP:k]
        out.sp[w] = tk.sp[k:k + H]
        kc = k + chk + 1                                        # pose after the block's last step
        out.y[w] = tk.odom[kc][:, pose_cols]
        out.my[w] = tk.odom_ok[kc]
        eb = tk.e_log[k:k + H][:, list(idx)].reshape(C, ev, len(idx))
        fin = np.isfinite(eb).all(axis=2)
        cnt = fin.sum(axis=1)
        out.ebar[w] = np.where(cnt[:, None] > 0, np.nansum(np.where(fin[..., None], eb, 0.0), axis=1)
                               / np.maximum(cnt, 1)[:, None], 0.0)
        out.me[w] = cnt >= max(1, ev // 2)
    # unwrap the measured headings against the start (angles compared wrapped anyway)
    return out


# ============================================================================================ the closed loop
def stiff_nsub(L, theta, dt, v=1.5, margin=2.0, cap=40):
    """Heun substeps from the largest eigenvalue of M_a^-1 D_lin(v) (damping linearised at ``v`` m/s or rad/s incl.
    the speed terms), with ``margin`` (dt_sub * rate <= 1 / margin). Why not pem.n_substeps: it uses D_ii / M_ii and
    ignores the mass couplings; on the world BlueROV2 a fit with M_ZM 0.89, M_M 0.15 sat at the Heun stability edge
    at the substeps it was fitted with and diverged with one fewer (12-06)."""
    th = np.asarray(theta, float)
    ix = np.array(L.dofs)
    M = np.asarray(SX.mass_matrix(np, L, th), float)[np.ix_(ix, ix)]
    d = np.exp(th[L.sl['logD1']]) + 2.0 * np.exp(th[L.sl['logD2']]) * v
    D = np.diag(d)
    if L.xterms:
        k = {dof: i for i, dof in enumerate(L.dofs)}
        for c, (i, j) in enumerate(L.xterms):
            D[k[i], k[j]] += abs(th[L.sl['Dx']][c]) * v
    try:
        rate = float(np.max(np.abs(np.linalg.eigvals(np.linalg.solve(M, D)))))
    except np.linalg.LinAlgError:
        rate = 1e3
    return int(np.clip(np.ceil(dt * rate * margin), 1, cap))


class Loop:
    """The candidate card in a loop with the controller replica over every window (xp = jax.numpy, jitted)."""

    def __init__(self, L, spec, controller, stack, win: Windows, nsub=None, theta_ref=None):
        self.L, self.spec, self.win = L, spec, win
        _jax()                                      # x64 before anything is traced
        self.C = ControllerSpec.of(controller)
        self.S = StackSpec.of(stack, spec)
        self.law = make_law(self.C, win.idx)
        self.al = make_alloc(spec, self.C, self.S)
        self.dofs = tuple(L.dofs)
        self.na = len(self.dofs)
        from .pem import vbound
        th = L.mu if theta_ref is None else theta_ref
        self.nsub = nsub or stiff_nsub(L, th, win.dt)
        self.vb = vbound(self.dofs)
        self.pos = np.array([t.pos for t in spec.thrusters], float)
        self.dirs = np.array([t.dir for t in spec.thrusters], float)
        self.db = np.array([t.deadband for t in spec.thrusters], float)
        p = (win.obuf.shape[1] - 1) - win.age / win.dt
        self.oi0 = int(np.floor(p))
        self.of = float(p - self.oi0)

    def pieces(self, xp, theta):
        L = self.L
        M = SX.mass_matrix(xp, L, theta)
        ix = np.array(self.dofs)
        Ma = M[np.ix_(ix, ix)]
        Minv = xp.linalg.inv(Ma)
        A = SX.allocation(xp, (self.pos, self.dirs), theta, L)
        delay = xp.exp(theta[L.sl['logdelay']][0])
        lag = xp.exp(theta[L.sl['loglag']][0])
        s = xp.clip(delay / self.win.dt, 0.0, NB - 2.001)
        kd = xp.floor(s)
        return dict(M=M, Minv=Minv, A=A, delay=delay, lag=lag, kd=kd.astype(int), fd=s - kd,
                    alpha=1.0 - xp.exp(-self.win.dt / lag))

    def step(self, xp, theta, pc, carry, sp, b):
        """One controller tick + one plant step of dt. carry = (x, I, lastv, first, obuf, qbuf, hbuf, y)."""
        L, na, dt = self.L, self.na, self.win.dt
        x, I, lastv, first, obuf, qbuf, hbuf, y = carry
        eta, nu = x[:na], x[na:]
        pos, rpy = SX.pose_full(xp, L, eta)
        obs = xp.concatenate([pos, rpy, SX.full_nu(xp, L, nu)])
        obuf = xp.concatenate([obuf[1:], obs[None]])
        od = (1 - self.of) * obuf[self.oi0] + self.of * obuf[self.oi0 + 1]
        e6, I, lastv = control(xp, self.law, I, lastv, first, sp, xp.asarray(self.win.spm), od, dt)
        a_iss = allocate(xp, self.al, e6)
        if self.win.nd > 0:
            applied = qbuf[0]
            qbuf = xp.concatenate([qbuf[1:], a_iss[None]])
        else:
            applied = a_iss
        hbuf = xp.concatenate([hbuf[1:], applied[None]])
        kd, fd = pc['kd'], pc['fd']
        ad = (1 - fd) * hbuf[NB - 1 - kd] + fd * hbuf[NB - 2 - kd]
        y = y + pc['alpha'] * (ad - y)
        T = SX.thrust(xp, L, theta, y, self.db, 1.0)
        tau6 = pc['A'] @ T
        h = dt / self.nsub

        def f(e_, n_):
            _, r_ = SX.pose_full(xp, L, e_)
            return SX.eta_dot(xp, L, e_, n_), SX.accel(xp, L, theta, r_, n_, tau6, b, Minv_a=pc['Minv'], M=pc['M'])
        for _ in range(self.nsub):
            e1, n1 = f(eta, nu)
            e2, n2 = f(eta + h * e1, nu + h * n1)
            eta = eta + 0.5 * h * (e1 + e2)
            nu = xp.clip(nu + 0.5 * h * (n1 + n2), -self.vb, self.vb)
        x = xp.concatenate([eta, nu])
        return (x, I, lastv, xp.zeros_like(first), obuf, qbuf, hbuf, y), (eta, e6[np.array(self.law.idx)])

    def run_window(self, theta, pc, x0, I0, lv0, first0, obuf, qbuf, pre, sp, b):
        """jax: pose after every step (H, na) and the controller's effort at every tick (H, m)."""
        jax, jnp = _jax()
        y0 = SX.effective_commands(jnp, pre, self.win.dt, pc['delay'], pc['lag'])[-1]
        hbuf = pre[-NB:]
        carry = (x0, I0, lv0, first0, obuf, qbuf, hbuf, y0)

        def body(c, s):
            return self.step(jnp, theta, pc, c, s, b)
        _, (eta, e) = jax.lax.scan(body, carry, sp)
        return eta, e

    def simulate(self, theta):
        """(eta at checkpoints (W, C, na), block-mean effort (W, C, m)) for every window."""
        jax, jnp = _jax()
        w = self.win
        pc = self.pieces(jnp, theta)
        f = jax.vmap(lambda *a: self.run_window(theta, pc, *a))
        eta, e = f(jnp.asarray(w.x0), jnp.asarray(w.I0), jnp.asarray(w.lv0), jnp.asarray(w.first0),
                   jnp.asarray(w.obuf), jnp.asarray(w.qbuf), jnp.asarray(w.pre), jnp.asarray(w.sp), jnp.asarray(w.b))
        Wn = eta.shape[0]
        eta_c = eta[:, w.chk]                       # eta[:, j] is the pose after step j (time j + 1)
        eb = e.reshape(Wn, len(w.chk), w.every, -1).mean(axis=2)
        return eta_c, eb


# ================================================================================================ objective
class Objective:
    """J(phi) = closed-loop pose NLL + w_cmd x command NLL [+ w_ol x open-loop multi-step NLL] + prior, with
    phi = [theta (card layout), log scales (pose per DOF, command per axis)]."""

    def __init__(self, loop: Loop, w_cmd=1.0, ol=None, w_ol=0.0, r_pose=(0.01, 0.005)):
        jax, jnp = _jax()
        self.loop, self.w_cmd, self.w_ol = loop, float(w_cmd), float(w_ol)
        L = loop.L
        self.p = L.p
        na, m = loop.na, len(loop.law.idx)
        ang = np.array([d >= 3 for d in loop.dofs])
        self.ang = ang
        self.mu = np.r_[L.mu, np.where(ang, np.log(0.1), np.log(0.2)), np.full(m, np.log(0.05))]
        self.sd = np.r_[L.sd, np.full(na + m, 2.0)]
        self.names = list(L.names) + [f'logS_cl_{AX[d]}' for d in loop.dofs] + \
            [f'logS_u_{AX[i]}' for i in loop.law.idx]
        self.rp = np.where(ang, r_pose[1], r_pose[0])
        self.ol = ol                      # (pem Model, xs) or None
        w = loop.win
        self._y, self._my = jnp.asarray(w.y), jnp.asarray(w.my)
        self._eb, self._me = jnp.asarray(w.ebar), jnp.asarray(w.me)
        self.frac = None
        self.value_and_grad = jax.jit(jax.value_and_grad(self._objective))
        self.value = jax.jit(self._objective)
        self.parts = jax.jit(self._parts)
        self.sim = jax.jit(loop.simulate)

    def _parts(self, phi):
        jnp = _jax()[1]
        p, na = self.p, self.loop.na
        theta = phi[:p]
        sP = jnp.exp(phi[p:p + na])
        sU = jnp.exp(phi[p + na:])
        eta_c, eb = self.loop.simulate(theta)
        e = self._y - eta_c
        e = jnp.where(jnp.asarray(self.ang), jnp.arctan2(jnp.sin(e), jnp.cos(e)), e)
        sd = jnp.sqrt(sP ** 2 + self.rp ** 2)
        nll_p = jnp.sum((0.5 * (e / sd) ** 2 + jnp.log(sd) + 0.9189385332) * self._my[..., None])
        du = self._eb - eb
        nll_u = jnp.sum((0.5 * (du / sU) ** 2 + jnp.log(sU) + 0.9189385332) * self._me[..., None])
        out = dict(pose=nll_p, cmd=nll_u, ol=0.0 * nll_p)
        if self.ol is not None and self.w_ol > 0:
            model, xs = self.ol
            prior = 0.5 * jnp.sum(((theta - model.mu) / model.sd) ** 2)
            out['ol'] = model._ms_objective(theta, xs) - prior
        return out

    def _objective(self, phi):
        jnp = _jax()[1]
        P = self._parts(phi)
        prior = 0.5 * jnp.sum(((phi - self.mu) / self.sd) ** 2)
        return P['pose'] + self.w_cmd * P['cmd'] + self.w_ol * P['ol'] + prior


# ================================================================================================ fit
@dataclass
class CloeFit:
    card: SX.Card
    status: str                  # 'fitted' | 'flagged' (fitted despite a wrong replica, force=True) | 'refused'
    check: Check | None
    nll: float
    iters: int
    seconds: float
    info: dict = field(default_factory=dict)
    objective: Objective = None


def _card_from(warm, spec):
    """(layout, theta, template card) from a warm start: a six.Card (PEM fit), a Physical (EE fit) or None."""
    if warm is None:
        c = SX.Card.prior(spec)
        return c.layout, c.theta.copy(), c
    if hasattr(warm, 'layout'):
        return warm.layout, np.asarray(warm.theta, float).copy(), warm
    from .pem import warm_from_physical
    c = SX.Card.prior(spec)
    return c.layout, warm_from_physical(c.layout, warm), c


def fit(log, spec, controller, stack=None, warm=None, segments=None, h=10.0, stride=2.0, every=0.5, w_cmd=1.0,
        ol=None, w_ol=0.0, maxiter=150, check=True, force=False, age=None, cov=False, verbose=False, free=None):
    """CLOE fit. ``warm``: six.Card (e.g. pem.fit(...).card), a Physical (equation-error fit) or None (prior).
    ``ol``: a hydroid.est.pem Fit/Model built on the same log with ``multistep`` (its layout must be the card's): the
    open-loop multi-step term is added with weight ``w_ol`` (start states filtered once at the warm start).
    ``free``: names of the theta coordinates to fit (default every dynamics coordinate: masses, couplings, damping,
    speed terms, restoring, thrust gains, CG, delay, lag). Returns CloeFit."""
    from .pem import laplace_cov, _Sub
    t_start = time.time()
    C = ControllerSpec.of(controller)
    S = StackSpec.of(stack, spec)
    L, theta0, tmpl = _card_from(warm, spec)
    chk = replica_check(log, spec, C, S, age=age) if check else None
    status = 'fitted'
    if chk is not None and chk.verdict in ('wrong', 'unsupported', 'no data'):
        if not force or chk.verdict != 'wrong':
            card = SX.Card(L, theta0, getattr(tmpl, 'cov', None), tmpl.A0, tmpl.pos, tmpl.dirs, tmpl.deadband,
                           dict(getattr(tmpl, 'info', {}) or {}, cloe='refused: ' + chk.summary()))
            return CloeFit(card, 'refused', chk, np.nan, 0, time.time() - t_start, dict(reason=chk.summary()))
        status = 'flagged'
    rep = chk.rep if chk is not None and chk.rep is not None else replay(log, spec, C, S, age=age)
    win = windows(rep, L.dofs, h=h, stride=stride, every=every, segments=segments, age=age, delay=C.delay)
    if len(win.k0) == 0:
        raise ValueError('no closed-loop window long enough (setpoint, odometry and commands over h s)')
    olm = None
    notes = []
    if ol is not None and w_ol > 0:
        model = getattr(ol, 'model', ol)
        if model.L is not L:
            raise ValueError('the open-loop model must share the card layout (use the PEM fit card as warm start)')
        olm = (model, model.states(theta0))
    nsub = stiff_nsub(L, theta0, win.dt)
    theta_start = theta0
    for rnd in range(3):
        loop = Loop(L, spec, C, S, win, nsub=nsub)
        obj = Objective(loop, w_cmd=w_cmd, ol=olm, w_ol=w_ol)
        p = L.p
        phi0 = np.r_[theta_start, obj.mu[p:]] if rnd == 0 else np.r_[theta_start, phi[p:]]
        if olm is not None:
            v0, g0 = obj.value_and_grad(phi0)
            if not (np.isfinite(float(v0)) and np.all(np.isfinite(np.asarray(g0)))):
                notes.append('open-loop term non-finite at the warm start (pem Model substeps too few for this card); '
                             'dropped')
                olm, w_ol = None, 0.0
                obj = Objective(loop, w_cmd=w_cmd)
        theta, phi, res, J0, it = _minimize(obj, phi0, free, maxiter, verbose)
        need = stiff_nsub(L, theta, win.dt)
        if need <= nsub:
            break
        notes.append(f'substeps {nsub} -> {need} (fitted card stiffer than the start); refit')
        nsub, theta_start = need, theta
    covm = np.array(getattr(tmpl, 'cov', None) if getattr(tmpl, 'cov', None) is not None else np.diag(L.sd ** 2),
                    float)
    names = obj.names
    freem = _freemask(names, free)
    if cov:
        ix = np.where(freem[:p])[0]
        Cf = laplace_cov(_Sub(lambda th: _theta_vg(obj, phi, th)), theta, idx=ix)
        covm = covm.copy()
        covm[np.ix_(ix, ix)] = Cf
    parts = {k: float(v) for k, v in obj.parts(phi).items()}
    sc = np.exp(phi[p:])
    info = dict(stage='cloe', status=status, h=float(win.H * win.dt), stride=stride, every=every,
                windows=int(len(win.k0)), w_cmd=w_cmd, w_ol=w_ol if olm is not None else 0.0, age_s=win.age,
                J0=float(J0), J=float(min(res.fun, J0)), parts=parts, message=str(res.message), nsub=int(nsub),
                notes=notes, scales={n: float(s) for n, s in zip(names[p:], sc)},
                check=chk.summary() if chk else None, controller=C.name)
    card = SX.Card(L, theta, covm, tmpl.A0, tmpl.pos, tmpl.dirs, tmpl.deadband,
                   dict(getattr(tmpl, 'info', {}) or {}, cloe=info))
    return CloeFit(card, status, chk, float(min(res.fun, J0)), int(res.nit), time.time() - t_start, info, obj)


def _freemask(names, free):
    if free is None:
        return np.array([not any(n.startswith(k) for k in NOISE_KEYS) for n in names])
    return np.array([n in set(free) or n.startswith('logS_cl_') or n.startswith('logS_u_') for n in names])


def _minimize(obj, phi0, free, maxiter, verbose):
    """L-BFGS-B over the free coordinates in prior-whitened coordinates; the start is kept if nothing is better."""
    from scipy.optimize import minimize
    p = obj.p
    names = obj.names
    freem = _freemask(names, free)
    mu, sd = obj.mu, obj.sd
    it = [0]
    last = [None]

    def fg(z):
        ph = phi0.copy()
        ph[freem] = mu[freem] + sd[freem] * z
        v, g = obj.value_and_grad(ph)
        it[0] += 1
        v, g = float(v), np.asarray(g, float)[freem] * sd[freem]
        if verbose and it[0] % 10 == 0:
            print(f'  cloe iter {it[0]}: J = {v:.2f}', flush=True)
        if not (np.isfinite(v) and np.all(np.isfinite(g))):
            if last[0] is None:
                return 1e12, z.copy()
            v0, z0 = last[0]
            return abs(v0) * 2 + 1e3, (z - z0) * 1e3
        last[0] = (v, z.copy())
        return v, g
    z0 = (phi0[freem] - mu[freem]) / sd[freem]
    J0 = fg(z0)[0]
    res = minimize(fg, z0, jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter, maxcor=30))
    z = res.x if res.fun <= J0 else z0
    phi = phi0.copy()
    phi[freem] = mu[freem] + sd[freem] * z
    return phi[:p], phi, res, J0, it[0]


def _theta_vg(obj, phi, theta):
    """value_and_grad of the objective over theta with the scales fixed at ``phi`` (for the Laplace covariance)."""
    import jax.numpy as jnp
    ph = jnp.concatenate([jnp.asarray(theta), jnp.asarray(phi[obj.p:])])
    v, g = obj.value_and_grad(ph)
    return v, g[:obj.p]


# ================================================================================================ evaluation
def closed_loop_errors(card, log, spec, controller, stack=None, horizons=(2.0, 5.0, 10.0), h=None, stride=2.0,
                       every=0.5, segments=None, age=None, rep=None):
    """Held-out closed-loop prediction: the card in the loop with the replica from the logged setpoint, windows of
    max(horizons) s every ``stride`` s from the odometry state; mean position error (m, norm over the card's
    translational DOFs), mean |heading error| (rad) at each horizon, and the RMS of the block-mean command error over
    the window, all against the log (odometry, body effort)."""
    C = ControllerSpec.of(controller)
    S = StackSpec.of(stack, spec)
    L = card.layout
    H = max(horizons) if h is None else h
    rep = rep if rep is not None else replay(log, spec, C, S, age=age)
    win = windows(rep, L.dofs, h=H, stride=stride, every=every, segments=segments, age=age, delay=C.delay)
    if len(win.k0) == 0:
        return {}
    loop = Loop(L, spec, C, S, win, theta_ref=np.asarray(card.theta, float))
    jax, _ = _jax()
    eta_c, eb = jax.jit(loop.simulate)(np.asarray(card.theta, float))
    eta_c, eb = np.asarray(eta_c), np.asarray(eb)
    dofs = list(L.dofs)
    lin = [k for k, d in enumerate(dofs) if d < 3 and d != 2] if len(dofs) == 3 else \
        [k for k, d in enumerate(dofs) if d < 3]
    yaw = dofs.index(5)
    out = {}
    tchk = (win.chk + 1) * win.dt
    for hz in horizons:
        c = int(np.argmin(np.abs(tchk - hz)))
        m = win.my[:, c]
        ep = np.linalg.norm(eta_c[:, c, lin] - win.y[:, c, lin], axis=1)
        ey = np.abs(np.arctan2(np.sin(eta_c[:, c, yaw] - win.y[:, c, yaw]), np.cos(eta_c[:, c, yaw] - win.y[:, c, yaw])))
        bad = ~np.isfinite(ep)
        out[f'cl_pos_{hz:g}s'] = float(np.mean(np.where(bad, 10.0, ep)[m]))
        out[f'cl_yaw_{hz:g}s'] = float(np.mean(np.where(bad, np.pi, ey)[m]))
    du = (win.ebar - eb)[win.me]
    out['cl_cmd_rms'] = float(np.sqrt(np.mean(du ** 2))) if du.size else np.nan
    out['windows'] = int(len(win.k0))
    return out


# ============================================================================================ simulation (numpy)
def simulate_loop(card, spec, controller, stack, sp, spm, dt, x0, age=0.0, n_pre=None, b=None):
    """Closed-loop simulation of ``card`` with the controller replica from rest-like initial conditions (numpy):
    sp (N, 12) setpoint per tick (NaN-free), spm (6,) regulated axes, x0 (2 na) start state, ``age`` the odometry age
    at the controller (s). Returns dict(eta (N+1, na), nu (N+1, na), e (N, 6), a (N, n) applied commands)."""
    C = ControllerSpec.of(controller)
    S = StackSpec.of(stack, spec)
    L = card.layout
    th = np.asarray(card.theta, float)
    idx = tuple(int(i) for i in np.flatnonzero(spm))
    na = len(L.dofs)
    N = len(sp)
    nd = int(round(C.delay / dt))
    win = Windows(dt, N, 1, np.arange(N), np.zeros(1, int), np.zeros(1), x0[None], np.zeros((1, len(idx))),
                  np.zeros((1, 6)), np.ones(1, bool), None, None, None, sp[None], np.asarray(spm, float),
                  None, None, None, None, np.zeros((1, na)), float(age), nd, idx, tuple(L.dofs))
    nA = int(np.ceil(age / dt)) + 2
    win.obuf = np.zeros((1, nA, 12))
    loop = Loop(L, spec, C, S, win, theta_ref=th)
    pc = loop.pieces(np, th)
    pos, rpy = SX.pose_full(np, L, x0[:na])
    obs0 = np.concatenate([pos, rpy, SX.full_nu(np, L, x0[na:])])
    n = spec.n
    carry = (np.asarray(x0, float), np.zeros(len(idx)), np.zeros(6), True, np.repeat(obs0[None], nA, 0),
             np.zeros((max(nd, 1), n)), np.zeros((NB, n)), np.zeros(n))
    bb = np.zeros(na) if b is None else np.asarray(b, float)
    E6 = np.zeros((N, 6))
    AP = np.zeros((N, n))
    X = [carry[0].copy()]
    for k in range(N):
        carry, (eta, e) = loop.step(np, th, pc, carry, sp[k], bb)
        E6[k, list(idx)] = e
        AP[k] = carry[6][-1]
        X.append(carry[0].copy())
    X = np.array(X)
    return dict(eta=X[:, :na], nu=X[:, na:], e=E6, a=AP)
