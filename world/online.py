"""Sessions as they happen: a program (open-loop pulses/steps/chirps/PRBS, manual driving, or the team's own
controller tracking setpoints) drives the plant tick by tick, on what the vehicle's stack really has.

Closed loop: the controller reads the team's *online* state estimate, never truth. Each control tick the plant's
truth chunk is turned into the sensor samples acquired during it (pre-drawn schedules, the same clocks as
``world.logs.make_log``), the samples reach the stack's EKF (``world.odometry.EKFRunner``) in receipt order once
their receipt time has passed, the EKF emits at its rate, each output reaches the controller after the odometry age
(owner boat: aged 30 Hz ODL), and the controller acts on the newest one it has. The Log is assembled by make_log
with those live streams (``online=``), so the logged odom is exactly what the controller used.

Sensor noise online: the same sensor classes, with session constants (mount errors, compass soft/hard iron and
motor field direction, pressure surface fluctuation, GNSS multipath events) drawn once per session and every error
channel replaced by a streaming twin (``StreamChannel``: turn-on bias and scale once, random walk and Gauss-Markov
states carried across chunks). Statistically the same as the post-hoc path, not sample-identical
(world/tests/test_online.py checks the agreement).

Controller card (``ControllerCard``; what a team would hand the tool, cf. docs/SOURCES.md §6 owner boat): type
'pid' (pose, body-frame errors, D on measured velocity with the reference velocity as feed-forward) / 'lqr'
(state feedback on body-frame pose and velocity errors) / 'velocity_pid'; gains, rate, delay, normalised effort
conversion and limit, integral clamp (anti-windup by clamping and conditional integration); body wrench ->
allocation by the description's pseudoinverse (+ null-space common-mode offset and common-peak reduction, the
owner boat allocator) -> the stack's thrust-law inversion -> integer PWM (world.describe.nominal_pwm_map). Fins
(torpedo) get the yaw/pitch moments through the description's surface columns at the estimated speed.

Manual driving (``Manual``): ASSUMED operator model (no operator data): stick = Ornstein-Uhlenbeck wander +
recentring when the operator, who watches the vehicle with a reaction delay, sees it near a wall; amplitude level
changes mid-session. The operator sees the real vehicle (a person at the poolside), not the EKF.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field, fields, replace

import numpy as np

from hydroid.log import Stream

from . import logs as L
from . import plant as PT
from . import vehicles as V
from .clock import ages
from .describe import describe, nominal_pwm_map, thrust_to_command
from .faults import Faults
from .odometry import EKFRunner, POS_AIDS
from .pool import Env
from .sensors import (GNSS, Channel, Compass, Mount, Pressure, TruthState, quat_to_R, rpy_to_R, wrap, _Sensor)

AX = ('x', 'y', 'z', 'roll', 'pitch', 'yaw')
AXI = {a: i for i, a in enumerate(AX)}
DT = 0.02                                    # plant command period (50 Hz, owner CMD/PWMA rate)
I_FLOOR_PER_THRUSTER = 3.0                   # A, see OnlineSensing (ASSUMED)
ONBOARD_AGE = 0.002                          # s, estimator output -> onboard controller (same process). ASSUMED


# ============================================================================================================
# streaming sensing
# ============================================================================================================
class StreamChannel(Channel):
    """A Channel whose apply() continues across calls: turn-on bias and scale drawn once, bias random walk and
    Gauss-Markov state carried over, white noise per sample (its own rng)."""

    @classmethod
    def wrap(cls, ch: Channel, rng):
        obj = cls(**{f.name: getattr(ch, f.name) for f in fields(Channel)})
        obj._rng, obj._st = rng, None
        return obj

    def apply(self, x, t, rng, info=None, name=''):
        g_ = self._rng
        x = np.asarray(x, float)
        one = x.ndim == 1
        X = x.reshape(len(t), -1)
        n, k = X.shape
        st = self._st
        if st is None:
            bc = lambda v: np.broadcast_to(np.asarray(v, float), (k,)).copy()     # noqa: E731
            b0 = bc(self.bias) + bc(self.bias_sd) * g_.standard_normal(k)
            sc = 1.0 + self.scale_sd * g_.standard_normal(k)
            rw, gsd, sig = bc(self.rw), bc(self.gm_sd), bc(self.sigma)
            st = self._st = dict(b0=b0, sc=sc, walk=np.zeros(k), gm=None, t=t[0] if n else 0.0, rw=rw,
                                 rw_on=bool(np.any(rw > 0)), gsd=gsd, gm_on=bool(np.any(gsd > 0)), sig=sig)
        y = X * st['sc'] + st['b0']
        if n:
            tt = np.asarray(t, float)
            dt = np.empty(n)
            dt[0] = tt[0] - st['t']
            dt[1:] = tt[1:] - tt[:-1]
            np.maximum(dt, 0.0, out=dt)
            if st['rw_on']:
                walk = st['walk'] + np.cumsum(st['rw'] * np.sqrt(dt)[:, None] * g_.standard_normal((n, k)), axis=0)
                st['walk'] = walk[-1].copy()
                y = y + walk
            if st['gm_on']:
                gsd = st['gsd']
                phi = np.exp(-dt / self.gm_tau)
                e = g_.standard_normal((n, k))
                gm = np.empty((n, k))
                prev = st['gm']
                for i in range(n):
                    gm[i] = gsd * e[i] if prev is None else phi[i] * prev + gsd * np.sqrt(1 - phi[i] ** 2) * e[i]
                    prev = gm[i]
                st['gm'] = prev
                y = y + gm
            y = y + st['sig'] * g_.standard_normal((n, k))
            st['t'] = tt[-1]
        if self.quant:
            y = np.round(y / self.quant) * self.quant
        if self.sat is not None:
            y = np.clip(y, -self.sat, self.sat)
        if info is not None:
            info[name + 'bias0'] = st['b0'].tolist()
            info[name + 'scale'] = st['sc'].tolist()
        return y[:, 0] if one else y


class _FixedMount(Mount):
    """A Mount whose rotation is computed once."""

    @classmethod
    def of(cls, m: Mount):
        out = cls(tuple(m.lever), tuple(m.rpy))
        out._R = rpy_to_R(m.rpy)
        return out

    @property
    def R(self):
        return self._R


def streaming_sensor(sen, rng, span):
    """A copy of ``sen`` whose session constants are fixed once and whose channels stream (see module doc)."""
    kw = {}
    if isinstance(sen, _Sensor) and sen.mount_err is None:
        kw['mount_err'] = Mount(tuple(sen.mount_sd[0] * rng.standard_normal(3)),
                                tuple(sen.mount_sd[1] * rng.standard_normal(3)))
    err = kw.get('mount_err', getattr(sen, 'mount_err', None))
    if err is not None and getattr(sen, 'mount_off', None) is not None:
        err = sen.mount_off.plus(err)         # as _Sensor.true_mount: the data-matched offset, then the drawn error
    for f in fields(sen):
        v = getattr(sen, f.name)
        if isinstance(v, Channel):
            kw[f.name] = StreamChannel.wrap(v, np.random.default_rng(rng.integers(2 ** 63)))
    if isinstance(sen, Compass):
        if sen.soft is None:
            S = np.eye(3) + sen.soft_sd * rng.standard_normal((3, 3))
            kw['soft'] = tuple(map(tuple, 0.5 * (S + S.T)))
        if sen.hard is None:
            kw['hard'] = tuple(rng.normal(0, sen.hard_sd, 3))
        if sen.motor_dir is None:
            md = rng.standard_normal(3)
            kw['motor_dir'] = tuple(md / np.linalg.norm(md))
    if isinstance(sen, Pressure) and sen.wave is None:
        kw['wave'] = (tuple(rng.uniform(1.0, 3.0, 3)), tuple(rng.uniform(0, 2 * np.pi, 3)))
    if isinstance(sen, GNSS) and sen.events is None:        # the same draw as GNSS.measure, once per session
        t0, t1 = span
        ev = []
        for a in rng.uniform(t0, t1, rng.poisson(sen.multipath_per_min * (t1 - t0) / 60.0)):
            d = rng.standard_normal(3) * [1, 1, 1.5]
            d *= rng.uniform(*sen.jump) / np.linalg.norm(d[:2])
            ev.append((float(a), float(rng.uniform(*sen.jump_s)), tuple(d)))
        kw['events'] = ev
    out = replace(sen, **kw)
    if err is not None:                       # the true mount is fixed: compose it once, not per measure call
        m_true = _FixedMount.of(out.mount.plus(err))
        rec = {'lever': list(map(float, err.lever)), 'rpy': list(map(float, err.rpy))}

        def true_mount(rng_, info, m=m_true, rec=rec):
            info['mount_err'] = rec
            return m
        object.__setattr__(out, 'true_mount', true_mount)
    return out


class ChunkTruth:
    """Truth over one control tick (a handful of plant steps): the ``at`` interface of world.sensors.Truth with a
    single packed interpolation (the per-tick sensing hot path)."""
    COLS = (('pos', 3), ('q', 4), ('v', 3), ('w', 3), ('wd', 3), ('f', 3), ('load', 1), ('volt', 1), ('surface_z', 1),
            ('altitude', 1), ('wall_dist', 1))

    def __init__(self, rec, load):
        self.t = rec['t']
        q = rec['q'].copy()
        for i in range(1, len(q)):
            if np.dot(q[i], q[i - 1]) < 0:
                q[i] = -q[i]
        nu = rec['nu']
        self.X = np.column_stack([rec['pos'], q, nu[:, :3], nu[:, 3:], rec['nu_dot'][:, 3:], rec['f'], load,
                                  rec['volt'], rec['surface_z'], rec['altitude'], rec['wall_dist']])

    @property
    def span(self):
        return float(self.t[0]), float(self.t[-1])

    def at(self, tau):
        t = self.t
        tau = np.clip(np.asarray(tau, float), t[0], t[-1])
        i = np.clip(np.searchsorted(t, tau, side='right') - 1, 0, len(t) - 2)
        a = ((tau - t[i]) / np.maximum(t[i + 1] - t[i], 1e-12))[:, None]
        Y = self.X[i] * (1 - a) + self.X[i + 1] * a
        return TruthState(Y[:, 0:3], quat_to_R(Y[:, 3:7]).reshape(-1, 3, 3), Y[:, 7:10], Y[:, 10:13], Y[:, 13:16],
                          Y[:, 16:19], Y[:, 19], Y[:, 20], Y[:, 21], Y[:, 22], Y[:, 23])


TRUTH_KEYS = ('t', 'pos', 'q', 'nu', 'nu_dot', 'f', 'volt', 'contact', 'depth', 'surface_z', 'altitude', 'wall_dist',
              'current')


class OnlineSensing:
    """The sensors the stack consumes live, measured chunk by chunk on the session's pre-drawn schedules."""

    def __init__(self, suite, seed, span, pool=None, skew=True, names=None, n_thr=4):
        self.suite, self.seed, self.span = suite, seed, span
        self.domains = L.session_domains(suite, seed, skew)
        self.dv = self.domains['vehicle']
        pool = L.as_pool(pool)
        self.s = {}
        for spec in suite.sensors:
            if names is not None and spec.name not in names:
                continue
            if spec.clock.domain != 'vehicle':
                raise ValueError(f'{spec.name}: a sensor the stack fuses live must be on the vehicle clock')
            tm, _ = L.sensor_timing(spec, seed, span[0], span[1], self.domains)
            rng = L._rng(seed, spec.name + '/measure')
            self.s[spec.name] = dict(tm=tm, sen=streaming_sensor(L.sensor_for(spec, pool), rng, span), rng=rng,
                                     k=0, keep=[], fields={}, info={})
        self.prev = None
        # vibration/motor-field load = current / session maximum; live only the maximum so far is known, floored
        # at every thruster drawing ~3 A (ASSUMED) so a quiet start does not read as full load
        self.i_max = I_FLOOR_PER_THRUSTER * max(1, n_thr)

    def _truth(self, chunk):
        rec = {k: chunk[k] for k in TRUTH_KEYS}
        if self.prev is not None:
            rec = {k: np.concatenate([self.prev[k], rec[k]]) for k in TRUTH_KEYS}
        self.prev = {k: chunk[k][-1:] for k in TRUTH_KEYS}
        cur = np.abs(rec['current'])
        self.i_max = max(self.i_max, float(cur.max()))
        return ChunkTruth(rec, cur / self.i_max)         # load: causal, the session maximum so far

    def ingest(self, chunk):
        """Measure every scheduled sample acquired up to the chunk's end; returns [(t_rx, prio, name, sample)]."""
        tr = self._truth(chunk)
        t_end = float(chunk['t'][-1])
        out = []
        for name, S in self.s.items():
            tm = S['tm']
            j = int(np.searchsorted(tm.tau, t_end, side='right'))
            if j <= S['k']:
                continue
            idx = np.arange(S['k'], j)
            S['k'] = j
            f, ok, info = S['sen'].measure(tr, tm.tau[idx], S['rng'])
            S['info'] = info
            for m, i in enumerate(idx):
                if not ok[m]:
                    continue
                S['keep'].append(i)
                smp = {'t': tm.t[i:i + 1], 't_rx': tm.t_rx[i:i + 1]}
                for key, v in f.items():
                    v = np.asarray(v)[m:m + 1]
                    smp[key] = v
                    S['fields'].setdefault(key, []).append(v[0])
                out.append((float(tm.t_rx[i]), 0 if name == 'imu' else 1, name, smp))
        return out

    def bundle(self):
        """{name: (Timing kept, fields, info)} for make_log(online=...)."""
        res = {}
        for name, S in self.s.items():
            keep = np.zeros(len(S['tm'].tau), bool)
            keep[np.asarray(S['keep'], int)] = True
            tm = S['tm'].keep(keep[:len(S['tm'].tau)])
            n = int(keep.sum())
            flds = {k: np.asarray(v)[:n] for k, v in S['fields'].items()}
            # samples scheduled after the last chunk (none when the span matches the run) are simply absent
            res[name] = (tm, flds, S['info'])
        return res


class OnlineOdometry:
    """The stack's EKF run live; odometry messages reach the controller after their age."""

    def __init__(self, suite, seed, sensing: OnlineSensing, heading_fault=None):
        if suite.ekf is None:
            raise ValueError(f'suite {suite.name}: live odometry needs an EKF suite (pose-filter suites: post-hoc only)')
        hf = heading_fault if heading_fault is not None else getattr(suite, 'heading_fault', None)
        self.hf = hf.stream(L._rng(seed, 'heading_fault')) if hf is not None else None
        self.hf_rec = []
        self.cfg = suite.ekf
        self.ocfg = suite.odom
        self.rng = L._rng(seed, 'odom')
        self.run = EKFRunner(self.cfg, self.rng)
        self.expect = [a for a in self.cfg.aids if a in sensing.s]
        self.buf = []                       # (t_rx, prio, seq, name, sample) before the filter starts
        self.heap = []
        self.seq = 0
        self.n_out = 0
        self.msgs = []                      # the odometry topic (logged): dict(t, t_rx, pos, rpy, lin, ang)
        self.onboard = []                   # every estimator output as an onboard controller gets it
        self.onboard_age = ONBOARD_AGE
        self.tel = suite.ekf.rate > 1.5 * suite.odom.rate
        self.next_tel = None
        self.last_t = -np.inf
        self.last_rx = -np.inf
        self.next_msg = {False: 0, True: 0}
        span = sensing.span
        rb = L._rng(seed, 'odom/bursts')
        self.bursts = []
        if self.ocfg.burst_per_min > 0:
            for a in rb.uniform(span[0], span[1], rb.poisson(self.ocfg.burst_per_min * (span[1] - span[0]) / 60)):
                self.bursts.append((a, a + rb.uniform(*self.ocfg.burst_s)))
        self.rb = rb
        self.log = {k: [] for k in ('t', 't_rx', 'pos', 'rpy', 'lin', 'ang')}

    def _try_start(self, now):
        names = {e[3] for e in self.buf}
        n_imu = sum(1 for e in self.buf if e[3] == 'imu')
        t_first = min(e[0] for e in self.buf)
        if n_imu < 10 or (not all(a in names for a in self.expect) and now - t_first < 2.0):
            return
        self.buf.sort()
        streams = {}
        for t_rx, _, _, name, smp in self.buf:
            d = streams.setdefault(name, {})
            for k, v in smp.items():
                d.setdefault(k, []).append(v[0])
        streams = {n: {k: np.asarray(v) for k, v in d.items()} for n, d in streams.items()}
        self.run.start(streams, self.buf[0][0], [a for a in self.cfg.aids if a in streams])
        for a in self.cfg.aids:                          # aids that start late still need their mounts
            self.run.M.setdefault(a, (np.asarray(self.cfg.mount(a).lever, float), self.cfg.mount(a).R))
        for t_rx, _, _, name, smp in self.buf:
            self.run.advance(t_rx)
            self.run.process(name, smp, 0)
        self.buf = []

    def feed(self, events, tv):
        """New sensor samples; process all received by vehicle time ``tv``; emit outputs due before ``tv``."""
        for t_rx, prio, name, smp in events:
            heapq.heappush(self.heap, (t_rx, prio, self.seq, name, smp))
            self.seq += 1
        while self.heap and self.heap[0][0] <= tv:
            e = heapq.heappop(self.heap)
            if not self.run.started:
                self.buf.append(e)
                self._try_start(e[0])
                continue
            self.run.advance(e[0])
            self.run.process(e[3], e[4], 0)
        if self.run.started:
            self.run.advance(tv)
            self._emit()

    def _emit(self):
        out = self.run.out
        while self.n_out < len(out['t']):
            i = self.n_out
            self.n_out += 1
            t = out['t'][i]
            if t <= self.last_t:
                continue
            self.last_t = t
            te = out['t_emit'][i]
            rpy_i, lin_i = out['rpy'][i], out['lin'][i]
            if self.hf is not None:                       # estimator heading fault: the controller sees it too
                d = self.hf(t)
                rpy_i, lin_i = L.apply_heading_fault(rpy_i, lin_i, d)
                self.hf_rec.append((t, d))
            self.onboard.append(dict(t=t, t_rx=te + self.onboard_age, pos=out['pos'][i], rpy=rpy_i,
                                     lin=lin_i, ang=out['ang'][i]))
            if self.tel:                                  # telemetry copy at the odometry topic's rate
                T = 1.0 / self.ocfg.rate
                if self.next_tel is None:
                    self.next_tel = te
                if te < self.next_tel - 1e-12:
                    continue
                self.next_tel += T * max(1, int((te - self.next_tel) // T) + 1)
            a = float(ages(self.ocfg, 1, self.rng)[0])
            t_rx = max(t + a, out['t_emit'][i], self.last_rx)
            self.last_rx = t_rx
            if any(b0 <= t < b1 for b0, b1 in self.bursts) or \
                    (self.ocfg.drop > 0 and self.rb.random() < self.ocfg.drop):
                continue
            m = dict(t=t, t_rx=t_rx, pos=out['pos'][i], rpy=rpy_i, lin=lin_i, ang=out['ang'][i])
            self.msgs.append(m)
            for k in self.log:
                self.log[k].append(m[k])

    def latest(self, tv, onboard=False):
        """Newest estimate received by vehicle time ``tv`` (None before the first): from the odometry topic (aged,
        at its rate), or ``onboard`` every estimator output after ONBOARD_AGE (a controller on the vehicle)."""
        L_ = self.onboard if onboard else self.msgs
        k = self.next_msg[onboard]
        while k < len(L_) and L_[k]['t_rx'] <= tv:
            k += 1
        self.next_msg[onboard] = k
        return L_[k - 1] if k else None

    def bundle(self):
        lg = {k: np.asarray(v) for k, v in self.log.items()}
        if not len(lg['t']):
            lg = {'t': np.zeros(0), 't_rx': np.zeros(0)} | {k: np.zeros((0, 3)) for k in ('pos', 'rpy', 'lin', 'ang')}
        return Stream(lg['t'], {k: lg[k] for k in ('pos', 'rpy', 'lin', 'ang', 't_rx')}), self.run.result()['info']


# ============================================================================================================
# controller card
# ============================================================================================================
@dataclass
class ControllerCard:
    """The team's controller as they would describe it. Units: errors in m / rad (body frame), velocities in m/s /
    rad/s; the PID output times ``conv`` is a normalised body effort (owner boat: 0.13 translation, 0.055 yaw),
    clipped per axis to ``effort_limit`` and scaled to a wrench by ``wrench_scale`` (N, N m per unit effort)."""
    name: str
    type: str = 'pid'                       # 'pid' | 'lqr' | 'velocity_pid'
    axes: tuple = ('x', 'y', 'yaw')
    kp: dict = field(default_factory=dict)
    ki: dict = field(default_factory=dict)
    kd: dict = field(default_factory=dict)
    K: list | None = None                   # lqr: (m, 2m) on [pose error (axes), velocity error (axes)] -> wrench;
    #                                         ki (N per m s) adds integral action (LQI)
    rate: float = 50.0                      # Hz
    delay: float = 0.0                      # s from odometry read to PWM out (beyond the ESC/stack dead time)
    conv: dict = field(default_factory=dict)       # per axis, default 1 / wrench_scale (gains in N, N m)
    wrench_scale: tuple = (1, 1, 1, 1, 1, 1)       # N / N m per unit normalised effort, X Y Z K M N
    effort_limit: float = 1.0               # per-axis clip of the normalised effort (owner boat combined +-0.65)
    i_limit: float = 1.0                    # clamp of each integral state (owner boat +-1)
    anti_windup: str = 'clamp+conditional'
    alloc_rows: tuple = (0, 1, 5)           # wrench rows the thrusters are allocated on
    fins: bool = False                      # yaw/pitch moments through the control surfaces
    depth_via_pitch: tuple | None = None    # (gain rad/m, max pitch rad): depth error -> pitch reference (torpedo)
    ff: dict = field(default_factory=dict)  # constant feed-forward wrench (N, N m) per active axis (e.g. net buoyancy)
    estimate: str = 'odom'                  # 'odom': the logged odometry topic (aged; owner boat) | 'onboard': the
    #                                         estimator output on the vehicle (ArduSub-style onboard controller)
    src: str = 'ASSUMED'

    def gain(self, d, a):
        return float(d.get(a, 0.0))


class Controller:
    """Runs a ControllerCard: setpoint + odometry message -> normalised body effort (6,)."""

    def __init__(self, card: ControllerCard):
        self.card = card
        self.I = np.zeros(6)
        self.active = ()
        self.last_e = None

    def reset(self):
        self.I[:] = 0.0
        self.last_e = None

    def effort(self, sp, od, axes, dt):
        """sp: dict(pos, rpy world; lin, ang body reference velocity); od: odometry message. Returns e (6,)."""
        c = self.card
        if tuple(axes) != self.active:
            self.active = tuple(axes)
            self.reset()
        e = np.zeros(6)
        if od is None or not axes:
            return e
        R = rpy_to_R(od['rpy'])
        sp_rpy = np.array(sp['rpy'], float)
        if c.depth_via_pitch is not None and 'pitch' in axes:
            kz, th_max = c.depth_via_pitch
            sp_rpy[1] = -np.clip(kz * (sp['pos'][2] - od['pos'][2]), -th_max, th_max)
        ep = R.T @ (np.nan_to_num(np.asarray(sp['pos'], float) - od['pos']))
        ea = wrap(np.nan_to_num(sp_rpy - od['rpy']))
        err = np.concatenate([ep, ea])
        vref = np.concatenate([np.nan_to_num(sp.get('lin', np.zeros(3))), np.nan_to_num(sp.get('ang', np.zeros(3)))])
        vel = np.concatenate([od['lin'], od['ang']])
        verr = vref - vel
        idx = [AXI[a] for a in axes]
        scale = np.asarray(c.wrench_scale, float)
        conv = np.array([c.conv.get(a, 1.0 / scale[AXI[a]]) for a in AX])
        u = np.zeros(6)
        if c.type == 'lqr':
            K = np.asarray(c.K, float)
            if tuple(axes) != tuple(c.axes):          # a subset of the card's axes held: their block of K
                m_, ks = len(c.axes), [list(c.axes).index(a) for a in axes]
                K = K[np.ix_(ks, ks + [m_ + j for j in ks])]
            x = np.concatenate([err[idx], verr[idx]])
            w = K @ x + np.array([c.gain(c.ki, AX[i]) * self.I[i] for i in idx])   # wrench (N, N m); LQI part
            u[idx] = w / scale[idx]
            for k, i in enumerate(idx):
                sat = abs(u[i]) >= c.effort_limit
                if not ('conditional' in c.anti_windup and sat and np.sign(err[i]) == np.sign(u[i])):
                    self.I[i] = np.clip(self.I[i] + err[i] * dt, -c.i_limit, c.i_limit)
        else:
            if c.type == 'velocity_pid':
                pe, de = verr, np.zeros(6)
                if self.last_e is not None:
                    de = (verr - self.last_e) / dt
                self.last_e = verr.copy()
            else:
                pe, de = err, verr
            for i in idx:
                a = AX[i]
                u[i] = conv[i] * (c.gain(c.kp, a) * pe[i] + c.gain(c.ki, a) * self.I[i] + c.gain(c.kd, a) * de[i])
            # anti-windup: clamp the state, and do not integrate further into saturation
            for i in idx:
                sat = abs(u[i]) >= c.effort_limit
                if not ('conditional' in c.anti_windup and sat and np.sign(pe[i]) == np.sign(u[i])):
                    self.I[i] = np.clip(self.I[i] + pe[i] * dt, -c.i_limit, c.i_limit)
        for i in idx:
            u[i] += c.gain(c.ff, AX[i]) / scale[i]
        e[idx] = np.clip(u[idx], -c.effort_limit, c.effort_limit)
        return e


class Allocator:
    """Normalised body effort -> per-channel PWM, as the team's stack does it (description geometry only)."""

    def __init__(self, spec, pmap, card: ControllerCard):
        self.spec, self.pmap, self.card = spec, pmap, card
        A = spec.allocation()
        self.rows = list(card.alloc_rows)
        self.A = A
        self.Ar = A[self.rows]
        self.Ap = np.linalg.pinv(self.Ar)
        ns = np.linalg.svd(self.Ar)[2][np.linalg.matrix_rank(self.Ar):]
        self.null = ns[0] if len(ns) == 1 else None
        self.kf = np.array([t.kf for t in spec.thrusters])
        self.kr = np.array([t.kr for t in spec.thrusters])
        self.scale = np.asarray(card.wrench_scale, float)
        self.sf = spec.surface_model() if card.fins else None

    def _util(self, T):
        return np.where(T >= 0, T / self.kf, -T / self.kr)

    def thrusts(self, wrench):
        T = self.Ap @ wrench[self.rows]
        if self.null is not None and np.any(T != 0):
            # common-mode offset c along the null space minimising the peak utilisation max_i u_i(T_i + c n_i):
            # u_i is the max of two lines in c, so the optimum is at an intersection of two of the 2n lines
            n_ = self.null
            sl = np.concatenate([n_ / self.kf, -n_ / self.kr])
            ic = np.concatenate([T / self.kf, -T / self.kr])
            dS = sl[:, None] - sl[None, :]
            with np.errstate(divide='ignore', invalid='ignore'):
                c = (ic[None, :] - ic[:, None]) / dS
            c = np.concatenate([[0.0], c[np.isfinite(c)]])
            peak = (ic[None, :] + c[:, None] * sl[None, :]).max(axis=1)
            T = T + c[int(np.argmin(peak))] * n_
        peak = self._util(T).max()
        if peak > 1.0:                                       # common-peak reduction
            T = T / peak
        return T

    def pwm(self, e, speed=0.0):
        """e (6,) normalised effort -> (pwm (nch,) int, a_thr (n,), servo angles)."""
        w = e * self.scale
        T = self.thrusts(w)
        a = thrust_to_command(T, self.spec, self.pmap.thrust_law)
        ang = np.zeros(0)
        if self.sf is not None:
            CL, _ = self.sf.columns()
            q = max(abs(speed), 0.5) ** 2
            M = (self.sf.cL * q)[:, None] * CL                # (k, 6) wrench per rad
            rows = [4, 5]
            ang = np.linalg.lstsq(M[:, rows].T, w[rows], rcond=None)[0]
            ang = np.clip(ang, self.sf.lo, self.sf.hi)
        return self.pmap.pwm(np.concatenate([a, ang])), a, ang

    def effort_of(self, a):
        """The nominal normalised body effort of direct per-thruster commands (logged as CMD for pulses)."""
        a = np.asarray(a, float)
        shape = a if self.pmap.thrust_law == 'linear' else a * np.abs(a)
        T = np.where(a >= 0, self.kf, self.kr) * shape
        return (self.A @ T) / self.scale


# ============================================================================================================
# programs
# ============================================================================================================
@dataclass
class Request:
    """What a program asks for in one tick. ``a``: direct per-thruster commands (bypass the allocator); ``e``: open-
    loop normalised body effort; ``sp`` + ``axes``: closed-loop setpoint on those axes; ``servo``: fin angles;
    ``pilot``: raw sticks (logged)."""
    a: np.ndarray | None = None
    e: np.ndarray | None = None
    sp: dict | None = None
    axes: tuple = ()
    servo: np.ndarray | None = None
    pilot: np.ndarray | None = None


@dataclass
class Segment:
    name: str
    duration: float
    fn: object                                # fn(t_seg, ctx) -> Request
    info: dict = field(default_factory=dict)


def _e(axis, v):
    e = np.zeros(6)
    e[AXI[axis]] = v
    return e


def pulses(n_thr, level=0.5, on=2.0, off=3.0, both=True, thrusters=None):
    """Per-thruster pulses: each thruster at +level (and -level) for ``on`` s, ``off`` s neutral between."""
    segs = []
    for j in (thrusters if thrusters is not None else range(n_thr)):
        for sgn in ((1, -1) if both else (1,)):
            def fn(t, ctx, j=j, sgn=sgn):
                a = np.zeros(n_thr)
                if t < on:
                    a[j] = sgn * level
                return Request(a=a)
            segs.append(Segment(f'pulse_{j}_{"+" if sgn > 0 else "-"}', on + off, fn,
                                dict(kind='pulse', thruster=j, level=sgn * level, on_s=on)))
    return segs


def steps(axis, levels=(0.3,), on=3.0, off=3.0, doublet=True, hold=None):
    """Body-axis steps (or doublets: +L then -L) at each level, ``off`` s rest. ``hold``: (sp, axes) keeps other
    axes closed-loop meanwhile (ArduSub ALT_HOLD-like)."""
    segs = []
    for L_ in levels:
        def fn(t, ctx, L_=L_):
            v = L_ if t < on else (-L_ if (doublet and t < 2 * on) else 0.0)
            r = Request(e=_e(axis, v))
            if hold is not None:
                r.sp, r.axes = hold
            return r
        segs.append(Segment(f'{"doublet" if doublet else "step"}_{axis}_{L_:g}', on * (2 if doublet else 1) + off,
                            fn, dict(kind='doublet' if doublet else 'step', axis=axis, level=L_, on_s=on,
                                     closed=hold is not None)))
    return segs


def chirp(axis, amp=0.3, f0=0.05, f1=1.0, T=30.0, hold=None):
    """Linear chirp f0 -> f1 Hz over T s on one body axis, amplitude ``amp`` (normalised effort)."""
    def fn(t, ctx):
        ph = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) / T * t * t)
        r = Request(e=_e(axis, amp * np.sin(ph) if t < T else 0.0))
        if hold is not None:
            r.sp, r.axes = hold
        return r
    return [Segment(f'chirp_{axis}', T + 2.0, fn, dict(kind='chirp', axis=axis, amp=amp, f0=f0, f1=f1, T=T,
                                                       closed=hold is not None))]


def prbs(axes, amp=0.3, dwell=0.6, T=30.0, seed=0, hold=None):
    """Pseudo-random binary sequence on several body axes (independent, minimum dwell ``dwell`` s)."""
    g = np.random.default_rng(seed)
    n = int(np.ceil(T / dwell)) + 1
    seq = {a: amp * np.where(g.random(n) < 0.5, -1.0, 1.0) for a in axes}

    def fn(t, ctx):
        k = min(int(t / dwell), n - 1)
        e = np.zeros(6)
        if t < T:
            for a in axes:
                e[AXI[a]] = seq[a][k]
        r = Request(e=e)
        if hold is not None:
            r.sp, r.axes = hold
        return r
    return [Segment('prbs_' + ''.join(axes), T + 2.0, fn, dict(kind='prbs', axes=list(axes), amp=amp, dwell=dwell,
                                                               closed=hold is not None))]


def hold(sp, axes, T, name='hold'):
    """Closed loop on ``axes`` at a fixed setpoint (pose in the team's odometry frame)."""
    spd = dict(pos=np.asarray(sp['pos'], float), rpy=np.asarray(sp['rpy'], float), lin=np.zeros(3), ang=np.zeros(3))
    return [Segment(name, T, lambda t, ctx: Request(sp=spd, axes=tuple(axes)),
                    dict(kind='hold', axes=list(axes), pos=list(map(float, spd['pos'])),
                         rpy=list(map(float, spd['rpy']))))]


def track(ref, axes, T, name='track', e_ff=None):
    """Closed loop tracking ``ref(t) -> (pos, rpy, vel_world, rate_world)`` (odometry frame); the reference
    velocity enters as feed-forward. ``e_ff(t)`` adds open-loop effort (e.g. constant surge for a torpedo)."""
    def fn(t, ctx):
        p, r, v, w = ref(t)
        R = rpy_to_R(r)
        sp = dict(pos=np.asarray(p, float), rpy=np.asarray(r, float), lin=R.T @ np.asarray(v, float),
                  ang=np.asarray(w, float))
        return Request(sp=sp, axes=tuple(axes), e=None if e_ff is None else e_ff(t))
    return [Segment(name, T, fn, dict(kind='track', axes=list(axes)))]


@dataclass
class Manual:
    """ASSUMED operator model (no operator data exist for this): sticks = OU wander (tau ``tau`` s) at an
    amplitude level that changes every 30-90 s, plus recentring toward the pool centre when the operator sees the
    vehicle within ``margin`` m of a wall (or out of the depth band), seen ``react`` s late (visual reaction +
    stick motion; human simple reaction ~0.2-0.3 s, ASSUMED 0.35 s, sweep 0.2-0.8). Stick deadzone 0.05, pilot
    gain ``gain`` (ArduSub-like 50 %). Axes: names of body axes the sticks command."""
    axes: tuple = ('x', 'y', 'yaw')
    tau: float = 1.5
    levels: tuple = (0.3, 0.6, 0.9)
    react: float = 0.35
    margin: float = 1.5
    gain: float = 0.5
    depth_band: tuple = (0.4, 1.0)            # fraction of pool depth kept for submerged vehicles (lo m, hi frac)
    seed: int = 0

    def segment(self, T, name='manual'):
        g = np.random.default_rng(self.seed)
        st = dict(s=np.zeros(len(self.axes)), lvl=float(g.choice(self.levels)), next=g.uniform(30, 90))

        def fn(t, ctx):
            if t >= st['next']:
                st['lvl'] = float(g.choice(self.levels))
                st['next'] = t + g.uniform(30, 90)
            a = np.exp(-DT / self.tau)
            st['s'] = a * st['s'] + np.sqrt(1 - a * a) * st['lvl'] * g.standard_normal(len(self.axes))
            s = st['s'].copy()
            view = ctx.view(self.react)                     # (pos, rpy) of the real vehicle, seen late
            if view is not None:
                p, r = view
                pool = ctx.pool
                lo, hi = pool.extent
                cen = 0.5 * (lo + hi)
                d = float(pool.wall_distance(p[:2])[0])
                Rz = rpy_to_R([0.0, 0.0, r[2]])
                to_c = Rz.T @ np.array([cen[0] - p[0], cen[1] - p[1], 0.0])
                urg = np.clip((self.margin - d) / self.margin, 0.0, 1.0)
                if urg > 0:
                    to_c /= max(np.linalg.norm(to_c), 1e-6)
                    hdg = np.arctan2(to_c[1], to_c[0])
                    for k, ax in enumerate(self.axes):
                        if ax == 'x':
                            s[k] = (1 - urg) * s[k] + urg * to_c[0]
                        elif ax == 'y':
                            s[k] = (1 - urg) * s[k] + urg * to_c[1]
                        elif ax == 'yaw' and 'y' not in self.axes:
                            s[k] = (1 - urg) * s[k] + urg * np.clip(hdg, -1, 1)
                if 'z' in self.axes and not ctx.surface:
                    k = self.axes.index('z')
                    zlo, zhi = self.depth_band[0], self.depth_band[1] * pool.depth
                    if p[2] < zlo:
                        s[k] = max(s[k], 0.6)
                    elif p[2] > zhi:
                        s[k] = min(s[k], -0.6)
            s = np.clip(s, -1, 1)
            s = np.where(np.abs(s) < 0.05, 0.0, s)
            e = np.zeros(6)
            for k, ax in enumerate(self.axes):
                e[AXI[ax]] = self.gain * s[k]
            return Request(e=e, pilot=s)
        return [Segment(name, T, fn, dict(kind='manual', axes=list(self.axes), react_s=self.react,
                                          operator='ASSUMED model (world.online.Manual)'))]


# ============================================================================================================
# the session
# ============================================================================================================
@dataclass
class SessionSpec:
    vehicle: str
    pool: object
    suite: object                             # Suite or preset name
    program: list                             # [Segment]
    seed: int = 0
    start_pos: tuple = (1.0, 1.0, 0.5)
    start_rpy: tuple = (0.0, 0.0, 0.0)
    env: Env | None = None
    faults: Faults | None = None
    card: ControllerCard | None = None
    soc0: float | None = None
    installed: float | None = None
    odom_offset: tuple = (0.0, 0.0, 0.0)      # pool-frame position of the team's odometry origin (no position aid)
    skew: bool = True


class _Ctx:
    def __init__(self, P, pool, surface):
        self.P, self.pool, self.surface = P, pool, surface
        self.hist_t, self.hist_p, self.hist_r = [], [], []
        # hooks for programs that think on the vehicle (bench/baselines: online identification, field protocols):
        # ``od``/``tv`` the newest odometry the stack has and the vehicle time at this tick; ``events`` the live raw
        # sensor samples (t_rx, prio, name, sample) measured so far, appended only once a program sets
        # ``want_events`` (it must check t_rx <= tv itself); setting ``stop`` ends the session after this tick.
        self.od, self.tv, self.events, self.want_events, self.stop = None, 0.0, [], False, False

    def push(self, chunk):
        self.hist_t.append(float(chunk['t'][-1]))
        self.hist_p.append(chunk['pos'][-1].copy())
        self.hist_r.append(chunk['rpy'][-1].copy())

    def view(self, delay):
        if not self.hist_t:
            return None
        k = int(np.searchsorted(self.hist_t, self.hist_t[-1] - delay))
        k = min(k, len(self.hist_t) - 1)
        return self.hist_p[k], self.hist_r[k]


def needs_odometry(program):
    return any(s.info.get('kind') in ('hold', 'track') or s.info.get('closed') for s in program)


def simulate(ss: SessionSpec):
    """Run a session. Returns (Log, hidden): hidden holds the truth record, the plant's true parameters, the faults,
    the realised sensor errors and clocks (never for the tool)."""
    veh = V.load(ss.vehicle)
    spec = describe(veh, ss.pool)
    pmap = nominal_pwm_map(veh)
    suite = L.SUITES[ss.suite]() if isinstance(ss.suite, str) else ss.suite
    faults = ss.faults if ss.faults is not None else Faults()
    env = ss.env if ss.env is not None else Env()
    P = PT.Plant(veh, ss.pool, faults=faults, env=env, seed=ss.seed, pos=ss.start_pos, rpy=ss.start_rpy,
                 soc0=ss.soc0, installed=ss.installed)
    durs = [s.duration for s in ss.program]
    n_ticks = int(round(sum(durs) / DT))
    span = (0.0, n_ticks * P.h * int(round(DT / P.h)))
    card = ss.card or ControllerCard('none', axes=(), wrench_scale=tuple(np.maximum(spec.max_wrench(), 1e-6)),
                                     alloc_rows=default_alloc_rows(spec))
    alloc = Allocator(spec, pmap, card)
    ctrl = Controller(card)
    live = needs_odometry(ss.program)
    sens = odo = None
    if live:
        names = {'imu'} | set(suite.ekf.aids if suite.ekf else ())
        sens = OnlineSensing(suite, ss.seed, span, pool=ss.pool, skew=ss.skew, names=names, n_thr=veh.n_thr)
        odo = OnlineOdometry(suite, ss.seed, sens, heading_fault=faults.heading_fault)
        dv = sens.dv
    else:
        dv = L.session_domains(suite, ss.seed, ss.skew)['vehicle']
    ctx = _Ctx(P, ss.pool, veh.surface)
    every = max(1, int(round(1.0 / (card.rate * DT))))
    nd = int(round(card.delay / DT))
    queue = []
    rec = {k: [] for k in ('t', 'pwm', 'body', 'marks')}
    sp_rec = {k: [] for k in ('pos', 'rpy', 'lin', 'ang')}
    pilot_rec = []
    any_sp = any_pilot = False
    bounds = np.cumsum([0.0] + durs)
    off = np.asarray(ss.odom_offset, float)
    pwm = np.full(P.nch, 1500, int)
    e_tot = np.zeros(6)
    req = Request()
    seg_i, t_seg = 0, 0.0
    od = None
    for k in range(n_ticks):
        tau = k * DT
        while seg_i < len(ss.program) - 1 and tau >= bounds[seg_i + 1] - 1e-9:
            seg_i += 1
        t_seg = tau - bounds[seg_i]
        if k % every == 0:
            tv = float(dv(tau))
            od = odo.latest(tv, onboard=card.estimate == 'onboard') if odo is not None else None
            ctx.od, ctx.tv = od, tv
            req = ss.program[seg_i].fn(t_seg, ctx)
            closed = req.sp is not None and bool(req.axes)
            if req.a is not None and not closed:              # direct per-thruster commands
                a = np.asarray(req.a, float)
                out = pmap.pwm(np.concatenate([a, np.zeros(veh.n_srv)]))
                e_tot = alloc.effort_of(a)
                ctrl.effort({}, None, (), every * DT)
            else:
                e_tot = np.zeros(6) if req.e is None else np.asarray(req.e, float).copy()
                if closed:
                    e_tot = e_tot + ctrl.effort(req.sp, od, req.axes, every * DT)
                else:
                    ctrl.effort({}, None, (), every * DT)
                speed = od['lin'][0] if od is not None else 0.0
                out, a_al, ang = alloc.pwm(e_tot, speed)
                if req.a is not None:                          # pulses on top of the closed loop
                    a = np.clip(a_al + np.asarray(req.a, float), -1.0, 1.0)
                    out = pmap.pwm(np.concatenate([a, ang]))
                    e_tot = e_tot + alloc.effort_of(np.asarray(req.a, float))
                if req.servo is not None:
                    out[veh.n_thr:] = pmap.pwm(np.concatenate([np.zeros(veh.n_thr), req.servo]))[veh.n_thr:]
            queue.append(out)
        if len(queue) > nd:
            pwm = queue.pop(0)
        chunk = P.step(pwm, DT)
        ctx.push(chunk)
        if live:
            ev = sens.ingest(chunk)
            odo.feed(ev, float(dv(chunk['t'][-1])))
            if ctx.want_events:
                ctx.events.extend(ev)
        rec['t'].append(tau)
        rec['pwm'].append(pwm.copy())
        rec['body'].append(e_tot.copy())
        rec['marks'].append(seg_i)
        if req.sp is not None and req.axes:
            any_sp = True
            m = np.full(6, np.nan)
            for a in req.axes:
                m[AXI[a]] = 1.0
            if card.depth_via_pitch is not None and 'pitch' in req.axes:   # the reference is depth, not pitch
                m[2], m[4] = 1.0, np.nan
            sp_rec['pos'].append(np.asarray(req.sp['pos'], float) * m[:3])
            sp_rec['rpy'].append(np.asarray(req.sp['rpy'], float) * m[3:])
            sp_rec['lin'].append(np.asarray(req.sp.get('lin', np.zeros(3)), float) * m[:3])
            sp_rec['ang'].append(np.asarray(req.sp.get('ang', np.zeros(3)), float) * m[3:])
        else:
            for v in sp_rec.values():
                v.append(np.full(3, np.nan))
        if req.pilot is not None:
            any_pilot = True
            pilot_rec.append(np.asarray(req.pilot, float))
        else:
            pilot_rec.append(None)
        if ctx.stop:                                   # the program ended the session (hook, see _Ctx)
            span = (span[0], (k + 1) * P.h * int(round(DT / P.h)))
            break
    truth = P.truth()
    cmd = {'t': np.asarray(rec['t']), 'pwm': np.asarray(rec['pwm'])[:, :veh.n_thr], 'body': np.asarray(rec['body']),
           'marks': np.asarray(rec['marks'], float),
           'segments': [dict(id=i, name=s.name, t0=float(bounds[i]), t1=float(bounds[i + 1]), **s.info)
                        for i, s in enumerate(ss.program)]}
    if any_sp:
        cmd['setpoint'] = {k: np.asarray(v) for k, v in sp_rec.items()}
    if any_pilot:
        w = max(len(p) for p in pilot_rec if p is not None)
        cmd['pilot'] = {'axes': np.array([p if p is not None else np.full(w, np.nan) for p in pilot_rec])}
    H = {}
    online = None
    if live:
        online = {'span': span, 'internal': sens.bundle(), 'odom': odo.bundle()}
    log = L.make_log(truth, cmd, suite, ss.seed, pool=ss.pool, hidden=H, skew=ss.skew, online=online,
                     heading_fault=faults.heading_fault)          # post-hoc odometry (live: applied online)
    if veh.n_srv:
        sv = np.asarray(rec['pwm'])[:, veh.n_thr:]
        log.streams['surfaces'] = Stream(log['thrusters'].t, {
            'a': (sv[np.clip(np.searchsorted(cmd['t'], log['thrusters'].t, side='right') - 1, 0, len(sv) - 1)]
                  - 1500.0) * pmap.servo_rad_per_us,
            't_rx': log['thrusters']['t_rx']})
    log.meta['vehicle'] = veh.name
    log.meta['controller'] = card.name
    log.meta['odom_frame'] = 'pool frame' if _has_pos_aid(suite) else 'origin at the launch point (no position aid)'
    if live:                                       # what the stack had live (for checks; never for the tool)
        H['live_internal'] = {n: dict(f, t=tm.t, t_rx=tm.t_rx) for n, (tm, f, _) in online['internal'].items()}
        H['live_ekf'] = odo.run.result()
    hidden = dict(H, truth=truth, faults=faults, faults_described=faults.describe(), vehicle=veh.name,
                  plant=dict(mass=P.mass, r_g=P.r_g.tolist(), inertia=P.inertia.tolist(),
                             added_mass=veh.added_mass.tolist(), lin_damp=veh.lin_damp.tolist(),
                             quad_damp=veh.quad_damp.tolist(), thrusters=P.tp[:veh.n_thr].tolist(),
                             thruster_cols=list(PT.TH.TP)),
                  env=env, pool=ss.pool, odom_offset=off.tolist(), description=spec, pwm_map=pmap, card=card)
    return log, hidden


def _has_pos_aid(suite):
    if suite.ekf is None:
        return True
    return any(a in suite.ekf.aids for a in POS_AIDS)


def default_alloc_rows(spec):
    """Rows a team allocates on: planar for a surface craft; for a submerged one every axis whose authority is at
    least 15 % of the strongest of its kind (Epsilon: pitch is passive)."""
    if not spec.submerged:
        return (0, 1, 5)
    W = spec.max_wrench()
    rows = [i for i in range(3) if W[i] > 0.15 * W[:3].max()] + \
           [i for i in range(3, 6) if W[i] > 0.15 * W[3:].max()]
    return tuple(rows)
