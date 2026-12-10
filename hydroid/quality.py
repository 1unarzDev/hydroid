"""Quality labels (owner #2: "the numbers shouldn't enter the sim without quality ... segmented into windows that are
trusted, degraded, suspect, and invalid"; docs/SYSTEM.md §3.2).

    from hydroid import quality
    q = quality.label(log, spec)                 # one label per window, each with its evidence in plain words
    print('\\n'.join(q.words()))
    w = q.weight_at(t)                           # fit weight per sample: trusted 1, degraded 0.3, suspect/invalid 0
    segs = q.segments(min_s=8.0)                 # contiguous usable stretches (trusted + degraded) for the PEM fit

Only what the product sees is used: the logged streams (stamps and receipt times, odometry, IMU, depth, battery,
commands) and the vehicle description (mass, thrusters, hull, arena). Never world truth.

Evidence per window and the label it can give (the window takes the worst):
  gaps         odometry silent > ODOM_GAP_S (suspect), > ODOM_GAP_INVALID_S or under half its samples (invalid);
               IMU / depth silent > SENSOR_GAP_S, a regular command log silent > CMD_GAP_S (degraded)
  age          receipt age (t_rx - t) of odometry / IMU above the session median + AGE_K robust sd (degraded):
               the stack was overloaded or the link stalled
  clock        stamps going backwards or repeated (degraded; invalid when odometry)
  reset        odometry pose jumps more than the speed allows (EKF reset / relocalisation: invalid); battery voltage
               steps up (battery swap: degraded, a new thrust scale)
  saturation   any thruster (or body axis) at |command| >= SAT_LEVEL for more than SAT_FRAC of the window: degraded
               when only body efforts are logged (the mixer clipped them), a note with per-thruster commands
  battery      voltage below SAG_FRAC of the session's resting voltage (degraded): thrust ~ V^1.5-2
  impact       a sudden push the commands cannot explain: short-time residual of the command/motion regression above
               IMPACT_Z robust sd AND above IMPACT_ACC of the thrusters' acceleration (suspect)
  stall        commanded thrust along an axis with no motion along it for STALL_S (pushing against a wall: suspect)
  wall / floor within PROX_M (+ half the hull) of a wall of the arena or the floor (degraded: proximity changes the
               added mass and drag); needs the arena (spec.arena x, y, depth around the start, or a polygon + origin)
  surface      submerged vehicle shallower than SURF_SUSPECT_M (suspect: broaching, ventilation) or SURF_DEGRADED_M
               (degraded: surface proximity)
  disturbance  motion the commands do not explain (residual RMS above DIST_Z x its typical level) while the commands
               are steady (wake, gust, current, tether): degraded; above DIST_Z_SUSPECT: suspect
  response     commands vs response inconsistent: the window's response to the predicted command acceleration is below
               RESP_SUSPECT of the session's (pulses that never arrived: suspect) or one thruster fits better as dead
               (GLRT, DEAD_LLR: suspect)
  heading      under (nearly) pure surge the body velocity points away from the push by more than HDG_ALLOW_DEG:
               the odometry heading is off; one constant offset over the judged windows: degraded (every moving
               window), varying: suspect (and moving windows within HDG_NEAR_S of agreeing judged ones: a drift)
  operator     the driving amplitude changes abruptly (x OP_RATIO between 10 s blocks): a note, the label is unchanged
               (a change of operator or style is not bad data; the fit pools across it and the report says so)

The command/motion regression is a model-free check, not the hydrodynamic fit: body acceleration (differentiated
velocity) regressed on lagged per-thruster commands (a, a|a|), velocity terms (linear, quadratic, products) and a
constant, with Huber reweighting so the bursts it must find do not bend it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LABELS = ('trusted', 'degraded', 'suspect', 'invalid')
WEIGHT = {'trusted': 1.0, 'degraded': 0.3, 'suspect': 0.0, 'invalid': 0.0}

WIN_S = 2.0                 # label resolution (s): the shortest bad stretch worth cutting; PEM chunks are >= 2 s
DT = 0.05                   # analysis grid (s), as hydroid.est.dataset
ODOM_GAP_S = 0.3            # = dataset.max_gap: velocity is interpolated across a gap this long
ODOM_GAP_INVALID_S = 1.0
SENSOR_GAP_S = 0.25
CMD_GAP_S = 1.0
AGE_K = 8.0                 # receipt-age outlier: median + AGE_K x 1.4826 MAD, and at least AGE_MIN_S above the median
AGE_MIN_S = 0.1
JUMP_M = 0.3                # odometry pose jump beyond what the speed explains in one sample (m)
JUMP_RAD = 0.35
SWAP_FRAC = 0.04            # resting voltage rising this much between blocks, and staying up: battery swap
SWAP_S = 20.0              # blocks for the resting-voltage envelope (90th percentile)
SAT_LEVEL = 0.97
SAT_FRAC = 0.25
SAG_FRAC = 0.90             # V / V_rest below this: thrust down ~15-20 % (T200 thrust ~ V^1.5-2)
IMPACT_Z = 8.0
IMPACT_ACC = 1.0            # x the thrusters' largest acceleration (max wrench / (1.5 mass))
IMPACT_S = 0.3              # impacts are short: residual smoothed over this
STALL_S = 1.0
STALL_CMD = 0.3             # fraction of the axis's thrust acceleration
STALL_V = 0.05              # m/s
PROX_M = 0.5                # wall/floor proximity beyond half the hull length (image-method effects ~1 beam)
ARENA_OUT_M = 0.5           # odometry leaving the arena by more than this: its wall distances are notes only
CONTACT_M = 0.05            # body origin within half the beam + this of a wall: the hull touches it
SURF_SUSPECT_M = 0.10
SURF_DEGRADED_M = 0.30
DIST_Z = 3.0
DIST_Z_SUSPECT = 6.0
STEADY_CMD = 0.1            # command range within a window below this = steady commands
RESP_SUSPECT = 0.4
RESP_DEGRADED = 0.7
RESP_MIN_Z = 3.0            # the predicted command acceleration must stand this far above the noise to judge
DEAD_LLR = 15.0
DEAD_ACTIVE = 0.2
OP_RATIO = 2.5
ACTIVE_CMD = 0.05           # a sample is 'driven' when a command above this was given in the last ACTIVE_S s ...
ACTIVE_S = 3.0
ACTIVE_V = 0.1              # ... or the vehicle moves (m/s) or turns (rad/s): the residual scale comes from these
ACTIVE_R = 0.1
HDG_ALLOW_DEG = 20.0        # steady sideslip a hull may show under (nearly) pure surge (ASSUMED; current, trim;
                            # world manual driving with a small sway stick shows up to ~19 deg)
HDG_SPREAD_DEG = 12.0       # judged windows within this of the session's offset share one constant offset
HDG_SURGE = 0.25            # surge push of at least this fraction of the thrusters' surge acceleration ...
HDG_SWAY_RATIO = 0.3        # ... with the sway push under this fraction of it (normalised by each axis's max)
HDG_R = 0.5                 # rad/s: not turning hard (world drift dev 12-06, 0.2/0.35/0.5/0.8: 0.5 judges the most
                            # windows at the fewest false flags: recall 0.55 vs 0.47 at 0.2, clean-session flags 1.6 %)
HDG_V = 0.25                # m/s: moving enough for a direction
HDG_MIN_S = 0.5             # judged samples needed in a window
HDG_MIN_WINDOWS = 4         # judged windows needed before one constant offset is claimed for the whole session
HDG_DECEL = 0.1             # m/s^2: samples slowing faster than this are not judged (braking / reversing: the velocity
                            # points against the push; world drift dev 12-06: 20 of 180 judged windows read ~180 deg)
HDG_NEAR_S = 30.0           # s: a drifting offset is carried to moving windows from judged ones within this (world
                            # HeadingFault tau 600 s: the OU offset moves ~6 deg in 30 s)
DELAYS = (0.0, 0.1, 0.2, 0.3)
PLAIN_FIRST = False         # True: command coefficients by plain LS, then Huber on the rest (world dev A/B: Huber all
                            # the way recalls more: dropout 0.93 vs 0.87, wall contact 0.98 vs 0.97 flagged)
LAG = 0.1


@dataclass
class Window:
    t0: float
    t1: float
    label: str
    evidence: list = field(default_factory=list)     # plain words, worst first
    kinds: dict = field(default_factory=dict)        # evidence kind -> severity (0 note, 1 degraded, 2 suspect, 3 inv.)

    @property
    def weight(self):
        return WEIGHT[self.label]


@dataclass
class Labels:
    windows: list
    weights: dict = field(default_factory=lambda: dict(WEIGHT))
    meta: dict = field(default_factory=dict)

    # -- per sample
    def _idx(self, t):
        t0 = np.array([w.t0 for w in self.windows])
        return np.clip(np.searchsorted(t0, np.asarray(t, float), side='right') - 1, 0, len(t0) - 1)

    def label_at(self, t):
        """Label index (0 trusted .. 3 invalid) at times t; times outside the labelled span are invalid."""
        t = np.asarray(t, float)
        lab = np.array([LABELS.index(w.label) for w in self.windows])[self._idx(t)]
        out = (t < self.windows[0].t0) | (t > self.windows[-1].t1)
        return np.where(out, 3, lab)

    def weight_at(self, t):
        w = np.array([self.weights[x] for x in LABELS])
        return w[self.label_at(t)]

    # -- stretches
    def segments(self, usable=('trusted', 'degraded'), min_s=0.0):
        """Contiguous stretches [(t0, t1)] of windows whose label is in ``usable``, at least ``min_s`` long."""
        out, prev_ok = [], False
        for w in self.windows:
            ok = w.label in usable
            if ok and prev_ok:
                out[-1][1] = w.t1
            elif ok:
                out.append([w.t0, w.t1])
            prev_ok = ok
        return [(float(a), float(b)) for a, b in out if b - a >= min_s]

    def seconds(self):
        out = dict.fromkeys(LABELS, 0.0)
        for w in self.windows:
            out[w.label] += w.t1 - w.t0
        return out

    def runs(self):
        """Merged runs of consecutive windows with the same label and evidence kinds: [(t0, t1, label, evidence)]."""
        out = []
        for w in self.windows:
            key = (w.label, tuple(sorted(k for k, s in w.kinds.items() if s > 0)))
            if out and out[-1][4] == key and abs(out[-1][1] - w.t0) < 1e-6:
                out[-1][1] = w.t1
                for e in w.evidence:
                    if len(out[-1][3]) < 6 and e not in out[-1][3]:
                        out[-1][3].append(e)
            else:
                out.append([w.t0, w.t1, w.label, list(w.evidence), key])
        return [tuple(r[:4]) for r in out]

    def words(self, max_runs=25):
        s = self.seconds()
        tot = max(sum(s.values()), 1e-9)
        out = [f'quality: {len(self.windows)} windows of {self.meta.get("win_s", WIN_S):g} s: ' + ', '.join(
            f'{k} {v:.0f} s ({v / tot:.0%})' for k, v in s.items()) +
            ' (fit weights ' + ', '.join(f'{k} {self.weights[k]:g}' for k in LABELS) + ')']
        bad = [r for r in self.runs() if r[2] != 'trusted' or r[3]]
        for t0, t1, lab, ev in bad[:max_runs]:
            out.append(f'  {t0:7.1f}-{t1:7.1f} s {lab}: ' + '; '.join(ev[:3]))
        if len(bad) > max_runs:
            out.append(f'  ... {len(bad) - max_runs} more stretches (card: quality.runs)')
        for n in self.meta.get('notes', []):
            out.append(f'  note: {n}')
        return out

    def card(self):
        """The card's quality section (plain types)."""
        return dict(win_s=self.meta.get('win_s', WIN_S), weights=dict(self.weights),
                    seconds={k: round(v, 1) for k, v in self.seconds().items()},
                    runs=[dict(t0=round(a, 2), t1=round(b, 2), label=l, evidence=list(e)) for a, b, l, e in self.runs()
                          if l != 'trusted' or e],
                    checks=self.meta.get('checks', {}), notes=list(self.meta.get('notes', [])))


# =============================================================================================== evidence helpers
class _Ev:
    """Evidence collector: severity and words per window."""

    def __init__(self, edges):
        self.edges = edges
        n = len(edges) - 1
        self.sev = [dict() for _ in range(n)]
        self.txt = [dict() for _ in range(n)]

    def add(self, k, kind, sev, text):
        if sev > self.sev[k].get(kind, -1) or kind not in self.sev[k]:
            self.sev[k][kind] = sev
            self.txt[k][kind] = text

    def at_times(self, t, mask, kind, sev, text_fn, pad=0.0):
        """Flag every window touched by samples ``mask`` (padded by ``pad`` s); text_fn(window index, samples)."""
        if not np.any(mask):
            return
        idx = np.flatnonzero(mask)
        tt = np.asarray(t, float)[idx]
        inside = (tt >= self.edges[0] - pad) & (tt < self.edges[-1] + pad)
        idx, tt = idx[inside], tt[inside]
        ks = np.concatenate([_win_index(tt - pad, self.edges), _win_index(tt + pad, self.edges)])
        ids = np.concatenate([idx, idx])
        order = np.argsort(ks, kind='stable')
        ks, ids = ks[order], ids[order]
        cut = np.flatnonzero(np.diff(ks)) + 1
        for kgrp, igrp in zip(np.split(ks, cut), np.split(ids, cut)):
            if len(kgrp):
                self.add(int(kgrp[0]), kind, sev, text_fn(int(kgrp[0]), np.unique(igrp)))


def _win_index(t, edges):
    return np.clip(np.searchsorted(edges, t, side='right') - 1, 0, len(edges) - 2)


def _bounds(kk, n):
    """Index ranges [(a, b)] of each window w in a sorted window-index array ``kk``."""
    a = np.searchsorted(kk, np.arange(n), side='left')
    b = np.searchsorted(kk, np.arange(n), side='right')
    return list(zip(a, b))


def _mad(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return 0.0
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def _movmean(x, n):
    if n <= 1:
        return x
    k = np.ones(n) / n
    if x.ndim == 1:
        return np.convolve(x, k, mode='same')
    return np.column_stack([np.convolve(x[:, j], k, mode='same') for j in range(x.shape[1])])


def _rot2(yaw, v):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.column_stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]])


# =============================================================================================== evidence
def _gaps(log, ev, span):
    edges = ev.edges
    for name, gap_s, sev, inv_s in (('odom', ODOM_GAP_S, 2, ODOM_GAP_INVALID_S), ('imu', SENSOR_GAP_S, 1, None),
                                    ('depth', SENSOR_GAP_S, 1, None)):
        if name not in log:
            continue
        t = log[name].t
        if len(t) < 3:
            continue
        med = float(np.median(np.diff(t)))
        thr = max(gap_s, 5 * med)
        dtt = np.diff(t)
        for i in np.flatnonzero(dtt > thr):
            a, b = t[i], t[i + 1]
            for k in range(_win_index(a, edges), _win_index(b, edges) + 1):
                if edges[k + 1] <= a or edges[k] >= b:
                    continue
                s = 3 if (inv_s is not None and b - a > inv_s) else sev
                ev.add(k, 'gaps', s, f'{name} silent {b - a:.2f} s (typ. {med * 1e3:.0f} ms)')
        if name == 'odom':                       # coverage: under half the expected samples (bursty drop-outs)
            cnt = np.histogram(t, edges)[0]
            exp = (edges[1:] - edges[:-1]) / med
            for k in np.flatnonzero(cnt < 0.5 * exp):
                if edges[k] >= span[0] and edges[k + 1] <= span[1] + 1e-9:
                    ev.add(k, 'gaps', 3, f'odometry has {cnt[k]} of ~{exp[k]:.0f} samples')
        bad = np.flatnonzero(np.diff(t) <= 0)
        for i in bad:
            ev.add(_win_index(t[i], edges), 'clock', 3 if name == 'odom' else 1,
                   f'{name} stamps go backwards or repeat ({t[i + 1] - t[i]:+.3f} s)')
    for name in ('thrusters', 'body'):           # a regular command log falling silent: the held value is assumed
        if name not in log:
            continue
        t = log[name].t
        if len(t) < 10:
            continue
        med = float(np.median(np.diff(t)))
        if med > 0.1:
            continue
        for i in np.flatnonzero(np.diff(t) > max(CMD_GAP_S, 20 * med)):
            a, b = t[i], t[i + 1]
            for k in range(_win_index(a, edges), _win_index(b, edges) + 1):
                if edges[k + 1] > a and edges[k] < b:
                    ev.add(k, 'gaps', 1, f'{name} command log silent {b - a:.1f} s (held value assumed)')


def _ages(log, ev):
    for name in ('odom', 'imu'):
        if name not in log or 't_rx' not in log[name].data:
            continue
        s = log[name]
        age = np.asarray(s['t_rx'], float) - s.t
        if len(age) < 20:
            continue
        med, mad = float(np.median(age)), _mad(age)
        thr = med + max(AGE_K * mad, AGE_MIN_S)
        m = age > thr
        ev.at_times(s.t, m, 'age', 1, lambda k, i: f'{name} arrived {np.max(age[i]):.2f} s late (typ. {med:.2f} s)')


def _resets(log, ev, nu_mag_max):
    od = log['odom']
    t = od.t
    if len(t) > 3:
        p = np.asarray(od['pos'], float)
        dp = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1)
        dt = np.maximum(np.diff(t), 1e-3)
        allow = JUMP_M + nu_mag_max * dt
        m = np.r_[False, dp > allow]
        ev.at_times(t, m, 'reset', 3, lambda k, i: f'odometry jumped {np.max(dp[i - 1]):.2f} m in one sample '
                                                   f'(estimator reset or relocalisation)')
        yaw = np.asarray(od['rpy'], float)[:, 2]
        dy = np.abs(np.angle(np.exp(1j * np.diff(yaw))))
        rate = np.abs(np.asarray(od['ang'], float)[:-1, 2]) if 'ang' in od.data else np.zeros(len(dy))
        my = np.r_[False, dy > JUMP_RAD + 2 * rate * dt]
        ev.at_times(t, my, 'reset', 3, lambda k, i: f'heading jumped {np.degrees(np.max(dy[i - 1])):.0f} deg in one '
                                                    f'sample (estimator reset)')
    if 'battery' in log and len(log['battery'].t) > 10:
        # the resting voltage (upper envelope) only falls while a battery discharges: a rise of the envelope between
        # consecutive SWAP_S blocks is a new (or recharged) battery, not load relief
        b = log['battery']
        v = np.asarray(b['v'], float)
        tb = b.t
        nb = int((tb[-1] - tb[0]) // SWAP_S)
        env = []
        for i in range(nb):
            sel = (tb >= tb[0] + i * SWAP_S) & (tb < tb[0] + (i + 1) * SWAP_S)
            env.append(np.percentile(v[sel], 90) if sel.sum() >= 3 else np.nan)
        env = np.array(env)
        for i in range(2, nb):
            ref = np.nanmax(env[i - 2:i]) if np.isfinite(env[i - 2:i]).any() else np.nan
            nxt = env[i + 1] if i + 1 < nb else env[i]
            if np.isfinite(ref) and env[i] > ref * (1 + SWAP_FRAC) and nxt > ref * (1 + 0.75 * SWAP_FRAC):
                ts = tb[0] + i * SWAP_S
                ev.add(_win_index(ts, ev.edges), 'reset', 1, f'battery resting voltage rose to {env[i]:.1f} V from '
                       f'{ref:.1f} V (battery swapped or recharged: a new thrust scale)')


def _saturation(t, cmd, names, ev, per_thruster):
    """Saturated commands. With per-thruster commands logged, the command IS what the thruster was told (the thrust
    curve at 100 % is still the vehicle's): a note. With body efforts only, a saturated mixer means the logged effort
    was not delivered as asked: degraded."""
    if cmd is None:
        return
    sat = np.abs(cmd) >= SAT_LEVEL
    k = _win_index(t, ev.edges)
    sev = 0 if per_thruster else 1
    for w, (a, b) in enumerate(_bounds(k, len(ev.edges) - 1)):
        sel = slice(a, b)
        if b <= a:
            continue
        frac = sat[sel].mean(axis=0)
        if frac.max() > SAT_FRAC:
            who = [names[j] for j in np.flatnonzero(frac > SAT_FRAC)]
            ev.add(w, 'saturation', sev, f'{", ".join(who)} saturated {frac.max():.0%} of the window' +
                   (' (thrust at its limit)' if per_thruster else ' (the mixer could not deliver the logged effort)'))


def _battery(log, ev, notes):
    if 'battery' not in log or len(log['battery'].t) < 10:
        return
    b = log['battery']
    v = np.asarray(b['v'], float)
    ok = np.isfinite(v) & (v > 1.0)
    if ok.sum() < 10:
        return
    tb, v = b.t[ok], v[ok]
    from scipy.ndimage import median_filter
    vs = median_filter(v, size=5, mode='nearest')
    vrest = float(np.percentile(vs, 95))
    m = vs < SAG_FRAC * vrest
    ev.at_times(tb, m, 'battery', 1, lambda k, i: f'battery {np.min(vs[i]):.1f} V, {1 - np.min(vs[i]) / vrest:.0%} '
                                                  f'below the session\'s {vrest:.1f} V (thrust lower)')


def _arena_walls(log, spec, t, pos_w):
    """Distance (N,) to the nearest arena wall, or None when the arena is unknown. ``spec.arena``: polygon [[x, y],..]
    with ``frame`` (a logged pose stream in the polygon's frame, e.g. optical tracking) or ``origin`` (the odometry
    origin in the polygon's frame), else x, y extents of clear water centred on the start."""
    ar = dict(getattr(spec, 'arena', None) or {})
    if 'polygon' in ar:
        poly = np.asarray(ar['polygon'], float)
        fr = ar.get('frame')
        if fr and fr in log and 'pos' in log[fr].data and len(log[fr].t) > 10:
            # a pose stream in the pool's own frame (optical tracking, a fused GNSS): no odometry drift
            P = log[fr]
            p = np.column_stack([np.interp(t, P.t, np.asarray(P['pos'], float)[:, i]) for i in range(2)])
            gap = np.interp(t, P.t[1:], np.diff(P.t), left=np.inf, right=np.inf)
            p[gap > 1.0] = np.nan
            framed = True
        else:
            framed = False
            org = np.asarray(ar.get('origin', (0.0, 0.0)), float)[:2]
            p = pos_w[:, :2] + org
        d = np.full(len(p), np.inf)
        orient = np.sign(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])) or 1.0
        inside = np.ones(len(p), bool)
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            ab = b - a
            s = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
            d = np.minimum(d, np.linalg.norm(p - (a + s[:, None] * ab), axis=1))
            inside &= orient * (ab[0] * (p[:, 1] - a[1]) - ab[1] * (p[:, 0] - a[0])) >= 0   # convex polygons
        d = np.where(inside, d, -d)                  # negative: outside the arena
        return np.where(np.isfinite(d), d, np.inf), framed
    if 'x' in ar and 'y' in ar:
        c = pos_w[0, :2]
        hx, hy = 0.5 * float(ar['x']), 0.5 * float(ar['y'])
        dx = hx - np.abs(pos_w[:, 0] - c[0])
        dy = hy - np.abs(pos_w[:, 1] - c[1])
        return np.minimum(dx, dy), False
    return None, False


def _proximity(log, spec, t, pos_w, ev, notes):
    hb = getattr(spec, 'hull_box', None)
    half = 0.5 * float(hb[1] - hb[0]) if hb is not None else 0.3
    d, framed = _arena_walls(log, spec, t, pos_w)
    lim = PROX_M + half
    sev_scale = 1
    if d is not None and not framed and np.any(np.isfinite(d)):
        out = float(-np.min(d[np.isfinite(d)]))
        if out > ARENA_OUT_M:
            # the odometry track leaves the arena: its frame drifts or is misplaced, so a wall distance from it is a
            # guess; keep it as a note (impacts and stalls still find contacts)
            notes.append(f'the odometry track leaves the arena by {out:.1f} m (drift or a misplaced start): wall '
                         f'proximity from odometry is a note only; give a pool-frame pose stream (arena.frame) to '
                         f'use it')
            sev_scale = 0
    if d is not None:
        touch = CONTACT_M + (0.5 * float(hb[2]) if hb is not None else 0.2)
        m2 = d < touch
        # from odometry this is degraded, not suspect: without a position aid the odometry drifts by metres in a few
        # minutes (world owner_boat suite, bench/quality.py: 21 % of clean windows flagged by odometry, 3 % by a
        # pool-frame stream); a contact is then called suspect from its dynamics (impact, stall, response)
        src = (getattr(spec, 'arena', None) or {}).get('frame') if framed else 'odometry'
        ev.at_times(t, m2, 'wall', 2 if framed else sev_scale,
                    lambda k, i: f'at the arena wall by {src} ({max(np.min(d[i]), 0):.2f} m from the body origin, half '
                                 f'beam {touch - CONTACT_M:.2f} m)')
        m = (d < lim) & ~m2
        ev.at_times(t, m, 'wall', 1 if framed else sev_scale,
                    lambda k, i: f'{max(np.min(d[i]), 0):.2f} m from the arena wall by {src} (wall effects on added '
                                 f'mass and drag within {lim:.1f} m)')
    ar = dict(getattr(spec, 'arena', None) or {})
    if getattr(spec, 'submerged', False):
        z = pos_w[:, 2]
        if 'depth' in log:
            z = np.interp(t, log['depth'].t, np.asarray(log['depth']['z'], float))
        if 'depth' in ar:
            alt = float(ar['depth']) - z
            m = alt < lim
            ev.at_times(t, m, 'floor', 1, lambda k, i: f'{max(np.min(alt[i]), 0):.2f} m above the floor')
        m2 = z < SURF_SUSPECT_M
        ev.at_times(t, m2, 'surface', 2, lambda k, i: f'at the surface (depth {np.min(z[i]):.2f} m: broaching, '
                                                      f'ventilating thrusters)')
        m1 = (z < SURF_DEGRADED_M) & ~m2
        ev.at_times(t, m1, 'surface', 1, lambda k, i: f'near the surface (depth {np.min(z[i]):.2f} m)')


# ----------------------------------------------------------------------------------- command/motion regression
@dataclass
class _Reg:
    acc: np.ndarray            # (N, m) measured acceleration
    pred_cmd: np.ndarray       # (N, m) command part
    pred_rest: np.ndarray      # (N, m) velocity + constant part
    resid: np.ndarray          # (N, m)
    sig: np.ndarray            # (m,) robust residual sd
    col: list                  # per thruster: (N, m) acceleration of its columns
    r2: float
    delay: float
    ok: np.ndarray             # (N,) used


def _act(cmd, dt, delay, lag):
    """Command shifted by ``delay`` and passed through a first-order lag (the fit's actuator state, inline)."""
    k = int(round(delay / dt))
    a = np.vstack([np.repeat(cmd[:1], k, axis=0), cmd[:len(cmd) - k]]) if k else cmd.copy()
    if lag > 0:
        al = min(1.0, dt / lag)
        out = np.empty_like(a)
        out[0] = a[0]
        for i in range(1, len(a)):
            out[i] = out[i - 1] + al * (a[i] - out[i - 1])
        a = out
    return a


def _cmd_columns(cmd, spec, kind, rows):
    """Per-channel acceleration (N, m) each command gives through the description: thruster j's force k_f a (k_r for
    reverse) along its axis, mapped by the allocation, divided by a rough mass (1.5 x rigid: an added-mass guess);
    body efforts: effort x the axis's max wrench / mass. Rows u v r (+ w)."""
    m = 1.5 * float(spec.mass)
    I = np.diag(np.asarray(spec.inertia, float))
    mrow = {0: m, 1: m, 5: 1.5 * I[2], 2: m}
    out = []
    if kind == 'thrusters':
        A = spec.allocation()
        for j, th in enumerate(spec.thrusters[:cmd.shape[1]]):
            f = np.where(cmd[:, j] >= 0, th.kf, th.kr) * cmd[:, j]
            out.append(np.column_stack([f * A[r, j] / mrow[r] for r in rows]))
    else:
        W = np.asarray(spec.max_wrench(), float)
        for j, ax in enumerate(kind):
            e = np.zeros((len(cmd), len(rows)))
            if ax in rows:
                e[:, rows.index(ax)] = cmd[:, j] * W[ax] / mrow[ax]
            out.append(e)
    return out


def _regress(t, nu, acc, cmd, ok, dt, plain_first=None, active=None):
    """Each acceleration row on [a, a|a|] per channel (thrust curves free: real thrusters are asymmetric and
    non-linear), velocity terms (linear, quadratic, products) and a constant, Huber-reweighted (at 2 robust sd) so the
    bursts the labels must find do not bend it. ``plain_first``: the command coefficients from plain least squares,
    then held while the Huber passes fit the rest (step data: the transients that identify the commands are what a
    Huber weight discounts first). The delay is chosen from DELAYS by residual."""
    plain_first = PLAIN_FIRST if plain_first is None else plain_first
    # the noise scale comes from the driven samples: a long idle stretch at the dock (most of a watch session) has
    # tiny residuals, and its scale would make every manoeuvre look like a burst
    act = ok if active is None or (ok & active).sum() < 200 else (ok & active)
    N, m = acc.shape
    V = [nu, nu * np.abs(nu)]
    if nu.shape[1] >= 3:
        V.append(np.column_stack([nu[:, 1] * nu[:, 2], nu[:, 0] * nu[:, 2], nu[:, 0] * nu[:, 1]]))
    Vx = np.column_stack(V + [np.ones(N)])
    n = cmd.shape[1]
    best = None
    for d in DELAYS:
        a = _act(cmd, dt, d, LAG)
        C = np.column_stack([a, a * np.abs(a)])
        X = np.column_stack([C, Vx])
        sc = np.maximum(np.std(X[ok], axis=0), 1e-6)
        Xs = X / sc
        nc = C.shape[1]
        w = np.ones(N)
        B = np.zeros((X.shape[1], m))
        for it in range(3):
            sw = np.sqrt(w[ok])[:, None]
            if it == 0 or not plain_first:
                A = Xs[ok] * sw
                B = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ (acc[ok] * sw))
            else:
                yv = acc - Xs[:, :nc] @ B[:nc]
                A = Xs[ok, nc:] * sw
                B[nc:] = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ (yv[ok] * sw))
            r = acc - Xs @ B
            s_ = np.array([max(_mad(r[act, i]), 1e-6) for i in range(m)])
            z = np.sqrt(np.mean((r / s_) ** 2, axis=1))
            w = np.minimum(1.0, 2.0 / np.maximum(z, 1e-9))
        rss = float(np.sum(w[ok][:, None] * r[ok] ** 2))
        if best is None or rss < best[0]:
            best = (rss, d, B / sc[:, None], X, C)
    _, d, B, X, C = best
    nc = C.shape[1]
    pc = C @ B[:nc]
    pr = X[:, nc:] @ B[nc:]
    r = acc - pc - pr
    sig = np.array([max(_mad(r[act, i]), 1e-6) for i in range(m)])
    tot = np.sum((acc[ok] - acc[ok].mean(axis=0)) ** 2)
    r2 = 1.0 - float(np.sum(r[ok] ** 2)) / max(float(tot), 1e-12)
    a = C[:, :n]
    cols = [a[:, [j]] * B[j][None, :] + C[:, [n + j]] * B[n + j][None, :] for j in range(n)]
    return _Reg(acc, pc, pr, r, sig, cols, r2, d, ok)


def _motion(log, spec, t):
    """Body velocity (N, m) and its derivative on the grid (twist if logged and alive, else differentiated pose),
    rows u v r (+ w for submerged vehicles), and the world pose (N, 3) + yaw."""
    from scipy.signal import savgol_filter
    od = log['odom']
    pos = np.column_stack([np.interp(t, od.t, np.asarray(od['pos'], float)[:, i]) for i in range(3)])
    yaw = np.interp(t, od.t, np.unwrap(np.asarray(od['rpy'], float)[:, 2]))
    live = 'lin' in od.data and np.abs(np.asarray(od['lin'], float)[:, :2]).max() > 0.05
    if live:
        lin = np.column_stack([np.interp(t, od.t, np.asarray(od['lin'], float)[:, i]) for i in range(3)])
        r = np.interp(t, od.t, np.asarray(od['ang'], float)[:, 2])
        nu = np.column_stack([lin[:, 0], lin[:, 1], r])
        w = lin[:, 2]
    else:
        win = max(5, int(round(0.6 / DT)) | 1)
        dp = savgol_filter(pos, win, 2, deriv=1, delta=DT, axis=0, mode='interp')
        nu = np.column_stack([_rot2(yaw, dp[:, :2]), savgol_filter(yaw, win, 2, deriv=1, delta=DT, mode='interp')])
        w = dp[:, 2]
    if getattr(spec, 'submerged', False):
        nu = np.column_stack([nu, w])
    win = max(5, int(round(0.6 / DT)) | 1)
    nus = savgol_filter(nu, win, 3, axis=0, mode='interp')
    nud = savgol_filter(nu, win, 3, deriv=1, delta=DT, axis=0, mode='interp')
    return nus, nud, pos, yaw


def _commands(log, spec, t):
    """Per-thruster commands on the grid (zero-order hold) and their names, else body efforts; (None, ()) without."""
    if 'thrusters' in log and len(log['thrusters'].t) > 2:
        a = np.nan_to_num(log.interp('thrusters', 'a', t, hold=True).astype(float))
        a[t < log['thrusters'].t[0]] = 0.0
        names = tuple(th.name for th in spec.thrusters)
        if len(names) != a.shape[1]:
            names = tuple(f'ch{j}' for j in range(a.shape[1]))
        return a, names, 'thrusters'
    for src in ('body_applied', 'body'):
        if src in log and len(log[src].t) > 2:
            e = np.nan_to_num(log.interp(src, 'e', t, hold=True).astype(float))
            e[t < log[src].t[0]] = 0.0
            keep = [j for j in range(e.shape[1]) if np.abs(e[:, j]).max() > 0.02]
            return e[:, keep], tuple('XYZKMN'[j] for j in keep), tuple(keep)
    return None, (), None


def _a_max(spec):
    """Largest acceleration the thrusters give per row (u, v, r[, w]), with a 1.5x added-mass guess."""
    W = np.asarray(spec.max_wrench(), float)
    I = np.diag(np.asarray(spec.inertia, float))
    m = 1.5 * float(spec.mass)
    out = [W[0] / m, W[1] / m, W[5] / (1.5 * I[2])]
    if getattr(spec, 'submerged', False):
        out.append(W[2] / m)
    return np.maximum(np.array(out), 1e-3)


def _dynamics(t, nu, nud, cmd, names, ok, spec, ev, notes, checks, kind):
    edges = ev.edges
    amax = _a_max(spec)
    if cmd is None or ok.sum() < 200:
        notes.append('no command stream (or too little data): disturbance and command-response checks skipped')
        return
    rows = [0, 1, 5] + ([2] if nu.shape[1] > 3 else [])
    cols = _cmd_columns(cmd, spec, kind, rows)
    n3 = max(1, int(round(ACTIVE_S / DT)))
    busy = np.convolve((np.max(np.abs(cmd), axis=1) > ACTIVE_CMD).astype(float), np.ones(n3), mode='full')[:len(t)] > 0
    active = busy | (np.hypot(nu[:, 0], nu[:, 1]) > ACTIVE_V) | (np.abs(nu[:, 2]) > ACTIVE_R)
    reg = _regress(t, nu, nud, cmd, ok, DT, active=active)
    checks['active_s'] = round(float(np.sum(active & ok) * DT), 1)
    checks['regression'] = dict(r2=round(reg.r2, 3), delay_s=reg.delay, sigma=[round(float(x), 4) for x in reg.sig])
    z = reg.resid / reg.sig
    nimp = max(1, int(round(IMPACT_S / DT)))
    zi = np.sqrt(np.mean(_movmean(z ** 2, nimp), axis=1))
    acc_res = np.abs(_movmean(reg.resid, nimp))
    over = np.max(acc_res / amax[None, :], axis=1)
    imp = ok & (zi > IMPACT_Z) & (over > IMPACT_ACC)
    ev.at_times(t, imp, 'impact', 2, lambda k, i: f'sudden push the commands cannot explain ({np.max(over[i]):.1f}x '
                                                  f'the thrusters\' acceleration): impact or contact', pad=0.25)
    # stall: an axis commanded hard (by the description) with no motion along it
    ca = _act(np.sum(np.stack(cols), axis=0), DT, reg.delay, LAG)
    for ax, nm in enumerate(('surge', 'sway')):
        push = np.abs(ca[:, ax]) > STALL_CMD * amax[ax]
        still = (np.abs(nu[:, ax]) < STALL_V) & (np.abs(nud[:, ax]) < 0.2 * STALL_CMD * amax[ax])
        run = np.zeros(len(t))
        for i in range(1, len(t)):
            run[i] = run[i - 1] + DT if (push[i] and still[i] and ok[i]) else 0.0
        m = run >= STALL_S
        if m.any():
            ev.at_times(t, m, 'stall', 2, lambda k, i, nm=nm: f'{nm} pushed for {STALL_S:.0f}+ s with no {nm} motion '
                                                              f'(against a wall, snagged or tethered)', pad=STALL_S)
    _heading(t, nu, nud, ca, amax, ev, checks, notes)
    # per window: response gain, one-channel-off GLRT, disturbance
    kk = _win_index(t, edges)
    bnd = _bounds(kk, len(edges) - 1)
    rng = np.arange(len(t))

    def wsel(w):
        a, b = bnd[w]
        return rng[a:b][ok[a:b]]
    full = [w for w in range(len(edges) - 1) if len(wsel(w)) >= 0.5 * (edges[w + 1] - edges[w]) / DT]
    busy_w = [w for w in full if np.mean(active[wsel(w)]) > 0.5]
    zw_all = [float(np.sqrt(np.mean(z[wsel(w)] ** 2))) for w in (busy_w or full)]
    zref = float(np.median(zw_all)) if zw_all else 1.0
    checks['residual_rms_typ'] = round(zref, 3)
    gains = []
    for w in full:
        sel = wsel(w)
        zw = float(np.sqrt(np.mean(z[sel] ** 2))) / max(zref, 1e-9)
        crange = float(np.max(np.ptp(cmd[sel], axis=0)))
        y = (reg.acc[sel] - reg.pred_rest[sel]) / reg.sig
        p = reg.pred_cmd[sel] / reg.sig
        pe = float(np.sqrt(np.mean(np.sum(p ** 2, axis=1))))
        g = float(np.sum(y * p) / max(np.sum(p * p), 1e-12))
        judged = pe > RESP_MIN_Z * max(zref, 1.0)
        resp_bad = False
        if judged:
            gains.append(g)
            if g < RESP_SUSPECT:
                resp_bad = True
                ev.add(w, 'response', 2, f'response x{g:.2f} of what the commands predict (commands not reaching the '
                                         f'thrusters? pulses lost, ESC drop-out)')
            elif g < RESP_DEGRADED:
                resp_bad = True
                ev.add(w, 'response', 1, f'weak response x{g:.2f} of what the commands predict')
            rr = y - p
            sse0 = float(np.sum(rr ** 2))
            best = None
            for j, cj in enumerate(reg.col):
                if np.mean(np.abs(cmd[sel, j]) > DEAD_ACTIVE) < 0.3:
                    continue
                sse1 = float(np.sum((rr + cj[sel] / reg.sig) ** 2))
                llr = 0.5 * (sse0 - sse1) / max(zref ** 2, 1e-9)
                if best is None or llr > best[0]:
                    best = (llr, j)
            if best is not None and best[0] > DEAD_LLR:
                resp_bad = True
                ev.add(w, 'response', 2, f'{names[best[1]]} acts as if off in this window (fits {best[0]:.0f} log '
                                         f'units better without it)')
        if zw > DIST_Z and not resp_bad:
            steady = 'steady ' if crange < STEADY_CMD else ''
            sev = 2 if zw > DIST_Z_SUSPECT else 1
            ev.add(w, 'disturbance', sev, f'{"strong " if sev == 2 else ""}disturbance: motion the {steady}commands '
                                          f'do not explain ({zw:.1f}x typical; wake, gust, current, tether)')
    if gains:
        checks['response_gain_median'] = round(float(np.median(gains)), 3)


def _wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


def _heading(t, nu, nud, ca, amax, ev, checks, notes):
    """Odometry heading vs the commanded motion: while the description says the push is (nearly) pure surge and the
    vehicle moves and barely turns, the body-frame velocity should point along the push; a steady sideslip beyond
    HDG_ALLOW_DEG means the heading (compass, EKF yaw) is off. One offset explaining every judged window: degraded
    (a constant heading offset); an offset that changes between windows: suspect, and a moving window that was not
    judged itself gets the offset of the judged windows within HDG_NEAR_S when they agree (a drifting heading).
    Samples where the vehicle slows (braking, a reversal) are not judged: there the velocity points against the push."""
    edges = ev.edges
    fx = ca[:, 0] / amax[0]
    fy = ca[:, 1] / amax[1]
    spd = np.hypot(nu[:, 0], nu[:, 1])
    spd_dot = (nu[:, 0] * nud[:, 0] + nu[:, 1] * nud[:, 1]) / np.maximum(spd, 1e-3)
    pure = (np.abs(fx) > HDG_SURGE) & (np.abs(fy) < HDG_SWAY_RATIO * np.abs(fx)) & (np.abs(nu[:, 2]) < HDG_R) \
        & (spd > HDG_V) & (spd_dot > -HDG_DECEL)
    if pure.sum() * DT < 2.0:
        return
    beta = _wrap(np.arctan2(nu[:, 1], nu[:, 0]) - np.where(fx >= 0, 0.0, np.pi))
    kk = _win_index(t, edges)
    bnd = _bounds(kk, len(edges) - 1)
    judged = {}
    for w in np.unique(kk[pure]):
        a, b = bnd[w]
        sel = np.arange(a, b)[pure[a:b]]
        if len(sel) * DT >= HDG_MIN_S:
            judged[int(w)] = float(np.angle(np.mean(np.exp(1j * beta[sel]))))
    if not judged:
        return
    b = np.array(list(judged.values()))
    # circular median (the judged value with the least total angular distance): a few odd windows (a turn that
    # slipped through, a gust) must not drag one session offset (11-25: +120..+140 deg with outliers at -26, +60)
    b0 = float(b[np.argmin([np.sum(np.abs(_wrap(b - x))) for x in b])])
    dev = np.abs(_wrap(b - b0))
    allow, spread = np.radians(HDG_ALLOW_DEG), np.radians(HDG_SPREAD_DEG)
    checks['heading'] = dict(windows=len(b), offset_deg=round(float(-np.degrees(b0)), 1),
                             spread_deg=round(float(np.degrees(np.median(dev))), 1))
    const = len(b) >= HDG_MIN_WINDOWS and abs(b0) > allow and np.median(dev) < spread
    off = lambda x: -np.degrees(x)                  # noqa: E731 - heading minus course = minus the sideslip
    if const:
        notes.append(f'odometry heading off by ~{off(b0):+.0f} deg against the commanded motion (heading vs course in '
                     f'{len(b)} pure-surge windows; one constant offset: a compass / heading offset)')
        # every moving window carries it (its velocity is in the wrong body axes), not only the judged ones
        mv = np.array([np.mean(spd[a:b] > HDG_V) > 0.3 if b > a else False for a, b in bnd])
        for w in np.flatnonzero(mv):
            if int(w) not in judged:
                ev.add(int(w), 'heading', 1, f'heading offset ~{off(b0):+.0f} deg (constant, from {len(b)} pure-surge '
                                             f'windows): velocities in the wrong body axes')
    for w, bw in judged.items():
        d = abs(_wrap(bw - b0))
        if const and d <= allow:
            ev.add(w, 'heading', 1, f'heading off by ~{off(bw):+.0f} deg (heading vs course under pure surge; '
                                    f'constant offset {off(b0):+.0f} deg)')
        elif const or abs(bw) > allow:
            ev.add(w, 'heading', 2, f'heading off by ~{off(bw):+.0f} deg (heading vs course under pure surge; '
                                    f'session median {off(b0):+.0f} deg, not constant: the heading estimate is '
                                    f'unreliable here)')
    if not const:                                   # a drifting heading: moving windows take their neighbours' offset
        jw = np.array(sorted(judged))
        jc = 0.5 * (edges[jw] + edges[jw + 1])
        jb = np.array([judged[int(w)] for w in jw])
        for w in range(len(edges) - 1):
            a, bb = bnd[w]
            if w in judged or bb <= a or np.mean(spd[a:bb] > HDG_V) < 0.3:
                continue
            near = np.abs(jc - 0.5 * (edges[w] + edges[w + 1])) <= HDG_NEAR_S
            if near.sum() < 2:
                continue
            nb = jb[near]
            loc = float(nb[np.argmin([np.sum(np.abs(_wrap(nb - x))) for x in nb])])
            agree = np.abs(_wrap(nb - loc)) < spread         # >= 2 neighbours, most of them, mean beyond the allowance
            loc = float(np.angle(np.mean(np.exp(1j * nb[agree]))))
            if agree.sum() >= 2 and agree.mean() > 0.5 and abs(loc) > allow:
                ev.add(w, 'heading', 2, f'heading off by ~{off(loc):+.0f} deg (from {int(agree.sum())} pure-surge '
                                        f'windows within {HDG_NEAR_S:.0f} s; the offset drifts)')
    nbad = int(np.sum(np.abs(b) > allow))
    if not const and nbad:
        why = ('the session median agrees with the motion' if abs(b0) <= allow else
               f'spread {np.degrees(np.median(dev)):.0f} deg: not one constant offset' if len(b) >= HDG_MIN_WINDOWS
               else f'too few windows ({len(b)} < {HDG_MIN_WINDOWS}) to call it one constant offset')
        notes.append(f'odometry heading inconsistent with the commanded motion in {nbad} of {len(b)} pure-surge '
                     f'windows (heading vs course median {off(b0):+.0f} deg; {why}): those windows are suspect')


def _operator(t, cmd, ev, notes, block_s=10.0):
    if cmd is None:
        return
    n = int(round(block_s / DT))
    nb = len(t) // n
    if nb < 3:
        return
    amp = np.array([float(np.sqrt(np.mean(cmd[i * n:(i + 1) * n] ** 2))) for i in range(nb)])
    for i in range(1, nb):
        a, b = amp[i - 1], amp[i]
        if min(a, b) < 0.03:                      # idle <-> driving is not a style change
            continue
        r = b / a
        if r > OP_RATIO or r < 1 / OP_RATIO:
            k = _win_index(t[i * n], ev.edges)
            ev.add(k, 'operator', 0, f'driving amplitude changed x{r:.1f} (operator or style change; pooled)')


# =============================================================================================== entry point
def label(log, spec, win_s=WIN_S, weights=None, span=None):
    """Quality labels of ``log`` for vehicle ``spec`` (hydroid.describe.spec.VehicleSpec): a Labels with one Window
    per ``win_s`` over the odometry span (or ``span``). Non-finite sensor samples are gaps (hydroid.est.dataset.finite)."""
    from .est.dataset import finite
    log = finite(log)
    if 'odom' not in log:
        raise ValueError('the log has no odometry')
    t0, t1 = span or log.span()
    nwin = max(1, int(np.ceil((t1 - t0) / win_s - 1e-9)))
    edges = t0 + win_s * np.arange(nwin + 1)
    edges[-1] = max(edges[-1], t1)
    ev = _Ev(edges)
    notes, checks = [], {}
    t = np.arange(t0, t1, DT)
    nu, nud, pos, yaw = _motion(log, spec, t)
    cmd, names, kind = _commands(log, spec, t)
    od_t = log['odom'].t
    idx = np.clip(np.searchsorted(od_t, t), 1, len(od_t) - 1)
    ok = (od_t[idx] - od_t[idx - 1]) <= ODOM_GAP_S
    _gaps(log, ev, (t0, t1))
    _ages(log, ev)
    vmax = float(np.percentile(np.linalg.norm(nu[:, :2], axis=1), 99.5)) if len(nu) else 1.0
    _resets(log, ev, max(2.0 * vmax, 0.5))
    _saturation(t, cmd, names, ev, 'thrusters' in log and len(log['thrusters'].t) > 2)
    _battery(log, ev, notes)
    _proximity(log, spec, t, pos, ev, notes)
    _dynamics(t, nu, nud, cmd, names, ok, spec, ev, notes, checks, kind)
    _operator(t, cmd, ev, notes)
    wins = []
    for k in range(nwin):
        sev = ev.sev[k]
        worst = max([s for s in sev.values()], default=0)
        order = sorted(sev, key=lambda q: -sev[q])
        wins.append(Window(float(edges[k]), float(edges[k + 1]), LABELS[worst], [ev.txt[k][q] for q in order],
                           dict(sev)))
    meta = dict(win_s=win_s, notes=notes, checks=checks,
                arena=bool(getattr(spec, 'arena', None)), n_thr=len(names))
    if not getattr(spec, 'arena', None):
        notes.append('no arena in the description: wall and floor proximity not checked (impacts and stalls are)')
    return Labels(wins, dict(weights or WEIGHT), meta)


def merge_masks(labels, t):
    """(valid, weight) per sample time for a dataset: weight 0 samples are not valid."""
    w = labels.weight_at(t)
    return w > 0, w
