"""Documented field practice: von Benzon et al. 2022 (JMSE 10:1898) §4.2-style manual characterisation, run inside the
pool's walls for the M1 benchmark (bench/m1.py).

Procedure (one DOF at a time; surge, sway, yaw, then heave for a submerged vehicle):
* inputs 20 % ... 100 % of the stack's body effort in 10 % steps; each level run twice, once per direction (the return
  run doubles as the repeat, as one does in a pool), the other axes held by the team's own controller (ArduSub-style
  depth/heading hold; on the boat sway/heading hold);
* each run starts at the end of a run line (repositioned by the team's controller), holds the input until the
  velocity is steady (change < 3 % over 1.5 s, at least 3 s in) and records the steady velocity (mean of the last
  1 s of the odometry velocity);
* inside the pool the run is cut when the odometry says the remaining distance to the far wall (or depth limit) is
  below a stopping margin (1 m + 1 s of travel + v^2 / (2 x 0.5 m/s^2)) along the direction of travel: such a level
  is "arena-limited", reported, and left out of the drag fit (its velocity is only a lower bound); a translational
  run whose heading drifts more than 0.35 rad from the line is aborted and discarded (not a single-DOF run);
* drag: least squares of tau(L) = d1 v + d2 v|v| (+ W - B in heave) over the steady runs, tau from the static thrust
  curve the stack believes (its datasheet law: the commanded wrench), d1, d2 >= 0;
* added mass: step-response rise (fit m in m v_dot = tau - d1 v - d2 v|v| to the first seconds of each steady run,
  median over runs); if no run reached steady state the description mass x the rule-of-thumb added-mass fraction
  (hydroid.model.physical.ADDED) is used. No delay, no thruster dynamics (static curve).
Roll and pitch (BlueROV2 Heavy) are not characterised: held level in the model's free run; the controller retune
uses the description's nominal roll/pitch terms.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from bench import m1_model as MM
from world import online as O
from world.sensors import rpy_to_R, wrap

AXIS = {'surge': 0, 'sway': 1, 'heave': 2, 'yaw': 5}
CARD_AX = {'surge': 'x', 'sway': 'y', 'heave': 'z', 'yaw': 'yaw'}


@dataclass
class Config:
    levels: tuple = tuple(np.round(np.arange(0.2, 1.01, 0.1), 2))
    steady_tol: float = 0.03
    steady_win: float = 1.5
    min_run: float = 3.0
    max_run: float = 20.0
    stop_margin: float = 1.0          # m kept from the wall (plus 1 s of travel and the braking distance)
    brake_acc: float = 0.5            # m/s^2 assumed braking deceleration (ASSUMED, conservative)
    wall_margin: float = 1.2          # run lines start this far from the wall
    pos_tol: float = 0.35             # repositioning done when within this (m / rad) and slow
    settle_s: float = 3.0
    max_pos_s: float = 25.0
    depth_band: tuple = (0.6, 0.6)    # submerged: [lo m, frac * depth]
    rise_s: float = 3.0               # step-response window for the added-mass fit
    max_yaw_err: float = 0.35         # rad: a translational run whose heading hold is lost is discarded
    order: tuple = ('surge', 'sway', 'yaw', 'heave')


class FieldProtocol:
    def __init__(self, public, cfg: Config):
        self.pub, self.cfg = public, cfg
        self.spec = public['spec']
        self.card = public['card']
        self.sub = not public['surface']
        self.axes = [a for a in cfg.order if (a != 'heave' or self.sub) and CARD_AX[a] in self.card.axes]
        poly = np.asarray(public['pool_odom'], float)
        self.lo, self.hi = poly.min(axis=0), poly.max(axis=0)
        self.c = 0.5 * (self.lo + self.hi)
        self.depth = public['depth']
        self.zlo, self.zhi = cfg.depth_band[0], cfg.depth_band[1] * self.depth
        self.z0 = float(public['home'][2])
        self.scale = np.asarray(self.card.wrench_scale, float)
        self.queue = [(a, s * L) for a in self.axes for L in cfg.levels for s in (1.0, -1.0)]
        self.brake_sp = None
        self.bad = False
        self.k = 0
        self.state = 'position'
        self.t_state = 0.0
        self.sp = None
        self.run_rec = []
        self.runs = []                    # dict(axis, level, v_ss, steady, arena, t, v)
        self.done = False

    # ----------------------------------------------------------------------------------------- geometry
    def _line(self, axis, sgn):
        """Start pose (odom frame) of a run on ``axis`` in direction sgn: heading 0 (x along the pool's x)."""
        m = self.cfg.wall_margin
        p = np.array([self.c[0], self.c[1], self.z0])
        if axis == 'surge':
            p[0] = self.lo[0] + m if sgn > 0 else self.hi[0] - m
        elif axis == 'sway':
            p[1] = self.lo[1] + m if sgn > 0 else self.hi[1] - m
        elif axis == 'heave':
            p[2] = self.zlo if sgn > 0 else self.zhi
        return p, np.zeros(3)

    def _room(self, axis, sgn, od):
        """Distance (odometry frame) to the wall along the current horizontal direction of travel (to the nearest
        wall when nearly still); heave: to the depth limit in the commanded direction."""
        p = np.asarray(od['pos'], float)
        if axis == 'heave':
            return (self.zhi + 0.4 - p[2]) if sgn > 0 else (p[2] - self.zlo + 0.4)
        near = min(p[0] - self.lo[0], self.hi[0] - p[0], p[1] - self.lo[1], self.hi[1] - p[1])
        vw = rpy_to_R(od['rpy']) @ np.asarray(od['lin'], float)
        sp = np.hypot(vw[0], vw[1])
        if sp < 0.1:
            return near
        d = vw[:2] / sp
        ts = [((self.hi[k] if d[k] > 0 else self.lo[k]) - p[k]) / d[k] for k in range(2) if abs(d[k]) > 1e-6]
        return max(min(ts), 0.0)

    def _speed(self, axis, od):
        """Translational speed the stopping margin is computed for: vertical for heave, horizontal otherwise (a yaw
        run's margin covers the drift while spinning, not the yaw rate)."""
        if axis == 'heave':
            return abs(float(od['lin'][2]))
        vw = rpy_to_R(od['rpy']) @ np.asarray(od['lin'], float)
        return float(np.hypot(vw[0], vw[1]))

    def _vel(self, axis, od):
        i = AXIS[axis]
        return float(od['lin'][i]) if i < 3 else float(od['ang'][2])

    # --------------------------------------------------------------------------------------------- program
    def fn(self, t, ctx):
        od = ctx.od
        allax = tuple(self.card.axes)
        if od is None or self.done:
            if self.done:
                ctx.stop = True
            return O.Request(sp=self._hold_here(od), axes=allax) if od is not None else O.Request(e=np.zeros(6))
        if self.k >= len(self.queue):
            self.done = True
            ctx.stop = True
            return O.Request(e=np.zeros(6))
        axis, L = self.queue[self.k]
        sgn = np.sign(L)
        if self.state == 'brake':                      # stop where we are before repositioning
            slow = np.linalg.norm(od['lin']) < 0.08 and abs(od['ang'][2]) < 0.08
            if (slow and t - self.t_state > 1.0) or t - self.t_state > 10.0:
                self.state = 'position'
            return O.Request(sp=self.brake_sp, axes=allax)
        if self.state == 'position':
            if self.sp is None:
                p, r = self._line(axis, sgn)
                self.sp = dict(pos=p, rpy=r, lin=np.zeros(3), ang=np.zeros(3))
                self.t_state = t
            err = np.linalg.norm(np.asarray(od['pos'])[:3 if self.sub else 2] - self.sp['pos'][:3 if self.sub else 2])
            ey = abs(wrap(od['rpy'][2] - self.sp['rpy'][2]))
            slow = np.linalg.norm(od['lin']) < 0.05 and abs(od['ang'][2]) < 0.05
            el = t - self.t_state
            if (err < self.cfg.pos_tol and ey < 0.1 and slow and el > self.cfg.settle_s) or el > self.cfg.max_pos_s:
                self.state, self.t_state, self.run_rec = 'run', t, []
                self.run_sp = dict(self.sp)
            return O.Request(sp=self.sp, axes=allax)
        # run: open loop on the axis, the team's controller on the others
        el = t - self.t_state
        v = self._vel(axis, od)
        self.run_rec.append((el, v))
        e = np.zeros(6)
        e[AXIS[axis]] = L
        others = tuple(a for a in allax if a != CARD_AX[axis])
        room = self._room(axis, sgn, od)
        vt = self._speed(axis, od)                  # translational speed towards the wall (m/s; yaw runs: drift)
        arena = room < self.cfg.stop_margin + vt * 1.0 + vt * vt / (2 * self.cfg.brake_acc)
        steady = False
        if AXIS[axis] < 3 and abs(wrap(od['rpy'][2] - self.run_sp['rpy'][2])) > self.cfg.max_yaw_err:
            self.bad = True                         # not a single-DOF run any more (heading hold lost)
        if el > self.cfg.min_run:
            rec = np.array(self.run_rec)
            w = rec[rec[:, 0] > el - self.cfg.steady_win, 1]
            vm = np.mean(np.abs(w))
            steady = vm > 0.01 and (w.max() - w.min()) < self.cfg.steady_tol * max(vm, 0.05) + 0.004
        if steady or arena or self.bad or el > self.cfg.max_run:
            rec = np.array(self.run_rec)
            v_ss = float(np.mean(rec[rec[:, 0] > el - 1.0, 1]))
            ok = bool(steady and not arena and not self.bad)
            self.runs.append(dict(axis=axis, level=float(L), v_ss=v_ss, steady=ok,
                                  arena=bool(arena and not steady), bad=self.bad, t=rec[:, 0].copy(),
                                  v=rec[:, 1].copy(), t_end=float(el)))
            self.bad = False
            self.k += 1
            self.state, self.sp, self.t_state = 'brake', None, t
            self.brake_sp = self._hold_here(od)
        return O.Request(e=e, sp=self.run_sp, axes=others)

    def _hold_here(self, od):
        return dict(pos=np.asarray(od['pos'], float), rpy=np.asarray(od['rpy'], float), lin=np.zeros(3),
                    ang=np.zeros(3))

    # ----------------------------------------------------------------------------------------------- fit
    def model(self):
        from hydroid.model.physical import ADDED
        spec = self.spec
        nom = MM.nominal_model(spec)
        masses, d1, d2 = {}, {}, {}
        rest = nom.rest.copy()
        report = {}
        for axis in self.axes:
            i = AXIS[axis]
            R = [r for r in self.runs if r['axis'] == axis]
            ok = [r for r in R if r['steady']]
            report[axis] = dict(runs=len(R), steady=len(ok), arena=[r['level'] for r in R if r['arena']],
                                lost_heading=[r['level'] for r in R if r.get('bad')],
                                levels_done=sorted({abs(r['level']) for r in R}))
            tau = np.array([r['level'] * self.scale[i] for r in ok])
            v = np.array([r['v_ss'] for r in ok])
            if len(ok) >= 2 and np.ptp(np.abs(v)) > 1e-3:
                cols = [v, v * np.abs(v)] + ([np.ones_like(v)] if axis == 'heave' else [])
                X = np.column_stack(cols)
                from scipy.optimize import lsq_linear
                lb = [0.0, 0.0] + ([-np.inf] if axis == 'heave' else [])
                ub = [np.inf, np.inf] + ([np.inf] if axis == 'heave' else [])
                sol = lsq_linear(X, tau, bounds=(lb, ub)).x
                d1[i], d2[i] = float(sol[0]), float(sol[1])
                if axis == 'heave':
                    rest[0] = -float(sol[2])         # tau + (W - B) = D(v): offset column = -(W - B)
            else:
                d1[i], d2[i] = float(nom.D1[i]), float(nom.D2[i])
                report[axis]['drag'] = 'nominal (no steady runs)'
            # added mass: step-response rise
            ms = []
            for r in ok:
                tt, vv = r['t'], r['v']
                sel = tt <= self.cfg.rise_s
                if sel.sum() < 10:
                    continue
                f = r['level'] * self.scale[i] + (rest[0] if axis == 'heave' else 0.0)
                ms.append(_rise_mass(tt[sel], vv[sel], f, d1[i], d2[i]))
            ms = [m for m in ms if np.isfinite(m)]
            if ms:
                masses[i] = float(np.median(ms))
            else:
                I = np.diag(spec.inertia)
                fr = dict(zip((0, 1, 5, 2), ADDED['submerged' if self.sub else 'surface']))
                rigid = spec.mass if i < 3 else I[2]
                masses[i] = float(rigid * (1 + fr.get(i, 0.5)))
                report[axis]['mass'] = 'rule of thumb'
        m = MM.diagonal(spec, 'field', masses, d1, d2, dofs=tuple(sorted(AXIS[a] for a in self.axes)), rest=rest,
                        delay=0.0, lag=0.0, base=nom,
                        thr=MM.stack_thrusters(spec, self.pub['pmap']))
        m.info.update(report=report, n_runs=len(self.runs), complete=self.k >= len(self.queue))
        return m


def _rise_mass(t, v, f, d1, d2):
    """m minimising the squared error of the simulated step response v(t) (from the first sample) to the record."""
    def sim(m):
        out = np.empty_like(v)
        x = v[0]
        out[0] = x
        for k in range(1, len(t)):
            dt = t[k] - t[k - 1]
            x = (x + dt * f / m) / (1.0 + dt * (d1 + d2 * abs(x)) / m)     # semi-implicit: stable for any m
            out[k] = x
        return out
    grid = np.exp(np.linspace(np.log(0.01), np.log(1000.0), 160))
    err = [np.mean((sim(m) - v) ** 2) for m in grid]
    k = int(np.argmin(err))
    return float(grid[k]) if 0 < k < len(grid) - 1 else np.nan


def identify(pool, cfg: Config):
    fp = FieldProtocol(pool.public, cfg)
    seg = O.Segment('field_protocol', pool.remaining, fp.fn, dict(kind='field', closed=True))
    pool.run([seg], 'field_protocol')
    m = fp.model()
    m.info['pool_s'] = pool.used
    return m
