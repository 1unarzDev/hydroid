"""Does each thruster push the way the description says? Checked from per-thruster pulses before any fit trusts it.

Two independent questions per thruster:

  readback  When hydroid commands thruster j alone (thrust-intent space, ``io.thrusters_out``), does the per-thruster
            readback (``io.thrusters``) move the same way? A mismatch means ``io.thrusters.reversed`` disagrees with
            the stack's net wiring flip (its driver's reversed list and any pin-level invert), so every readback
            sample of that thruster has the wrong sign.
  thrust    Does the vehicle accelerate the way the description's axis predicts? Over the pulse samples, the measured
            acceleration minus what the prior model gives without that thruster (damping, Coriolis, current,
            restoring) is regressed on the acceleration the thruster should give per unit gain. The gain g (1 = as
            described) and its z = g / sd decide: z > +z_min ok, z < -z_min reversed, else inconclusive.

A reversed thruster cannot be fitted honestly (the gains would come out negative and the card would call it weak),
so ``hydroid run``/``fit`` stop and print the line to change; ``hydroid check --spin`` runs only this check.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from ..io.pwm import PwmMap
from ..model import planar as P
from ..model.physical import nominal
from . import dataset as D

Z_MIN = 3.0


@dataclass
class SignResult:
    index: int
    name: str
    readback: str                 # ok | flipped | unknown (no readback, or no pulse of this thruster)
    thrust: str                   # ok | reversed | inconclusive | unknown (no pulse of this thruster)
    gain: float = float('nan')    # measured / described push (1 = as described)
    z: float = float('nan')
    samples: int = 0
    fix: Optional[str] = None

    @property
    def bad(self):
        return self.readback == 'flipped' or self.thrust == 'reversed'


def _pulse_mask(ds, segs, j):
    ids = [s['id'] for s in (segs or []) if s.get('space') == 'thrusters' and s.get('thruster') == j]
    return np.isin(ds.seg, ids) & ds.valid if ids else np.zeros(len(ds), bool)


def check_signs(log, spec, z_min=Z_MIN) -> List[SignResult]:
    """One SignResult per thruster from the per-thruster pulses in ``log`` (hydroid runner segments)."""
    segs = log.meta.get('segments')
    if 'thrusters_cmd' not in log or not any(s.get('space') == 'thrusters' for s in (segs or [])):
        return [SignResult(j, t.name, 'unknown', 'unknown') for j, t in enumerate(spec.thrusters)]
    ds = D.build(log)
    cmd = log.interp('thrusters_cmd', 'a', ds.t, hold=True)
    ph = nominal(spec)
    thr = ph.thr
    cur = D.current_from_still(ds)
    rows = 3
    vert = ph.vertical is not None and ds.vert is not None
    if vert:
        rows = 6
    # measured acceleration and what the prior gives with no thrust at all
    y = np.zeros((len(ds), rows))
    y[:, :3] = ds.nud
    th = ph.theta()
    for i in range(len(ds)):
        y[i, :3] -= P.accel(ph.M, th, ds.nu[i], ds.psi[i], np.zeros(3), np.zeros(3), cur)
    if vert:
        v, V = ph.vertical, ds.vert
        wd, pd, qd = v.accel(V['w'], V['phi'], V['theta'], V['p'], V['q'], 0.0, 0.0, 0.0)
        y[:, 3:] = np.column_stack([V['wd'] - wd, V['pd'] - pd, V['qd'] - qd])
    rev = PwmMap.of(spec.io.get('thrusters'), spec.n).reversed
    out = []
    for j, t in enumerate(spec.thrusters):
        m = _pulse_mask(ds, segs, j)
        r = SignResult(j, t.name, 'unknown', 'unknown', samples=int(m.sum()))
        if m.sum() < 10:
            out.append(r)
            continue
        cj = np.nan_to_num(cmd[:, j])
        # readback: same sign as the command?
        if ds.thr is not None:
            on = m & (np.abs(cj) > 0.05)
            if on.sum() >= 5:
                s = float(np.sum(cj[on] * ds.thr[on, j]) / np.sum(cj[on] ** 2))
                r.readback = 'flipped' if s < -0.5 else ('ok' if s > 0.5 else 'unknown')
        # thrust: regress y on the acceleration this thruster should give per unit gain (commands as described)
        a = np.zeros((len(ds), spec.n))
        a[:, j] = cj
        if ds.steer is not None and j in thr.steered:                   # a steered thruster along its measured angle
            w6 = np.array([thr.wrench(a[i], ds.steer[i]) for i in range(len(ds))])
        else:
            w6 = np.outer(thr.thrust(a)[:, j], thr.A[:, j])             # (N, 6) body wrench, FRD
        x = np.zeros((len(ds), rows))
        x[:, :3] = np.linalg.solve(ph.M, w6[:, [0, 1, 5]].T).T
        if vert:
            v = ph.vertical
            x[:, 3:] = w6[:, 2:5] / np.array([v.m_w, v.I_p, v.I_q])
        x = ds.smooth(x)                                                # filtered like the measured side
        xm, ym = x[m], y[m]
        # only the axes this thruster pushes (an axis it barely touches adds nothing but noise to the regression)
        sig = np.sqrt(np.mean(xm ** 2, axis=0))
        pushed = sig >= 0.2 * sig.max() if sig.max() > 0 else np.ones(len(sig), bool)
        xm, ym = xm[:, pushed], ym[:, pushed]
        scale = np.maximum(np.std(ym, axis=0), 1e-9)                    # rows on a common scale
        xs, ys = (xm / scale).ravel(), (ym / scale).ravel()
        sxx = float(xs @ xs)
        if sxx < 1e-12:
            r.thrust = 'inconclusive'
            out.append(r)
            continue
        g = float(xs @ ys) / sxx
        res = ys - g * xs
        sd = float(np.std(res)) / np.sqrt(sxx) * np.sqrt(max(ds.win, 1))   # smoothed residuals are correlated
        r.gain, r.z = g, g / max(sd, 1e-12)
        r.thrust = 'ok' if r.z > z_min else ('reversed' if r.z < -z_min else 'inconclusive')
        r.fix = _fix(r, spec, rev)
        out.append(r)
    return out


def _fix(r, spec, rev):
    if r.readback == 'flipped':
        new = list(rev or [False] * spec.n)
        new[r.index] = not new[r.index]
        return (f'{r.name}: the readback runs opposite to the command; in the vehicle file set '
                f'io.thrusters.reversed: [{", ".join(str(x).lower() for x in new)}]')
    if r.thrust == 'reversed':
        ax = -np.asarray(spec.thrusters[r.index].dir)
        return (f'{r.name}: pushes the opposite way to the description (measured {r.gain:+.2f} x the described push, '
                f'z {r.z:+.1f}). If the thruster is wired backwards, flip it in the stack (the driver\'s reversed '
                f'flag for thruster {r.index}); if the description is wrong (propeller handedness or mounting), '
                f'negate its axis in the vehicle file (thrusters.per.{r.name}.axis), so a positive command pushes FRD '
                f'[{", ".join(f"{v:+.3g}" for v in ax)}]')
    if r.thrust == 'inconclusive':
        return f'{r.name}: too little motion to tell its direction (z {r.z:+.1f}); run longer or stronger pulses'
    return None


class SignError(ValueError):
    """A thruster pushes, or reads back, the other way to the description; the message says what to change."""

    def __init__(self, results):
        self.results = results
        super().__init__('\n'.join(r.fix for r in results if r.bad))


def require(log, spec, z_min=Z_MIN):
    """check_signs, raising SignError when any thruster is reversed or reads back flipped."""
    res = check_signs(log, spec, z_min)
    if any(r.bad for r in res):
        raise SignError(res)
    return res


def words(results):
    """Plain lines for the terminal."""
    out = []
    for r in results:
        if r.thrust == 'unknown' and r.readback == 'unknown':
            out.append(f'{r.name}: not pulsed alone (no sign check)')
        elif not r.bad and r.thrust == 'ok':
            out.append(f'{r.name}: pushes as described ({r.gain:.2f} x, z {r.z:+.1f}); readback {r.readback}')
        else:
            out.append(r.fix or f'{r.name}: {r.thrust}, readback {r.readback}')
    return out
