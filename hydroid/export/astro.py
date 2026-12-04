"""Corrections as an astro result file, so ``astro apply PATH`` writes them into a vehicle's hardware config
exactly like the astro ladder's own results (same layout: test, type, status, summary, upstream, changes).

Keys written (the mhseals_hardware characterization schema; frames converted from hydroid's FRD to the vehicle's
FLU: sway positive to port, yaw counter-clockwise):
  decoupling, decoupling_negative       3x3, row-major, composed with the matrices the data were taken through
                                        (C_new = C_current C), since hydroid saw the vehicle through them
  characterization.speed_curves.<axis><sign>   {d1, d2} with e|e| = d1 v + d2 v|v| (non-negative least squares)
  characterization.motion_limits.velocity.<axis>, .acceleration.<axis>, characterization.t95.<axis>
  characterization.mechanical_bias      {surge, sway, yaw} body velocity the bias alone causes (m/s, rad/s)
Axes the vehicle cannot push (a diff-thrust boat's sway) are left out and named in ``notes``.
"""
from __future__ import annotations

import datetime
import os

import numpy as np
from scipy.optimize import nnls

from .. import yamlio as Y

AXES3 = ('surge', 'sway', 'yaw')
IDX6 = (0, 1, 5)
FLIP = np.array([1.0, -1.0, -1.0])            # FRD <-> FLU on (surge, sway, yaw)


def _flu_matrices(Cp6, Cn6):
    """FRD sign-split decoupling (6x6) to FLU 3x3 pair. A FLU-positive command on a flipped axis is FRD-negative,
    so its column comes from the other matrix."""
    Cp, Cn = Cp6[np.ix_(IDX6, IDX6)], Cn6[np.ix_(IDX6, IDX6)]
    out = {1: np.eye(3), -1: np.eye(3)}
    for s in (1, -1):
        for j in range(3):
            src = Cp if s * FLIP[j] > 0 else Cn
            out[s][:, j] = FLIP * src[:, j] * FLIP[j]
    return out[1], out[-1]


def _curve(effort, speed):
    e2 = np.asarray(effort) ** 2
    v = np.abs(np.asarray(speed))
    (d1, d2), _ = nnls(np.column_stack([v, v * v]), e2)
    return float(d1), float(d2)


def result(d, spec, current=None, current_negative=None, plan='hydroid', commit=''):
    """d: hydroid.export.derive output. current*: the vehicle's decoupling matrices when the data were taken
    (row-major 9 numbers or 3x3; identity when unknown)."""
    Cp, Cn = _flu_matrices(d['decoupling'], d['decoupling_negative'])
    Cc = np.eye(3) if current is None else np.asarray(current, float).reshape(3, 3)
    Ccn = Cc if current_negative is None else np.asarray(current_negative, float).reshape(3, 3)
    newp, newn = Cc @ Cp, Ccn @ Cn
    axes = [a for a in AXES3 if a in spec.axes()]
    changes, notes = [], []
    notes += list(d.get('notes') or [])
    identity = np.allclose(d['decoupling'], np.eye(6)) and np.allclose(d['decoupling_negative'], np.eye(6))
    if set(axes) == set(AXES3) and not identity:
        changes += [dict(key='decoupling', value=[round(float(x), 5) for x in newp.reshape(-1)]),
                    dict(key='decoupling_negative', value=[round(float(x), 5) for x in newn.reshape(-1)])]
    elif set(axes) != set(AXES3):
        notes.append(f'decoupling not written: the vehicle cannot push {", ".join(set(AXES3) - set(axes))} '
                     'on its own (the mhseals mixer expects three actuated axes)')
    vel, acc, t95 = {}, {}, {}
    for a in axes:
        j = AXES3.index(a)
        for flu_sign in ('+', '-'):
            frd = ('+' if (flu_sign == '+') == (FLIP[j] > 0) else '-')
            c = d['speed'].get(a + frd)
            if not c:
                continue
            d1, d2 = _curve(c['effort'], c['speed'])
            changes.append(dict(key=f'characterization.speed_curves.{a}{flu_sign}', value=dict(d1=round(d1, 5),
                                                                                               d2=round(d2, 5))))
            vel[a] = min(vel.get(a, np.inf), abs(c['vmax']))
            acc[a] = min(acc.get(a, np.inf), c['accel'])
            t95[a] = max(t95.get(a, 0.0), c['t95'])
    for a in axes:
        if a in vel:
            changes += [dict(key=f'characterization.motion_limits.velocity.{a}', value=round(float(vel[a]), 4)),
                        dict(key=f'characterization.motion_limits.acceleration.{a}', value=round(float(acc[a]), 4)),
                        dict(key=f'characterization.t95.{a}', value=round(float(t95[a]), 3))]
    if set(axes) != set(AXES3):
        notes.append('mhseals calibrated_velocity_controller refuses to start without a velocity limit on every axis')
    bv = FLIP * np.asarray(d['bias_velocity'], float)
    changes.append(dict(key='characterization.mechanical_bias',
                        value={a: round(float(bv[i]), 5) for i, a in enumerate(AXES3)}))
    cg = d.get('cg_offset')
    summary = (f'hydroid {plan}: gains from {d["gain_source"]}; trim effort '
               f'{np.round(d["trim_effort"][list(IDX6)], 3).tolist()}; bias velocity {np.round(bv, 3).tolist()}'
               + (f'; push line {cg[1] * 100:+.1f} cm off the CG (FRD y)' if cg is not None and np.isfinite(cg[1])
                  else ''))
    return dict(test=f'hydroid-{plan}', type='hydroid', layer='L3+L4 hydroid characterization', status='done',
                summary=summary, software=dict(hydroid=commit),
                upstream=dict(decoupling=[float(x) for x in Cc.reshape(-1)],
                              decoupling_negative=[float(x) for x in Ccn.reshape(-1)]),
                changes=changes, notes=notes)


def write(res, data_root=None, now=None):
    """Write under <data_root>/<date>/results/ (data_root: $ASTRO_DATA, else ~/.local/share/hydroid)."""
    now = now or datetime.datetime.now()
    root = os.path.expanduser(data_root or os.environ.get('ASTRO_DATA') or '~/.local/share/hydroid')
    d = os.path.join(root, f'{now:%Y-%m-%d}', 'results')
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f'{res["test"]}-{now:%H%M%S}.yaml')
    with open(path, 'w') as f:
        f.write(Y.dump(res))
    return path
