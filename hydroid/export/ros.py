"""A card as a ROS 2 parameter file, so any node can take hydroid's model and corrections with ``--params-file``.

    /**:
      ros__parameters:
        hydroid:
          schema, vehicle, date, plan, version, frame ('FLU'), axes ...
          model.*         masses, damping, speed terms, bias force, thruster gains or body gains, CG offset, delay,
                          lag, vertical
          corrections.*   gated corrections only: decoupling, trim effort, bias velocity, speed curves, vertical
          gate.*          the export gate's verdict per correction
          corrections.withheld, corrections.notes

Frames are ROS's (REP-103, body FLU), converted by hydroid.frames. Values are ROS-parameter types only: doubles,
integers, strings, bools and flat arrays of one of them. A matrix is written row-major with ``<key>_shape``; a value
with a 90 % interval has ``<key>_ci90_lo`` and ``<key>_ci90_hi`` beside it (the card's sampled interval when it has
one, else mean +- 1.645 sd of the posterior, which is already scaled to cover model-form error). Non-finite numbers
are left out. A correction the export gate withheld is never written; ``corrections.withheld`` names it.
"""
from __future__ import annotations

import math
import os

import numpy as np

from .. import frames as F, yamlio as Y

Z90 = 1.6448536269514722
AXES6 = ['surge', 'sway', 'heave', 'roll', 'pitch', 'yaw']
PLANAR3 = ['surge', 'sway', 'yaw']


def _num(x):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    x = float(x)
    return x if math.isfinite(x) else None


def _vec(v):
    """A flat array of doubles, or None when any entry is missing or not finite."""
    try:
        a = np.asarray(v, float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if not a.size or not np.all(np.isfinite(a)):
        return None
    return [float(x) for x in a]


class _Params:
    def __init__(self):
        self.root = {}

    def put(self, key, value, ci=None):
        """``key`` dotted under hydroid.; ``value`` a scalar, string, bool, vector or matrix; ``ci`` (lo, hi)."""
        if value is None:
            return
        if isinstance(value, str):
            v = value
        elif isinstance(value, (list, tuple)) and value and all(isinstance(s, str) for s in value):
            v = list(value)
        elif np.ndim(value) == 0:
            v = _num(value)
        else:
            a = np.asarray(value, float)
            v = _vec(a)
            if v is not None and a.ndim > 1:
                self._set(key + '_shape', [int(n) for n in a.shape])
        if v is None:
            return
        self._set(key, v)
        if ci is not None:
            if isinstance(v, list):
                lo, hi = _vec(ci[0]), _vec(ci[1])
            else:
                lo, hi = (_num(np.asarray(c, float).reshape(-1)[0]) for c in ci)
            if lo is not None and hi is not None:
                self._set(key + '_ci90_lo', lo)
                self._set(key + '_ci90_hi', hi)

    def _set(self, key, v):
        d = self.root
        parts = key.split('.')
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v


def _posterior(card):
    p = card.get('posterior') or {}
    return {n: (float(m), float(s)) for n, m, s in zip(p.get('names') or [], p.get('mean') or [], p.get('sd') or [])}


def _gauss(post, names, sign=1.0, flip=None):
    """Gaussian 90 % interval (mean +- 1.645 sd) of posterior entries; None unless every name is there."""
    if not names or not all(n in post for n in names):
        return None
    m = sign * np.array([post[n][0] for n in names])
    s = np.array([post[n][1] for n in names])
    lo, hi = m - Z90 * s, m + Z90 * s
    return (lo, hi) if flip is None else F.interval(lo, hi, flip)


def _ci(card, key, flip=None):
    c = (card.get('ci90') or {}).get(key)
    if not c:
        return None
    lo, hi = np.asarray(c['lo'], float), np.asarray(c['hi'], float)
    return (lo, hi) if flip is None else F.interval(lo, hi, flip)


def params(card):
    """The parameter tree (dict) under ``/**: ros__parameters:``."""
    P = _Params()
    post = _posterior(card)
    fit, model, corr = card['fit'], card['model'], card['corrections']
    P.put('schema', 'hydroid.params/1')
    for k in ('vehicle', 'date', 'plan'):
        P.put(k, str(card.get(k) or ''))
    P.put('version', str(card.get('hydroid') or ''))
    P.put('frame', 'FLU')
    P.put('axes6', AXES6)
    P.put('axes3', PLANAR3)
    # ------------------------------------------------------------------ model
    P.put('model.actuator', str(fit['actuator']))
    P.put('model.delay_s', fit.get('delay_s'))
    P.put('model.lag_s', fit.get('lag_s'))
    P.put('model.samples', fit.get('samples'))
    P.put('model.mass', model['mass'], _gauss(post, ['M0', 'M1', 'M2']))
    P.put('model.damping_linear', model['damping_linear'], _gauss(post, ['th0_u', 'th1_v', 'th2_r'], -1.0))
    P.put('model.damping_quadratic', model['damping_quadratic'],
          _gauss(post, ['th0_u|u|', 'th1_v|v|', 'th2_r|r|'], -1.0))
    # speed-dependent sway-yaw terms (force -= Dx u v or Dx u r): Y, v, N and r all flip from FRD to FLU, so every
    # Dx keeps its value and sign
    for k, th in (('Dx_Yuv', 'th1_uv'), ('Dx_Yur', 'th1_ur'), ('Dx_Nuv', 'th2_uv'), ('Dx_Nur', 'th2_ur')):
        if k in (model.get('speed_terms') or {}):
            P.put(f'model.speed_terms.{k}', model['speed_terms'][k], _gauss(post, [th], -1.0))
    if model.get('bias_force') is not None:
        P.put('model.bias_force', F.planar(model['bias_force']),
              _ci(card, 'bias_force', F.PLANAR) or _gauss(post, ['b0', 'b1', 'b2'], flip=F.PLANAR))
    thr = model.get('thrusters')
    if thr:
        names = list(thr)
        P.put('model.thruster_names', names)
        shared = 'kf' in post
        for k in ('kf', 'kr'):
            ns = [k] * len(names) if shared else [f'{k}{j}' for j in range(len(names))]
            P.put(f'model.thruster_{k}', [thr[n][k] for n in names], _gauss(post, ns))
    cg = model.get('cg_offset_m')
    if cg is not None and all(x is not None for x in cg):
        flu = F.vec([cg[0], cg[1], 0.0])[:2]
        P.put('model.cg_offset_m', flu, _gauss(post, ['cgx', 'cgy'], flip=F.FLIP3[:2]))
    if model.get('body_gain_positive') is not None:
        Gp, Gn = F.split_pair(model['body_gain_positive'], model['body_gain_negative'])
        P.put('model.body_gain_positive', Gp)
        P.put('model.body_gain_negative', Gn)
    v = model.get('vertical')
    if v:
        P.put('model.vertical.heave_mass', v['heave_mass'], _gauss(post, ['Mw']))
        P.put('model.vertical.heave_damping', v['heave_damping'], _gauss(post, ['dw1', 'dw2'], -1.0))
        P.put('model.vertical.net_buoyancy_N', v['net_buoyancy_N'], _gauss(post, ['fnet']))
        for ax, pre, sg in (('roll', 'p', 1.0), ('pitch', 'q', -1.0)):     # a pitch moment flips with the frame
            r = v[ax]
            P.put(f'model.vertical.{ax}_inertia', r['inertia'], _gauss(post, ['I' + pre]))
            P.put(f'model.vertical.{ax}_damping', r['damping'], _gauss(post, [f'd{pre}1'], -1.0))
            P.put(f'model.vertical.{ax}_restoring', r['restoring'], _gauss(post, ['k' + pre]))
            P.put(f'model.vertical.{ax}_offset_moment', sg * r['offset'],
                  _gauss(post, [f'off_{ax}'], flip=np.array([sg])))
    # ------------------------------------------------------------------ corrections (gated)
    gate = corr.get('gate') or {}
    withheld = [k for k, g in gate.items() if not g.get('kept')]
    P.put('corrections.gain_source', str(corr.get('gain_source') or ''))
    C, Cn = corr.get('decoupling'), corr.get('decoupling_negative')
    if C is not None and 'decoupling' not in withheld:
        if np.allclose(C, np.eye(6)) and np.allclose(Cn, np.eye(6)):
            withheld.append('decoupling')                      # not derived (the notes say why)
        else:
            Cf, Cnf = F.split_pair(C, Cn)
            P.put('corrections.decoupling', Cf)
            P.put('corrections.decoupling_negative', Cnf)
    te = corr.get('trim_effort')
    if te is not None and 'trim' not in withheld:
        if np.any(np.asarray(te, float) != 0):
            P.put('corrections.trim_effort', F.six(te), _ci(card, 'trim_effort', F.FLIP6))
        else:
            withheld.append('trim')
    if corr.get('bias_velocity') is not None:
        P.put('corrections.bias_velocity', F.planar(corr['bias_velocity']), _ci(card, 'bias_velocity', F.PLANAR))
    cg = corr.get('cg_offset')
    if cg is not None and _vec(cg) is not None:
        P.put('corrections.cg_offset_m', F.vec([cg[0], cg[1], 0.0])[:2], _ci(card, 'cg_offset', F.FLIP3[:2]))
    for name, g in (corr.get('thruster_gain_relative') or {}).items():
        P.put(f'corrections.thruster_gain_relative.{name}', g)
    for k, c in sorted((corr.get('speed') or {}).items()):
        i = PLANAR3.index(k[:-1])
        flu = F.signed_axis(k, F.PLANAR[i])
        key = f'corrections.speed.{flu[:-1]}_{"pos" if flu[-1] == "+" else "neg"}'
        for f in ('effort', 'speed', 'vmax', 't95', 'accel'):
            P.put(f'{key}.{f}', c.get(f))
    vc = corr.get('vertical') or {}
    if vc:
        ci = _ci(card, 'vertical', np.array([1.0, 1.0, -1.0]))     # (net buoyancy, roll0, pitch0)
        P.put('corrections.vertical.net_buoyancy_N', vc.get('net_buoyancy_N'), ci and (ci[0][0], ci[1][0]))
        P.put('corrections.vertical.ballast_g', vc.get('ballast_g'))
        P.put('corrections.vertical.roll0_deg', vc.get('roll0_deg'), ci and (ci[0][1], ci[1][1]))
        if vc.get('pitch0_deg') is not None:
            P.put('corrections.vertical.pitch0_deg', -vc['pitch0_deg'], ci and (ci[0][2], ci[1][2]))
        P.put('corrections.vertical.roll_moment_Nm', vc.get('roll_moment_Nm'))
        if vc.get('pitch_moment_Nm') is not None:
            P.put('corrections.vertical.pitch_moment_Nm', -vc['pitch_moment_Nm'])
        if vc.get('hold_effort') is not None:
            P.put('corrections.vertical.hold_effort', -vc['hold_effort'])          # heave effort: FLU z is up
    if withheld:
        P.put('corrections.withheld', sorted(set(withheld)))
    if corr.get('notes'):
        P.put('corrections.notes', [str(n) for n in corr['notes']])
    for k, g in gate.items():
        for f, x in g.items():
            P.put(f'gate.{k}.{f}', str(x) if isinstance(x, str) else x)
    return {'hydroid': P.root}


def document(card):
    return {'/**': {'ros__parameters': params(card)}}


# ---------------------------------------------------------------------------------------------- exporter (registry)
NAME = 'ros'
SUMMARY = 'Write a card as a ROS 2 parameter file (model, gated corrections, 90 % intervals) for any node.'
DETAILS = ('<vehicle>.hydroid.params.yaml under /**: ros__parameters, so any node takes it with --params-file: '
           'hydroid.model.*, hydroid.corrections.* and hydroid.gate.*, in FLU (REP-103). Matrices row-major with a '
           '_shape param; intervals as _ci90_lo/_ci90_hi. Corrections the export gate withheld are not written.')
PARAMS = [dict(name='card', type='path', description='The card to export, e.g. card.yaml.'),
          dict(name='--out', type='path', default='', required=False,
               description='Folder to write into (default: beside the card), e.g. ~/my_ws/src/my_pkg/config.')]
EXAMPLES = ['hydroid export ros card.yaml',
            'ros2 run my_pkg my_node --ros-args --params-file my_boat.hydroid.params.yaml']
NEXT = 'ros2 run PKG NODE --ros-args --params-file {path}'


def write(card, spec, out_dir, say=None, **_):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'{card.get("vehicle") or spec.name}.hydroid.params.yaml')
    doc = document(card)
    with open(path, 'w') as f:
        f.write(f'# hydroid {card.get("hydroid", "")} parameters for {card.get("vehicle")} ({card.get("date", "")}), '
                'generated by hydroid export ros. FLU (REP-103).\n'
                '# Corrections the export gate withheld are not written (hydroid.corrections.withheld).\n')
        f.write(Y.dump(doc))
    for n in (doc['/**']['ros__parameters']['hydroid'].get('corrections', {}).get('withheld') or []):
        (say or (lambda s: None))(f'withheld (not written): {n}')
    return [path]
