"""A card as crane's vehicle card (``crane.vehicle/1``): a simulator model, not a correction (no correction is
written, so nothing the export gate withheld can leak in). One writer for boats and subs; crane's T1 and T2 both read
it (crane/card/schema.py, Docs/VehicleCard.md).

Every number is cited ``{value, source, location}``: ``hydroid-card-<sha>`` with the card key for what the card
identified, ``hydroid-description`` for the vehicle file and URDF, ``hydroid-prior`` for rules of thumb. The same
status (identified / provisional / prior) is listed per parameter in ``provenance.parameters``.

  rigid          mass and full inertia from the description (hydroid identifies effective masses); rG the identified
                 CG offset (x, y) from the description's CG, which is the card's body origin; maxStep from the
                 identified damping's stiffness (crane substeps by it)
  hydrostatics   subs: buoyancy from the identified net buoyancy, rB from the identified restoring and trim offsets;
                 boats: a nominal thruster submersion depth (prior)
  addedMass      identified effective mass minus the description's rigid mass, per axis; vr (m26) when fitted
  damping        identified linear / quadratic (hydroid's is symmetric: one number per axis); a boat's heave, roll
                 and pitch from a rough prior; speedTerms (Yuv, Yur, Nuv, Nur: force -= value u v / u r, on top of
                 the Coriolis/Munk forces of the total masses) when the card has them
  bias           the identified constant body force (X, Y) and yaw moment
  thrusters      pose and direction from the description, gains identified on a per-thruster fit (else the
                 description's), the description's table shape when it has one; lag and dead time fitted; the PWM map
                 of the readback (neutral, span, deadband in us). A thruster whose readback is reversed gets its
                 direction flipped and its gains swapped, so a pulse above neutral pushes the way it does on the water.
  validity       top speeds from the card's speed curves, else the prior's
"""
from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np

from .. import __version__
from ..io.pwm import PwmMap
from ..model.physical import G, SPEED

SCHEMA = 'crane.vehicle/1'
SUBMERSION = 0.08                              # m, prior thruster depth for a boat (the description has no waterline)
# prior vertical damping of a boat, per kg (heave) and per kg m^2 (roll, pitch): a rough rule
VERT_PER = dict(w=(5.0, 1.3), p=(14.0, 4.5), q=(14.0, 4.5))
DEFAULT_DT = 0.02
AX = ('u', 'v', 'r')


def card_hash(card, card_path=None):
    """sha256 of the card file (of its canonical JSON when there is no file)."""
    if card_path and os.path.exists(card_path):
        with open(card_path, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()
    return hashlib.sha256(json.dumps(card, sort_keys=True, default=str).encode()).hexdigest()


def _file_hash(path):
    try:
        with open(path, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return ''


class _Prov:
    """Per-parameter provenance rows (crane's {name, status, reason}): identified, provisional or prior."""

    def __init__(self):
        self.rows = []

    def add(self, name, status, reason):
        self.rows.append(dict(name=name, status=status, reason=reason))

    def names(self, status):
        return [r['name'] for r in self.rows if r['status'] == status]


def _gains(card, spec):
    """Per-thruster (kf, kr) and whether they were identified (a per-thruster fit) or the description's."""
    names = set((card.get('posterior') or {}).get('names') or [])
    thr = (card.get('model') or {}).get('thrusters')
    out = []
    for j, t in enumerate(spec.thrusters):
        if thr and t.name in thr and ({f'kf{j}', f'kr{j}'} <= names or {'kf', 'kr'} <= names):
            out.append((float(thr[t.name]['kf']), float(thr[t.name]['kr']), 'shared' if 'kf' in names else 'per'))
        else:
            out.append((float(t.kf), float(t.kr), None))
    return out


def _cg(card):
    names = set((card.get('posterior') or {}).get('names') or [])
    cg = (card.get('model') or {}).get('cg_offset_m')
    if cg is not None and {'cgx', 'cgy'} <= names and all(x is not None and math.isfinite(x) for x in cg):
        return float(cg[0]), float(cg[1])
    return None


def _top_speeds(card, spec):
    sp = (card.get('corrections') or {}).get('speed') or {}
    pr = dict(SPEED[spec.hull])
    pr.update(spec.prior or {})
    prior = dict(surge=float(pr['top_speed']), sway=0.6 * float(pr['top_speed']), yaw=float(pr['yaw_rate']))
    out, src = {}, {}
    for a in ('surge', 'sway', 'yaw'):
        v = [abs(sp[k]['vmax']) for k in (a + '+', a + '-') if k in sp and sp[k].get('vmax')]
        out[a], src[a] = (max(v), 'card') if v else (prior[a], 'prior')
    return out, src


def _pwm(spec):
    """(neutral, span, reversed[]) of the vehicle's per-thruster readback (1500 +- 400 us when unknown)."""
    m = PwmMap.of(spec.io.get('thrusters'), spec.n)
    return m.neutral, m.span, list(m.reversed)


def _max_step(meff, damp, env):
    """The largest step (a 5 ms grid, at least 5 ms, at most 20 ms) with dt J(1.5 v_max) / M_eff <= 0.5 on every
    planar axis: an implicit damping step stays stable beyond it but stops being accurate."""
    worst = 0.0
    for j, a in enumerate(AX):
        J = damp['linear'][a] + 2 * damp['quadratic'][a] * 1.5 * env[a]
        worst = max(worst, J / meff[j])
    dt = DEFAULT_DT
    while dt > 0.005 + 1e-12 and dt * worst > 0.5:
        dt = round(dt - 0.005, 3)
    return dt


def build(card, spec, card_path=None):
    """(crane.vehicle/1 document, provenance rows) for a card and its vehicle description."""
    prov = _Prov()
    sha = card_hash(card, card_path)
    CARD, DESC, PRIOR = f'hydroid-card-{sha[:12]}', 'hydroid-description', 'hydroid-prior'
    model, fit = card['model'], card['fit']
    post = set((card.get('posterior') or {}).get('names') or [])
    sub = spec.submerged
    v = model.get('vertical') or {}

    def cite(name, value, source, location, status=None, reason=''):
        if status:
            prov.add(name, status, reason or location)
        return dict(value=value, source=source, location=location)

    m, I = float(spec.mass), np.asarray(spec.inertia, float)
    rigid = dict(massKg=cite('massKg', m, DESC, 'hydroid.yaml / URDF: mass', 'prior',
                             'the vehicle description (hydroid identifies effective masses)'),
                 inertia=cite('inertia', I.tolist(), DESC, 'hydroid.yaml / URDF: inertia about the CG (FRD)', 'prior',
                              'the vehicle description; hydroid identifies effective inertias (see addedMass)'))
    cg = _cg(card)
    xg, yg = cg if cg is not None else (0.0, 0.0)
    rigid['rG'] = cite('rG', [xg, yg, 0.0], CARD if cg else PRIOR,
                       'model.cg_offset_m (x, y); z 0' if cg else 'CG at the description CG (needs a per-thruster fit)',
                       'identified' if cg else 'prior')
    # added mass: effective (identified) minus rigid
    Me = model['mass']

    def added(key, eff, rig, loc, ok):
        a = float(eff) - float(rig)
        st = ('identified' if a >= 0 else 'provisional') if ok else 'prior'
        return cite(f'addedMass.{key}', max(a, 0.0), CARD if ok else PRIOR,
                    f'{loc} - description rigid {rig:.6g}' + ('' if a >= 0 else ' (negative: clamped to 0)'), st)
    am = dict(u=added('u', Me[0], m, 'model.mass[0]', 'M0' in post),
              v=added('v', Me[1], m, 'model.mass[1]', 'M1' in post),
              r=added('r', Me[2], I[2, 2], 'model.mass[2]', 'M2' in post))
    if 'M26' in post:
        po = card['posterior']
        am['coupled'] = dict(vr=cite('addedMass.coupled.vr', float(po['mean'][po['names'].index('M26')]), CARD,
                                     'posterior M26 (sway-yaw added mass)', 'identified'))
    # damping (symmetric in hydroid: one number per axis)
    lin, quad = {}, {}
    planar = {'th0_u', 'th1_v', 'th2_r'} <= post

    def damp(table, key, value, loc, ok, src=None):
        st = ('identified' if value >= 0 else 'provisional') if ok else 'prior'
        return cite(f'damping.{table}.{key}', max(float(value), 0.0), src or (CARD if ok else PRIOR),
                    loc + ('' if value >= 0 else ' (negative: clamped to 0)'), st)
    for i, key in enumerate(AX):
        lin[key] = damp('linear', key, model['damping_linear'][i], f'model.damping_linear[{i}]', planar)
        quad[key] = damp('quadratic', key, model['damping_quadratic'][i], f'model.damping_quadratic[{i}]', planar)
    spd = {}
    for k, val in (model.get('speed_terms') or {}).items():
        th = {'Dx_Yuv': 'th1_uv', 'Dx_Yur': 'th1_ur', 'Dx_Nuv': 'th2_uv', 'Dx_Nur': 'th2_ur'}[k]
        ok = th in post or 'ca1' in post             # a body fit's Yur / Nuv come from its free Coriolis terms
        spd[k[3:]] = cite(f'damping.speedTerms.{k[3:]}', float(val), CARD if ok else PRIOR,
                          f'model.speed_terms.{k} (force -= value u v or u r, beyond the masses\' Coriolis/Munk)',
                          'identified' if ok else 'prior')
    if sub:
        hd = v.get('heave_damping', [0.0, 0.0])
        lin['w'] = damp('linear', 'w', hd[0], 'model.vertical.heave_damping[0]', 'dw1' in post)
        quad['w'] = damp('quadratic', 'w', hd[1], 'model.vertical.heave_damping[1]', 'dw2' in post)
        lin['p'] = damp('linear', 'p', v['roll']['damping'] if v else 0.0, 'model.vertical.roll.damping', 'dp1' in post)
        lin['q'] = damp('linear', 'q', v['pitch']['damping'] if v else 0.0, 'model.vertical.pitch.damping',
                        'dq1' in post)
        for key in ('p', 'q'):
            quad[key] = cite(f'damping.quadratic.{key}', 0.0, PRIOR, 'hydroid\'s roll/pitch model is linear in rate',
                             'prior')
        am['w'] = added('w', v.get('heave_mass', m), m, 'model.vertical.heave_mass', 'Mw' in post)
        am['p'] = added('p', v['roll']['inertia'] if v else I[0, 0], I[0, 0], 'model.vertical.roll.inertia',
                        'Ip' in post)
        am['q'] = added('q', v['pitch']['inertia'] if v else I[1, 1], I[1, 1], 'model.vertical.pitch.inertia',
                        'Iq' in post)
    else:
        for key, rig in (('w', m), ('p', I[0, 0]), ('q', I[1, 1])):
            k1, k2 = VERT_PER[key]
            lin[key] = cite(f'damping.linear.{key}', k1 * rig, PRIOR, f'{k1} x the rigid mass / inertia (rough rule)',
                            'prior', 'a boat\'s vertical channel is not identified')
            quad[key] = cite(f'damping.quadratic.{key}', k2 * rig, PRIOR, f'{k2} x the rigid mass / inertia', 'prior',
                             'a boat\'s vertical channel is not identified')
    # hydrostatics
    if sub:
        W = m * G
        vid = {'fnet', 'kp', 'kq', 'off_roll', 'off_pitch'} <= post
        F_net = float(v.get('net_buoyancy_N', 0.0))
        B = W - F_net
        if B <= 0:
            raise ValueError(f'net buoyancy {F_net:+.2f} N makes the buoyancy {B:.2f} N non-positive')
        k = 0.5 * (float(v['roll']['restoring']) + float(v['pitch']['restoring'])) if v else W * 0.02
        L0 = float(v['roll']['offset']) if v else 0.0
        M0 = float(v['pitch']['offset']) if v else 0.0
        # restoring at level: K = yg W - yb B, M = xb B - xg W, roll stiffness zg W - zb B (zg = 0)
        hyd = dict(buoyancyN=cite('buoyancyN', B, CARD if vid else PRIOR,
                                  'mass g - model.vertical.net_buoyancy_N' if vid else 'B = W (prior: neutral)',
                                  'identified' if vid else 'prior'),
                   rB=cite('rB', [(M0 + xg * W) / B, (yg * W - L0) / B, -k / B], CARD if vid else PRIOR,
                           'xb = (pitch.offset + xg W) / B, yb = (yg W - roll.offset) / B, zb = -mean(roll, pitch '
                           'restoring) / B' + ('' if vid else ' (prior: BG 0.02 m)'), 'identified' if vid else 'prior'),
                   gravity=cite('gravity', G, PRIOR, 'standard gravity (hydroid.model.physical.G)'))
    else:
        hyd = dict(submersionDepth=cite('submersionDepth', SUBMERSION, PRIOR, 'nominal thruster depth (m)', 'prior',
                                        'the description has no waterline'))
    # bias
    bias = None
    b = model.get('bias_force')
    if b is not None:
        b = np.asarray(b, float)
        ok = {'b0', 'b1', 'b2'} <= post
        bias = dict(force=cite('bias.force', [float(b[0]), float(b[1]), 0.0], CARD if ok else PRIOR,
                               'model.bias_force (X, Y)', 'identified' if ok else 'prior'),
                    moment=cite('bias.moment', [0.0, 0.0, float(b[2])], CARD if ok else PRIOR,
                                'model.bias_force (N)', 'identified' if ok else 'prior'))
    # thrusters
    neutral, span, rev = _pwm(spec)
    gains = _gains(card, spec)
    lag, delay = max(float(fit.get('lag_s') or 0.0), 0.0), max(float(fit.get('delay_s') or 0.0), 0.0)
    thrusters = []
    for j, t in enumerate(spec.thrusters):
        kf, kr, how = gains[j]
        d = np.asarray(t.dir, float) * (-1.0 if rev[j] else 1.0)
        if rev[j]:                                # a pulse above neutral pushes the other way, with the reverse gain
            kf, kr = kr, kf
        src, loc = (CARD, f'model.thrusters.{t.name}') if how else (DESC, f'hydroid.yaml: thrusters ({t.name})')
        st = 'identified' if how else 'prior'
        if t.table is not None:
            e, shape = (np.asarray(x, float) for x in t.table)
            if rev[j]:
                e, shape = -e[::-1], -shape[::-1]
            N = np.where(shape >= 0, shape * kf, shape * kr)
            curve = dict(kind='table', e=[float(x) for x in e], N=[float(x) for x in N])
            cloc = 'hydroid.yaml: the thrust table\'s shape, scaled by the gains'
        else:
            curve, cloc = dict(kind='quadratic'), 'hydroid thrust law: k a^2 outside a hard dead zone (as crane)'
        thrusters.append(dict(
            name=t.name,
            position=cite(f'{t.name}.position', [float(x) for x in t.pos], DESC, 'URDF pose, FRD about the CG'),
            direction=cite(f'{t.name}.direction', [float(x) for x in d], DESC,
                           'URDF + hydroid.yaml axis' + ('; io.thrusters reversed' if rev[j] else '')),
            maxForwardN=cite(f'{t.name}.maxForwardN', float(kf), src, loc + '.kf', st),
            maxReverseN=cite(f'{t.name}.maxReverseN', float(kr), src, loc + '.kr', st),
            curve=cite(f'{t.name}.curve', curve, DESC, cloc),
            timeConstantS=cite(f'{t.name}.timeConstantS', lag, CARD, 'fit.lag_s'),
            deadTime=cite(f'{t.name}.deadTime', delay, CARD, 'fit.delay_s'),
            pwm=dict(neutral=cite(f'{t.name}.pwm.neutral', neutral, DESC, 'io.thrusters.neutral (us)'),
                     span=cite(f'{t.name}.pwm.span', span, DESC, 'io.thrusters.span (us)'),
                     deadband=cite(f'{t.name}.pwm.deadband', float(t.deadband) * span, DESC,
                                   'hydroid.yaml deadband x span (us)'))))
    prov.add('thrusters.timeConstantS', 'identified', f'fitted actuator lag {lag} s (fit.lag_s)')
    prov.add('thrusters.deadTime', 'identified', f'fitted command delay {delay} s (fit.delay_s)')
    prov.add('thrusters.pose', 'prior', 'thruster positions and directions from the vehicle description')
    env, esrc = _top_speeds(card, spec)
    envelope = {k: env[a] for k, a in zip(AX, ('surge', 'sway', 'yaw'))}
    for a in ('surge', 'sway', 'yaw'):
        prov.add(f'envelope.{a}', 'identified' if esrc[a] == 'card' else 'prior',
                 'top speed of the identified model' if esrc[a] == 'card' else 'hydroid prior top speed')
    meff = [m + am['u']['value'], m + am['v']['value'], I[2, 2] + am['r']['value']]
    dt = _max_step(meff, {k: {a: (lin if k == 'linear' else quad)[a]['value'] for a in AX}
                          for k in ('linear', 'quadratic')}, envelope)
    rigid['maxStep'] = cite('maxStep', dt, CARD if planar else PRIOR,
                            'largest 5 ms step with dt J(1.5 v_max) / M_eff <= 0.5 per axis',
                            'identified' if planar else 'prior', 'from the damping\'s stiffness and the masses')
    n_id = len(prov.names('identified'))
    doc = dict(
        schema=SCHEMA,
        vehicle=dict(name=f'hydroid-{card.get("vehicle") or spec.name}', family='submerged' if sub else 'surface',
                     urdf=None),
        rigid=rigid, hydrostatics=hyd, addedMass=am,
        damping=dict(linear=lin, quadratic=quad, **({'speedTerms': spd} if spd else {})),
        thrusters=thrusters, validity=dict(envelope=dict(value=envelope, source=CARD if n_id else PRIOR,
                                                         location='corrections.speed vmax, else the prior')),
        sources={CARD: dict(citation=f'hydroid {card.get("hydroid", __version__)} card ({card.get("vehicle")}, plan '
                                     f'{card.get("plan") or "?"}, fitted on {fit.get("actuator")} commands, '
                                     f'{card.get("date", "")})', path=str(card_path or ''), sha256=sha),
                 DESC: dict(citation='hydroid vehicle description (URDF + hydroid.yaml)', path=str(spec.source),
                            sha256=_file_hash(spec.source)),
                 PRIOR: dict(citation='hydroid prior (hydroid/model/physical.py nominal and fixed rules); not data')},
        provenance=dict(kind='characterized', summary='characterized' if n_id else 'prior', parameters=prov.rows))
    if bias is not None:
        doc['bias'] = bias
    _finite(doc)
    return doc, prov


def _finite(o, path=''):
    if isinstance(o, dict):
        for k, x in o.items():
            _finite(x, f'{path}.{k}' if path else str(k))
    elif isinstance(o, (list, tuple)):
        for i, x in enumerate(o):
            _finite(x, f'{path}[{i}]')
    elif isinstance(o, float) and not math.isfinite(o):
        raise ValueError(f'{path} is not finite in the card')


# ---------------------------------------------------------------------------------------------- exporter (registry)
NAME = 'crane'
SUMMARY = 'Write a card as a crane vehicle card (crane.vehicle/1), the sim model crane sim up --card takes.'
DETAILS = ('A sim model, not a correction: one card for boats and subs (FRD about the CG, every number cited to the '
           'hydroid card, the description or the prior). Effective masses are split into the description\'s rigid '
           'mass and added mass. What hydroid did not identify (a boat\'s vertical terms, per-thruster gains on a body '
           'fit) comes from the prior and is listed in the card\'s provenance as prior.')
PARAMS = [dict(name='card', type='path', description='The card whose model to export, e.g. card.yaml.'),
          dict(name='--out', type='path', default='', required=False,
               description='Folder to write into (default: beside the card), e.g. ~/sim/profiles.')]
EXAMPLES = ['hydroid export crane card.yaml', 'crane sim up --tier T1 --card my_boat.crane.json']


def NEXT(paths):
    return f'crane sim up --tier T1 --card {paths[0]}'


def write(card, spec, out_dir, card_path=None, say=None, out=None, **_):
    say = say or (lambda s: None)
    prof, prov = build(card, spec, card_path)
    os.makedirs(out_dir, exist_ok=True)
    name = card.get('vehicle') or spec.name
    path = os.path.join(out_dir, f'{name}.crane.json')
    with open(path, 'w') as f:
        json.dump(prof, f, indent=1)
        f.write('\n')
    for status in ('identified', 'provisional', 'prior'):
        rows = prov.names(status)
        if rows:
            say(f'{status} ({len(rows)}): {", ".join(rows)}')
    return [path]
