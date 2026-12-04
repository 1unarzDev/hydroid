"""A card as a simulator model for crane: a sim model, not a correction (no correction is written, so nothing the
export gate withheld can leak in).

Boats (``hull: surface``): crane's planar profile JSON, the file ``crane sim up --card PATH`` takes. Body FLU at the
description's CG (thruster poses are given about it; ``comBow``/``comPort`` move the CG from there). Fields:

  mass, ixx, iyy, izz            the description's (hydroid identifies effective masses, not the rigid body)
  addedMass a11, a22, a66        identified effective mass (surge, sway, yaw) minus the rigid mass / yaw inertia
  addedMass a26                  prior 0 (hydroid's model has a diagonal mass matrix)
  surge|sway|yaw {d1,d2}{Pos,Neg} identified linear / quadratic damping (hydroid's is symmetric: Pos = Neg)
  comBow, comPort                identified CG offset on a per-thruster fit (FRD x, -y); prior 0 on a body fit
  thrusters[]                    pose and push direction (alphaDeg, CCW from bow) from the description; kForward /
                                 kReverse identified on a per-thruster fit, else the description's (prior); tauT =
                                 the fitted actuator lag, deadTime = the fitted command delay; PWM law through the
                                 vehicle's readback neutral/span (crane: 1500 +- 400 us)
  heave|roll|pitch {d1,d2}       prior (a boat's vertical channel is not identified)
  envelope                       top speeds from the card's speed curves, else the prior's
  fixedDeltaTime                 crane's 0.02 s, shortened when the identified damping is too stiff for it

Subs (``hull: submerged``): ``crane.underwater.vehicle_profile/v1`` (FRD/NED, positive magnitudes), every number
cited as {value, source, location}: ``hydroid-card-<sha>`` with the card key for identified numbers, the description
or ``hydroid-prior`` for the rest. crane has one BG and one thrust maximum for all thrusters: roll/pitch restoring are
averaged into rB, the median thruster gains are used and the per-thruster ones are listed beside them.

What hydroid did not identify is listed in the profile's ``provenance.parameters`` with status ``prior``, never as
identified; hydroid's identified planar bias force has no field in either schema and is listed as dropped.
"""
from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np

from .. import __version__, frames as F
from ..model.physical import G, SPEED

PWM_NEUTRAL, PWM_SPAN = 1500.0, 400.0          # crane's PWM law: q = (pwm - 1500 - offset) / 400
SUBMERSION = 0.08                              # m, prior thruster depth for a boat (the description has no waterline)
# prior vertical damping of a boat, per kg (heave) and per kg m^2 (roll, pitch): a rough rule, crane's planar boat
# runs it only through its buoyancy model
VERT_PER = dict(heave=(5.0, 1.3), roll=(14.0, 4.5), pitch=(14.0, 4.5))
DEFAULT_DT = 0.02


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


def _pwm(spec):
    """(neutral, span, reversed[]) of the vehicle's per-thruster readback (crane's defaults when unknown)."""
    t = spec.io.get('thrusters')
    neutral, span, rev = PWM_NEUTRAL, PWM_SPAN, [False] * spec.n
    if isinstance(t, dict):
        neutral, span = float(t.get('neutral', neutral)), float(t.get('span', span))
        if t.get('reversed') is not None:
            rev = [bool(x) for x in t['reversed']]
    return neutral, span, rev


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


def _added(prov, name, eff, rigid, what):
    a = float(eff) - float(rigid)
    if a < 0:
        prov.add(name, 'provisional', f'identified {what} effective mass {eff:.4g} is below the rigid {rigid:.4g} '
                                      f'from the description: added mass set to 0 (check the description\'s mass)')
        return 0.0
    prov.add(name, 'identified', f'identified {what} effective mass {eff:.4g} minus the description\'s {rigid:.4g}')
    return a


def _damp(prov, axis, lin, quad, identified):
    d1, d2 = float(lin), float(quad)
    if not identified:
        prov.add(axis, 'prior', 'hydroid prior (nominal: top speed rule); not identified on this card')
    elif d1 < 0 or d2 < 0:
        prov.add(axis, 'provisional', f'identified d1 {d1:.4g}, d2 {d2:.4g}: negative part set to 0')
    else:
        prov.add(axis, 'identified', 'linear + quadratic damping (symmetric: Pos = Neg)')
    d1, d2 = max(d1, 0.0), max(d2, 0.0)
    return dict(d1Pos=d1, d1Neg=d1, d2Pos=d2, d2Neg=d2)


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


def boat_profile(card, spec, card_path=None):
    """crane's planar profile JSON (dict) and its provenance rows."""
    prov = _Prov()
    model, fit = card['model'], card['fit']
    post = set((card.get('posterior') or {}).get('names') or [])
    m, I = float(spec.mass), F.tensor(spec.inertia)
    ixx, iyy, izz = (float(I[i, i]) for i in range(3))
    prov.add('mass', 'prior', 'the vehicle description (URDF / hydroid.yaml); hydroid identifies effective masses')
    prov.add('ixx', 'prior', 'the vehicle description; roll inertia is not identified on a boat')
    prov.add('iyy', 'prior', 'the vehicle description; pitch inertia is not identified on a boat')
    prov.add('izz', 'prior', 'the vehicle description; hydroid identifies the effective yaw inertia (see a66)')
    Me = model['mass']
    am = dict(a11=_added(prov, 'addedMass.a11', Me[0], m, 'surge'),
              a22=_added(prov, 'addedMass.a22', Me[1], m, 'sway'),
              a26=0.0, a66=_added(prov, 'addedMass.a66', Me[2], izz, 'yaw'))
    prov.add('addedMass.a26', 'prior', 'hydroid prior 0: its mass matrix is diagonal (no sway-yaw coupling)')
    th = {0: ('th0_u', 'th0_u|u|'), 1: ('th1_v', 'th1_v|v|'), 2: ('th2_r', 'th2_r|r|')}
    damp = {a: _damp(prov, a, model['damping_linear'][i], model['damping_quadratic'][i], set(th[i]) <= post)
            for i, a in enumerate(('surge', 'sway', 'yaw'))}
    vert = {}
    for a, I_ in (('heave', m), ('roll', ixx), ('pitch', iyy)):
        k1, k2 = VERT_PER[a]
        vert[a] = dict(d1=k1 * I_, d2=k2 * I_)
        prov.add(a, 'prior', 'rough rule scaled by mass / inertia; a boat\'s vertical channel is not identified')
    cg = _cg(card)
    if cg is None:
        com = (0.0, 0.0)
        prov.add('comBow', 'prior', 'CG offset not identified (needs a per-thruster fit): 0')
        prov.add('comPort', 'prior', 'CG offset not identified (needs a per-thruster fit): 0')
    else:
        flu = F.vec([cg[0], cg[1], 0.0])
        com = (float(flu[0]), float(flu[1]))
        prov.add('comBow', 'identified', 'CG offset x from the thruster lever arms (model.cg_offset_m[0])')
        prov.add('comPort', 'identified', 'CG offset -y (FRD starboard -> FLU port) (model.cg_offset_m[1])')
    neutral, span, rev = _pwm(spec)
    scale = (PWM_SPAN / span) ** 2                # hydroid's command a = (pwm - neutral) / span
    thrusters, flat = [], []
    gains = _gains(card, spec)
    for j, t in enumerate(spec.thrusters):
        kf, kr, how = gains[j]
        d = np.asarray(t.dir, float) * (-1.0 if rev[j] else 1.0)
        if rev[j]:                                # PWM above neutral pushes the other way, with the reverse gain
            kf, kr = kr, kf
        h = float(np.hypot(d[0], d[1]))
        if h < 0.99:
            flat.append(t.name)
        pos = F.vec(t.pos)
        thrusters.append(dict(name=t.name, x=float(pos[0]), y=float(pos[1]), z=float(pos[2]),
                              alphaDeg=F.heading_deg(d), kForward=kf * h * scale, kReverse=kr * h * scale,
                              vRef=16.0, nV=0.0, deadbandUs=float(t.deadband) * span, offsetUs=neutral - PWM_NEUTRAL,
                              tauT=max(float(fit.get('lag_s') or 0.0), 0.0),
                              deadTime=max(float(fit.get('delay_s') or 0.0), 0.0),
                              submersionDepth=SUBMERSION, kappa=0.0))
        if how:
            prov.add(f'thrusters.{t.name}.kForward', 'identified',
                     'per-thruster gain from the readback fit' if how == 'per' else 'one gain shared by all thrusters')
            prov.add(f'thrusters.{t.name}.kReverse', 'identified', prov.rows[-1]['reason'])
        else:
            prov.add(f'thrusters.{t.name}.kForward', 'prior', 'the description\'s gain (a body-effort fit identifies '
                                                             'effort -> wrench, not per-thruster gains)')
            prov.add(f'thrusters.{t.name}.kReverse', 'prior', prov.rows[-1]['reason'])
    prov.add('thrusters.pose', 'prior', 'thruster positions and push directions from the vehicle description'
             + (f'; {", ".join(flat)} push partly out of the plane: gains scaled to the planar part' if flat else ''))
    prov.add('thrusters.tauT', 'identified', f'fitted actuator lag {fit.get("lag_s")} s (fit.lag_s, profiled)')
    prov.add('thrusters.deadTime', 'identified', f'fitted command delay {fit.get("delay_s")} s (fit.delay_s, profiled)')
    db = any(t.deadband > 0 for t in spec.thrusters)
    prov.add('thrusters.deadbandUs', 'prior', 'the description\'s deadband'
             + ('; crane steps from 0 to k q^2 at its edge where hydroid rescales (|a| - db) / (1 - db)' if db else ''))
    prov.add('thrusters.vRef,nV,offsetUs,submersionDepth,kappa', 'prior',
             'not identified: no voltage law (nV 0), offset from the readback neutral, nominal submersion depth')
    env, src = _top_speeds(card, spec)
    for a in ('surge', 'sway', 'yaw'):
        prov.add(f'envelope.{a}', 'identified' if src[a] == 'card' else 'prior',
                 'top speed of the identified model (corrections.speed)' if src[a] == 'card'
                 else 'hydroid prior top speed (the vehicle cannot push this axis on its own)')
    b = model.get('bias_force')
    if b is not None:
        prov.add('bias_force', 'prior', 'dropped: the profile has no constant body force, so the sim vehicle has '
                                        'none; identified (FLU X, Y, N) ' + str(np.round(F.planar(b), 4).tolist()))
    dt = _step(m, izz, am, damp, env)
    prov.add('fixedDeltaTime', 'prior', f'sim step {dt} s: crane\'s {DEFAULT_DT} s' + (
        '' if dt == DEFAULT_DT else ', shortened so dt J(1.5 v_max) / M_eff stays <= 0.5 on every axis (crane\'s '
                                    'accuracy limit; the identified damping is stiff for the mass)'))
    n_id = len(prov.names('identified'))
    prof = dict(name=f'hydroid-{card.get("vehicle") or spec.name}', fixedDeltaTime=dt, mass=m, ixx=ixx,
                iyy=iyy, izz=izz, comBow=com[0], comPort=com[1], addedMass=am, surge=damp['surge'],
                sway=damp['sway'], yaw=damp['yaw'], heave=vert['heave'], roll=vert['roll'], pitch=vert['pitch'],
                thrusters=thrusters, envelope=env,
                provenance=dict(kind='characterized',
                                source=f'hydroid {card.get("hydroid", __version__)} card ({card.get("vehicle")}, plan '
                                       f'{card.get("plan") or "?"}, fitted on {fit.get("actuator")} commands, '
                                       f'{card.get("date", "")}); FLU at the description\'s CG',
                                summary='characterized' if n_id else 'prior',
                                inputs=[dict(path=str(card_path or ''), sha256=card_hash(card, card_path)),
                                        dict(path=str(spec.source), sha256=_file_hash(spec.source))],
                                gateReport='', parameters=prov.rows))
    _finite(prof)
    return prof, prov


def _step(m, izz, am, damp, env):
    """crane's physics step: its default, or shorter (a 5 ms grid, at least 5 ms) when the linearized damping step
    dt J / M_eff at 1.5x the top speed would pass 0.5, where crane's implicit damping stays stable but stops being
    accurate."""
    meff = (m + am['a11'], m + am['a22'], izz + am['a66'])
    worst = 0.0
    for j, a in enumerate(('surge', 'sway', 'yaw')):
        c, v = damp[a], 1.5 * env[a]
        J = max(c['d1Pos'] + 2 * c['d2Pos'] * v, c['d1Neg'] + 2 * c['d2Neg'] * v)
        worst = max(worst, J / meff[j])
    dt = DEFAULT_DT
    while dt > 0.005 + 1e-12 and dt * worst > 0.5:
        dt = round(dt - 0.005, 3)
    return dt


# ---------------------------------------------------------------------------------------------- subs
SUB_SCHEMA = 'crane.underwater.vehicle_profile/v1'


def sub_profile(card, spec, card_path=None):
    """``crane.underwater.vehicle_profile/v1`` (dict) and its provenance rows."""
    prov = _Prov()
    sha = card_hash(card, card_path)
    CARD, DESC, PRIOR = f'hydroid-card-{sha[:12]}', 'hydroid-description', 'hydroid-prior'
    model, fit = card['model'], card['fit']
    post = set((card.get('posterior') or {}).get('names') or [])
    v = model.get('vertical') or {}

    def cite(name, value, source, location, status=None, reason=''):
        if status:
            prov.add(name, status, reason or location)
        return dict(value=value, source=source, location=location)

    m = float(spec.mass)
    I = np.diag(spec.inertia)
    W = m * G
    rigid = dict(
        massKg=cite('massKg', m, DESC, 'hydroid.yaml / URDF: mass', 'prior', 'the vehicle description'),
        gravityMps2=cite('gravityMps2', G, PRIOR, 'hydroid.model.physical.G (standard gravity)'),
        weightN=cite('weightN', W, DESC, 'W = mass * g'),
        inertiaCgKgM2={k: cite(f'inertia.{k}', float(I[i]), DESC, f'hydroid.yaml / URDF: inertia[{i}][{i}]', 'prior',
                               'the vehicle description; hydroid identifies effective inertias (see addedMass)')
                       for i, k in enumerate(('Ixx', 'Iyy', 'Izz'))})
    vid = {'fnet', 'kp', 'kq', 'off_roll', 'off_pitch'} <= post
    F_net = float(v.get('net_buoyancy_N', 0.0))
    B = W - F_net
    if B <= 0:
        raise ValueError(f'net buoyancy {F_net:+.2f} N makes the buoyancy {B:.2f} N non-positive')
    rigid['buoyancyN'] = cite('buoyancyN', B, CARD if vid else PRIOR,
                              'B = mass * g - model.vertical.net_buoyancy_N' if vid else
                              'B = W (hydroid prior: neutral)', 'identified' if vid else 'prior')
    cg = _cg(card)
    xg, yg = cg if cg is not None else (0.0, 0.0)
    rigid['rGMeters'] = cite('rG', [xg, yg, 0.0], CARD if cg else PRIOR,
                             'model.cg_offset_m (x, y); z 0 (origin at the description CG)' if cg else
                             'hydroid prior: CG at the description CG', 'identified' if cg else 'prior')
    k = 0.5 * (float(v['roll']['restoring']) + float(v['pitch']['restoring'])) if v else W * 0.02
    L0 = float(v['roll']['offset']) if v else 0.0
    M0 = float(v['pitch']['offset']) if v else 0.0
    # crane's restoring at level: K = yg W - yb B, M = xb B - xg W, roll stiffness zg W - zb B (zg = 0)
    rB = [(M0 + xg * W) / B, (yg * W - L0) / B, -k / B]
    rigid['rBMeters'] = cite('rB', rB, CARD if vid else PRIOR,
                             'xb = (model.vertical.pitch.offset + xg W) / B, yb = (yg W - model.vertical.roll.offset) / '
                             'B, zb = -mean(model.vertical.roll.restoring, model.vertical.pitch.restoring) / B'
                             + ('' if vid else ' (prior values: BG 0.02 m)'), 'identified' if vid else 'prior')
    planar = {'th0_u', 'th1_v', 'th2_r'} <= post
    Me = model['mass']
    am, dl, dq = {}, {}, {}

    def added(key, eff, rig, loc, ok):
        a = float(eff) - float(rig)
        st = ('identified' if a >= 0 else 'provisional') if ok else 'prior'
        return cite(f'addedMass.{key}', max(a, 0.0), CARD if ok else PRIOR,
                    f'{loc} - description rigid {rig:.6g}' + ('' if a >= 0 else ' (negative: clamped to 0)'), st)
    am['u'] = added('u', Me[0], m, 'model.mass[0]', 'M0' in post)
    am['v'] = added('v', Me[1], m, 'model.mass[1]', 'M1' in post)
    am['r'] = added('r', Me[2], I[2], 'model.mass[2]', 'M2' in post)
    am['w'] = added('w', v.get('heave_mass', m), m, 'model.vertical.heave_mass', 'Mw' in post)
    am['p'] = added('p', v['roll']['inertia'] if v else I[0], I[0], 'model.vertical.roll.inertia', 'Ip' in post)
    am['q'] = added('q', v['pitch']['inertia'] if v else I[1], I[1], 'model.vertical.pitch.inertia', 'Iq' in post)

    def damp(table, key, value, loc, ok):
        st = ('identified' if value >= 0 else 'provisional') if ok else 'prior'
        return cite(f'{table}.{key}', max(float(value), 0.0), CARD if ok else PRIOR,
                    loc + ('' if value >= 0 else ' (negative: clamped to 0)'), st)
    for i, key in enumerate(('u', 'v', 'r')):
        dl[key] = damp('linearDamping', key, model['damping_linear'][i], f'model.damping_linear[{i}]', planar)
        dq[key] = damp('quadraticDamping', key, model['damping_quadratic'][i], f'model.damping_quadratic[{i}]',
                       planar)
    hd = v.get('heave_damping', [0.0, 0.0])
    dl['w'] = damp('linearDamping', 'w', hd[0], 'model.vertical.heave_damping[0]', 'dw1' in post)
    dq['w'] = damp('quadraticDamping', 'w', hd[1], 'model.vertical.heave_damping[1]', 'dw2' in post)
    dl['p'] = damp('linearDamping', 'p', v['roll']['damping'] if v else 0.0, 'model.vertical.roll.damping',
                   'dp1' in post)
    dl['q'] = damp('linearDamping', 'q', v['pitch']['damping'] if v else 0.0, 'model.vertical.pitch.damping',
                   'dq1' in post)
    for key in ('p', 'q'):
        dq[key] = cite(f'quadraticDamping.{key}', 0.0, PRIOR, 'hydroid\'s roll/pitch model is linear in rate',
                       'prior')
    neutral, span, rev = _pwm(spec)
    gains = _gains(card, spec)
    scale = (PWM_SPAN / span) ** 2
    layout, per = [], []
    for j, t in enumerate(spec.thrusters):
        kf, kr, how = gains[j]
        d = np.asarray(t.dir, float) * (-1.0 if rev[j] else 1.0)
        if rev[j]:
            kf, kr = kr, kf
        layout.append(dict(name=t.name, positionM=[float(x) for x in t.pos], direction=[float(x) for x in d]))
        per.append(dict(name=t.name, forwardN=kf * scale, reverseN=kr * scale))
    ident = any(g[2] for g in gains)
    thr_src, thr_loc = (CARD, 'model.thrusters.*.kf') if ident else (DESC, 'hydroid.yaml: thrusters kf')
    st = 'identified' if ident else 'prior'
    thrusters = dict(
        model='hydroid card' if ident else 'hydroid description',
        maxForwardN=cite('thrusters.maxForwardN', float(np.median([p['forwardN'] for p in per])), thr_src,
                         thr_loc + ' (median over thrusters; crane has one maximum for all)', st),
        maxReverseN=cite('thrusters.maxReverseN', float(np.median([p['reverseN'] for p in per])), thr_src,
                         thr_loc.replace('kf', 'kr') + ' (median over thrusters)', st),
        perThrusterN=cite('thrusters.perThrusterN', per, thr_src, thr_loc + ', kr (each thruster)'),
        timeConstantS=cite('thrusters.timeConstantS', max(float(fit.get('lag_s') or 0.0), 0.0), CARD, 'fit.lag_s',
                           'identified'),
        deadTimeS=cite('thrusters.deadTimeS', max(float(fit.get('delay_s') or 0.0), 0.0), CARD, 'fit.delay_s',
                       'identified'),
        deadbandFraction=cite('thrusters.deadbandFraction', float(np.median([t.deadband for t in spec.thrusters])),
                              DESC, 'hydroid.yaml: thrusters deadband (median)', 'prior'),
        layout=cite('thrusters.layout', layout, DESC, 'URDF thruster poses (FRD about the description CG) and '
                                                      'hydroid.yaml axis' + ('; io.thrusters reversed applied'
                                                                             if any(rev) else ''), 'prior'))
    b = model.get('bias_force')
    if b is not None:
        prov.add('bias_force', 'prior', 'dropped: the schema has no constant body force; identified (FRD X, Y, N) '
                 + str(np.round(np.asarray(b, float), 4).tolist()))
    prof = dict(
        schema=SUB_SCHEMA, vehicle=card.get('vehicle') or spec.name, evidenceLabel='UNKNOWN',
        evidenceNote=(f'Identified by hydroid {card.get("hydroid", __version__)} from vehicle data (plan '
                      f'{card.get("plan") or "?"}, {card.get("date", "")}, fitted on {fit.get("actuator")} commands). '
                      'Numbers cited to the card are identified (absolute forces carry the force-scale prior, see '
                      'the card); the rest are the description\'s or hydroid\'s prior, listed in provenance.'),
        frames=dict(world='NED', body='FRD, origin at CO = the vehicle description\'s CG; rGMeters is the '
                                      'identified CG offset from it',
                    signConvention='Added mass and damping are POSITIVE magnitudes: M_A = -diag(X_udot, ...), '
                                   'D = -diag(X_u, ...).'),
        sources={CARD: dict(citation=f'hydroid card (schema {card.get("schema")}) for {card.get("vehicle")}',
                            path=str(card_path or ''), sha256=sha, license='as the vehicle data'),
                 DESC: dict(citation='hydroid vehicle description (URDF + hydroid.yaml)', path=str(spec.source),
                            sha256=_file_hash(spec.source)),
                 PRIOR: dict(citation='hydroid prior (hydroid/model/physical.py nominal and fixed rules); not data')},
        rigidBody=rigid, hydrodynamics=dict(addedMass=am, linearDamping=dl, quadraticDamping=dq),
        thrusters=thrusters, provenance=dict(kind='characterized', parameters=prov.rows))
    _finite(prof)
    return prof, prov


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
SUMMARY = 'Write a card as a crane sim model: a boat profile for crane sim up --card, or a sub vehicle profile.'
DETAILS = ('A sim model, not a correction. Boats: the planar profile JSON (FLU at the CG); subs: '
           'crane.underwater.vehicle_profile/v1 (FRD, every number cited to the card). Effective masses are split '
           'into the description\'s rigid mass and added mass. Fields hydroid did not identify (a26, per-thruster gains '
           'on a body fit, a boat\'s vertical terms) come from the prior and are listed in the profile\'s provenance '
           'as prior.')
PARAMS = [dict(name='card', type='path', description='The card whose model to export, e.g. card.yaml.'),
          dict(name='--out', type='path', default='', required=False,
               description='Folder to write into (default: beside the card), e.g. ~/sim/profiles.')]
EXAMPLES = ['hydroid export crane card.yaml', 'crane sim up --tier T1 --card my_boat.crane.json']


def NEXT(paths):
    p = str(paths[0])
    if p.endswith('.vehicle_profile.json'):
        return f'load {p} with crane\'s underwater profile loader (engine/kernels/marine6_profile.py)'
    return f'crane sim up --card {p}'


def build(card, spec, card_path=None):
    return (sub_profile if spec.submerged else boat_profile)(card, spec, card_path)


def write(card, spec, out_dir, card_path=None, say=None, out=None, **_):
    say = say or (lambda s: None)
    prof, prov = build(card, spec, card_path)
    os.makedirs(out_dir, exist_ok=True)
    name = card.get('vehicle') or spec.name
    path = os.path.join(out_dir, f'{name}.crane.vehicle_profile.json' if spec.submerged else f'{name}.crane.json')
    with open(path, 'w') as f:
        json.dump(prof, f, indent=1)
        f.write('\n')
    for status in ('identified', 'provisional', 'prior'):
        rows = prov.names(status)
        if rows:
            say(f'{status} ({len(rows)}): {", ".join(rows)}')
    return [path]
