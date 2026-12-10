"""Runs primitives on a vehicle and records everything into a Log.

The vehicle is anything with this interface (hydroid.io.Vehicle):

    now() -> s            sleep(dt)             sample() -> {stream: {field: array}}
    send_body(e6)         send_thrusters(a)     stop()

so the same code drives the loopback plant (its sleep advances the simulation), a ROS vehicle (wall or sim clock)
and the TUI's guided mode. Between primitives the vehicle is brought back near its start with a gentle position
hold on odometry (a 'reset' segment, recorded and marked as closed loop). Any exception or a True from ``abort``
stops the vehicle at once (neutral commands, several times).
"""
from __future__ import annotations

import numpy as np

from ..log import Recorder
from ..model.planar import wrap

TICK = 0.05
SAT = 0.98            # a readback this close to full means the vehicle's mixer scaled the command down
SHRINK = 0.6          # a saturated step is repeated at this fraction of its level ...
MIN_LEVEL = 0.16      # ... while it stays above this (just over the mixer measurement's 0.15 floor)


HOLD_SUB = ('roll', 'pitch', 'heave', 'yaw')   # what a team holds under each primitive on a submerged vehicle
ATT_W, ATT_ZETA, ATT_ALPHA = 5.0, 0.7, 0.5   # rad/s, -, -: roll / pitch hold PID by pole placement on the prior
#                               inertia, (s^2 + 2 zeta w s + w^2)(s + alpha w) (the bench.m1 rule's form). The integral
#                               carries a steady moment (thruster spread under a heave step, CG offset); w = 5 rad/s:
#                               loopback BlueROV2 heavy with faults, heave steps 0.6-0.9: |roll| 0.85-46 rad open loop,
#                               0.4-20 with a PD at 2 rad/s, 0.15-2.0 with a PD at 5; ~ a stabilise mode's bandwidth.
ATT_CAP = 0.4                 # effort cap of the roll / pitch hold (leaves the primitive most of the authority)


class Aborted(Exception):
    pass


def hold_gains(spec, prior=None):
    """The under-primitive hold for a submerged vehicle (empty for a surface one): {axis: (kp, kd)} for the actuated
    axes of HOLD_SUB. Roll / pitch: PD placed at ATT_W / ATT_ZETA on the description's prior inertia and the
    moment per unit effort (every thruster helping); depth and heading: the reset's own gains (one hold style).
    ``mixer`` adds the hold to per-thruster pulses."""
    if not spec.submerged:
        return {}
    from ..model.physical import nominal
    prior = prior or nominal(spec)
    W = spec.max_wrench()
    out = {}
    ax = spec.axes()
    v = prior.vertical
    w, z, al = ATT_W, ATT_ZETA, ATT_ALPHA
    for a, I, row in (('roll', getattr(v, 'I_p', None), 3), ('pitch', getattr(v, 'I_q', None), 4)):
        if a in ax and I and W[row] > 0:
            out[a] = (I * w * w * (1 + 2 * z * al) / W[row], I * w * (2 * z + al) / W[row], I * al * w ** 3 / W[row])
    if 'heave' in ax:
        out['heave'] = (0.6, 0.8)
    if 'yaw' in ax:
        out['yaw'] = (0.4, 0.3)
    try:
        out['mixer'] = spec.mixer()
    except Exception:                               # noqa: BLE001  (no stand-in mixer: pulses stay open loop)
        pass
    return out


def hold_effort(sample, home, gains, own=(), integ=None, dt=TICK):
    """Body effort of the under-primitive hold (roll, pitch level; depth and heading at ``home``), minus ``own``.
    ``integ``: the roll / pitch integral state (a dict kept over one primitive; anti-windup at the cap)."""
    e = np.zeros(6)
    od = sample.get('odom')
    if od is None or not gains:
        return e
    integ = {} if integ is None else integ
    rpy, ang, lin = np.asarray(od['rpy'], float), np.asarray(od['ang'], float), np.asarray(od['lin'], float)
    for a, i in (('roll', 0), ('pitch', 1)):
        if a in gains and a not in own:
            kp, kd, ki = gains[a]
            err = -wrap(rpy[i])
            u = kp * err - kd * ang[i] + ki * integ.get(a, 0.0)
            if abs(u) < ATT_CAP or np.sign(err) != np.sign(u):
                integ[a] = integ.get(a, 0.0) + err * dt
            e[3 + i] = np.clip(u, -ATT_CAP, ATT_CAP)
    if 'heave' in gains and 'heave' not in own and len(home) > 3:
        z = float(np.ravel(sample.get('depth', {}).get('z', od['pos'][2]))[0])
        kp, kd = gains['heave']
        e[2] = np.clip(kp * (home[3] - z) - kd * lin[2], -0.3, 0.3)
    if 'yaw' in gains and 'yaw' not in own:
        kp, kd = gains['yaw']
        e[5] = np.clip(kp * wrap(home[2] - rpy[2]) - kd * ang[2], -0.2, 0.2)
    return e


def _record(rec, veh, t):
    for name, fields in veh.sample().items():
        rec.add(name, t, **fields)


def run_primitive(veh, p, rec, seg_id, abort=None, on_tick=None, hold=None, home=None):
    """``hold`` (``hold_gains``) and ``home``: a submerged vehicle's roll / pitch / depth / heading hold runs under the
    primitive, minus the primitive's own axes (the per-thruster pulses get it through the stand-in mixer)."""
    own = tuple((p.axis or '').split('+'))
    held = bool(hold) and home is not None and p.kind != 'still'
    integ = {}
    for dur, cmd, phase in p.phases:
        t_end = veh.now() + dur
        while veh.now() < t_end - 1e-9:
            if abort is not None and abort():
                raise Aborted(f'stopped during {p.label}')
            eh = hold_effort(veh.sample(), home, hold, own, integ) if held else None
            if p.space == 'thrusters':
                a = np.asarray(cmd, float)
                if eh is not None and hold.get('mixer') is not None:
                    a = np.clip(a + np.asarray(hold['mixer'](eh), float)[: len(a)], -1.0, 1.0)
                veh.send_thrusters(a)
                rec.add('thrusters_cmd', veh.now(), a=a)
                rec.add('body', veh.now(), e=np.full(6, np.nan))     # the mixer was bypassed: no body effort
            else:
                e = np.asarray(cmd, float) if eh is None else np.clip(np.asarray(cmd, float) + eh, -1.0, 1.0)
                veh.send_body(e)
                rec.add('body', veh.now(), e=e)
            rec.add('marks', veh.now(), id=seg_id)
            veh.sleep(TICK)
            _record(rec, veh, veh.now())
            if on_tick:
                on_tick(p, phase, max(t_end - veh.now(), 0.0))


def reset(veh, rec, seg_id, home, axes, seconds=40.0, tol=0.8, abort=None, on_tick=None):
    """Gentle return towards ``home`` (x, y, psi) on odometry: proportional efforts, capped low. A vehicle with no
    sway authority turns towards the target and drives (pure pursuit), then aligns."""
    t_end = veh.now() + seconds
    sway = 'sway' in axes
    heave = 'heave' in axes
    turns = 'yaw' in axes                          # False: yaw only through surfaces, so it turns only while moving
    while veh.now() < t_end:
        if abort is not None and abort():
            raise Aborted('stopped during reset')
        od = veh.sample().get('odom')
        if od is None:
            veh.sleep(TICK)
            continue
        x, y, psi = od['pos'][0], od['pos'][1], od['rpy'][2]
        dx, dy = home[0] - x, home[1] - y
        dist = np.hypot(dx, dy)
        lin = od['lin']
        speed = float(np.hypot(lin[0], lin[1]))
        z = float(np.ravel(veh.sample().get('depth', {}).get('z', od['pos'][2]))[0])
        dz = (home[3] - z) if heave and len(home) > 3 else 0.0
        if dist < tol and (abs(wrap(home[2] - psi)) < 0.2 or not turns) and speed < 0.08 and abs(dz) < 0.3:
            break
        c, s = np.cos(psi), np.sin(psi)
        bx, by = c * dx + s * dy, -s * dx + c * dy
        e = np.zeros(6)
        if sway:
            e[0] = np.clip(0.25 * bx - 0.6 * lin[0], -0.25, 0.25)
            e[1] = np.clip(0.25 * by - 0.6 * lin[1], -0.25, 0.25)
            e[5] = np.clip(0.4 * wrap(home[2] - psi) - 0.3 * od['ang'][2], -0.2, 0.2)
        else:
            bearing = wrap(np.arctan2(dy, dx) - psi) if dist > tol else wrap(home[2] - psi)
            e[5] = np.clip(0.5 * bearing - 0.3 * od['ang'][2], -0.25, 0.25)
            if dist > tol and abs(bearing) < 0.6:
                e[0] = np.clip(0.2 * dist - 0.6 * lin[0], 0.0, 0.25)
            elif dist > tol and not turns:         # a rudder needs flow: creep forward while turning
                e[0] = 0.15
        if heave and len(home) > 3:                # hold the start depth too (FRD: +heave effort pushes down)
            e[2] = np.clip(0.6 * dz - 0.8 * od['lin'][2], -0.3, 0.3)
        veh.send_body(e)
        rec.add('body', veh.now(), e=e)
        rec.add('marks', veh.now(), id=seg_id)
        veh.sleep(TICK)
        _record(rec, veh, veh.now())
        if on_tick:
            on_tick(None, 'reset', max(t_end - veh.now(), 0.0))


def _saturated(rec, t0, hold, settle=0.5):
    """True when the per-thruster readback was at full for most of a hold (None: no readback recorded)."""
    a = rec.since('thrusters', 'a', t0 + settle)
    if not len(a):
        return None
    a = np.atleast_2d(a)[: max(1, int(round((hold - settle) / TICK)))]
    return bool(np.mean(np.nanmax(np.abs(a), axis=1) >= SAT) > 0.5)


def unsaturated_step(p, rec, t0, clean):
    """A single-axis step whose readback stayed at full measures only the direction of the vehicle's mixer column,
    not its scale (the mixer scaled the command down), so the mixer and every correction through it miss that axis.
    Return the same step at a lower level to run next (smaller, so its footprint fits too), or None. ``clean`` holds
    the (axis, sign) pairs already measured unsaturated."""
    if p.kind != 'step' or p.space != 'body' or p.meta.get('at_speed') or not p.level:
        return None
    key = (p.axis, p.level > 0)
    sat = _saturated(rec, t0, p.phases[0][0])
    if sat is None or key in clean:
        return None
    if not sat:
        clean.add(key)
        return None
    lvl = p.level * SHRINK
    if abs(lvl) < MIN_LEVEL:
        return None
    from .primitives import step
    q = step(p.axis, lvl, hold=p.phases[0][0], coast=p.phases[1][0])
    q.footprint = p.footprint
    q.meta = dict(p.meta, unsaturated=True)
    return q


def run(veh, prims, meta=None, axes=('surge', 'sway', 'yaw'), do_reset=True, abort=None, on_tick=None,
        on_segment=None, home=None, unsaturate=False, hold=None):
    """Run a list of primitives. Returns the Log (meta['segments'] describes every segment id; meta['home'] the
    start pose). With ``unsaturate`` and a per-thruster readback, a single-axis step that saturated the thrusters is
    followed by the same step at a lower level (``unsaturated_step``). ``home`` (x, y, psi, z) from an earlier run:
    return there first, so a plan run in several parts (``hydroid run optimized``) keeps one start point. ``hold``
    (``hold_gains(spec)``): a submerged vehicle's roll / pitch / depth / heading hold under every primitive, minus its
    own axes, as a team flies one in a stabilised mode (12-06: open-loop surge / sway steps roll a BlueROV2 over)."""
    rec = Recorder({**(getattr(veh, 'meta', None) or {}), **(meta or {})})   # the vehicle's (e.g. its mixer)
    segs = []
    od = None
    for _ in range(40):
        od = veh.sample().get('odom')
        if od is not None:
            break
        veh.sleep(TICK)
    if od is None:
        raise RuntimeError('no odometry: hydroid needs the odom topic before it can move the vehicle')
    s0 = veh.sample()
    z0 = float(np.ravel(s0.get('depth', {}).get('z', od['pos'][2]))[0])
    start = home is not None
    home = tuple(float(h) for h in home) if start else (float(od['pos'][0]), float(od['pos'][1]),
                                                         float(od['rpy'][2]), z0)
    rec.meta['home'] = list(home)
    try:
        if start and do_reset and prims:
            sid = len(segs)
            segs.append(dict(id=sid, kind='reset', label='return to start', closed_loop=True, t0=veh.now()))
            reset(veh, rec, sid, home, axes, abort=abort, on_tick=on_tick)
            segs[-1]['t1'] = veh.now()
        prims, clean, i = list(prims), set(), -1
        while i + 1 < len(prims):
            i += 1
            p = prims[i]
            sid = len(segs)
            segs.append(dict(id=sid, kind=p.kind, label=p.label, axis=p.axis, level=p.level, space=p.space,
                             thruster=p.thruster, t0=veh.now(),
                             **(dict(closed_loop=True, held=[a for a in HOLD_SUB if a in hold and a not in
                                                             (p.axis or '').split('+')])
                                if hold and p.kind != 'still' else {})))
            if on_segment:
                on_segment(i, p)
            t0 = veh.now()
            run_primitive(veh, p, rec, sid, abort, on_tick, hold=hold, home=home)
            segs[-1]['t1'] = veh.now()
            q = unsaturated_step(p, rec, t0, clean) if unsaturate else None
            if q is not None:
                prims.insert(i + 1, q)
            if do_reset and p.kind != 'still' and i < len(prims) - 1:
                sid = len(segs)
                segs.append(dict(id=sid, kind='reset', label='return to start', closed_loop=True, t0=veh.now()))
                reset(veh, rec, sid, home, axes, abort=abort, on_tick=on_tick)
                segs[-1]['t1'] = veh.now()
    finally:
        for _ in range(5):
            veh.stop()
            veh.sleep(TICK)
        rec.meta['segments'] = segs
    return rec.log()
