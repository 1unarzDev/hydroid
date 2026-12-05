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


class Aborted(Exception):
    pass


def _record(rec, veh, t):
    for name, fields in veh.sample().items():
        rec.add(name, t, **fields)


def run_primitive(veh, p, rec, seg_id, abort=None, on_tick=None):
    for dur, cmd, phase in p.phases:
        t_end = veh.now() + dur
        while veh.now() < t_end - 1e-9:
            if abort is not None and abort():
                raise Aborted(f'stopped during {p.label}')
            if p.space == 'thrusters':
                veh.send_thrusters(cmd)
                rec.add('thrusters_cmd', veh.now(), a=cmd)
                rec.add('body', veh.now(), e=np.full(6, np.nan))     # the mixer was bypassed: no body effort
            else:
                veh.send_body(cmd)
                rec.add('body', veh.now(), e=cmd)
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
        on_segment=None, home=None, unsaturate=False):
    """Run a list of primitives. Returns the Log (meta['segments'] describes every segment id; meta['home'] the
    start pose). With ``unsaturate`` and a per-thruster readback, a single-axis step that saturated the thrusters is
    followed by the same step at a lower level (``unsaturated_step``). ``home`` (x, y, psi, z) from an earlier run:
    return there first, so a plan run in several parts (``hydroid run optimized``) keeps one start point."""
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
                             thruster=p.thruster, t0=veh.now()))
            if on_segment:
                on_segment(i, p)
            t0 = veh.now()
            run_primitive(veh, p, rec, sid, abort, on_tick)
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
