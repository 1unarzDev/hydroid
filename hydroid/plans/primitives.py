"""Manoeuvre primitives: short, bounded, piecewise-constant command sequences, each ending in a coast.

A primitive is a list of phases (duration, command, name). Commands are body efforts (6 axes, X Y Z K M N) unless
``space == 'thrusters'``. Every primitive gets a footprint: how far the vehicle travels from its start under a set
of pessimistic variants of the prior model (light damping, strong thrust, current), plus braking. A plan only uses
a primitive whose footprint fits the arena with a margin; longer holds are shortened, never the arena trusted.
(Staying inside the region is a guardrail, not something hydroid optimises: owner D0015.)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..model.actuators import AXES

AXIS = {a: i for i, a in enumerate(AXES)}
MARGIN = 1.5            # m kept clear of the arena edge (positioning error + vehicle size + reaction)
OWN_ATTITUDE = ('roll', 'pitch')   # primitives that drive roll / pitch open loop (a submerged vehicle's runner holds
#                                    roll, pitch, depth and heading under every other primitive)


def attitude_max():
    """rad: a roll / pitch primitive must keep the vehicle within this of level on every pessimistic variant; the fit
    drops samples beyond it anyway (hydroid.est.fit.ATTITUDE_MAX), and beyond it a low-BG vehicle may not come back."""
    from ..est.fit import ATTITUDE_MAX
    return float(ATTITUDE_MAX)


@dataclass
class Primitive:
    kind: str                       # still | step | decay | doublet | spin | pulse | multisine | reset
    phases: list                    # [(duration s, command array, phase name)]
    axis: str = None
    level: float = 0.0
    space: str = 'body'             # body | thrusters
    thruster: int = None
    footprint: float = None         # m, worst-case distance from the start
    meta: dict = field(default_factory=dict)

    @property
    def duration(self):
        return float(sum(p[0] for p in self.phases))

    @property
    def label(self):
        if self.kind == 'still':
            return f'still {self.duration:.0f} s'
        if self.space == 'thrusters':
            word = 'pulse' if self.kind == 'pulse' else 'step'
            return f'thruster {self.meta.get("name", self.thruster)} {word} {self.level:+.0%}'
        speed = f' at surge {self.meta["at_speed"]:.0%}' if self.meta.get('at_speed') else ''
        if self.kind == 'arc':
            return f'arc surge {self.level:+.0%} yaw {self.meta.get("yaw_level", 0.0):+.0%}'
        return f'{self.kind} {self.axis} {self.level:+.0%}{speed}'

    def instruction(self):
        """What a person driving by hand should do to produce the same data."""
        hold = self.phases[0][0]
        if self.kind == 'still':
            return f'Let go of everything and hold still for {self.duration:.0f} s.'
        if self.kind == 'pulse':
            return (f'Run thruster {self.meta.get("name", self.thruster)} alone at {self.level:+.0%} for {hold:.0f} s, '
                    f'then let go.')
        word = {'surge': ('forward', 'back'), 'sway': ('right', 'left'), 'yaw': ('turn right', 'turn left'),
                'heave': ('down', 'up'), 'roll': ('roll right', 'roll left'), 'pitch': ('nose up', 'nose down')}
        w = word.get(self.axis, ('+', '-'))[0 if self.level >= 0 else 1]
        if self.meta.get('at_speed'):
            return (f'Drive forward at ~{self.meta["at_speed"]:.0%} and hold {self.axis} {w} at ~{abs(self.level):.0%} '
                    f'for {hold:.0f} s, then let go and coast.')
        if self.kind == 'arc':
            side = 'right' if self.meta.get('yaw_level', 0.0) >= 0 else 'left'
            return (f'Drive forward at ~{abs(self.level):.0%} while turning {side} at ~'
                    f'{abs(self.meta.get("yaw_level", 0.0)):.0%} for {hold:.0f} s (a steady circle), then let go.')
        if self.kind == 'doublet':
            return f'Tap {w} at ~{abs(self.level):.0%} for {hold:.1f} s, then the opposite for {hold:.1f} s, then let go.'
        return f'Hold {self.axis} {w} at ~{abs(self.level):.0%} for {hold:.0f} s, then let go and coast.'


def body(axis, level):
    e = np.zeros(6)
    e[AXIS[axis]] = level
    return e


def still(seconds=20.0):
    return Primitive('still', [(seconds, np.zeros(6), 'still')])


def step(axis, level, hold, coast):
    return Primitive('step', [(hold, body(axis, level), 'hold'), (coast, np.zeros(6), 'coast')], axis, level)


def doublet(axis, level, half, coast):
    return Primitive('doublet', [(half, body(axis, level), 'up'), (half, body(axis, -level), 'down'),
                                 (coast, np.zeros(6), 'coast')], axis, level)


def pulse(n, j, level, hold, coast, name=None, kind='pulse'):
    """Thruster j alone at ``level`` (thrust-intent space) for ``hold`` s, then a coast. ``kind='step'`` labels it as
    one rung of a step ladder (a coupled thruster's own ladder in the quick plan)."""
    a = np.zeros(n)
    a[j] = level
    return Primitive(kind, [(hold, a, 'hold'), (coast, np.zeros(n), 'coast')], None, level, 'thrusters', j,
                     meta=dict(name=name or j))


def step_at_speed(axis, level, hold, coast, speed=0.6):
    """``axis`` at ``level`` while driving forward at ``speed`` (a fin or rudder needs flow), then a coast."""
    e = body('surge', speed) + body(axis, level)
    return Primitive('step', [(hold, e, 'hold'), (coast, np.zeros(6), 'coast')], axis, level,
                     meta=dict(at_speed=speed))


def arc(level, yaw_level, hold, coast):
    """Surge and yaw held together: a steady circle of radius ~ u/r. Where no straight settled hold fits the pool,
    it still settles surge (steady drag and speed at that level) after the acceleration (mass)."""
    e = body('surge', level) + body('yaw', yaw_level)
    return Primitive('arc', [(hold, e, 'arc'), (coast, np.zeros(6), 'coast')], 'surge+yaw', level,
                     meta=dict(yaw_level=float(yaw_level)))


def multisine(axes, level, seconds, seed=0, coast=4.0):
    """Orthogonal low-frequency multisines on several axes at once (thrusters-space fits only use these well)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 0.5)
    phases = []
    freqs = {a: rng.choice(np.arange(1, 8), 3, replace=False) / seconds for a in axes}
    ph0 = {a: rng.uniform(0, 2 * np.pi, 3) for a in axes}
    for ti in t:
        e = np.zeros(6)
        for a in axes:
            e[AXIS[a]] = level / 3 * np.sum(np.sin(2 * np.pi * freqs[a] * ti + ph0[a]))
        phases.append((0.5, np.clip(e, -1, 1), 'excite'))
    phases.append((coast, np.zeros(6), 'coast'))
    return Primitive('multisine', phases, '+'.join(axes), level)


def footprints(prims, spec, variants, arena):
    """Fill each primitive's footprint (worst over model variants) and drop those that do not fit the arena.
    ``variants``: list of (Physical, current) the plant is simulated with; ``arena``: dict with x, y (m)."""
    from ..loopback import Plant, Sensors
    half = 0.5 * min(float(arena.get('x', 20.0)), float(arena.get('y', 10.0))) - MARGIN
    att_max = attitude_max()
    keep = []
    for p in prims:
        if p.kind == 'still':
            p.footprint = 0.0
            keep.append(p)
            continue
        worst, att = 0.0, 0.0
        own_att = p.space == 'body' and p.axis in OWN_ATTITUDE
        h = 0.05 if own_att else 0.25              # roll / pitch periods are ~2 s: sample the peak finely
        for ph, cur in variants:
            pl = Plant(spec, ph, current=cur, sensors=Sensors(0, 0, 0, 0, 0), seed=0, dt=0.05)
            for dur, cmd, _ in p.phases:
                send = pl.send_thrusters if p.space == 'thrusters' else pl.send_body
                for _ in range(max(1, int(round(dur / h)))):
                    send(cmd)
                    pl.advance(h)
                    worst = max(worst, float(np.hypot(pl.x[0], pl.x[1])))
                    if own_att:
                        att = max(att, float(np.max(np.abs(pl.vz[1:3]))))
            # braking from the end state at the measured coast deceleration is already in the coast phase
        p.footprint = worst
        if own_att:
            p.meta['attitude'] = att
        if worst <= half and (not own_att or att <= att_max):
            keep.append(p)
    return keep


def variants(spec, prior, current=0.05):
    """Pessimistic versions of the prior: light damping and strong thrust travel furthest."""
    out = []
    for damp, thrust in ((0.5, 1.4), (1.0, 1.0), (0.7, 1.2)):
        ph = prior.copy()
        ph.lin = ph.lin * damp
        ph.quad = ph.quad * damp
        ph.thr.kf = ph.thr.kf * thrust
        ph.thr.kr = ph.thr.kr * thrust
        out.append((ph, (current, 0.0)))
    return out
