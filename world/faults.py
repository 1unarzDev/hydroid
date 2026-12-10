"""Hidden assembly and operation faults (E9, owner decisions: "detection is a headline feature").

A ``Faults`` is drawn by the scenario and handed to the plant; the plant applies it to the truth and never reports
it. Faults compose (``a + b`` or ``compose(a, b, ...)``): per-thruster gains multiply, signs multiply, rotations
compose, permutations chain, dropout windows and dead sets union, CG offsets / payloads add.

Thruster faults (index = physical thruster as listed in the vehicle profile):
- ``sign``         {i: -1}: motor phases swapped -> the propeller spins the other way: a forward command gives the
                   *reverse* thrust curve (78 %) in the opposite direction (not a mirrored forward curve).
- ``rot``          {i: (rx, ry, rz)}: misorientation, rotation vector (rad, body axes) applied to the true axis.
- ``perm``         channel mapping: physical thruster i is driven by command channel perm[i].
- ``dead``         set of thrusters that produce nothing (ESC/motor failure; still draw no current).
- ``derate``       {i: g}: thrust gain factor (owner boat FL 0.65, [corpus] boat protocol derate_fl_1).
- ``dropouts``     [(t0, t1, channels or None)]: pulses not reaching the ESCs in [t0, t1) (owner pool day 11-04);
                   the ESC sees no pulse and stops (BESC signal-loss behaviour -> neutral).
Body faults:
- ``cg_offset``    (3,) m added to the true CG (body FRD) at unchanged mass.
- ``payload``      [(mass kg, pos (3,) body FRD, volume m^3)]: rigid payload; changes mass, CG, inertia (point mass)
                   and buoyancy (its displaced volume acts at its position).
- ``buoyancy_scale``  multiplies the displaced volume (foam compression, trapped air, wrong ballast), e.g. 1.02.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Faults:
    sign: dict = field(default_factory=dict)
    rot: dict = field(default_factory=dict)
    perm: tuple | None = None
    dead: frozenset = frozenset()
    derate: dict = field(default_factory=dict)
    dropouts: list = field(default_factory=list)
    cg_offset: tuple = (0.0, 0.0, 0.0)
    payload: list = field(default_factory=list)
    buoyancy_scale: float = 1.0
    heading_fault: object = None          # world.logs.HeadingFault in the team estimator (yaw + body twist), or None

    def __add__(self, other: 'Faults') -> 'Faults':
        return compose(self, other)

    # ---- what the plant needs --------------------------------------------------------------------------------
    def thruster_sign(self, n):
        s = np.ones(n)
        for i, v in self.sign.items():
            s[int(i)] *= float(np.sign(v) or 1.0)
        return s

    def thruster_gain(self, n):
        g = np.ones(n)
        for i, v in self.derate.items():
            g[int(i)] *= float(v)
        for i in self.dead:
            g[int(i)] = 0.0
        return g

    def thruster_rotation(self, i):
        """3x3 rotation of thruster i's axis (identity when none)."""
        return rotvec_to_R(self.rot.get(i, (0.0, 0.0, 0.0)))

    def channel_of(self, n):
        """Command channel feeding each physical thruster."""
        if self.perm is None:
            return np.arange(n)
        p = np.asarray(self.perm, int)
        if sorted(p.tolist()) != list(range(len(p))):
            raise ValueError(f'perm must be a permutation, got {self.perm}')
        return p

    def dropout_table(self, n):
        """(K, 2 + n) rows [t0, t1, mask_0..mask_n-1] for the numba side (mask 1 = pulse dropped)."""
        rows = []
        for w in self.dropouts:
            t0, t1 = float(w[0]), float(w[1])
            chans = w[2] if len(w) > 2 else None
            m = np.ones(n) if chans is None else np.isin(np.arange(n), np.asarray(list(chans), int)).astype(float)
            rows.append([t0, t1, *m])
        return np.array(rows, float).reshape(-1, 2 + n)

    def describe(self):
        """Human-readable summary (for scenario logs; never given to the tool)."""
        out = {}
        for k in ('sign', 'rot', 'perm', 'derate', 'dropouts', 'payload'):
            v = getattr(self, k)
            if v:
                out[k] = v
        if self.dead:
            out['dead'] = sorted(self.dead)
        if any(self.cg_offset):
            out['cg_offset'] = tuple(self.cg_offset)
        if self.buoyancy_scale != 1.0:
            out['buoyancy_scale'] = self.buoyancy_scale
        if self.heading_fault is not None:
            hf = self.heading_fault
            out['heading_fault'] = dict(sd_deg=hf.sd_deg, tau_s=hf.tau_s, jumps_per_min=hf.jumps_per_min,
                                        offset_deg=hf.offset_deg)
        return out


def rotvec_to_R(rv):
    rv = np.asarray(rv, float)
    th = float(np.linalg.norm(rv))
    if th < 1e-15:
        return np.eye(3)
    k = rv / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def R_to_rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-12:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def compose(*fs: Faults) -> Faults:
    out = Faults()
    for f in fs:
        sign = dict(out.sign)
        for i, v in f.sign.items():
            sign[i] = sign.get(i, 1) * v
        rot = dict(out.rot)
        for i, v in f.rot.items():
            rot[i] = tuple(R_to_rotvec(rotvec_to_R(v) @ rotvec_to_R(rot.get(i, (0, 0, 0)))))
        der = dict(out.derate)
        for i, v in f.derate.items():
            der[i] = der.get(i, 1.0) * v
        if out.perm is None:
            perm = f.perm
        elif f.perm is None:
            perm = out.perm
        else:                                  # thruster i reads channel out.perm[f.perm[i]]
            perm = tuple(int(out.perm[j]) for j in f.perm)
        out = Faults(sign=sign, rot=rot, perm=perm, dead=frozenset(out.dead) | frozenset(f.dead), derate=der,
                     dropouts=list(out.dropouts) + list(f.dropouts),
                     cg_offset=tuple(np.add(out.cg_offset, f.cg_offset)), payload=list(out.payload) + list(f.payload),
                     buoyancy_scale=out.buoyancy_scale * f.buoyancy_scale,
                     heading_fault=f.heading_fault if f.heading_fault is not None else out.heading_fault)
    return out


def draw(n_thr, seed, p_sign=0.1, p_rot=0.15, rot_sd_deg=8.0, p_perm=0.1, p_dead=0.03, p_derate=0.15,
         derate_range=(0.5, 0.9), p_dropout=0.1, session_s=600.0, cg_sd_m=0.01, buoy_sd=0.01, p_heading=0.0):
    """A random fault draw for a scenario (probabilities ASSUMED; sweep them in the benchmark). ``p_heading``: chance
    of an estimator heading fault (world.logs.HeadingFault defaults, matched to the owner boat's November bags;
    ASV sessions use 0.25). Drawn last, so the other faults of a seed do not change with it."""
    g = np.random.default_rng(seed)
    f = Faults()
    sign = {i: -1 for i in range(n_thr) if g.random() < p_sign}
    rot = {i: tuple(np.deg2rad(rot_sd_deg) * g.standard_normal(3)) for i in range(n_thr) if g.random() < p_rot}
    perm = None
    if g.random() < p_perm and n_thr > 1:
        p = np.arange(n_thr)
        i, j = g.choice(n_thr, 2, replace=False)
        p[i], p[j] = p[j], p[i]
        perm = tuple(int(x) for x in p)
    dead = frozenset(i for i in range(n_thr) if g.random() < p_dead)
    der = {i: float(g.uniform(*derate_range)) for i in range(n_thr) if g.random() < p_derate}
    drops = []
    if g.random() < p_dropout:
        t0 = float(g.uniform(0, session_s))
        drops.append((t0, t0 + float(g.uniform(0.5, 20.0)), None))
    cg = tuple(cg_sd_m * g.standard_normal(3))
    bs = float(1 + buoy_sd * g.standard_normal())
    hf = None
    if p_heading > 0 and g.random() < p_heading:
        from .logs import HeadingFault
        hf = HeadingFault()
    return Faults(sign=sign, rot=rot, perm=perm, dead=dead, derate=der, dropouts=drops, cg_offset=cg,
                  buoyancy_scale=bs, heading_fault=hf)
