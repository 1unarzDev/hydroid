"""Body gains: the vehicle's own mixer is unknown, so its effort -> wrench map is identified as sign-split gain matrices
on the body efforts (hydroid.model.actuators.BodyGain). Used when only body effort is visible."""
from __future__ import annotations

import numpy as np

from ..model.actuators import Mixer, PLANAR, VERTICAL, body_columns, body_shape
from . import Block, Kind


def nominal_body_gain(spec, ph=None):
    """What the nominal thrusters behind a pseudo-inverse mixer would give per unit effort (prior for body fits)."""
    from ..model.physical import nominal
    ph = ph or nominal(spec)
    axes = PLANAR + (VERTICAL if spec.submerged else ())
    mix = Mixer(spec.allocation(), (ph.thr.kf + ph.thr.kr) / 2, axes=tuple(sorted(axes)), steer=spec.steer())
    Gp, Gn = np.zeros((6, 6)), np.zeros((6, 6))
    for j in mix.axes:
        e = np.zeros(6)
        e[j] = 1.0
        Gp[:, j] = ph.thr.wrench(*mix.mix(e))
        Gn[:, j] = -ph.thr.wrench(*mix.mix(-e))
    return Gp, Gn


class BodyKind(Kind):
    key = 'body'
    streams = {'body': False}
    ties_masses = False            # each row's scale is its own: free Coriolis coefficients instead

    def __init__(self, spec, prior, shape='linear', axes=()):
        body_shape(shape)
        self.spec, self.shape, self.axes = spec, shape, tuple(axes)
        self.Gp0, self.Gn0 = nominal_body_gain(spec, prior)

    def params(self, rows, gains):
        out = []
        for j in self.axes:
            diag = max(abs(self.Gp0[j, j]), abs(self.Gn0[j, j]), 1e-3)
            for rr in rows:
                for nm, G0 in ((f'Gp{rr}{j}', self.Gp0), (f'Gn{rr}{j}', self.Gn0)):
                    out.append((nm, G0[rr, j], 0.6 * abs(G0[rr, j]) + 0.1 * diag if rr == j else 0.15 * diag))
        # extra columns: centred on zero (the family's column carries the prior), same spread as their base gain
        pres = [pre for pre, _ in body_columns(self.shape, 0.0)[1:]]
        return out + [(pre + nm[1:], 0.0, sd) for pre in pres for nm, _, sd in out]

    def blocks(self, st, nu_r, vs, gains, rows):
        a = st['body'] * vs[:, None]
        E = np.eye(6)[list(rows)]
        out = []
        for j in self.axes:
            for pre, s in body_columns(self.shape, a[:, j]):
                out.append(Block(tuple(f'{pre}p{rr}{j}' for rr in rows), np.maximum(s, 0), E))
                out.append(Block(tuple(f'{pre}n{rr}{j}' for rr in rows), np.minimum(s, 0), E))
        return out

    def bollard(self, gains):
        return {'Gp00': 1.0}
