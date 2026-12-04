"""Control surfaces (rudders, fins): lift and drag from the measured deflection and the speed through the water.

    surfaces:
      - {joint: rudder_joint, area: 0.02}            # hinge = the URDF joint's axis; or axis: [0, 0, 1] (joint frame)
      - {joint: fin_joint, axis: [0, 1, 0], area: 0.01, range: [-0.4, 0.4], name: elevator}

Per surface i at the joint pose p_i, with q = u_r|u_r| (u_r the surge speed relative to the water) and delta_i the
measured deflection (rad, stream ``surfaces``):

    lift  = cL_i q delta_i     along n_i = hinge x forward (perpendicular to the flow, in the fin's plane)
    drag  = cD_i q delta_i^2   against the flow

both linear in (cL_i, cD_i), so the fit identifies them from the measured deflection like any gain. Priors:
cL = 0.5 rho A dCL/dalpha with dCL/dalpha = 3 /rad (a low-aspect fin), cD = 0.5 rho A (wide: 50 %). Not modelled:
propeller wash over a rudder (thrust at zero speed), stall, the fin's own speed from rotation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import yamlio as Y
from . import Block, Kind

KEYS = ('joint', 'axis', 'area', 'range', 'name')
RHO = 1000.0
CL_ALPHA = 3.0
PRIOR_SD = 0.5


@dataclass
class Surface:
    name: str
    pos: np.ndarray                # FRD, relative to the CG
    hinge: np.ndarray              # FRD unit hinge axis
    normal: np.ndarray             # FRD unit lift direction for a positive deflection at forward speed
    area: float
    lo: float
    hi: float


def parse(sd, u, cg_flu, frd):
    """``surfaces:`` (a list of mappings) -> [Surface]."""
    if not isinstance(sd, list):
        raise Y.ConfigError(f'{Y.where(sd)}: surfaces must be a list of {{joint: ..., area: ...}}')
    out = []
    for e in sd:
        Y.check_keys(e, KEYS, 'a surface')
        w = Y.where(e)
        if 'joint' not in e:
            raise Y.ConfigError(f'{w}: a surface needs joint: (the URDF joint it turns on)')
        hit = [(child, j) for child, j in u.joints.items() if j[0] == e['joint']]
        if not hit:
            raise Y.ConfigError(f'{w}: no URDF joint {e["joint"]!r}; joints: {", ".join(sorted(j[0] for j in u.joints.values()))}')
        child, (name, typ, axis) = hit[0]
        if 'axis' in e:
            axis = np.asarray(e['axis'], float).reshape(-1)
            if axis.shape != (3,) or np.linalg.norm(axis) == 0:
                raise Y.ConfigError(f'{w}: axis must be three numbers (the hinge in the joint frame)')
        elif axis is None or typ not in ('revolute', 'continuous'):
            raise Y.ConfigError(f'{w}: joint {name!r} is {typ} with no axis; give axis: [x, y, z] (the hinge)')
        T = u.poses[child]
        k = frd @ (T[:3, :3] @ (axis / np.linalg.norm(axis)))
        n = np.cross(k, [1.0, 0.0, 0.0])
        if np.linalg.norm(n) < 0.5:
            raise Y.ConfigError(f'{w}: the hinge of {name!r} lies along the flow (x); deflecting it makes no lift')
        if 'area' not in e or float(e['area']) <= 0:
            raise Y.ConfigError(f'{w}: area: (m^2, > 0) is required; it sets the lift prior')
        rng = e.get('range', [-0.5, 0.5])
        try:
            lo, hi = (float(x) for x in rng)
        except (TypeError, ValueError):
            raise Y.ConfigError(f'{w}: range must be [lo, hi] (rad), got {rng!r}') from None
        if not lo < 0 < hi:
            raise Y.ConfigError(f'{w}: range must be [lo, hi] (rad) with lo < 0 < hi, got [{lo:g}, {hi:g}]')
        out.append(Surface(str(e.get('name', name.replace('_joint', ''))), frd @ (T[:3, 3] - cg_flu), k,
                           n / np.linalg.norm(n), float(e['area']), lo, hi))
    return out


class SurfaceKind(Kind):
    key = 'surfaces'
    streams = {'surfaces': True}

    def __init__(self, spec, prior=None):
        self.spec = spec
        sf = prior.surf if prior is not None and prior.surf is not None else spec.surface_model()
        self.cL0, self.cD0 = sf.cL, sf.cD
        self.CL, self.CD = sf.columns()

    def _names(self, i, gains):
        return (f'cL{i}', f'cD{i}') if gains == 'per' else ('cL', 'cD')

    def params(self, rows, gains):
        out = []
        for i in range(len(self.cL0)):
            nl, nd = self._names(i, gains)
            out += [(nl, self.cL0[i], PRIOR_SD * self.cL0[i]), (nd, self.cD0[i], PRIOR_SD * self.cD0[i])]
        return out

    def _sig(self, st, nu_r):
        q = (nu_r[:, 0] * np.abs(nu_r[:, 0]))[:, None]
        d = st['surfaces']
        return q * d, q * d * d

    def blocks(self, st, nu_r, vs, gains, rows):
        sl, sd = self._sig(st, nu_r)
        k = len(self.cL0)
        return [Block(tuple(self._names(i, gains)[0] for i in range(k)), sl, self.CL),
                Block(tuple(self._names(i, gains)[1] for i in range(k)), sd, self.CD)]

    def reference_force(self, st, nu_r, vs, smooth):
        sl, sd = self._sig(st, nu_r)
        return (smooth(sl) * self.cL0) @ self.CL[:, :3] + (smooth(sd) * self.cD0) @ self.CD[:, :3]

    def apply(self, ph, s, lag, d):
        from ..model.actuators import Surfaces
        k = len(self.cL0)
        cL = np.array([s.get(f'cL{i}', s.get('cL')) for i in range(k)])
        cD = np.array([s.get(f'cD{i}', s.get('cD')) for i in range(k)])
        sf = ph.surf
        ph.surf = Surfaces(self.spec.surface_model().pos - d, sf.normal, cL, cD, sf.lo, sf.hi, sf.names)

    def describe(self, spec):
        from ..model.actuators import AXES
        free = set(spec.axes())
        out = []
        for i, (x, col) in enumerate(zip(spec.surfaces, self.CL)):
            rows = [r for r in range(6) if (r in (0, 1, 5) or spec.submerged)]
            big = np.abs(col[rows]).max()
            ax = [AXES[r] + ('' if AXES[r] in free else ' (at speed)') for r in rows
                  if abs(col[r]) > 0.05 * max(big, 1e-9)]
            out.append(f'{x.name:<10} surface, area {x.area:g} m^2, at {np.round(x.pos, 3).tolist()} m; reads '
                       f'io.surfaces[{i}] (measured deflection, {x.lo:+.2f}..{x.hi:+.2f} rad); pushes {", ".join(ax)}')
        return out

    def excite(self, spec, tc, plan, levels=(), thrusters=False):
        """quick: turns (rudders: yaw; fins on a sub: also pitch) the thrusters cannot make, held while surging at
        60 % (a fin needs flow)."""
        from ..plans import primitives as PR
        if plan != 'quick' or 'surge' not in spec.axes():
            return []
        out = []
        for a in ('yaw', 'pitch'):
            if a not in spec.surface_axes() or a in spec.axes():
                continue
            t = max(tc.get(a, 5.0), tc.get('surge', 5.0))
            for lvl in levels:
                for sgn in (1, -1):
                    e = PR.body('surge', 0.6) + PR.body(a, sgn * lvl)
                    out.append(PR.Primitive('step', [(t, e, 'hold'), (t, np.zeros(6), 'coast')], a, sgn * lvl,
                                            meta=dict(at_speed=0.6)))
        return out
