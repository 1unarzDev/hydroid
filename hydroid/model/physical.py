"""A vehicle's physical model in SI units: what the estimator's prior is built from, what a fit is turned back into,
and what the loopback plant simulates.

``nominal(spec)`` makes a deliberately rough model from the description alone (mass, inertia, thruster geometry) and
a few rules of thumb (added-mass fractions, damping that puts the top speed near ``prior.top_speed``). It is a prior
with wide uncertainty, never a substitute for data.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from . import planar as P
from .actuators import Surfaces, Thrusters
from .vertical import Vertical

G = 9.80665
# The speed-dependent sway-yaw manoeuvring terms (Fossen 2011 §7.1) as named by hydroid.model.six (force -= Dx u nu_col,
# on top of the added-mass Coriolis/Munk forces) and the Theta entry (row, basis) each lives in: Dx = -Theta.
SPEED_CELLS = {'Dx_Yuv': (1, 'uv'), 'Dx_Yur': (1, 'ur'), 'Dx_Nuv': (2, 'uv'), 'Dx_Nur': (2, 'ur')}
# added-mass fractions of the rigid-body mass/inertia (surge, sway, yaw[, heave, roll, pitch]); rough, see docstring
ADDED = {'surface': (0.08, 0.5, 0.3), 'submerged': (0.5, 0.6, 0.6, 0.8, 0.3, 0.3)}
SPEED = {'surface': dict(top_speed=1.5, yaw_rate=1.0, heave_speed=0.0),
         'submerged': dict(top_speed=0.9, yaw_rate=1.2, heave_speed=0.6)}


@dataclass
class Physical:
    M: np.ndarray                  # (3,3) planar mass incl. added mass (diagonal, or with the sway-yaw m26)
    lin: np.ndarray                # (3,) linear damping, positive
    quad: np.ndarray               # (3,) quadratic damping, positive
    thr: Thrusters
    bias: np.ndarray = field(default_factory=lambda: np.zeros(3))   # body force/moment at zero command
    extra: dict = field(default_factory=dict)                       # coupled Theta entries {(row, basis): coef},
                                                                    # incl. the speed terms (SPEED_CELLS)
    delay: float = 0.05            # s, command to thruster
    vertical: Vertical = None
    surf: Surfaces = None          # control surfaces, if any

    def theta(self):
        th = P.theta_from_damping(self.lin, self.quad, self.extra)
        return th + P.coriolis_theta(self.M[0, 0], self.M[1, 1], self.M[1, 2])

    @property
    def speed_terms(self):
        """{'Dx_Yuv', 'Dx_Yur', 'Dx_Nuv', 'Dx_Nur'}: the speed-dependent sway-yaw terms in hydroid.model.six's
        convention (force -= Dx u v or Dx u r, beyond the Coriolis/Munk forces of M); 0 where not modelled."""
        ex = self.extra or {}
        return {k: -float(ex.get(c, 0.0)) for k, c in SPEED_CELLS.items()}

    @speed_terms.setter
    def speed_terms(self, d):
        self.extra = dict(self.extra or {})
        for k, v in dict(d).items():
            if k not in SPEED_CELLS:
                raise KeyError(f'{k}: not a speed term ({", ".join(SPEED_CELLS)})')
            self.extra[SPEED_CELLS[k]] = -float(v)

    def wrench(self, st, nu_r=None):
        """Body wrench (6,) of every actuator from its stream's state (``st``: stream -> array, e.g. 'thr')."""
        w = self.thr.wrench(st['thr'], st.get('steer'))
        if self.surf is not None and st.get('surfaces') is not None:
            w = w + self.surf.wrench(st['surfaces'], nu_r)
        return w

    def reach(self, speed=None):
        """Per axis: the wrench with every actuator helping at full (thrusters both signs averaged; surfaces at full
        deflection at ``speed``, the vehicle's top speed): what leakage is measured against."""
        w = self.thr.reach()
        if self.surf is not None and speed:
            w = w + self.surf.reach(speed)
        return w

    def copy(self):
        return copy.deepcopy(self)


def strip_m26(spec, rho=1000.0):
    """Slender-body strip rule for the sway-yaw added mass m26 = int x m_a(x) dx with a uniform section
    m_a = rho pi (beam/2)^2 over the hull's length (x from the CG): (prior mean, prior sd). The sd is wide (a quarter of
    sqrt(m22 m66)): fins, a tapered nose and a free surface move it, and the sign is what matters most."""
    m, Iz = spec.mass, spec.inertia[2, 2]
    fr = ADDED[spec.hull]
    scale = 0.25 * np.sqrt(m * (1 + fr[1]) * Iz * (1 + fr[2]))
    if spec.hull_box is None:
        return 0.0, scale
    xa, xf, beam = spec.hull_box
    ma = rho * np.pi * (beam / 2) ** 2 * (0.5 if spec.hull == 'surface' else 1.0)   # half a section at the surface
    return float(ma * (xf * xf - xa * xa) / 2), float(scale)


def nominal(spec, prior=None):
    pr = dict(SPEED[spec.hull])
    pr.update(spec.prior or {})
    pr.update(prior or {})
    m = spec.mass
    Iz = spec.inertia[2, 2]
    fr = ADDED[spec.hull]
    M = np.diag([m * (1 + fr[0]), m * (1 + fr[1]), Iz * (1 + fr[2])])
    if getattr(spec, 'slender', False):
        M[1, 2] = M[2, 1] = strip_m26(spec)[0]
    thr = spec.actuators()
    W = spec.max_wrench()                          # per axis, every thruster helping
    U, R = float(pr['top_speed']), float(pr['yaw_rate'])
    Fx = max(W[0], 1e-3)
    Fy = W[1] if W[1] > 0.05 * Fx else 1.5 * Fx    # unactuated sway: assume a blunter hull than surge
    Uy = 0.6 * U
    Nz = max(W[5], 1e-3)
    # top speed: F = d1 U + d2 U^2 with 20 % of the drag linear
    lin = np.array([0.2 * Fx / U, 0.2 * Fy / Uy, 0.2 * Nz / R])
    quad = np.array([0.8 * Fx / U ** 2, 0.8 * Fy / Uy ** 2, 0.8 * Nz / R ** 2])
    vert = None
    if spec.submerged:
        Ixx, Iyy = spec.inertia[0, 0], spec.inertia[1, 1]
        Fz = W[2] if W[2] > 0 else 0.5 * Fx
        Uz = float(pr['heave_speed'])
        bg = float(pr.get('bg', 0.02))             # m, CG below CB
        k = m * G * bg
        I_p, I_q = Ixx * (1 + fr[4]), Iyy * (1 + fr[5])
        vert = Vertical(m_w=m * (1 + fr[3]), d1_w=0.2 * Fz / Uz, d2_w=0.8 * Fz / Uz ** 2, F_net=0.0,
                        I_p=I_p, d1_p=2 * 0.4 * np.sqrt(k * I_p), k_p=k, L_0=0.0,
                        I_q=I_q, d1_q=2 * 0.4 * np.sqrt(k * I_q), k_q=k, M_0=0.0)
    return Physical(M, lin, quad, thr, delay=float(pr.get('delay', 0.05)), vertical=vert, surf=spec.surface_model())
