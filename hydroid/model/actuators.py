"""Actuator models: what turns a command into a body wrench.

Wrench order everywhere is the 6-axis FRD order AXES = (X, Y, Z, K, M, N) = surge, sway, heave, roll, pitch, yaw.
The planar model uses rows PLANAR = (0, 1, 5); the vertical channel uses VERTICAL = (2, 3, 4).

Two models, picked by which command hydroid can see:

* ``Thrusters``: per-thruster commands a in [-1, 1] (what the thrusters were actually told). Thrust per thruster
  T = k * s(a), with k = kf forward / kr reverse and s(a) = a|a| outside a deadband (propeller law), or a measured
  thrust table normalised to 1 at full command per sign; the wrench is A @ T with A (6, n) from the thruster poses
  (hydroid.describe). An azimuth (steered) thruster's column turns with its measured angle about the steer axis. This is the exact model when a per-thruster tap
  exists (a PWM readback after the vehicle's mixer).
* ``BodyGain``: body effort e (6,) in [-1, 1] given to the vehicle's own mixer (the two-topic contract). The mixer is
  unknown, so its effect is identified: tau = Gp @ s(e+) + Gn @ s(e-), with sign-split gain matrices (6, 6) and
  s = identity ("linear", thrust-space mixers) or e|e| ("quadratic", effort-space mixers). The off-diagonals of Gp/Gn
  are the cross-coupling that a decoupling matrix removes. The shape may add columns ("linear+pwl": hinges at
  |e| = 0.1, 0.4, 0.7; "+linquad": the other family's column), each with its own sign-split gains, for a stack whose
  effort -> thrust curve is neither linear nor quadratic (a thrust table with a deadband behind the mixer).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import mixing

AXES = ('surge', 'sway', 'heave', 'roll', 'pitch', 'yaw')
PLANAR = (0, 1, 5)
VERTICAL = (2, 3, 4)


def rotate(d, k, ang):
    """Rodrigues: d (3,) turned by ``ang`` (scalar or (N,)) about the unit axis k; returns (3,) or (N, 3)."""
    ang = np.asarray(ang, float)
    c, s = np.cos(ang)[..., None], np.sin(ang)[..., None]
    return d * c + np.cross(k, d) * s + k * np.dot(k, d) * (1 - c)


def steer_column(st, ang):
    """Wrench per newton (6,) or (N, 6) of a steered thruster at angle ``ang``: st = (axis, pos, dir0, lo, hi)."""
    k, p, d0 = st[0], st[1], st[2]
    d = rotate(d0, k, ang)
    return np.concatenate([d, np.cross(p, d)], axis=-1)


def shift_steer(steer, d):
    """Steer geometry with the reference point moved by d (a CG offset): positions become pos - d."""
    if steer is None or d is None:
        return steer
    d = np.asarray(d, float)
    return tuple(None if x is None else (x[0], np.asarray(x[1], float) - d) + tuple(x[2:]) for x in steer)


def prop_shape(a, deadband=0.0):
    """Propeller law a|a| with a symmetric dead zone: no thrust for |a| <= deadband, the plain a|a| outside it.
    Chosen by data (Blue Robotics T200 bench curves, 10-20 V): quadratic from neutral fits better at every voltage
    than a quadratic restarted from the deadband edge (3-8 % vs 5.5-11 % RMS of full thrust); crane uses the same law
    (its vehicle card's thrust())."""
    a = np.asarray(a, dtype=float)
    deadband = np.asarray(deadband, dtype=float)
    return np.where(np.abs(a) > deadband, a * np.abs(a), 0.0)


@dataclass
class Thrusters:
    A: np.ndarray                  # (6, n) wrench per newton of thrust, FRD about the reference point
    kf: np.ndarray                 # (n,) N at full forward command
    kr: np.ndarray                 # (n,) N at full reverse command (positive number)
    deadband: np.ndarray = None    # (n,) command fraction
    lag: np.ndarray = None         # (n,) s, first-order
    names: tuple = ()
    table: tuple = None            # per thruster None or (cmd, shape): a thrust table, shape +-1 at full command
    steer: tuple = None            # per thruster None or (axis, pos, dir0, lo, hi): an azimuth thruster (FRD)

    def __post_init__(self):
        n = self.A.shape[1]
        self.kf = np.broadcast_to(np.asarray(self.kf, float), (n,)).copy()
        self.kr = np.broadcast_to(np.asarray(self.kr, float), (n,)).copy()
        self.deadband = np.zeros(n) if self.deadband is None else np.broadcast_to(
            np.asarray(self.deadband, float), (n,)).copy()
        self.lag = np.full(n, 0.05) if self.lag is None else np.broadcast_to(np.asarray(self.lag, float), (n,)).copy()

    @property
    def n(self):
        return self.A.shape[1]

    def shape(self, a):
        """s(a) per thruster (last axis): the propeller law, or the thruster's table where it has one."""
        s = prop_shape(a, self.deadband)
        if self.table is not None and any(t is not None for t in self.table):
            a = np.asarray(a, float)
            s = np.array(s, dtype=float, copy=True)
            for j, t in enumerate(self.table):
                if t is not None:
                    s[..., j] = np.interp(a[..., j], t[0], t[1])
        return s

    def thrust(self, a):
        s = self.shape(a)
        return np.where(s >= 0, self.kf, self.kr) * s

    @property
    def steered(self):
        return [j for j, x in enumerate(self.steer or ()) if x is not None]

    def wrench(self, a, ang=None):
        """Body wrench (6,) of commands a (n,); ``ang`` (n_steered,) the measured angles of the steered thrusters
        (in their order; None: all at zero)."""
        T = self.thrust(a)
        w = self.A @ T
        if ang is not None:
            for k, j in enumerate(self.steered):
                w = w + (steer_column(self.steer[j], ang[k]) - self.A[:, j]) * T[j]
        return w

    def columns(self):
        """(6, n) per-thruster reach: the allocation, with a steered thruster's column replaced by its envelope
        over angles (per row, the largest |entry| any angle in range gives)."""
        E = np.abs(self.A)
        for j in self.steered:
            st = self.steer[j]
            E[:, j] = np.abs(steer_column(st, np.linspace(st[3], st[4], 91))).max(axis=0)
        return E

    def reach(self):
        """Per axis: the wrench with every thruster helping at full (both signs averaged)."""
        return self.columns() @ ((self.kf + self.kr) / 2)


@dataclass
class Surfaces:
    """Control surfaces: lift cL q delta along ``normal`` and drag cD q delta^2 against the flow, q = u_r|u_r|, at
    ``pos`` (FRD about the reference point). See hydroid.actuate.surface."""
    pos: np.ndarray                # (k, 3)
    normal: np.ndarray             # (k, 3)
    cL: np.ndarray                 # (k,) N per (m/s)^2 per rad
    cD: np.ndarray                 # (k,) N per (m/s)^2 per rad^2
    lo: np.ndarray                 # (k,) rad
    hi: np.ndarray
    names: tuple = ()

    def columns(self):
        """(CL, CD) (k, 6): wrench per unit q delta of lift and per unit q delta^2 of drag."""
        pos, n = np.atleast_2d(self.pos), np.atleast_2d(self.normal)
        back = np.tile([-1.0, 0.0, 0.0], (len(pos), 1))
        return (np.hstack([n, np.cross(pos, n)]), np.hstack([back, np.cross(pos, back)]))

    def wrench(self, delta, nu_r):
        q = float(nu_r[0] * abs(nu_r[0]))
        d = np.asarray(delta, float)
        CL, CD = self.columns()
        return (self.cL * q * d) @ CL + (self.cD * q * d * d) @ CD

    def reach(self, speed):
        """Per axis: |wrench| with every surface at full deflection at ``speed`` (forward)."""
        CL, _ = self.columns()
        return np.abs(CL).T @ (self.cL * speed * speed * np.minimum(-np.asarray(self.lo), self.hi))

    def mix(self, e, axes=(5,)):
        """Stand-in surface mixer: each body effort axis in ``axes`` moves the surfaces that push it (sign from the
        lift direction), full effort = full deflection; the parts add, then each is clipped to its range."""
        CL, _ = self.columns()
        lim = np.minimum(-np.asarray(self.lo), self.hi)
        d = np.zeros(len(lim))
        for i in axes:
            col = CL[:, i]
            big = np.abs(col).max()
            if big < 1e-9 or e[i] == 0:
                continue
            use = np.abs(col) > 0.3 * big
            d += np.where(use, lim * e[i] * col / big, 0.0)
        return np.clip(d, self.lo, self.hi)


BODY_KNOTS = (0.1, 0.4, 0.7)       # pwl hinges: a T200-like deadband edge and the spans between the plans' 0.3/0.6/0.9
BODY_EXTRAS = ('', 'linquad', 'pwl')


def body_shape(shape):
    """'family[+extra]' -> (family, extra): family linear | quadratic, extra '' | linquad | pwl."""
    fam, _, extra = shape.partition('+')
    if fam not in ('linear', 'quadratic') or extra not in BODY_EXTRAS:
        raise ValueError(f'body shape {shape!r}: family linear|quadratic, extra linquad|pwl')
    return fam, extra


def body_columns(shape, e):
    """[(prefix, s(e))]: the regressor columns of a body-gain model, one sign-split gain pair per column (parameter
    names f'{prefix}p{row}{axis}', f'{prefix}n{row}{axis}'). 'G' is the family's own column."""
    e = np.asarray(e, dtype=float)
    fam, extra = body_shape(shape)
    lin, quad = e, e * np.abs(e)
    out = [('G', lin if fam == 'linear' else quad)]
    if extra == 'linquad':
        out.append(('H', quad if fam == 'linear' else lin))
    elif extra == 'pwl':
        out += [(f'K{q}', np.sign(e) * np.maximum(np.abs(e) - k, 0.0)) for q, k in enumerate(BODY_KNOTS)]
    return out


@dataclass
class BodyGain:
    Gp: np.ndarray                 # (6, 6) N (or N m) per unit positive effort, column = command axis
    Gn: np.ndarray                 # (6, 6) per unit negative effort (applied to the negative part)
    shape: str = 'linear'          # family[+extra], see body_shape
    lag: float = 0.05
    H: dict = field(default_factory=dict)   # extra column prefix -> (Hp, Hn), as Gp/Gn

    def wrench(self, e):
        """Body wrench (6,) for effort e (6,), or (N, 6) for efforts (N, 6)."""
        out = 0.0
        for pre, s in body_columns(self.shape, e):
            Pp, Pn = (self.Gp, self.Gn) if pre == 'G' else self.H[pre]
            out = out + np.maximum(s, 0.0) @ Pp.T + np.minimum(s, 0.0) @ Pn.T
        return out

    def secant(self, level=0.6):
        """(Gp, Gn) of the straight line through zero and the wrench at +-level per axis: the gain a correction sized
        at that push level sees (decoupling is derived from it)."""
        Gp, Gn = np.zeros((6, 6)), np.zeros((6, 6))
        for j in range(6):
            u = np.zeros(6)
            u[j] = level
            Gp[:, j] = self.wrench(u) / level
            Gn[:, j] = -self.wrench(-u) / level
        return Gp, Gn


@dataclass
class Mixer:
    """A stand-in for a vehicle's own body-effort mixer (used by the loopback plant and to seed priors): thrust-space
    pseudo-inverse of the *nominal* geometry, then a = sgn sqrt(T / k), desaturated uniformly. ``C`` is an optional
    decoupling pre-matrix on the effort (what an exported correction changes). Real mixers differ; hydroid never
    assumes this one on a real vehicle."""
    A: np.ndarray
    k: np.ndarray
    C: np.ndarray = field(default=None)
    axes: tuple = PLANAR
    Cn: np.ndarray = None          # decoupling for the negative part of the effort (None: same as C)
    trim: np.ndarray = None        # constant effort added after decoupling (a bias correction)
    space: str = 'thrust'          # thrust: pinv in thrust space, a = sgn sqrt(T/k) | effort: a = M (C e), the
                                   # per-axis effort mixing (per column; thrust then goes as a|a|)
    steer: tuple = None            # as Thrusters.steer: an azimuth thruster is allocated as two virtual thrusters
                                   # (zero angle and +90 deg), then turned into a magnitude and an angle in its range

    def __post_init__(self):
        n = self.A.shape[1]
        self.n = n
        self.steered = [j for j, x in enumerate(self.steer or ()) if x is not None]
        self.Av, self.kv = self.A, self.k
        if self.steered:
            perp = [steer_column(self.steer[j], np.pi / 2) for j in self.steered]
            self.Av = np.column_stack([self.A] + perp)
            self.kv = np.concatenate([np.broadcast_to(np.asarray(self.k, float), (n,)),
                                      [np.broadcast_to(np.asarray(self.k, float), (n,))[j] for j in self.steered]])
        # only axes the thrusters can actually push (a mixer that also tried to hold an unactuated axis at zero
        # would trade real authority for it)
        Afull = self.Av[list(self.axes)]
        keep = []
        for k, i in enumerate(self.axes):
            e = np.zeros(len(self.axes))
            e[k] = 1.0
            x, *_ = np.linalg.lstsq(Afull, e, rcond=None)
            if np.linalg.norm(Afull @ x - e) < 1e-6 and np.linalg.norm(Afull[k]) > 1e-9:
                keep.append(i)
        self.axes = tuple(keep)
        Ar = self.Av[list(self.axes)]
        self.full = np.abs(Ar) @ self.kv             # per axis: wrench with every thruster helping at full thrust
        self.pinv = np.linalg.pinv(Ar)
        # effort-space mixing matrix (thrusters x axes): the pinv direction per axis, scaled so the largest |entry|
        # of each column is 1 (one axis at full effort drives its strongest thruster at full), like an X-boat's
        # +-1 matrix
        P = self.pinv * self.full[None, :]
        self.M_eff = P / np.maximum(np.abs(P).max(axis=0, keepdims=True), 1e-9)
        if self.C is None:
            self.C = np.eye(6)

    def __call__(self, e):
        return self.mix(e)[0]

    def _turn(self, T):
        """Virtual thrusts -> per-thruster thrust and the steered thrusters' angles (mixing.turn)."""
        if not self.steered:
            return T, None
        return mixing.turn(T, self.n, self.steered, [(self.steer[j][3], self.steer[j][4]) for j in self.steered])

    def law(self):
        """This mixer as a mixing.Law (built per call: ``space`` may be switched after construction)."""
        ax = list(self.axes)
        if self.space == 'effort':
            return mixing.Law('effort', lambda v: self.M_eff @ np.asarray(v, float)[ax], self.axes, 1.0, self._turn)
        return mixing.Law('thrust', lambda v: self.pinv @ (np.asarray(v, float)[ax] * self.full), self.axes, self.k,
                          self._turn)

    def mix(self, e):
        """(thruster commands (n,), steered angles (n_steered,) or None) for body effort e (hydroid.model.mixing)."""
        return mixing.mix(self.law(), e, self.C, self.Cn, self.trim)
