"""Planar (surge, sway, yaw) vehicle model, linear in its parameters, numpy only.

    M nu_r_dot = Theta phi(nu_r) + tau(a) + b          nu_r = nu - nu_c (constant world current, body frame)
    eta_dot    = R(psi) nu

Body frame FRD (x forward, y starboard, z down); world frame NED-like (x north, y east, yaw clockwise from above).
``phi`` is a fixed basis of nu_r (BASIS); damping, lift and Coriolis are coefficients on it, so a model class is a
mask over Theta. Coriolis/Munk entries are not free: they follow from M (``coriolis_theta``), which is diagonal
except for a slender hull's sway-yaw added mass m26 = M[1, 2] = M[2, 1].
``b`` is the body-fixed bias (net thrust offset at zero command, e.g. a mis-trimmed ESC or a CoM offset turning a
symmetric push into a yaw moment). ``tau`` comes from an actuator model (hydroid.model.actuators).
"""
from __future__ import annotations

import numpy as np

BASIS = ('u', 'v', 'r', 'u|u|', 'v|v|', 'r|r|', 'vr', 'ur', 'uv', 'rr', '|v|r', '|r|v', 'uu')
K = len(BASIS)
IDX = {b: i for i, b in enumerate(BASIS)}
DOFS = ('surge', 'sway', 'yaw')

# Model classes over Theta: which (row, basis) entries are free. Coriolis entries are never free (tied to M).
DIAGONAL = ((0, 'u'), (0, 'u|u|'), (1, 'v'), (1, 'v|v|'), (2, 'r'), (2, 'r|r|'))
# Coupled: the cross-flow (strip) drag of a hull, Y = -int c |v + x r| (v + x r) dx, N = -int c x |v + x r| (v + x r) dx
# (Fossen 2011 §6.4.3). Fore-aft symmetric, Y is odd in v and even in r, N even in v and odd in r: Y_|r|v and N_|v|r,
# both damping (<= 0, hydroid.est.fit DAMPING). The earlier Y_r, N_v, Y_|v|r, N_|r|v (the other parity) took the strip
# drag of yawing sway as Y_r ~ +25 (energy-adding) and halved the sway quadratic damping on every world ROV (dev
# adversary + generality 0-19, bench/sway_diag.py: 10 s error -0.29 m mean, 27 better / 7 worse).
COUPLED = DIAGONAL + ((1, '|r|v'), (2, '|v|r'))
CLASSES = {'diagonal': DIAGONAL, 'coupled': COUPLED}


def phi(nu):
    nu = np.asarray(nu, dtype=float)
    u, v, r = nu[..., 0], nu[..., 1], nu[..., 2]
    return np.stack([u, v, r, u * np.abs(u), v * np.abs(v), r * np.abs(r), v * r, u * r, u * v, r * r,
                     np.abs(v) * r, np.abs(r) * v, u * u], axis=-1)


def coriolis_theta(m11, m22, m26=0.0):
    """C(nu) nu of the planar mass matrix, moved to the right-hand side (Fossen 2011 Thm 3.2). With the sway-yaw
    coupling m26: X gains m26 r^2 and N gains -m26 u r."""
    th = np.zeros((3, K))
    th[0, IDX['vr']] = m22
    th[1, IDX['ur']] = -m11
    th[2, IDX['uv']] = -(m22 - m11)
    if m26:
        th[0, IDX['rr']] = m26
        th[2, IDX['ur']] = -m26
    return th


def theta_from_damping(lin, quad, extra=None):
    """Theta (without Coriolis) from positive linear and quadratic damping per DOF; ``extra`` maps
    (row, basis) -> force coefficient (sign as in the equation)."""
    th = np.zeros((3, K))
    for i, (bl, bq) in enumerate((('u', 'u|u|'), ('v', 'v|v|'), ('r', 'r|r|'))):
        th[i, IDX[bl]] -= lin[i]
        th[i, IDX[bq]] -= quad[i]
    for (row, b), val in (extra or {}).items():
        th[row, IDX[b]] += val
    return th


def rot(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s], [s, c]])


def body_current(psi, cur_w):
    """World current (2,) expressed in the body frame (3,) (no rotational current)."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([c * cur_w[0] + s * cur_w[1], -s * cur_w[0] + c * cur_w[1], 0.0])


def accel(M, theta, nu, psi, tau, bias, cur_w):
    """Body acceleration nu_dot (3,). theta must include the Coriolis entries."""
    nu_c = body_current(psi, cur_w)
    nu_r = nu - nu_c
    nur_dot = np.linalg.solve(M, theta @ phi(nu_r) + tau + bias)
    r = nu[2]
    return nur_dot + np.array([r * nu_c[1], -r * nu_c[0], 0.0])


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi
