"""Planar (surge, sway, yaw) marine vehicle model, linear in parameters, for the hydroid MVEs.

Equation of motion (relative velocity nu_r = nu - nu_c, constant irrotational current, Fossen 2011 eq. 10.1 form):

    M nu_r_dot = Theta @ phi(nu_r) + tau_act(nu_r, a)
    nu_dot     = nu_r_dot + [r * vc_y_b, -r * vc_x_b, 0]
    eta_dot    = R(psi) nu

* ``phi`` is a fixed library of K basis functions of nu_r (BASIS). Rigid-body and added-mass Coriolis, Munk moment,
  body lift and damping are all coefficients on these bases, so the truth uses the full Theta and an identifier
  model class is a *mask* over Theta (plus M and actuator gains). The model is linear in (M, Theta, gains), which is
  what equation-error identification and the information analysis need.
* Actuators: ``thr`` vehicles have n thrusters with allocation geometry B (3 x n) and per-thruster forward / reverse
  gains (quadratic thrust law T = k * a|a|). ``fin`` vehicles (torpedo) have a propeller (same law, surge only) and a
  rudder whose force/moment are coefficients on u|u| * delta.
* Actuator state a: first-order lag (exact exponential update) after a pure command delay of ``delay_steps``.

Signs: Theta holds the *force* coefficients, i.e. damping enters with negative values.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

BASIS = ["u", "v", "r", "u|u|", "v|v|", "r|r|", "vr", "ur", "uv", "rr", "|v|r", "|r|v", "uu"]
K = len(BASIS)
IDX = {b: i for i, b in enumerate(BASIS)}


def phi(nu):
    u, v, r = nu[..., 0], nu[..., 1], nu[..., 2]
    return jnp.stack([u, v, r, u * jnp.abs(u), v * jnp.abs(v), r * jnp.abs(r), v * r, u * r, u * v, r * r,
                      jnp.abs(v) * r, jnp.abs(r) * v, u * u], axis=-1)


def phi_np(nu):
    """float64 numpy twin of ``phi`` (jax defaults to float32)."""
    nu = np.asarray(nu, dtype=float)
    u, v, r = nu[..., 0], nu[..., 1], nu[..., 2]
    return np.stack([u, v, r, u * np.abs(u), v * np.abs(v), r * np.abs(r), v * r, u * r, u * v, r * r,
                     np.abs(v) * r, np.abs(r) * v, u * u], axis=-1)


@dataclass
class Vehicle:
    """Static description plus a parameter dict. ``params`` keys: M (3,3), Theta (3,K), kf, kr (n,), B (3,n) for
    thr; kf, kr (1,), Gd (3,) rudder coefficients on u|u|*delta for fin; lag (n,) seconds."""
    name: str
    kind: str                      # "thr" | "fin"
    params: dict
    delay_s: float = 0.0
    cmd_lo: np.ndarray = None      # per actuator command bounds
    cmd_hi: np.ndarray = None
    mrb: np.ndarray = None         # rigid-body mass matrix (weighed; the scale anchor)
    mask: np.ndarray = None        # identifier class: which Theta entries are free (3,K) bool
    notes: str = ""
    arena: tuple = (18.0, 12.0)    # pool length, width (m) for in-envelope tasks
    speeds: dict = field(default_factory=dict)

    @property
    def n_act(self):
        return len(self.cmd_lo)


def tau_act(p, kind, nu_r, a):
    """Actuator force/moment (3,) from actuator states a."""
    if kind == "thr":
        shape = a * jnp.abs(a)
        k = jnp.where(a >= 0, p["kf"], p["kr"])
        return p["B"] @ (k * shape)
    # fin: a = [prop, delta]
    prop = a[0] * jnp.abs(a[0]) * jnp.where(a[0] >= 0, p["kf"][0], p["kr"][0])
    u = nu_r[0]
    return jnp.array([prop, 0.0, 0.0]) + p["Gd"] * (u * jnp.abs(u)) * a[1]


def body_accel(p, kind, nu, psi, a, cur_n):
    """nu_dot given state; cur_n = current velocity in the world frame (2,)."""
    c, s = jnp.cos(psi), jnp.sin(psi)
    vcx = c * cur_n[0] + s * cur_n[1]
    vcy = -s * cur_n[0] + c * cur_n[1]
    nu_c = jnp.array([vcx, vcy, 0.0])
    nu_r = nu - nu_c
    rhs = p["Theta"] @ phi(nu_r) + tau_act(p, kind, nu_r, a)
    nur_dot = jnp.linalg.solve(p["M"], rhs)
    r = nu[2]
    return nur_dot + jnp.array([r * vcy, -r * vcx, 0.0])


def deriv(p, kind, x, a, cur_n):
    """x = [x, y, psi, u, v, r]."""
    psi = x[2]
    nu = x[3:6]
    c, s = jnp.cos(psi), jnp.sin(psi)
    eta_dot = jnp.array([c * nu[0] - s * nu[1], s * nu[0] + c * nu[1], nu[2]])
    return jnp.concatenate([eta_dot, body_accel(p, kind, nu, psi, a, cur_n)])


def rk4(p, kind, x, a, cur_n, dt):
    k1 = deriv(p, kind, x, a, cur_n)
    k2 = deriv(p, kind, x + 0.5 * dt * k1, a, cur_n)
    k3 = deriv(p, kind, x + 0.5 * dt * k2, a, cur_n)
    k4 = deriv(p, kind, x + dt * k3, a, cur_n)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def rk4_lag(p, kind, x, a, c, cur_n, dt):
    """One RK4 step with the first-order actuator lag solved exactly inside the step: the actuator state at stage
    time s is c + (a - c) exp(-s / lag). Returns (x_next, a_next). Fourth order in dt for the coupled system.
    (``lag_update`` followed by ``rk4`` holds the end-of-step actuator state over the whole step, which is only
    first order in dt; fixed 2026-12-01 after the MVE-Q0 Otter comparison exposed it.)"""
    a = jnp.where(p["lag"] > 0, a, c)              # lag = 0: instantaneous actuator (no stale first stage)
    a_half = c + (a - c) * jnp.exp(-0.5 * dt / p["lag"])
    a_full = c + (a - c) * jnp.exp(-dt / p["lag"])
    k1 = deriv(p, kind, x, a, cur_n)
    k2 = deriv(p, kind, x + 0.5 * dt * k1, a_half, cur_n)
    k3 = deriv(p, kind, x + 0.5 * dt * k2, a_half, cur_n)
    k4 = deriv(p, kind, x + dt * k3, a_full, cur_n)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), a_full


def lag_update(p, a, c, dt):
    alpha = jnp.exp(-dt / p["lag"])
    return c + (a - c) * alpha


def wrap(a):
    return (a + jnp.pi) % (2 * jnp.pi) - jnp.pi


# --------------------------------------------------------------------------------------------------------------- #
# Vehicles (3-DOF). Values cite their source; "assumed" marks numbers chosen for the MVE, not measured.
# --------------------------------------------------------------------------------------------------------------- #
def _theta(entries):
    th = np.zeros((3, K))
    for (dof, b), val in entries.items():
        th[dof, IDX[b]] = val
    return th


def _coriolis_diag(m11, m22):
    """C(nu)nu for diagonal M (rigid + added, x_g = 0), moved to the right-hand side as Theta entries."""
    return {(0, "vr"): m22, (1, "ur"): -m11, (2, "uv"): -(m22 - m11)}


def coriolis_theta(M):
    """C(nu) nu of a symmetric planar mass matrix M (x_g-type sway-yaw coupling allowed), Fossen 2011 Thm 3.2
    skew-symmetric form, moved to the right-hand side as Theta entries. nu^T (Theta_C phi(nu)) = 0 exactly."""
    m11, m22, m23 = M[0, 0], M[1, 1], M[1, 2]
    return {(0, "vr"): m22, (0, "rr"): m23, (1, "ur"): -m11, (2, "uv"): -(m22 - m11), (2, "ur"): -m23}


def fossen_vehicle(name, M, Dl, Dq, B=None, kf=None, kr=None, lag=None, mrb=None, delay_s=0.0, notes=""):
    """Fossen-form planar vehicle: M nu_r_dot + C(nu_r) nu_r + Dl nu_r + diag(Dq)|nu_r| nu_r = tau. Dl (3,3) and
    Dq (3,) are positive (damping); Theta holds -Dl, -Dq and the Coriolis entries. Used by the benchmarks."""
    M = np.asarray(M, float)
    th = {}
    names = ["u", "v", "r"]
    for i in range(3):
        for j in range(3):
            if Dl[i][j] != 0:
                th[(i, names[j])] = th.get((i, names[j]), 0.0) - Dl[i][j]
    for i, b in enumerate(["u|u|", "v|v|", "r|r|"]):
        if Dq[i] != 0:
            th[(i, b)] = th.get((i, b), 0.0) - Dq[i]
    for k_, v_ in coriolis_theta(M).items():
        th[k_] = th.get(k_, 0.0) + v_
    n = 0 if B is None else np.asarray(B).shape[1]
    p = dict(M=M, Theta=_theta(th))
    if n:
        p.update(B=np.asarray(B, float), kf=np.asarray(kf, float), kr=np.asarray(kr, float),
                 lag=np.asarray(lag, float))
    else:
        p.update(B=np.zeros((3, 1)), kf=np.ones(1), kr=np.ones(1), lag=np.full(1, 1e-3))
        n = 1
    return Vehicle(name, "thr", p, delay_s=delay_s, cmd_lo=-np.ones(n), cmd_hi=np.ones(n),
                   mrb=np.diag(np.diag(M)) if mrb is None else np.asarray(mrb, float), mask=np.abs(p["Theta"]) > 0,
                   notes=notes)


def _alloc(layout):
    """layout: list of (x, y, dir_x, dir_y) -> B (3, n)."""
    B = np.zeros((3, len(layout)))
    for i, (x, y, dx, dy) in enumerate(layout):
        B[:, i] = [dx, dy, x * dy - y * dx]
    return B


def bluerov2_heavy():
    """BlueROV2 Heavy, horizontal plane. Rigid body, added mass, damping and thruster layout from
    platform-sub profiles/bluerov2_heavy_v3.json (von Benzon 2022 / Wu 2018 lineage). Coupled damping terms are
    assumed (truth-only)."""
    m, Iz = 13.665, 0.3753
    Xud, Yvd, Nrd = 6.36, 7.12, 0.222
    m11, m22, m33 = m + Xud, m + Yvd, Iz + Nrd
    th = {(0, "u"): -13.7, (0, "u|u|"): -141.0, (1, "v|v|"): -217.0, (2, "r|r|"): -1.5,
          (1, "v"): -2.0, (2, "r"): -0.3,                              # small linear terms: assumed
          (1, "r"): -0.4, (2, "v"): -0.4, (1, "|v|r"): -3.0, (2, "|r|v"): -1.0}  # coupling: assumed, truth-only
    for k_, v_ in _coriolis_diag(m11, m22).items():
        th[k_] = th.get(k_, 0.0) + v_
    layout = [(0.1342, 0.098, 0.7431, -0.6691), (0.1342, -0.0973, 0.7431, 0.6691),
              (-0.1534, 0.0969, -0.6691, -0.7431), (-0.1534, -0.0963, -0.6691, 0.7431)]
    n = 4
    p = dict(M=np.diag([m11, m22, m33]), Theta=_theta(th), B=_alloc(layout),
             kf=np.full(n, 30.4), kr=np.full(n, 23.8), lag=np.full(n, 0.05))
    mask = _diag_mask() | _mask_of([(0, "vr"), (1, "ur"), (2, "uv")])
    return Vehicle("rov", "thr", p, delay_s=0.04, cmd_lo=-np.ones(n), cmd_hi=np.ones(n),
                   mrb=np.diag([m, m, Iz]), mask=mask, arena=(18.0, 12.0),
                   speeds=dict(pool=0.3, deploy=1.0), notes="BlueROV2 Heavy v3 profile; coupling assumed")


def catamaran():
    """Owner's RoboBoat catamaran, 3-DOF. Mass/inertia and thruster maxima from the corpus fit
    (~/.cache/boat-runs/2026-11/double_loop/fit/fit_cal.json: kf 51.75 N, kr 40.42 N, yaw d1/d2 9.98/19.53,
    sway m22_eff 45.8, d1/d2 15.05/42.50, delay 0.205 s, lag 0.091 s). Surge damping was not identified: assumed.
    X layout at (+-0.343, +-0.266) with 45 deg mounts: assumed from DATA.md geometry."""
    m, Iz = 31.0, 4.5
    m11, m22, m33 = 34.0, 45.8, 5.70
    th = {(0, "u"): -6.0, (0, "u|u|"): -18.0,                         # surge: assumed
          (1, "v"): -15.05, (1, "v|v|"): -42.50, (2, "r"): -9.98, (2, "r|r|"): -19.53,
          (1, "r"): -2.0, (2, "v"): -1.5, (1, "|v|r"): -6.0, (2, "|r|v"): -4.0}   # coupling: assumed, truth-only
    for k_, v_ in _coriolis_diag(m11, m22).items():
        th[k_] = th.get(k_, 0.0) + v_
    c45 = np.cos(np.pi / 4)
    layout = [(0.343, 0.266, c45, -c45), (0.343, -0.266, c45, c45), (-0.343, 0.266, c45, c45),
              (-0.343, -0.266, c45, -c45)]
    n = 4
    p = dict(M=np.diag([m11, m22, m33]), Theta=_theta(th), B=_alloc(layout),
             kf=np.full(n, 51.75), kr=np.full(n, 40.42), lag=np.full(n, 0.091))
    mask = _diag_mask() | _mask_of([(0, "vr"), (1, "ur"), (2, "uv")])
    return Vehicle("cat", "thr", p, delay_s=0.205, cmd_lo=-np.ones(n), cmd_hi=np.ones(n),
                   mrb=np.diag([m, m, Iz]), mask=mask, arena=(40.0, 25.0),
                   speeds=dict(pool=0.6, deploy=1.5), notes="owner boat corpus fit; surge + coupling assumed")


def torpedo():
    """REMUS-100-like torpedo AUV in the horizontal plane, Prestero (2001) coefficient set [verify exact values].
    Written in maneuvering form: rigid-body Coriolis as Theta entries; Prestero's combined terms (Yuv, Yur, Nuv,
    Nur, Xvr, Xrr) include added-mass Coriolis, body and fin lift, so added mass appears only in M.
    Identifier class drops the cross-flow quadratic coupling (Yrr, Nvv) and Xrr: truth-only."""
    m, Iz = 30.51, 3.45
    Xud, Yvd, Nrd = -0.93, -35.5, -4.88
    M = np.diag([m - Xud, m - Yvd, Iz - Nrd])
    M[1, 2] = M[2, 1] = -1.93          # Y_rdot = N_vdot = 1.93 -> -(1.93) on the left side
    th = {(0, "u|u|"): -1.62, (0, "vr"): 35.5 + m, (0, "rr"): -1.93,
          (1, "v|v|"): -131.0, (1, "|r|v"): 0.0, (1, "uv"): -28.6, (1, "ur"): 5.22 - m,
          (2, "v|v|"): -3.18, (2, "r|r|"): -94.0, (2, "uv"): -24.0, (2, "ur"): -2.0,
          (1, "r|r|"): 0.632}          # Yr|r|: truth-only
    p = dict(M=M, Theta=_theta(th), kf=np.array([10.0]), kr=np.array([5.0]),
             Gd=np.array([0.0, 9.64, -6.15]), lag=np.array([0.3, 0.1]))   # prop/rudder limits & lags: assumed
    mask = _mask_of([(0, "u|u|"), (0, "vr"), (1, "v|v|"), (1, "uv"), (1, "ur"), (2, "r|r|"), (2, "uv"), (2, "ur")])
    # truth-only: X_rr, Y_r|r|, N_v|v|
    return Vehicle("torpedo", "fin", p, delay_s=0.04, cmd_lo=np.array([-1.0, -0.35]),
                   cmd_hi=np.array([1.0, 0.35]), mrb=np.diag([m, m, Iz]), mask=mask, arena=(25.0, 12.0),
                   speeds=dict(pool=1.0, deploy=2.0), notes="REMUS-like, Prestero 2001 [verify]")


def _diag_mask():
    mk = np.zeros((3, K), bool)
    for dof, bs in [(0, ["u", "u|u|"]), (1, ["v", "v|v|"]), (2, ["r", "r|r|"])]:
        for b in bs:
            mk[dof, IDX[b]] = True
    return mk


def _mask_of(entries):
    mk = np.zeros((3, K), bool)
    for dof, b in entries:
        mk[dof, IDX[b]] = True
    return mk


FAMILIES = {"rov": bluerov2_heavy, "cat": catamaran, "torpedo": torpedo}


def to_jax(p):
    return {k: jnp.asarray(v) for k, v in p.items()}


def rollout(p, kind, x0, cmds, cur_n=(0.0, 0.0), dt=0.02, sub=5, a0=None):
    """Open-loop rollout (design/identification helper). p: params dict (numpy or jax); cmds (T, n) held for
    ``sub`` steps of ``dt`` each; cur_n: constant world current (2,) or per-command (T, 2). Returns dict of numpy
    arrays at the command rate: x (T+1, 6), a (T+1, n) actuator states, nudot (T+1, 3) body accelerations from
    body_accel at those samples (with the current)."""
    pj = {k: jnp.asarray(v) for k, v in p.items() if v is not None}
    cmds = jnp.asarray(cmds)
    T = cmds.shape[0]
    cur = jnp.broadcast_to(jnp.asarray(cur_n, cmds.dtype), (T, 2)) if jnp.ndim(jnp.asarray(cur_n)) == 1 \
        else jnp.asarray(cur_n)
    x0 = jnp.asarray(x0, cmds.dtype)
    a0 = jnp.zeros(cmds.shape[1], cmds.dtype) if a0 is None else jnp.asarray(a0, cmds.dtype)

    def body(carry, inp):
        x, a = carry
        c, cu = inp
        for _ in range(sub):
            x, a = rk4_lag(pj, kind, x, a, c, cu, dt)
        return (x, a), (x, a)
    _, (xs, As) = jax.lax.scan(body, (x0, a0), (cmds, cur))
    xs = jnp.concatenate([x0[None], xs])
    As = jnp.concatenate([a0[None], As])
    cur_s = jnp.concatenate([cur[:1], cur])
    acc = jax.vmap(lambda x, a, cu: body_accel(pj, kind, x[3:6], x[2], a, cu))(xs, As, cur_s)
    return dict(x=np.asarray(xs), a=np.asarray(As), nudot=np.asarray(acc))
