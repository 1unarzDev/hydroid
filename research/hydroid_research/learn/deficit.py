"""Per-mode information deficit a fixed-budget session in an 18 x 12 m pool leaves (H7 seed; 1-DOF FIM proxy).

For each mode d of a vehicle (truth chain, identifier class), the scale-free 1-DOF equation-error model
    nu_dot = g s(t) - b1 nu - b2 nu|nu|,   g = authority/M, b1 = D_lin/M, b2 = D_quad/M      (b1 absent for fin)
is excited for BUDGET_S seconds per mode with a wall-aware multi-level bang-bang (amplitudes 1, 0.6, 0.3; full
reverse braking when the stopping distance reaches the wall; travel = pool length/width minus vehicle length and
margin; yaw unconstrained, 4 s holds). Fin sway/yaw use the rudder at the pool speed (s = delta/delta_max, column
scaled by U^2 delta_max) as if decoupled, which favours the torpedo (Pi_5 turning-radius limits are not modelled).
Row variance: accelerometer noise plus velocity noise through the damping slope (effective variance; design.model
SIG_A, SIG_V at 20 Hz) plus an unmodelled-force fraction EPS_MODEL of the force terms; information is counted once
per TAU_CORR seconds (serial correlation). Unactuated modes get SD_NONE (no information). The proxy ignores lag,
coupling and disturbances beyond EPS_MODEL; H7 is reported for eps in {0, 0.1, 0.3}. The Fisher information gives data-only sd of each transformed target (targets.py); added
mass follows from k/M with a 5 % bollard anchor.

Outputs per vehicle: sd_data (T,), Pi groups (Pi1 = travel / l_D, kappa = u_c / U_term) per mode.
Deficit(target) = sd_data^2 / (sd_data^2 + sd_prior^2): the fraction of the physics prior's weight that survives the
session (1 = the arena teaches nothing about it).
"""
from __future__ import annotations

import numpy as np

from hydroid_research.learn import targets as TG

POOL = (18.0, 12.0)
BUDGET_S = 60.0
DT = 0.05
SIG_A = np.array([0.02, 0.02, 0.03])
SIG_V = np.array([0.01, 0.01, 0.005])
BOLLARD_SD = 0.05
EPS_MODEL = 0.10      # unmodelled force fraction (coupling, lag, disturbance) added to the row noise
TAU_CORR = 0.5        # residual decorrelation time (s): information counted once per TAU_CORR (serial correlation)
SD_NONE = 50.0        # sd for a target the session cannot excite at all (mode not actuated)
DELTA_MAX = 0.35
MARGIN = 1.0


def _excite(me, g_force, b1, b2, travel, rot, T=BUDGET_S, dt=DT):
    """Simulate the 1-DOF session; returns arrays (s, nu). g_force = max acceleration (authority/M)."""
    n = int(T / dt)
    s_out, nu_out = np.zeros(n), np.zeros(n)
    x = u = 0.0
    sgn, k, mode, t_hold = 1.0, 0, "drive", 0.0
    amps = (1.0, 0.6, 0.3)
    for i in range(n):
        if rot:
            if t_hold >= 4.0:
                sgn, k, t_hold = -sgn, (k + 1) % 3, 0.0
            s = sgn * amps[k]
        else:
            half = travel / 2
            if mode == "drive":
                stop = u * u / (2 * max(g_force, 1e-9)) if u * sgn > 0 else 0.0
                if sgn * x + stop >= half - 1e-9 or t_hold > 20.0:
                    mode = "brake"
                s = sgn * amps[k]
            if mode == "brake":
                s = -sgn
                if u * sgn <= 0:
                    sgn, k, mode, t_hold = -sgn, (k + 1) % 3, "drive", 0.0
        acc = g_force * s - b1 * u - b2 * u * abs(u)
        s_out[i], nu_out[i] = s, u
        u = u + acc * dt
        x = x + u * dt
        t_hold += dt
    return s_out, nu_out


def session_sd(it, budget=BUDGET_S, pool=POOL, eps=EPS_MODEL, tau_corr=TAU_CORR):
    """Data-only sd of each transformed target (T,) and Pi-group diagnostics for one DEV item (truth vehicle)."""
    v = it["vehicle"]
    L = float(it["meta"]["length"])
    p = v.params
    M = np.diag(np.asarray(p["M"], float))
    th = np.asarray(p["Theta"], float)
    auth = TG._authority(v)
    fin = v.kind == "fin"
    U = float(v.speeds.get("pool", 0.5))
    sd = np.full(TG.T, np.nan)
    pis = {}
    for d, mode in enumerate(TG.MODES):
        b1 = 0.0 if fin else max(-th[d, TG.LIN[d]] / M[d], 0.0)
        b2 = max(-th[d, TG.QUAD[d]] / M[d], 1e-4)
        if fin and d > 0:
            col = U * U * DELTA_MAX
            gk = auth[d] / M[d]                    # target gain |Gd|/M (per u|u| delta)
            gf = gk * col
        else:
            col = 1.0
            gk = auth[d] / M[d]
            gf = gk
        if not np.isfinite(gk) or gk <= TG.KFLOOR:
            for j in (d, 3 + d, 6 + d):                 # mode not actuated: the 1-DOF session teaches nothing
                sd[j] = SD_NONE
            if fin:
                sd[3 + d] = np.nan
            pis[mode] = dict(actuated=False)
            continue
        rot = d == 2
        travel = (pool[0] if d == 0 else pool[1]) - L - 2 * MARGIN
        travel = max(travel, 0.5)
        s, nu = _excite(M[d], gf, b1, b2, travel, rot, T=budget)
        var = SIG_A[d] ** 2 + ((b1 + 2 * b2 * np.abs(nu)) * SIG_V[d]) ** 2
        var = var + (eps * (np.abs(gf * s) + b1 * np.abs(nu) + b2 * nu * nu)) ** 2
        cols = [col * s, -nu * np.abs(nu)] if fin else [col * s, -nu, -nu * np.abs(nu)]
        Phi = np.stack(cols, 1)
        F = (Phi / var[:, None]).T @ Phi * min(DT / tau_corr, 1.0)
        F = F + 1e-12 * np.trace(F) * np.eye(len(F))
        C = np.linalg.inv(F)
        sd_g = np.sqrt(C[0, 0]) / gk
        sd[9 + d] = min(sd_g, 50.0)
        sd[d] = min(np.hypot(sd_g, BOLLARD_SD), 50.0)
        if not fin:
            sd[3 + d] = min(np.sqrt(C[1, 1]) / (b1 + TG.FLOOR), 50.0)
        sd[6 + d] = min(np.sqrt(C[-1, -1]) / (b2 + TG.FLOOR), 50.0)
        lD = 1.0 / b2
        Uterm = np.sqrt(gf / b2)
        pis[mode] = dict(Pi1=float(travel / lD) if not rot else float("nan"), kappa=float((b1 / b2) / Uterm),
                         Uterm=float(Uterm), Umax_reached=float(np.max(np.abs(nu))), travel=float(travel))
    return sd, pis


def deficit(sd_data, sd_prior):
    return sd_data ** 2 / (sd_data ** 2 + sd_prior ** 2)


def posterior_sq_err(y, mu, s, sd_data):
    """Expected squared error of the conjugate Gaussian posterior combining prior N(mu, s^2) with an unbiased
    estimate of y with sd sd_data."""
    w = sd_data ** 2 / (s ** 2 + sd_data ** 2)
    return w ** 2 * (mu - y) ** 2 + (1 - w) ** 2 * sd_data ** 2
