"""The plant: a vehicle in a pool, driven by integer PWM, producing the hidden truth record (world/README.md).

    P = Plant(vehicles.load('owner_cat'), pool.preset('basin'), faults=Faults(derate={0: 0.65}), env=Env(), seed=1,
              pos=(20, 12, 0), rpy=(0, 0, 0))
    chunk = P.step(np.array([1600, 1400, 1600, 1400]), 0.02)        # one 50 Hz command period
    truth = P.truth()

Integration: the rigid body, added mass (full 6x6), Coriolis, linear (6x6) and quadratic damping, gravity and the
uniform current are CRANE ``marine6.nb_deriv`` (Fossen 2011 eq. 10.1). A numba RK4 (the stage arithmetic of
``marine6.nb_step``, via ``marine6._stage``) adds at *every stage* the external wrench of this module: thrusters
and fins, buoyancy columns and the free surface, cross-flow strips, coupled/speed-dependent terms, wave
resistance, wall/floor contact, wall/surface proximity (added mass + Lagrangian forces + drag), waterfall jet,
tether and wind. The kernel's buoyancy B is 0 (the columns carry it) and its thrust columns are 0 (thrusters enter
as external wrench); its thruster lag slots integrate the rotor speeds. The configuration-dependent added mass of
the proximity model is applied by solving (M + dM) nu_dot = M nu_dot_kernel at each stage.

Actuator pipeline, battery and wind gusts are advanced once per internal step (zero-order hold inside the step).
Randomness: unit-to-unit spread from ``numpy.random.default_rng(SeedSequence([seed, 1]))``; gusts from the
counter-based ``marine6.normal`` (seed, counter). Deterministic for a seed; float64 throughout.

Independent-truth tier (world/indep.py; ``veh.indep``): strip-integrated cross-flow on every vehicle with
geometry weights, an alternative (resultant-velocity, Reynolds-dependent) damping family, Cummins fluid memory
(6 hidden filter states integrated with the RK4), thruster-hull Coanda and thruster-thruster jet losses, and
multi-segment wall/surface images with a 6x6 configuration-dependent added mass. Off (``veh.indep is None``) the
plant is bit-identical to the Fossen tier.

To upstream to CRANE: (1) a stage-wise external-wrench hook in nb_step/nb_advance (this module re-implements the
RK4 loop around nb_deriv to get it); (2) a configuration-dependent added-mass term; (3) the profile schema
extensions listed in world/vehicles.py; (4) a position-dependent current.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

CRANE = Path(os.environ.get('CRANE_ML', Path.home() / 'crane_ml'))
if str(CRANE) not in sys.path:
    sys.path.append(str(CRANE))   # append: ~/crane_ml has its own `bench` package that must not shadow ours
from engine.jit import numba                                   # noqa: E402
from engine.kernels import marine6 as K                        # noqa: E402
from engine.kernels import marine6_ref as REF                  # noqa: E402

from . import thrusters as TH                                  # noqa: E402
from .battery import OCV_CELL, OCV_SOC                         # noqa: E402
from . import indep as IND                                    # noqa: E402
from .faults import Faults                                     # noqa: E402
from .pool import EI, Env, Pool, env_array                     # noqa: E402

NT = K.NT
NS = 4                                     # servo slots
NSTRIP = 32                                # max strip stations
HMAX = 512                                 # command history ring
POS, QUAT, NU, THR, S = K.POS, K.QUAT, K.NU, K.THR, K.S
MRB, MA, DL, DQ, TC, FMIN, FMAX, CUR = K.MRB, K.MA, K.DL, K.DQ, K.TC, K.FMIN, K.FMAX, K.CUR
TPI = TH.TPI
T_PX, T_PY, T_PZ, T_DX, T_DY, T_DZ = (TPI[k] for k in ('px', 'py', 'pz', 'dx', 'dy', 'dz'))
T_DBL, T_DBH, T_PMIN, T_PMAX, T_DEAD, T_SLEW, T_TAU = (TPI[k] for k in ('db_lo', 'db_hi', 'pwm_min', 'pwm_max',
                                                                       'dead_time', 'slew', 'tau'))
T_GAIN, T_SIGN, T_KE, T_A, T_KTF, T_KTR, T_CB, T_CJ, T_D, T_KX, T_QT, T_QUANT, T_VENT, T_VON, T_VFL, T_IMAX, T_CHAN = (
    TPI[k] for k in ('gain', 'sign', 'ke', 'a', 'kTf', 'kTr', 'cb', 'cJ', 'D', 'kx', 'qT', 'quant', 'vent',
                     'vent_onset', 'vent_floor', 'i_max', 'chan'))
T_CJR = TPI['cJr']
# servo row
SP_CHAN, SP_RPU, SP_MAX, SP_RATE, SP_RA, SP_CA, SP_RB, SP_CB, SP_DEAD = range(9)
NSP = 9
# vehicle misc row
VMF = ('g', 'a_eq', 'ma_iso', 'dq_u', 'dq_v', 'dq_w', 'teth', 'tax', 'tay', 'taz', 'wres', 'wS', 'wL', 'wcw', 'wfn0',
       'wfnw', 'wind', 'AF', 'AL', 'Lw', 'asv', 'vol_full', 'nthr', 'nsrv', 'ncol', 'ncon', 'nxt', 'nwall', 'fixed')
VM = {k: i for i, k in enumerate(VMF)}
# aux workspace
A_THR = 0
A_TT = 8
A_TE = 14
A_CON, A_CF, A_WD, A_ALT, A_DEP, A_SZ, A_SUB = 20, 21, 22, 23, 24, 25, 26
A_WAT = 27
A_DM = 30                                  # 6x6 configuration-dependent added mass (row-major)
A_DMON = 66
NAUX = 67
NSEG = 16                                  # max wall-image segments (independent tier)
NU_W = IND.NU_W
# independent-tier scalar row
IAF = ('mem', 'beta', 'dA0', 'dA1', 'dA2', 'dA3', 'dA4', 'dA5', 'damp', 'kappa', 'c0', 'c1', 'c2', 'kind0', 'kind1',
       'kind2', 'lr0', 'lr1', 'lr2', 'fr0', 'fr1', 'fr2', 'sd0', 'sd1', 'sf0', 'sf1', 'thr', 'kco', 'ktt', 'wall',
       'nseg', 'wallg', 'zlat')
IA = {k: i for i, k in enumerate(IAF)}
NTJ = 4 + 2 * NT                           # thruster interaction row: coanda fwd/rev, Tmax, spare, jet G[j, sign]
# record columns
REC = (('t', 1), ('pos', 3), ('q', 4), ('nu', 6), ('nu_dot', 6), ('f', 3), ('water_n', 3), ('thrust', NT),
       ('rotor', NT), ('duty', NT), ('pwm_esc', NT), ('servo', NS), ('tau_thr', 6), ('tau_env', 6), ('volt', 1),
       ('current', 1), ('soc', 1), ('contact', 1), ('contact_force', 1), ('wall_dist', 1), ('altitude', 1),
       ('depth', 1), ('surface_z', 1), ('submerged', 1))
RI = {}
_o = 0
for _n, _k in REC:
    RI[_n] = (_o, _k)
    _o += _k
NREC = _o
R_T, R_POS, R_Q, R_NU, R_NUD, R_F, R_WAT, R_THR, R_ROT, R_DUTY, R_PWM, R_SRV, R_TT, R_TE = (
    RI[k][0] for k in ('t', 'pos', 'q', 'nu', 'nu_dot', 'f', 'water_n', 'thrust', 'rotor', 'duty', 'pwm_esc', 'servo',
                       'tau_thr', 'tau_env'))
R_V, R_I, R_SOC, R_CON, R_CF, R_WD, R_ALT, R_DEP, R_SZ, R_SUB = (
    RI[k][0] for k in ('volt', 'current', 'soc', 'contact', 'contact_force', 'wall_dist', 'altitude', 'depth',
                       'surface_z', 'submerged'))
E_RHO, E_G, E_RHOA = EI['rho'], EI['g'], EI['rho_air']
NEUTRAL = 1500.0

for _k, _i in VM.items():                 # numba reads module-level ints, not dicts
    globals()[f'VM_{_k}'] = _i
for _k, _i in EI.items():
    globals()[f'EI_{_k}'] = _i
for _k, _i in IA.items():
    globals()[f'IA_{_k}'] = _i

_jit = numba.njit(cache=True, fastmath=False)


# ============================================================================================================
# numba core
# ============================================================================================================
@_jit
def _rotm(x, R):
    w, qx, qy, qz = x[3], x[4], x[5], x[6]
    R[0, 0] = 1 - 2 * (qy * qy + qz * qz)
    R[0, 1] = 2 * (qx * qy - qz * w)
    R[0, 2] = 2 * (qx * qz + qy * w)
    R[1, 0] = 2 * (qx * qy + qz * w)
    R[1, 1] = 1 - 2 * (qx * qx + qz * qz)
    R[1, 2] = 2 * (qy * qz - qx * w)
    R[2, 0] = 2 * (qx * qz - qy * w)
    R[2, 1] = 2 * (qy * qz + qx * w)
    R[2, 2] = 1 - 2 * (qx * qx + qy * qy)


@_jit
def _surf(waves, nw, x, y, t):
    z = 0.0
    for i in range(nw):
        z -= waves[i, 0] * math.cos(waves[i, 2] * x + waves[i, 3] * y - waves[i, 1] * t + waves[i, 4])
    return z


@_jit
def _jet(ep, x, y, z, out):
    """Water velocity of the waterfall jet at (x, y, z) NED (adds into out[0:2])."""
    if ep[EI_jet_on] == 0.0:
        return
    dx, dy = x - ep[EI_jet_x], y - ep[EI_jet_y]
    cx, cy = ep[EI_jet_cx], ep[EI_jet_cy]
    s = dx * cx + dy * cy
    if s <= 0.0:
        return
    yl = -dx * cy + dy * cx
    b0 = ep[EI_jet_b0]
    um = ep[EI_jet_U0] * min(1.0, ep[EI_jet_K] * math.sqrt(b0 / s))
    bh = max(ep[EI_jet_spread] * s, 0.5 * b0)
    u = um * math.exp(-0.693 * (yl / bh) ** 2) * math.exp(-max(z, 0.0) / ep[EI_jet_dz])
    out[0] += u * cx
    out[1] += u * cy


@_jit
def _cf_fric(Re):
    """world.indep.cf_friction (Blasius / Prandtl-Schlichting transitional skin friction)."""
    Re = max(Re, 1e3)
    a = 1.328 / math.sqrt(Re)
    b = 0.455 / math.log10(Re) ** 2.58 - 1700.0 / Re
    return a if a > b else b


@_jit
def _cd_bluff(Re):
    """world.indep.cd_bluff: 1 + 10 Re^(-2/3)."""
    return 1.0 + 10.0 * max(Re, 1.0) ** (-2.0 / 3.0)


@_jit
def _smax(h, hmin):
    d = h - hmin
    return 0.5 * (h + hmin + math.sqrt(d * d + 1e-4))


@_jit
def _ext(x, t, p, tp, sp, ast, ep, walls, waves, cols, cpts, strips, xt, vm, gust, tau, aux, R, ia, sw, seg, tj,
         xm, dxm):
    """External wrench (body, about the origin) at state x, time t (memory states xm); fills aux and the memory
    derivative dxm."""
    for i in range(NAUX):
        aux[i] = 0.0
    for i in range(6):
        tau[i] = 0.0
    _rotm(x, R)
    rho, g = ep[E_RHO], ep[E_G]
    nthr, nsrv, ncol, ncon, nxt, nwall = int(vm[VM_nthr]), int(vm[VM_nsrv]), int(vm[VM_ncol]), \
        int(vm[VM_ncon]), int(vm[VM_nxt]), int(vm[VM_nwall])
    nw = int(ep[EI_nwaves])
    px, py, pz = x[0], x[1], x[2]
    u, v, w, pr, qr, rr = x[7], x[8], x[9], x[10], x[11], x[12]
    # ---- water velocity at the origin (uniform current in the kernel + jet) ----
    wat = np.zeros(3)
    wat[0], wat[1], wat[2] = p[CUR], p[CUR + 1], p[CUR + 2]
    jt = np.zeros(3)
    _jet(ep, px, py, pz, jt)
    for i in range(3):
        wat[i] += jt[i]
        aux[A_WAT + i] = wat[i]
    nr = np.empty(6)                       # velocity relative to the total water velocity, body
    nu_u = np.empty(6)                     # relative to the uniform current only (what the kernel uses)
    for i in range(3):
        wb = R[0, i] * wat[0] + R[1, i] * wat[1] + R[2, i] * wat[2]
        cb = R[0, i] * p[CUR] + R[1, i] * p[CUR + 1] + R[2, i] * p[CUR + 2]
        nr[i] = x[7 + i] - wb
        nu_u[i] = x[7 + i] - cb
        nr[3 + i] = x[10 + i]
        nu_u[3 + i] = x[10 + i]
    zs0 = _surf(waves, nw, px, py, t)
    aux[A_SZ] = zs0
    aux[A_DEP] = pz - zs0
    aux[A_ALT] = ep[EI_floor] - pz
    # ---- thrusters ----
    thr_on = ia[IA_thr] > 0.0
    T0a = np.zeros(NT)                     # nominal thrust of every unit (independent tier: interaction weights)
    if thr_on:
        for i in range(nthr):
            om = x[THR + i]
            T0a[i] = (tp[i, T_KTF] if om >= 0.0 else tp[i, T_KTR]) * om * om
    for i in range(nthr):
        om = x[THR + i]
        rx, ry, rz = tp[i, T_PX], tp[i, T_PY], tp[i, T_PZ]
        dx, dy, dz = tp[i, T_DX], tp[i, T_DY], tp[i, T_DZ]
        vpx = nr[0] + qr * rz - rr * ry
        vpy = nr[1] + rr * rx - pr * rz
        vpz = nr[2] + pr * ry - qr * rx
        Va = vpx * dx + vpy * dy + vpz * dz
        ex, ey, ez = vpx - Va * dx, vpy - Va * dy, vpz - Va * dz
        Vp = math.sqrt(ex * ex + ey * ey + ez * ez)
        kT = tp[i, T_KTF] if om >= 0.0 else tp[i, T_KTR]
        T0 = kT * om * om
        aom = abs(om)
        eff = 1.0
        if aom > 1e-6:
            sg = 1.0 if om >= 0.0 else -1.0
            eff = 1.0 - (tp[i, T_CJ] if om >= 0.0 else tp[i, T_CJR]) * sg * Va / aom
            eff = min(max(eff, -0.3), 1.5)
        Dp = tp[i, T_D]
        Vj = math.sqrt(2.0 * T0 / (rho * 0.25 * math.pi * Dp * Dp) + 0.0025)
        fac = 1.0 - tp[i, T_KX] * math.tanh(Vp / Vj)
        if thr_on:
            hco = tj[i, 0] if om >= 0.0 else tj[i, 1]
            qq = Vp / Vj
            fac *= 1.0 - ia[IA_kco] * hco * math.exp(-qq * qq)
            ai = T0a[i] / tj[i, 2]
            loss = 0.0
            for j in range(nthr):
                if j != i:
                    gj = tj[i, 4 + 2 * j] if x[THR + j] >= 0.0 else tj[i, 5 + 2 * j]
                    if gj > 0.0:
                        loss += gj * math.tanh(2.0 * (T0a[j] / tj[j, 2]) / (ai + 1e-2))
            fac *= 1.0 - 0.8 * math.tanh(ia[IA_ktt] * loss / 0.8)
        if tp[i, T_VENT] > 0.0:
            zt = pz + R[2, 0] * rx + R[2, 1] * ry + R[2, 2] * rz
            xt_ = px + R[0, 0] * rx + R[0, 1] * ry + R[0, 2] * rz
            yt_ = py + R[1, 0] * rx + R[1, 1] * ry + R[1, 2] * rz
            hi = zt - _surf(waves, nw, xt_, yt_, t)
            on, fl = tp[i, T_VON], tp[i, T_VFL]
            if hi >= on:
                vf = 1.0
            elif hi >= 0.0:
                vf = fl + (1.0 - fl) * hi / on
            elif hi > -0.5 * Dp:
                vf = fl * (1.0 + 2.0 * hi / Dp)
            else:
                vf = 0.0
            fac *= vf
        T = (1.0 if om >= 0.0 else -1.0) * T0 * eff * fac * tp[i, T_GAIN]
        aux[A_THR + i] = T
        fx, fy, fz = T * dx, T * dy, T * dz
        qt = tp[i, T_QT] * T
        aux[A_TT + 0] += fx
        aux[A_TT + 1] += fy
        aux[A_TT + 2] += fz
        aux[A_TT + 3] += ry * fz - rz * fy + qt * dx
        aux[A_TT + 4] += rz * fx - rx * fz + qt * dy
        aux[A_TT + 5] += rx * fy - ry * fx + qt * dz
    # ---- fins (servo angles in ast[NT + j]) ----
    for j in range(nsrv):
        d = ast[NT + j]
        q2 = nr[0] * abs(nr[0]) * d
        aux[A_TT + int(sp[j, SP_RA])] += sp[j, SP_CA] * q2
        aux[A_TT + int(sp[j, SP_RB])] += sp[j, SP_CB] * q2
    te = np.zeros(6)
    # ---- buoyancy columns and the free surface ----
    vsub = 0.0
    r22 = max(R[2, 2], 0.2)
    for e in range(ncol):
        cx, cy, cz, dA, H = cols[e, 0], cols[e, 1], cols[e, 2], cols[e, 3], cols[e, 4]
        bz_ = cz + 0.5 * H                                  # column bottom (body)
        wx = px + R[0, 0] * cx + R[0, 1] * cy + R[0, 2] * bz_
        wy = py + R[1, 0] * cx + R[1, 1] * cy + R[1, 2] * bz_
        wz = pz + R[2, 0] * cx + R[2, 1] * cy + R[2, 2] * bz_
        zs = zs0 if nw == 0 else _surf(waves, nw, wx, wy, t)
        hs = (wz - zs) / r22
        if hs <= 0.0:
            continue
        if hs > H:
            hs = H
        V = dA * hs
        vsub += V
        Fb = rho * g * V                                    # upward (-z NED)
        fbx, fby, fbz = -Fb * R[2, 0], -Fb * R[2, 1], -Fb * R[2, 2]
        ax_, ay_, az_ = cx, cy, bz_ - 0.5 * hs
        te[0] += fbx
        te[1] += fby
        te[2] += fbz
        te[3] += ay_ * fbz - az_ * fby
        te[4] += az_ * fbx - ax_ * fbz
        te[5] += ax_ * fby - ay_ * fbx
    aux[A_SUB] = vsub / vm[VM_vol_full]
    # ---- cross-flow strips (lateral: v, r; vertical: w, q) ----
    damp = ia[IA_damp] > 0.0
    kap = ia[IA_kappa]
    nl = int(strips[0, 1])
    if nl > 0:
        kdx = strips[0, 0]
        zl = ia[IA_zlat]
        fy = 0.0
        mz = 0.0
        for j in range(nl):
            xs = strips[0, 2 + j]
            ww = nr[1] + xs * rr - zl * pr
            if damp and ia[IA_sd0] > 0.0:
                we = math.sqrt(ww * ww + kap * (nr[0] * nr[0] + nr[2] * nr[2]))
                f = -kdx * sw[0, j] * _cd_bluff(we * ia[IA_sd0] / NU_W) / ia[IA_sf0] * ww * we
            else:
                f = -kdx * sw[0, j] * ww * abs(ww)
            fy += f
            mz += xs * f
        te[1] += fy
        te[5] += mz
        te[3] -= zl * fy
    nv = int(strips[1, 1])
    if nv > 0:
        kdx = strips[1, 0]
        fz = 0.0
        my = 0.0
        for j in range(nv):
            xs = strips[1, 2 + j]
            ww = nr[2] - xs * qr
            if damp and ia[IA_sd1] > 0.0:
                we = math.sqrt(ww * ww + kap * (nr[0] * nr[0] + nr[1] * nr[1]))
                f = -kdx * sw[1, j] * _cd_bluff(we * ia[IA_sd1] / NU_W) / ia[IA_sf1] * ww * we
            else:
                f = -kdx * sw[1, j] * ww * abs(ww)
            fz += f
            my -= xs * f
        te[2] += fz
        te[4] += my
    # ---- independent tier: alternative damping family on the translational axes not carried by strips ----
    if damp:
        s2 = nr[0] * nr[0] + nr[1] * nr[1] + nr[2] * nr[2]
        for i in range(3):
            kind = ia[IA_kind0 + i]
            if kind == 0.0:
                continue
            ui = nr[i]
            ue = math.sqrt(ui * ui + kap * (s2 - ui * ui))
            if kind == 1.0:
                fs = _cf_fric(ue * ia[IA_lr0 + i] / NU_W) / ia[IA_fr0 + i]
            else:
                fs = _cd_bluff(ue * ia[IA_lr0 + i] / NU_W) / ia[IA_fr0 + i]
            te[i] -= ia[IA_c0 + i] * fs * ui * ue
    # ---- independent tier: fluid memory (Cummins, first order per DOF) ----
    if ia[IA_mem] > 0.0:
        bm = ia[IA_beta]
        for i in range(6):
            dv = nr[i] - xm[i]
            te[i] -= ia[IA_dA0 + i] * bm * dv
            dxm[i] = bm * dv
    # ---- coupled / speed-dependent terms ----
    for k in range(nxt):
        a = nr[int(xt[k, 1])]
        b = nr[int(xt[k, 2])]
        if xt[k, 3] > 0.5:
            b = abs(b)
        te[int(xt[k, 0])] += xt[k, 4] * a * b
    # ---- jet: drag on the extra relative velocity (kernel damping uses the uniform current only) ----
    if ep[EI_jet_on] != 0.0:
        for i in range(6):
            d1 = 0.0
            d2 = 0.0
            for j in range(6):
                d1 += p[DL + 6 * i + j] * nu_u[j]
                d2 += p[DL + 6 * i + j] * nr[j]
            d1 += p[DQ + i] * abs(nu_u[i]) * nu_u[i]
            d2 += p[DQ + i] * abs(nr[i]) * nr[i]
            te[i] += d1 - d2
    # ---- wave resistance (ASV) ----
    if vm[VM_wres] > 0.0:
        Fn = abs(nr[0]) / math.sqrt(g * vm[VM_wL])
        cw = vm[VM_wcw] * math.exp(-((Fn - vm[VM_wfn0]) / vm[VM_wfnw]) ** 2)
        te[0] -= 0.5 * rho * vm[VM_wS] * cw * nr[0] * abs(nr[0])
    # ---- contact with walls and floor ----
    ck, cc, mu, veps = ep[EI_ck], ep[EI_cc], ep[EI_cmu], ep[EI_cveps]
    cfx, cfy, cfz = 0.0, 0.0, 0.0
    ncont = 0
    for c in range(ncon):
        rcx, rcy, rcz = cpts[c, 0], cpts[c, 1], cpts[c, 2]
        Px = px + R[0, 0] * rcx + R[0, 1] * rcy + R[0, 2] * rcz
        Py = py + R[1, 0] * rcx + R[1, 1] * rcy + R[1, 2] * rcz
        Pz = pz + R[2, 0] * rcx + R[2, 1] * rcy + R[2, 2] * rcz
        bvx = u + qr * rcz - rr * rcy
        bvy = v + rr * rcx - pr * rcz
        bvz = w + pr * rcy - qr * rcx
        vx = R[0, 0] * bvx + R[0, 1] * bvy + R[0, 2] * bvz
        vy = R[1, 0] * bvx + R[1, 1] * bvy + R[1, 2] * bvz
        vz = R[2, 0] * bvx + R[2, 1] * bvy + R[2, 2] * bvz
        for wi in range(nwall + 1):
            if wi < nwall:
                nx_, ny_, nz_ = walls[wi, 0], walls[wi, 1], 0.0
                pen = nx_ * Px + ny_ * Py - walls[wi, 2]
            else:
                nx_, ny_, nz_ = 0.0, 0.0, 1.0
                pen = Pz - ep[EI_floor]
            if pen <= 0.0:
                continue
            vn = nx_ * vx + ny_ * vy + nz_ * vz
            Fn = ck * pen + cc * vn
            if Fn <= 0.0:
                continue
            ncont += 1
            tx, ty, tz = vx - vn * nx_, vy - vn * ny_, vz - vn * nz_
            vt = math.sqrt(tx * tx + ty * ty + tz * tz)
            ff = 0.0
            if vt > 1e-12:
                ff = -mu * Fn * math.tanh(vt / veps) / vt
            Fx = -Fn * nx_ + ff * tx
            Fy = -Fn * ny_ + ff * ty
            Fz = -Fn * nz_ + ff * tz
            cfx += Fx
            cfy += Fy
            cfz += Fz
            fbx = R[0, 0] * Fx + R[1, 0] * Fy + R[2, 0] * Fz
            fby = R[0, 1] * Fx + R[1, 1] * Fy + R[2, 1] * Fz
            fbz = R[0, 2] * Fx + R[1, 2] * Fy + R[2, 2] * Fz
            te[0] += fbx
            te[1] += fby
            te[2] += fbz
            te[3] += rcy * fbz - rcz * fby
            te[4] += rcz * fbx - rcx * fbz
            te[5] += rcx * fby - rcy * fbx
    aux[A_CON] = 1.0 if ncont > 0 else 0.0
    aux[A_CF] = math.sqrt(cfx * cfx + cfy * cfy + cfz * cfz)
    # ---- wall distance and proximity (image method) ----
    wd = 1e9
    for wi in range(nwall):
        h = walls[wi, 2] - (walls[wi, 0] * px + walls[wi, 1] * py)
        if h < wd:
            wd = h
    aux[A_WD] = wd
    if ep[EI_prox] > 0.0 and ia[IA_wall] > 0.0:
        _wall_segments(x, nr, R, ep, walls, vm, seg, ia, zs0, nwall, te, aux)
    elif ep[EI_prox] > 0.0:
        a = vm[VM_a_eq]
        mag = vm[VM_ma_iso] * ep[EI_wm_gain]
        hmin = 1.2 * a
        vwx = R[0, 0] * nr[0] + R[0, 1] * nr[1] + R[0, 2] * nr[2]     # relative-to-water velocity, NED
        vwy = R[1, 0] * nr[0] + R[1, 1] * nr[1] + R[1, 2] * nr[2]
        vwz = R[2, 0] * nr[0] + R[2, 1] * nr[1] + R[2, 2] * nr[2]
        vex = R[0, 0] * u + R[0, 1] * v + R[0, 2] * w                  # earth velocity, NED
        vey = R[1, 0] * u + R[1, 1] * v + R[1, 2] * w
        vez = R[2, 0] * u + R[2, 1] * v + R[2, 2] * w
        DM = np.zeros((3, 3))
        Fw = np.zeros(3)
        gsum = 0.0
        nb = nwall + 1 + (0 if vm[VM_asv] > 0.0 else 1)
        for wi in range(nb):
            if wi < nwall:
                n0, n1, n2 = walls[wi, 0], walls[wi, 1], 0.0
                h = walls[wi, 2] - (n0 * px + n1 * py)
            elif wi == nwall:
                n0, n1, n2 = 0.0, 0.0, 1.0
                h = ep[EI_floor] - pz
            else:
                n0, n1, n2 = 0.0, 0.0, -1.0
                h = pz - zs0
            he = _smax(h, hmin)
            gg = (a / he) ** 3
            if gg < 1e-6:
                continue
            gsum += gg
            dd = h - hmin
            dg = -3.0 * gg / he * 0.5 * (1.0 + dd / math.sqrt(dd * dd + 1e-4))     # d g / d h through the clamp
            nn = (n0, n1, n2)
            hdot = -(n0 * vex + n1 * vey + n2 * vez)
            # tensor T = 3/8 n n^T + 3/16 (I - n n^T)
            vdotn = n0 * vwx + n1 * vwy + n2 * vwz
            vv = vwx * vwx + vwy * vwy + vwz * vwz
            vTv = 0.375 * vdotn * vdotn + 0.1875 * (vv - vdotn * vdotn)       # v^T T v
            for r_ in range(3):
                for c_ in range(3):
                    DM[r_, c_] += mag * gg * (0.1875 * nn[r_] * nn[c_] + (0.1875 if r_ == c_ else 0.0))
            Tv0 = 0.1875 * vwx + 0.1875 * vdotn * n0
            Tv1 = 0.1875 * vwy + 0.1875 * vdotn * n1
            Tv2 = 0.1875 * vwz + 0.1875 * vdotn * n2
            Fw[0] += -mag * dg * hdot * Tv0 - 0.5 * mag * dg * vTv * n0
            Fw[1] += -mag * dg * hdot * Tv1 - 0.5 * mag * dg * vTv * n1
            Fw[2] += -mag * dg * hdot * Tv2 - 0.5 * mag * dg * vTv * n2
        if gsum > 1e-6:
            for i in range(3):
                te[i] += R[0, i] * Fw[0] + R[1, i] * Fw[1] + R[2, i] * Fw[2]
            kd = ep[EI_wd_k] * gsum
            te[0] -= kd * vm[VM_dq_u] * nr[0] * abs(nr[0])
            te[1] -= kd * vm[VM_dq_v] * nr[1] * abs(nr[1])
            te[2] -= kd * vm[VM_dq_w] * nr[2] * abs(nr[2])
            for i in range(3):                      # body dM = R^T DM R
                for j in range(3):
                    s_ = 0.0
                    for k in range(3):
                        for l in range(3):
                            s_ += R[k, i] * DM[k, l] * R[l, j]
                    aux[A_DM + 6 * i + j] = s_
            aux[A_DMON] = 1.0
    # ---- tether ----
    if ep[EI_teth_on] > 0.0 and vm[VM_teth] > 0.0:
        rax, ray, raz = vm[VM_tax], vm[VM_tay], vm[VM_taz]
        Px = px + R[0, 0] * rax + R[0, 1] * ray + R[0, 2] * raz
        Py = py + R[1, 0] * rax + R[1, 1] * ray + R[1, 2] * raz
        Pz = pz + R[2, 0] * rax + R[2, 1] * ray + R[2, 2] * raz
        bvx = nr[0] + qr * raz - rr * ray
        bvy = nr[1] + rr * rax - pr * raz
        bvz = nr[2] + pr * ray - qr * rax
        vx = R[0, 0] * bvx + R[0, 1] * bvy + R[0, 2] * bvz
        vy = R[1, 0] * bvx + R[1, 1] * bvy + R[1, 2] * bvz
        vz = R[2, 0] * bvx + R[2, 1] * bvy + R[2, 2] * bvz
        lx, ly, lz = Px - ep[EI_teth_ax], Py - ep[EI_teth_ay], Pz - ep[EI_teth_az]
        dist = math.sqrt(lx * lx + ly * ly + lz * lz + 1e-9)
        lx, ly, lz = lx / dist, ly / dist, lz / dist
        vl = vx * lx + vy * ly + vz * lz
        ppx, ppy, ppz = vx - vl * lx, vy - vl * ly, vz - vl * lz
        vpn = math.sqrt(ppx * ppx + ppy * ppy + ppz * ppz)
        cdr = -ep[EI_teth_c] * (dist + ep[EI_teth_slack]) * vpn
        Fx, Fy, Fz = cdr * ppx, cdr * ppy, cdr * ppz
        if dist > ep[EI_teth_len]:
            ft = ep[EI_teth_k] * (dist - ep[EI_teth_len]) + ep[EI_teth_cd] * max(vl, 0.0)
            Fx -= ft * lx
            Fy -= ft * ly
            Fz -= ft * lz
        fbx = R[0, 0] * Fx + R[1, 0] * Fy + R[2, 0] * Fz
        fby = R[0, 1] * Fx + R[1, 1] * Fy + R[2, 1] * Fz
        fbz = R[0, 2] * Fx + R[1, 2] * Fy + R[2, 2] * Fz
        te[0] += fbx
        te[1] += fby
        te[2] += fbz
        te[3] += ray * fbz - raz * fby
        te[4] += raz * fbx - rax * fbz
        te[5] += rax * fby - ray * fbx
    # ---- wind (ASV) ----
    if ep[EI_wind_on] > 0.0 and vm[VM_wind] > 0.0:
        V = ep[EI_wind_mean] + gust[0]
        wnx, wny = V * math.cos(ep[EI_wind_dir]), V * math.sin(ep[EI_wind_dir])
        urw = R[0, 0] * wnx + R[1, 0] * wny - u
        vrw = R[0, 1] * wnx + R[1, 1] * wny - v
        Vr = math.sqrt(urw * urw + vrw * vrw)
        if Vr > 1e-9:
            q = 0.5 * ep[E_RHOA]
            gam = math.atan2(vrw, urw)
            te[0] += q * ep[EI_wind_cx] * vm[VM_AF] * Vr * urw
            te[1] += q * ep[EI_wind_cy] * vm[VM_AL] * Vr * vrw
            te[5] += q * ep[EI_wind_cn] * vm[VM_AL] * vm[VM_Lw] * Vr * Vr * math.sin(2.0 * gam)
    for i in range(6):
        aux[A_TE + i] = te[i]
        tau[i] = aux[A_TT + i] + te[i]


@_jit
def _wall_segments(x, nr, R, ep, walls, vm, seg, ia, zs0, nwall, te, aux):
    """Independent tier: image model on sphere-equivalent segments (world/indep.py 'wall'). Per segment k at body
    offset l: fluid kinetic energy 1/2 V^T D_k(X_k) V (world), V the segment's water-relative velocity; force
    -dD/dt V + 1/2 grad(V^T D V) - D R (w x (v + w x l)) (the remaining d/dt of R(v + w x l) is the mass term
    J^T R^T D R J nu_dot, J = [I, -[l]x]); moments l x F. Drag increase near boundaries on the mean image factor."""
    px, py, pz = x[0], x[1], x[2]
    u, v, w, pr, qr, rr = x[7], x[8], x[9], x[10], x[11], x[12]
    nseg = int(ia[IA_nseg])
    gain = ep[EI_wm_gain] * ia[IA_wallg]
    D6 = np.zeros((6, 6))
    gmean = 0.0
    nb = nwall + 1 + (0 if vm[VM_asv] > 0.0 else 1)
    for k in range(nseg):
        lx, ly, lz, a, share = seg[k, 0], seg[k, 1], seg[k, 2], seg[k, 3], seg[k, 4]
        mag = vm[VM_ma_iso] * gain * share
        hmin = 1.2 * a
        Px = px + R[0, 0] * lx + R[0, 1] * ly + R[0, 2] * lz
        Py = py + R[1, 0] * lx + R[1, 1] * ly + R[1, 2] * lz
        Pz = pz + R[2, 0] * lx + R[2, 1] * ly + R[2, 2] * lz
        bwx = nr[0] + qr * lz - rr * ly                  # water-relative velocity of the segment, body
        bwy = nr[1] + rr * lx - pr * lz
        bwz = nr[2] + pr * ly - qr * lx
        bex = u + qr * lz - rr * ly                      # earth velocity of the segment, body
        bey = v + rr * lx - pr * lz
        bez = w + pr * ly - qr * lx
        cx_ = qr * bez - rr * bey                        # w x (v + w x l), body
        cy_ = rr * bex - pr * bez
        cz_ = pr * bey - qr * bex
        vwx = R[0, 0] * bwx + R[0, 1] * bwy + R[0, 2] * bwz
        vwy = R[1, 0] * bwx + R[1, 1] * bwy + R[1, 2] * bwz
        vwz = R[2, 0] * bwx + R[2, 1] * bwy + R[2, 2] * bwz
        vex = R[0, 0] * bex + R[0, 1] * bey + R[0, 2] * bez
        vey = R[1, 0] * bex + R[1, 1] * bey + R[1, 2] * bez
        vez = R[2, 0] * bex + R[2, 1] * bey + R[2, 2] * bez
        wcx = R[0, 0] * cx_ + R[0, 1] * cy_ + R[0, 2] * cz_
        wcy = R[1, 0] * cx_ + R[1, 1] * cy_ + R[1, 2] * cz_
        wcz = R[2, 0] * cx_ + R[2, 1] * cy_ + R[2, 2] * cz_
        DM = np.zeros((3, 3))
        Fw = np.zeros(3)
        gsum = 0.0
        for wi in range(nb):
            if wi < nwall:
                n0, n1, n2 = walls[wi, 0], walls[wi, 1], 0.0
                h = walls[wi, 2] - (n0 * Px + n1 * Py)
            elif wi == nwall:
                n0, n1, n2 = 0.0, 0.0, 1.0
                h = ep[EI_floor] - Pz
            else:
                n0, n1, n2 = 0.0, 0.0, -1.0
                h = Pz - zs0
            he = _smax(h, hmin)
            gg = (a / he) ** 3
            if gg < 1e-7:
                continue
            gsum += gg
            dd = h - hmin
            dg = -3.0 * gg / he * 0.5 * (1.0 + dd / math.sqrt(dd * dd + 1e-4))
            hdot = -(n0 * vex + n1 * vey + n2 * vez)
            vdotn = n0 * vwx + n1 * vwy + n2 * vwz
            vv = vwx * vwx + vwy * vwy + vwz * vwz
            vTv = 0.375 * vdotn * vdotn + 0.1875 * (vv - vdotn * vdotn)
            nn = (n0, n1, n2)
            for r_ in range(3):
                for c_ in range(3):
                    DM[r_, c_] += mag * gg * (0.1875 * nn[r_] * nn[c_] + (0.1875 if r_ == c_ else 0.0))
            Fw[0] += -mag * dg * hdot * (0.1875 * vwx + 0.1875 * vdotn * n0) - 0.5 * mag * dg * vTv * n0
            Fw[1] += -mag * dg * hdot * (0.1875 * vwy + 0.1875 * vdotn * n1) - 0.5 * mag * dg * vTv * n1
            Fw[2] += -mag * dg * hdot * (0.1875 * vwz + 0.1875 * vdotn * n2) - 0.5 * mag * dg * vTv * n2
        if gsum <= 1e-7:
            continue
        gmean += share * gsum
        for i in range(3):
            Fw[i] -= DM[i, 0] * wcx + DM[i, 1] * wcy + DM[i, 2] * wcz
        fbx = R[0, 0] * Fw[0] + R[1, 0] * Fw[1] + R[2, 0] * Fw[2]
        fby = R[0, 1] * Fw[0] + R[1, 1] * Fw[1] + R[2, 1] * Fw[2]
        fbz = R[0, 2] * Fw[0] + R[1, 2] * Fw[1] + R[2, 2] * Fw[2]
        te[0] += fbx
        te[1] += fby
        te[2] += fbz
        te[3] += ly * fbz - lz * fby
        te[4] += lz * fbx - lx * fbz
        te[5] += lx * fby - ly * fbx
        Db = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                s_ = 0.0
                for k2 in range(3):
                    for l2 in range(3):
                        s_ += R[k2, i] * DM[k2, l2] * R[l2, j]
                Db[i, j] = s_
        Lx = np.zeros((3, 3))                            # [l]x
        Lx[0, 1] = -lz
        Lx[0, 2] = ly
        Lx[1, 0] = lz
        Lx[1, 2] = -lx
        Lx[2, 0] = -ly
        Lx[2, 1] = lx
        DL_ = Db @ Lx                                    # D [l]x
        LD_ = Lx @ Db                                    # [l]x D
        LDL = Lx @ Db @ Lx
        for i in range(3):
            for j in range(3):
                D6[i, j] += Db[i, j]
                D6[i, 3 + j] += -DL_[i, j]
                D6[3 + i, j] += LD_[i, j]
                D6[3 + i, 3 + j] += -LDL[i, j]
    if gmean > 1e-7:
        kd = ep[EI_wd_k] * gmean
        te[0] -= kd * vm[VM_dq_u] * nr[0] * abs(nr[0])
        te[1] -= kd * vm[VM_dq_v] * nr[1] * abs(nr[1])
        te[2] -= kd * vm[VM_dq_w] * nr[2] * abs(nr[2])
        for i in range(6):
            for j in range(6):
                aux[A_DM + 6 * i + j] = D6[i, j]
        aux[A_DMON] = 1.0


@_jit
def _solve6(M, b):
    """Solve M x = b (6x6, partial pivoting), in place on copies; returns x."""
    A = M.copy()
    x = b.copy()
    for c in range(6):
        piv = c
        for r in range(c + 1, 6):
            if abs(A[r, c]) > abs(A[piv, c]):
                piv = r
        if piv != c:
            for k in range(6):
                A[c, k], A[piv, k] = A[piv, k], A[c, k]
            x[c], x[piv] = x[piv], x[c]
        for r in range(c + 1, 6):
            f = A[r, c] / A[c, c]
            for k in range(c, 6):
                A[r, k] -= f * A[c, k]
            x[r] -= f * x[c]
    for c in range(5, -1, -1):
        s = x[c]
        for k in range(c + 1, 6):
            s -= A[c, k] * x[k]
        x[c] = s / A[c, c]
    return x


@_jit
def _deriv(x, f, t, p, tp, sp, ast, ep, walls, waves, cols, cpts, strips, xt, vm, gust, k, aux, tau, R, ia, sw,
           seg, tj, xm, dxm):
    _ext(x, t, p, tp, sp, ast, ep, walls, waves, cols, cpts, strips, xt, vm, gust, tau, aux, R, ia, sw, seg, tj,
         xm, dxm)
    K.nb_deriv(x, f, tau, p, k)
    if aux[A_DMON] > 0.0:
        M = np.empty((6, 6))
        for i in range(6):
            for j in range(6):
                M[i, j] = p[MRB + 6 * i + j] + p[MA + 6 * i + j]
        a0 = np.empty(6)
        for i in range(6):
            a0[i] = k[NU + i]
        rhs = M @ a0
        for i in range(6):
            for j in range(6):
                M[i, j] += aux[A_DM + 6 * i + j]
        a = _solve6(M, rhs)
        for i in range(6):
            k[NU + i] = a[i]


@_jit
def _pwm_at(hist, hk, tq, ch):
    n = hk[1]
    head = hk[0]
    for m in range(n):
        idx = (head - 1 - m) % HMAX
        if hist[idx, 0] <= tq + 1e-12:
            return hist[idx, 1 + ch]
    return NEUTRAL


@_jit
def _run(nsteps, h, t0, x, p, tp, sp, ast, hist, hk, drops, bp, bs, ocv, ep, walls, waves, cols, cpts, strips, xt,
         vm, gust, rk, xfix, out, ia, sw, seg, tj, xm):
    nthr, nsrv = int(vm[VM_nthr]), int(vm[VM_nsrv])
    ndrop = drops.shape[0]
    f = np.zeros(NT)
    pwm_rec = np.zeros(NT)
    k1, k2, k3, k4, y = np.empty(S), np.empty(S), np.empty(S), np.empty(S), np.empty(S)
    m1, m2, m3, m4, ym = np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6)
    aux = np.zeros(NAUX)
    tau = np.zeros(6)
    R = np.empty((3, 3))
    gtau = ep[EI_wind_tau]
    for st in range(nsteps):
        t = t0 + st * h
        V = bs[2]
        # ---- ESCs ----
        for i in range(nthr):
            ch = int(tp[i, T_CHAN])
            pw = _pwm_at(hist, hk, t - tp[i, T_DEAD], ch)
            dropped = False
            for kk in range(ndrop):
                if drops[kk, 0] <= t < drops[kk, 1] and drops[kk, 2 + ch] > 0.0:
                    dropped = True
            if dropped:
                pw = NEUTRAL
            qn = tp[i, T_QUANT]
            if qn > 0.0:
                pw = math.floor(pw / qn + 0.5) * qn
            pwm_rec[i] = pw
            lo, hi = tp[i, T_DBL], tp[i, T_DBH]
            if pw > hi:
                dl = min((pw - hi) / (tp[i, T_PMAX] - hi), 1.0)
            elif pw < lo:
                dl = -min((lo - pw) / (lo - tp[i, T_PMIN]), 1.0)
            else:
                dl = 0.0
            sl = tp[i, T_SLEW]
            if sl > 0.0:
                dm = sl * h
                ast[i] += min(max(dl - ast[i], -dm), dm)
            else:
                ast[i] = dl
            d = ast[i] * tp[i, T_SIGN]
            rhs = abs(d) * max(V, 0.0)
            ke, aa = tp[i, T_KE], tp[i, T_A]
            wss = 2.0 * rhs / (ke + math.sqrt(ke * ke + 4.0 * aa * rhs))
            f[i] = wss if d >= 0.0 else -wss
        # ---- servos ----
        for j in range(nsrv):
            ch = int(sp[j, SP_CHAN])
            pw = _pwm_at(hist, hk, t - sp[j, SP_DEAD], ch)
            for kk in range(ndrop):
                if drops[kk, 0] <= t < drops[kk, 1] and drops[kk, 2 + ch] > 0.0:
                    pw = NEUTRAL
            tgt = min(max((pw - NEUTRAL) * sp[j, SP_RPU], -sp[j, SP_MAX]), sp[j, SP_MAX])
            dm = sp[j, SP_RATE] * h
            ast[NT + j] += min(max(tgt - ast[NT + j], -dm), dm)
        # ---- battery (ZOH over the step) ----
        I = bp[5]
        for i in range(nthr):
            if tp[i, T_GAIN] > 0.0:
                om = x[THR + i]
                I += min(tp[i, T_CB] * abs(ast[i]) * om * om, tp[i, T_IMAX])
        soc = bs[0]
        cells = bp[0]
        sc = min(max(soc, 0.0), 1.0) * 20.0
        j0 = min(int(sc), 19)
        oc = cells * (ocv[j0] + (sc - j0) * (ocv[j0 + 1] - ocv[j0]))
        bs[2] = max(oc - I * bp[2] - bs[1], 0.0)
        bs[3] = I
        bs[0] = soc - I * h / (3600.0 * bp[1])
        ee = math.exp(-h / bp[4])
        bs[1] = bs[1] * ee + bp[3] * I * (1.0 - ee)
        # ---- wind gust (Ornstein-Uhlenbeck, counter-based normal) ----
        if ep[EI_wind_on] > 0.0 and ep[EI_wind_sd] > 0.0:
            ph = math.exp(-h / gtau)
            gust[0] = gust[0] * ph + ep[EI_wind_sd] * math.sqrt(1.0 - ph * ph) * K.normal(rk[0], rk[1])
            rk[1] += np.uint64(1)
        # ---- RK4 with the external wrench at every stage ----
        for j in range(NT):
            f[j] = min(max(f[j], p[FMIN + j]), p[FMAX + j])
            if not p[TC + j] > 0.0:
                x[THR + j] = 0.0
        _deriv(x, f, t, p, tp, sp, ast, ep, walls, waves, cols, cpts, strips, xt, vm, gust, k1, aux, tau, R, ia, sw, seg,
               tj, xm, m1)
        K._stage(x, k1, h / 2, y, False)
        for i in range(6):
            ym[i] = xm[i] + 0.5 * h * m1[i]
        _deriv(y, f, t + h / 2, p, tp, sp, ast, ep, walls, waves, cols, cpts, strips, xt, vm, gust, k2, aux, tau, R, ia,
               sw, seg, tj, ym, m2)
        K._stage(x, k2, h / 2, y, False)
        for i in range(6):
            ym[i] = xm[i] + 0.5 * h * m2[i]
        _deriv(y, f, t + h / 2, p, tp, sp, ast, ep, walls, waves, cols, cpts, strips, xt, vm, gust, k3, aux, tau, R, ia,
               sw, seg, tj, ym, m3)
        K._stage(x, k3, h, y, False)
        for i in range(6):
            ym[i] = xm[i] + h * m3[i]
        _deriv(y, f, t + h, p, tp, sp, ast, ep, walls, waves, cols, cpts, strips, xt, vm, gust, k4, aux, tau, R, ia,
               sw, seg, tj, ym, m4)
        for i in range(S):
            k1[i] = (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6.0
        K._stage(x, k1, h, y, True)
        for i in range(S):
            x[i] = y[i]
        for i in range(6):
            xm[i] += h * (m1[i] + 2 * m2[i] + 2 * m3[i] + m4[i]) / 6.0
        if vm[VM_fixed] > 0.0:                    # bollard fixture: the body is held, the rotors run
            for i in range(THR):
                x[i] = xfix[i]
        # ---- record (derivative and aux at the new state) ----
        _deriv(x, f, t + h, p, tp, sp, ast, ep, walls, waves, cols, cpts, strips, xt, vm, gust, k1, aux, tau, R, ia, sw,
               seg, tj, xm, m1)
        o = out[st]
        o[R_T] = t + h
        for i in range(3):
            o[R_POS + i] = x[i]
        for i in range(4):
            o[R_Q + i] = x[3 + i]
        for i in range(6):
            o[R_NU + i] = x[NU + i]
            o[R_NUD + i] = k1[NU + i]
            o[R_TT + i] = aux[A_TT + i]
            o[R_TE + i] = aux[A_TE + i]
        u_, v_, w_, p_, q_, r_ = x[7], x[8], x[9], x[10], x[11], x[12]
        g = ep[E_G]
        o[R_F + 0] = k1[NU + 0] + (q_ * w_ - r_ * v_) - R[2, 0] * g
        o[R_F + 1] = k1[NU + 1] + (r_ * u_ - p_ * w_) - R[2, 1] * g
        o[R_F + 2] = k1[NU + 2] + (p_ * v_ - q_ * u_) - R[2, 2] * g
        for i in range(3):
            o[R_WAT + i] = aux[A_WAT + i]
        for i in range(NT):
            o[R_THR + i] = aux[A_THR + i]
            o[R_ROT + i] = x[THR + i]
            o[R_DUTY + i] = ast[i] * tp[i, T_SIGN] if i < nthr else 0.0
            o[R_PWM + i] = pwm_rec[i] if i < nthr else 0.0
        for j in range(NS):
            o[R_SRV + j] = ast[NT + j] if j < nsrv else 0.0
        o[R_V] = bs[2]
        o[R_I] = bs[3]
        o[R_SOC] = bs[0]
        o[R_CON] = aux[A_CON]
        o[R_CF] = aux[A_CF]
        o[R_WD] = aux[A_WD]
        o[R_ALT] = aux[A_ALT]
        o[R_DEP] = aux[A_DEP]
        o[R_SZ] = aux[A_SZ]
        o[R_SUB] = aux[A_SUB]


# ============================================================================================================
# Python wrapper
# ============================================================================================================
UNIT_SD = dict(gain=0.05, db_us=3.0, tau=0.10)       # thrusters.SOURCES['unit_sd'] (ASSUMED; sweep)


class Plant:
    """A vehicle in a pool. ``step(pwm, dt)`` holds the integer PWM command (one per channel: thrusters in profile
    order, then servos) for ``dt`` and integrates in internal steps of ``dt_internal``.

    ``restrained=True`` holds the body at its initial pose (a bollard fixture: thrusters, ESCs and battery run;
    ``tau_thr`` is the load). ``installed`` overrides every thruster's installed-vs-bench factor (scenario sweep).
    ``unit_spread=False`` removes the hidden unit-to-unit spread (tests)."""

    def __init__(self, vehicle, pool: Pool, faults: Faults | None = None, env: Env | None = None, seed: int = 0,
                 pos=(1.0, 1.0, 0.5), rpy=(0.0, 0.0, 0.0), dt_internal: float = 1.0 / 400.0, soc0=None,
                 installed=None, unit_spread: bool = True, nu=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                 restrained: bool = False):
        self.vehicle = vehicle
        self.pool = pool
        self.faults = faults if faults is not None else Faults()
        self.env = env if env is not None else Env()
        self.seed = int(seed)
        self.h = float(dt_internal)
        veh, fl, en = vehicle, self.faults, self.env
        nthr, nsrv = veh.n_thr, veh.n_srv
        if nthr > NT or nsrv > NS:
            raise ValueError('too many actuators')
        self.nthr, self.nsrv, self.nch = nthr, nsrv, nthr + nsrv
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 1]))
        g = veh.gravity
        self.gravity = g
        # ---- rigid body with body faults ----
        m, rg, I = veh.mass, np.array(veh.r_g, float), np.array(veh.inertia_cg, float)
        rg = rg + np.asarray(fl.cg_offset, float)
        cols = np.array(veh.columns, float)
        if veh.columns_scale:
            v0 = np.sum(cols[:, 3] * cols[:, 4])
            cols[:, 3] *= veh.volume / v0
            cen = np.sum(cols[:, :3] * (cols[:, 3] * cols[:, 4])[:, None], axis=0) / veh.volume
            cols[:, :3] += np.asarray(veh.r_b, float) - cen
        cols[:, 3] *= fl.buoyancy_scale
        for (mp, rp, vp) in fl.payload:
            rp = np.asarray(rp, float)
            IO = I + m * (rg @ rg * np.eye(3) - np.outer(rg, rg)) + mp * (rp @ rp * np.eye(3) - np.outer(rp, rp))
            rg = (m * rg + mp * rp) / (m + mp)
            m = m + mp
            I = IO - m * (rg @ rg * np.eye(3) - np.outer(rg, rg))
            if vp > 0:
                s = vp ** (1.0 / 3.0)
                cols = np.vstack([cols, [rp[0], rp[1], rp[2], s * s, s]])
        self.mass, self.r_g, self.inertia = m, rg, I
        params = REF.VehicleParams(m, I, rg, veh.r_b, 0.0, veh.added_mass, veh.lin_damp, veh.quad_damp, gravity=g)
        # ---- thrusters (truth: unit spread + faults) ----
        sign, gain = fl.thruster_sign(nthr), fl.thruster_gain(nthr)
        chan = fl.channel_of(nthr)
        tp = np.zeros((NT, TH.NTP))
        for i, spec in enumerate(veh.thrusters):
            r = TH.row(spec, i)
            if installed is not None:
                r[T_GAIN] = float(installed)
            d = fl.thruster_rotation(i) @ r[T_DX:T_DZ + 1]
            r[T_DX:T_DZ + 1] = d / np.linalg.norm(d)
            if unit_spread:
                r[T_GAIN] *= 1.0 + UNIT_SD['gain'] * rng.standard_normal()
                r[T_DBL] += UNIT_SD['db_us'] * rng.standard_normal()
                r[T_DBH] += UNIT_SD['db_us'] * rng.standard_normal()
                r[T_TAU] = max(0.02, r[T_TAU] * (1.0 + UNIT_SD['tau'] * rng.standard_normal()))
            r[T_GAIN] *= gain[i]
            r[T_SIGN] = sign[i]
            r[T_CHAN] = chan[i]
            tp[i] = r
        self.tp = tp
        ths = [REF.Thruster(tp[i, T_PX:T_PZ + 1], tp[i, T_DX:T_DZ + 1], 1e6, 1e6, tp[i, T_TAU]) for i in range(nthr)]
        p = K.pack_params(params, ths, en.current, 1.0, None, 1)
        p[K.TT:K.TT + 6 * NT] = 0.0
        p[FMIN:FMIN + NT] = -1e6
        p[FMAX:FMAX + NT] = 1e6
        # ---- cross-flow strips (replace the card's quadratic entries they reproduce) ----
        strips = np.zeros((2, 2 + NSTRIP))
        dq = veh.quad_damp
        for row, key, (a, b) in ((0, 'lateral', (1, 5)), (1, 'vertical', (2, 4))):
            n = int(veh.strips.get(key, 0))
            if n > 0 and dq[a] > 0 and dq[b] > 0:
                n = min(n, NSTRIP)
                uu = (np.arange(n) + 0.5) / n - 0.5
                L = (dq[b] / dq[a] / np.mean(np.abs(uu) ** 3)) ** (1.0 / 3.0)
                strips[row, 0] = dq[a] / L * (L / n)
                strips[row, 1] = n
                strips[row, 2:2 + n] = uu * L
                p[DQ + a] = 0.0
                p[DQ + b] = 0.0
        self.p = p
        # ---- servos ----
        sp = np.zeros((NS, NSP))
        for j, s in enumerate(veh.servos):
            sp[j] = [nthr + j, s['rad_per_us'], s['max_rad'], s['rate'], s['row_a'], s['coef_a'], s['row_b'],
                     s['coef_b'], s.get('dead_time', 0.05)]
        self.sp = sp
        # ---- vehicle misc ----
        vm = np.zeros(len(VMF))
        vfull = float(np.sum(cols[:, 3] * cols[:, 4]))
        vsub_ref = veh.volume if veh.surface else vfull
        vm[VM_g] = g
        vm[VM_a_eq] = (3.0 * vsub_ref / (4.0 * np.pi)) ** (1.0 / 3.0)
        vm[VM_ma_iso] = float(np.trace(veh.added_mass[:3, :3]) / 3.0)
        vm[VM_dq_u], vm[VM_dq_v], vm[VM_dq_w] = dq[0], dq[1], dq[2]
        if veh.tether_attach is not None:
            vm[VM_teth] = 1.0
            vm[VM_tax:VM_taz + 1] = veh.tether_attach
        if veh.wave_res:
            w = veh.wave_res
            vm[VM_wres] = 1.0
            vm[VM_wS], vm[VM_wL], vm[VM_wcw], vm[VM_wfn0], vm[VM_wfnw] = (w['S'], w['L'], w['cw'],
                                                                                       w['fn0'], w['fnw'])
        if veh.wind:
            vm[VM_wind] = 1.0
            vm[VM_AF], vm[VM_AL], vm[VM_Lw] = veh.wind['AF'], veh.wind['AL'], veh.wind['L']
        vm[VM_asv] = 1.0 if veh.surface else 0.0
        vm[VM_vol_full] = vfull
        vm[VM_nthr], vm[VM_nsrv] = nthr, nsrv
        vm[VM_ncol], vm[VM_ncon] = len(cols), len(veh.contact)
        xt = np.zeros((max(len(veh.cross_terms), 1), 5))
        for k, e in enumerate(veh.cross_terms):
            xt[k] = [e['row'], e['a'], e['b'], 0.0 if e['type'] == 'ab' else 1.0, e['value']]
        vm[VM_nxt] = len(veh.cross_terms)
        self.ep, self.walls, self.waves = env_array(en, pool, g)
        vm[VM_nwall] = len(self.walls)
        self.vm, self.cols, self.cpts, self.strips, self.xt = vm, cols, np.array(veh.contact, float), strips, xt
        # ---- independent tier (world/indep.py); zeros / ones = off ----
        self.ia = np.zeros(len(IAF))
        self.sw = np.ones((2, NSTRIP))
        self.seg = np.zeros((NSEG, 5))
        self.tj = np.zeros((NT, NTJ))
        self.tj[:, 2] = 1.0
        self.xm = np.zeros(6)
        self.indep_info = None
        if getattr(veh, 'indep', None):
            self.indep_info = _indep_setup(self, veh, cols, nthr)
        # ---- battery ----
        bat = veh.battery
        self.bp = bat.params()
        s0 = bat.soc0 if soc0 is None else float(soc0)
        self.bs = np.array([s0, 0.0, bat.ocv(s0), 0.0])
        self.ocv = OCV_CELL.astype(float)
        # ---- dropouts, command history, actuator state, gusts ----
        self.drops = fl.dropout_table(self.nch) if fl.dropouts else np.zeros((0, 2 + max(self.nch, 1)))
        self.hist = np.zeros((HMAX, 1 + max(self.nch, 1)))
        self.hk = np.zeros(2, np.int64)
        self.ast = np.zeros(NT + NS)
        self.gust = np.zeros(1)
        self.rk = np.array([np.uint64(_key(self.seed, 'gust')), np.uint64(0)], dtype=np.uint64)
        # ---- state ----
        self.x = K.init(p[None], pos, rpy)[0].copy()
        self.x[NU:NU + 6] = np.asarray(nu, float)
        self.xfix = self.x.copy()
        self.vm[VM['fixed']] = 1.0 if restrained else 0.0
        self.t = 0.0
        self._chunks = [self._initial_record()]

    # ------------------------------------------------------------------------------------------------------
    def _initial_record(self):
        out = np.zeros((1, NREC))
        tmp = self.x.copy()
        # evaluate the derivative at the initial state with zero command: run 0 steps -> compute via one call
        aux = np.zeros(NAUX)
        tau = np.zeros(6)
        k = np.zeros(S)
        R = np.empty((3, 3))
        f = np.zeros(NT)
        _deriv(tmp, f, 0.0, self.p, self.tp, self.sp, self.ast, self.ep, self.walls, self.waves, self.cols, self.cpts,
               self.strips, self.xt, self.vm, self.gust, k, aux, tau, R, self.ia, self.sw, self.seg, self.tj,
               self.xm.copy(), np.zeros(6))
        o = out[0]
        o[R_T] = 0.0
        o[R_POS:R_POS + 3] = tmp[:3]
        o[R_Q:R_Q + 4] = tmp[3:7]
        o[R_NU:R_NU + 6] = tmp[7:13]
        o[R_NUD:R_NUD + 6] = k[NU:NU + 6]
        o[R_F:R_F + 3] = k[NU:NU + 3] - R[2, :] * self.gravity
        o[R_TT:R_TT + 6] = aux[A_TT:A_TT + 6]
        o[R_TE:R_TE + 6] = aux[A_TE:A_TE + 6]
        o[R_WAT:R_WAT + 3] = aux[A_WAT:A_WAT + 3]
        o[R_PWM:R_PWM + self.nthr] = NEUTRAL
        o[R_V], o[R_I], o[R_SOC] = self.bs[2], self.bs[3], self.bs[0]
        for r_, a_ in ((R_CON, A_CON), (R_CF, A_CF), (R_WD, A_WD), (R_ALT, A_ALT), (R_DEP, A_DEP), (R_SZ, A_SZ),
                       (R_SUB, A_SUB)):
            o[r_] = aux[a_]
        return out

    def push_command(self, pwm, t=None):
        """Record a command (integer µs per channel) issued at time t (default now)."""
        pwm = np.rint(np.asarray(pwm, float)).reshape(-1)
        if pwm.size != self.nch:
            raise ValueError(f'expected {self.nch} PWM channels, got {pwm.size}')
        i = int(self.hk[0])
        self.hist[i, 0] = self.t if t is None else float(t)
        self.hist[i, 1:1 + self.nch] = pwm
        self.hk[0] = (i + 1) % HMAX
        self.hk[1] = min(int(self.hk[1]) + 1, HMAX)

    def step(self, pwm, dt=0.02):
        """Hold ``pwm`` for ``dt`` seconds; returns the truth chunk (dict of arrays) of the internal steps."""
        self.push_command(pwm)
        n = max(1, int(round(dt / self.h)))
        out = np.zeros((n, NREC))
        _run(n, self.h, self.t, self.x, self.p, self.tp, self.sp, self.ast, self.hist, self.hk, self.drops, self.bp,
             self.bs, self.ocv, self.ep, self.walls, self.waves, self.cols, self.cpts, self.strips, self.xt, self.vm,
             self.gust, self.rk, self.xfix, out, self.ia, self.sw, self.seg, self.tj, self.xm)
        self.t += n * self.h
        self._chunks.append(out)
        return self._as_dict(out)

    def run(self, pwm_fn, duration, dt=0.02):
        """Drive with ``pwm_fn(t, plant) -> pwm`` at period ``dt`` for ``duration`` s."""
        for _ in range(int(round(duration / dt))):
            self.step(pwm_fn(self.t, self), dt)
        return self.truth()

    def truth(self):
        return self._as_dict(np.concatenate(self._chunks, axis=0))

    def _as_dict(self, a):
        d = {}
        for name, (o, k) in RI.items():
            if name in ('thrust', 'rotor', 'duty', 'pwm_esc'):
                d[name] = a[:, o:o + self.nthr]
            elif name == 'servo':
                d[name] = a[:, o:o + self.nsrv]
            else:
                d[name] = a[:, o] if k == 1 else a[:, o:o + k]
        Rm = _quat_R(d['q'])
        d['rpy'] = np.column_stack([np.arctan2(Rm[:, 2, 1], Rm[:, 2, 2]), -np.arcsin(np.clip(Rm[:, 2, 0], -1, 1)),
                                    np.arctan2(Rm[:, 1, 0], Rm[:, 0, 0])])
        d['vel_n'] = np.einsum('nij,nj->ni', Rm, d['nu'][:, :3])
        return d

    def wrench(self, nu=None, pos=None, rpy=None, rotor=None, xm=None, t=None):
        """Diagnostics: (tau_thr, tau_env, body acceleration) at a state (defaults: the current one), without
        advancing the plant. ``rotor``: rotor speeds (rad/s) per thruster; ``xm``: memory states."""
        x = self.x.copy()
        if pos is not None:
            x[:3] = np.asarray(pos, float)
        if rpy is not None:
            x[3:7] = K.init(self.p[None], x[:3], rpy)[0][3:7]
        if nu is not None:
            x[NU:NU + 6] = np.asarray(nu, float)
        if rotor is not None:
            x[THR:THR + self.nthr] = np.asarray(rotor, float)
        aux = np.zeros(NAUX)
        tau = np.zeros(6)
        k = np.zeros(S)
        R = np.empty((3, 3))
        dxm = np.zeros(6)
        _deriv(x, np.zeros(NT), self.t if t is None else float(t), self.p, self.tp, self.sp, self.ast, self.ep,
               self.walls, self.waves, self.cols, self.cpts, self.strips, self.xt, self.vm, self.gust, k, aux, tau, R,
               self.ia, self.sw, self.seg, self.tj, self.xm.copy() if xm is None else np.asarray(xm, float), dxm)
        return dict(tau_thr=aux[A_TT:A_TT + 6].copy(), tau_env=aux[A_TE:A_TE + 6].copy(), nu_dot=k[NU:NU + 6].copy(),
                    thrust=aux[A_THR:A_THR + self.nthr].copy(), dxm=dxm, dM=aux[A_DM:A_DM + 36].reshape(6, 6).copy())

    def kinetic_energy(self, pool_images=True):
        """Kinetic energy (no current): 1/2 nu^T (M_RB + M_A) nu with the kernel's mass (independent tier: M - dA)
        + memory storage 1/2 sum dA h^2 + the wall-image fluid energy 1/2 nu^T dM nu."""
        nu = self.x[NU:NU + 6]
        M = (self.p[MRB:MRB + 36] + self.p[MA:MA + 36]).reshape(6, 6)
        E = 0.5 * nu @ M @ nu
        if self.ia[IA['mem']] > 0:
            E += 0.5 * np.sum(self.ia[IA['dA0']:IA['dA5'] + 1] * self.xm ** 2)
        if pool_images:
            E += 0.5 * nu @ self.wrench()['dM'] @ nu
        return float(E)

    @property
    def state(self):
        return dict(t=self.t, pos=self.x[:3].copy(), q=self.x[3:7].copy(), nu=self.x[7:13].copy(),
                    rotor=self.x[THR:THR + self.nthr].copy(), soc=float(self.bs[0]), volt=float(self.bs[2]))


def _key(seed, name):
    import hashlib
    hsh = hashlib.blake2b(f'{int(seed)}/world/{name}'.encode(), digest_size=8).digest()
    return int.from_bytes(hsh, 'little')


def _quat_R(q):
    w, x, y, z = q.T
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _rpy(q):
    R = _quat_R(q)
    return np.column_stack([np.arctan2(R[:, 2, 1], R[:, 2, 2]), -np.arcsin(np.clip(R[:, 2, 0], -1, 1)),
                            np.arctan2(R[:, 1, 0], R[:, 0, 0])])


# ============================================================================================================
# independent-truth tier setup (world/indep.py)
# ============================================================================================================
def _ls_scale(shape, ref, U):
    """Least-squares s with s * shape(U) ~ ref(U) on the grid U."""
    a = np.array([shape(u) for u in U])
    b = np.array([ref(u) for u in U])
    return float(a @ b / max(a @ a, 1e-30))


def _indep_setup(P, veh, cols, nthr):
    """Fill the plant's independent-tier arrays (P.ia, P.sw, P.seg, P.tj) and modify the kernel parameters the
    effects replace. Returns an info dict (what was switched on, calibration numbers)."""
    kn = IND.parse_knobs(veh.indep.get('knobs'))
    prm = IND.params(veh)
    cls = IND.body_class(veh)
    ia, p = P.ia, P.p
    info = dict(cls=cls, knobs=kn, params=prm)
    dq = np.asarray(veh.quad_damp, float)
    DLm = p[DL:DL + 36].reshape(6, 6).copy()
    hi_, zw = IND.immersed_columns(cols, veh.volume, veh.surface)
    depth_scale = float(hi_.max())                           # draft (ASV) / column height (submerged)
    d_bluff = prm['d_member'] if prm['d_member'] else depth_scale
    U_u = np.linspace(0.1, 1.0, 19)
    U_t = np.linspace(0.05, 0.5, 19)
    # ---- strips on every vehicle, geometry weights ----
    strip_axes = set()
    if kn['strip'] > 0:
        st = np.zeros_like(P.strips)
        for row, which, (a, b) in ((0, 'lateral', (1, 5)), (1, 'vertical', (2, 4))):
            if not (dq[a] > 0 and dq[b] > 0):
                continue
            n = 24
            u, w, zbar = IND.strip_geometry(veh, cols, n, which)
            L = (dq[b] / dq[a] / np.mean(w * np.abs(u) ** 3)) ** (1.0 / 3.0)
            st[row, 0] = dq[a] / n * kn['strip']
            st[row, 1] = n
            st[row, 2:2 + n] = u * L
            P.sw[row, :n] = w
            p[DQ + a] = 0.0
            p[DQ + b] = 0.0
            strip_axes.add(a)
            info[f'strip_{which}'] = dict(L=float(L), z=float(zbar), w_min=float(w.min()), w_max=float(w.max()))
            if row == 0:
                ia[IA['zlat']] = zbar
        P.strips[:] = st
    elif veh.strips:                                          # keep the Fossen tier's strips when not replaced
        for row, (a, b) in ((0, (1, 5)), (1, (2, 4))):
            if P.strips[row, 1] > 0:
                strip_axes.add(a)
    # ---- alternative damping family ----
    if kn['damping'] > 0:
        ia[IA['damp']] = 1.0
        ia[IA['kappa']] = prm['kappa'] * kn['damping']
        for i in range(3):
            if i == 2 and veh.surface:                     # ASV heave: wave radiation (linear) + strip; not viscous
                continue
            if i in strip_axes:
                row = 0 if i == 1 else 1
                if P.strips[row, 1] > 0:
                    sd = d_bluff
                    ia[IA['sd0'] + row] = sd
                    ia[IA['sf0'] + row] = IND.cd_bluff(0.25 * sd / NU_W)
                    lin = DLm[i, i]
                    s = _ls_scale(lambda U: IND.cd_bluff(U * sd / NU_W) / ia[IA['sf0'] + row] * dq[i] * U * U,
                                  lambda U: lin * U + dq[i] * U * U, U_t)
                    P.strips[row, 0] *= s
                    p[DL + 7 * i] = 0.0
                    info[f'strip_scale_{row}'] = s
                continue
            stream = (i == 0 and cls in ('asv', 'torpedo'))
            lr = float(veh.extent[0]) if stream else d_bluff
            shape = (lambda U, lr=lr: IND.cf_friction(U * lr / NU_W)) if stream else \
                (lambda U, lr=lr: IND.cd_bluff(U * lr / NU_W))
            Ug = U_u if i == 0 else U_t
            fr = shape(Ug[len(Ug) // 2])
            lin, qd_ = DLm[i, i], dq[i]
            c = _ls_scale(lambda U: shape(U) / fr * U * U, lambda U: lin * U + qd_ * U * U, Ug)
            ia[IA['kind0'] + i] = 1.0 if stream else 2.0
            ia[IA['lr0'] + i] = lr
            ia[IA['fr0'] + i] = fr
            ia[IA['c0'] + i] = c
            p[DL + 7 * i] = 0.0
            p[DQ + i] = 0.0
            info[f'damp_{i}'] = dict(kind='friction' if stream else 'bluff', c=c, L=lr)
    # ---- memory ----
    if kn['memory'] > 0:
        f = min(prm['f_mem'] * kn['memory'], 0.9)
        MA_ = np.diag(np.asarray(veh.added_mass, float))
        dA = f * np.maximum(MA_, 0.0)
        Mhi = (p[MRB:MRB + 36] + p[MA:MA + 36]).reshape(6, 6) - np.diag(dA)
        if np.linalg.eigvalsh(0.5 * (Mhi + Mhi.T)).min() <= 0:
            raise ValueError('memory fraction makes the high-frequency mass indefinite')
        for i in range(6):
            p[MA + 7 * i] -= dA[i]
            ia[IA['dA0'] + i] = dA[i]
        p[K.MINV:K.MINV + 36] = np.linalg.inv(Mhi).reshape(-1)     # the kernel uses its cached inverse
        ia[IA['mem']] = 1.0
        ia[IA['beta']] = prm['beta']
        info['memory'] = dict(f=f, beta=prm['beta'], dA=dA.tolist())
    # ---- thruster-hull / thruster-thruster interaction ----
    if kn['thruster'] > 0 and nthr > 0:
        tp = P.tp
        Pp = tp[:nthr, T_PX:T_PZ + 1].copy()
        Dd = tp[:nthr, T_DX:T_DZ + 1].copy()
        Dv = tp[:nthr, T_D].copy()
        G = IND.jet_matrix(Pp, Dd, Dv)
        wmax = TH.rotor_ss(1.0, 16.0)
        for i in range(nthr):
            hf, hr = IND.coanda_h(Pp[i], Dd[i], Dv[i], cols, float(veh.extent[0]))
            P.tj[i, 0], P.tj[i, 1] = hf, hr
            P.tj[i, 2] = max(tp[i, T_KTF] * wmax * wmax, 1e-6)
            for j in range(nthr):
                P.tj[i, 4 + 2 * j], P.tj[i, 5 + 2 * j] = G[i, j, 0], G[i, j, 1]
        ia[IA['thr']] = 1.0
        ia[IA['kco']] = prm['k_co'] * kn['thruster']
        ia[IA['ktt']] = prm['k_tt'] * kn['thruster']
        info['thruster'] = dict(coanda=P.tj[:nthr, :2].round(3).tolist(), jet_max=float(G.max()) if G.size else 0.0)
    # ---- multi-segment images ----
    if kn['wall'] > 0:
        sg = IND.segments(veh, cols, int(prm['n_seg_x']))
        if len(sg) > NSEG:
            raise ValueError(f'{len(sg)} wall segments > NSEG {NSEG}')
        P.seg[:len(sg)] = sg
        ia[IA['wall']] = 1.0
        ia[IA['nseg']] = len(sg)
        ia[IA['wallg']] = prm['wall_gain'] * kn['wall']
        info['wall'] = dict(n=len(sg), a=sg[:, 3].round(3).tolist())
    return info
