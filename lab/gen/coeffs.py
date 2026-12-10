"""Chain-agnostic assembly: chain coefficients -> marine6 6-DOF parameters and the planar 3-DOF projection.

    card = vehicle_card(design)          # both chains, assembled, plus filter verdicts
    card["truth"]["marine6"], card["truth"]["planar"], card["prior"]["planar"], card["filters"]

marine6 layout (crane_ml engine/kernels/marine6.py FIELDS): Minv, Mrb, Ma, Dl (6x6), Dq (6), rg, rb, W, B, cur,
T (6 x NT), Tpinv (NT x 6), fmin, fmax, tc, db (NT), nsub, nthr; origin at the CG (rg = 0). Surface vehicles get
B = W (floating) and their hydrostatic restoring diag in ``G6`` (marine6 has no waterplane term: flagged).

Planar layout: hydroid/planar.py (M (3,3), Theta (3,K) over BASIS, B (3,n), kf, kr, lag; ``fin`` kind: Gd on
u|u| delta). Theta = Theta_cons (rigid + added-mass Coriolis from M) + Theta_damp (damping + lift). The truth chain's
Theta_damp is the least-squares projection of its element model onto the damping bases (L1 coupling); the prior's is
diagonal plus linear lift only.
"""
from __future__ import annotations

import numpy as np

from lab.gen import geom, perturb, prior, truth
from lab.gen.geom import gtype, G
from lab.gen.grammar import CATALOG

BASIS = ["u", "v", "r", "u|u|", "v|v|", "r|r|", "vr", "ur", "uv", "rr", "|v|r", "|r|v", "uu"]
K = len(BASIS)
IDX = {b: i for i, b in enumerate(BASIS)}
DAMP_BASES = ["u", "v", "r", "u|u|", "v|v|", "r|r|", "|v|r", "|r|v"]
NT = 8
FIELDS = (('Minv', 36), ('Mrb', 36), ('Ma', 36), ('Dl', 36), ('Dq', 6), ('rg', 3), ('rb', 3), ('W', 1), ('B', 1),
          ('cur', 3), ('T', 6 * NT), ('Tpinv', NT * 6), ('fmin', NT), ('fmax', NT), ('tc', NT), ('db', NT),
          ('nsub', 1), ('nthr', 1))


def phi(nu):
    u, v, r = nu[..., 0], nu[..., 1], nu[..., 2]
    return np.stack([u, v, r, u * np.abs(u), v * np.abs(v), r * np.abs(r), v * r, u * r, u * v, r * r,
                     np.abs(v) * r, np.abs(r) * v, u * u], axis=-1)


def speed_scales(d):
    if gtype(d) == "parts":
        U = 1.0
    elif gtype(d) == "rev":
        U = 2.0
    else:
        U = 0.6 * np.sqrt(G * max(h["L"] for h in d.hull["hulls"]))
    lo, hi = geom.bounding_box(d.prims, wet_only=False)
    L = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    return U, 0.5 * U, min(1.0, U / L)


def _theta_cons(M3):
    m11, m22, m66, m26 = M3[0, 0], M3[1, 1], M3[2, 2], M3[1, 2]
    th = np.zeros((3, K))
    th[0, IDX["vr"]] = m22
    th[0, IDX["rr"]] = m26
    th[1, IDX["ur"]] = -m11
    th[2, IDX["uv"]] = -(m22 - m11)
    th[2, IDX["ur"]] = -m26
    return th


# Generator (benchmark) version. 1 = hydroid-bench v1, pinned for every frozen result (default, bit-identical).
# 2 = hydroid-bench v2 (counsel OP-314 / D0205, D0207; docs/experiments/BENCH-V2): the element projection samples are
# mirror-balanced, every (u, v, r) sample is paired with its port/starboard image (u, -v, -r). The planar damping
# bases are each even or odd under that map, so on a mirror-symmetric element model the least-squares projection
# gives the symmetry-forbidden entries (X: v, r, v|v|, r|r|, |v|r, |r|v; Y/N: u, u|u|) exactly zero up to round-off
# (<= 1e-12 of the row), instead of the O(1e-2..1) values v1's 600 unbalanced samples leak (GEN-LEAK/QUANT.md).
# Asymmetric designs (cg_y != 0, payload, frame) keep their real asymmetric terms: mirror balancing removes only the
# sampling artifact, not physics. The truth perturbation layer scales each row's columns by one factor per column
# group, so it maps zeros to zeros and needs no v2 change.
BENCH_VERSIONS = (1, 2)
DEFAULT_BENCH_VERSION = 1
V1_SAMPLES = 600
V2_SAMPLES = 2400        # rng samples before mirroring (2 x V2_SAMPLES rows); D0217 sweep + orchestrator margin (BENCH-V2)
# v2 generation-time guard (orchestrator decision after D0217; never drops a draw): every v2 projection with n samples
# is checked against an independent rebuild with 2n samples; if any symmetry-forbidden damping entry differs by more
# than V2_GUARD_TOL (1 % of its row's dominant term |theta| * |phi| at the card speed scales, the D0217 level) the draw
# is re-projected at the next count in V2_ESCALATION (2x, then 4x V2_SAMPLES) and the first passing count is used and
# recorded (card / pin meta "v2_samples"). ProjectionGuardError is raised only if 4x still fails.
V2_GUARD = True
V2_GUARD_TOL = 0.01
V2_GUARD_SALT = 7_927
V2_ESCALATION = (1, 2, 4)


class ProjectionGuardError(ValueError):
    pass


def _forbidden_damp_mask():
    odd = {"v", "r", "v|v|", "r|r|", "|v|r", "|r|v"}
    m = np.zeros((3, K), bool)
    for b in DAMP_BASES:
        m[0, IDX[b]] = b in odd
        m[1, IDX[b]] = m[2, IDX[b]] = b in ("u", "u|u|")
    return m


def v2_guard_residual(elems, rho, scales, seed, th, n=None):
    """Max share of a symmetry-forbidden damping entry's difference between ``th`` (the v2 projection) and an
    independent 2x-sample mirrored rebuild, relative to its row's dominant term at the card speed scales."""
    n = V2_SAMPLES if n is None else n
    seed_list = list(np.atleast_1d(seed).astype(int))
    th2 = _project_elements(elems, rho, scales, seed=seed_list + [V2_GUARD_SALT, int(n)], n=2 * n, mirrored=True)[0]
    ph = np.abs(phi(np.asarray(scales, float)))
    dom = (np.abs(th) * ph).max(axis=1)
    diff = np.abs(th - th2) * ph
    fm = _forbidden_damp_mask()
    return float(max((diff[k][fm[k]].max() / dom[k]) if dom[k] > 0 else 0.0 for k in range(3)))


def check_bench_version(bench_version):
    """Validated int generator version (1 | 2)."""
    v = int(bench_version)
    if v not in BENCH_VERSIONS or v != bench_version:
        raise ValueError(f"bench_version must be one of {BENCH_VERSIONS}, got {bench_version!r}")
    return v


def _element_forces_planar(elems, nu, rho):
    """truth.element_forces for planar samples nu (n, 3) = (u, v, r), vectorised over samples -> (n, 3) [X, Y, N]."""
    n = nu.shape[0]
    v = np.zeros((n, 3))
    w = np.zeros((n, 3))
    v[:, 0], v[:, 1], w[:, 2] = nu[:, 0], nu[:, 1], nu[:, 2]
    F = np.zeros((n, 6))
    for pos, cda, d1 in elems:
        ve = v + np.cross(w, pos)
        f = -0.5 * rho * cda * np.abs(ve) * ve - d1 * ve
        F[:, :3] += f
        F[:, 3:] += np.cross(pos, f)
    return F[:, [0, 1, 5]]


def _project_elements(elems, rho, scales, seed=0, n=600, mirrored=False):
    """Least-squares projection of exact element damping (planar subset) onto DAMP_BASES; returns (Theta, R^2).
    ``mirrored`` (bench v2): n rng samples (the first 600 are v1's) plus their (u, -v, -r) images (2n samples),
    forces vectorised over samples; False is bench v1 (per-sample loop, unchanged)."""
    rng = np.random.default_rng(seed)
    U, V, R = scales
    nu = rng.uniform(-1, 1, (n, 3)) * np.array([U, V, R])
    if mirrored:
        nu = np.vstack([nu, nu * np.array([1.0, -1.0, -1.0])])
        n = nu.shape[0]
        F = _element_forces_planar(elems, nu, rho)
    else:
        F = np.zeros((n, 3))
        for i in range(n):
            f6 = truth.element_forces(elems, np.array([nu[i, 0], nu[i, 1], 0, 0, 0, nu[i, 2]]), rho)
            F[i] = f6[[0, 1, 5]]
    Phi = phi(nu)[:, [IDX[b] for b in DAMP_BASES]]
    th = np.zeros((3, K))
    r2 = []
    scale = np.linalg.norm(Phi, axis=0) + 1e-12
    for k in range(3):
        sol, *_ = np.linalg.lstsq(Phi / scale, F[:, k], rcond=None)
        sol = sol / scale
        th[k, [IDX[b] for b in DAMP_BASES]] = sol
        res = F[:, k] - Phi @ sol
        r2.append(1 - res.var() / max(F[:, k].var(), 1e-18))
    return th, np.array(r2)


def _project_v2(elems, rho, scales, d):
    """v2 projection with the escalating guard: (Theta, R^2, samples used, guard residuals per tried count)."""
    tried = []
    for mult in V2_ESCALATION:
        n = V2_SAMPLES * mult
        th, r2 = _project_elements(elems, rho, scales, seed=d.seed, n=n, mirrored=True)
        if not V2_GUARD:
            return th, r2, n, None
        res = v2_guard_residual(elems, rho, scales, d.seed, th, n=n)
        tried.append((n, res))
        if res <= V2_GUARD_TOL:
            return th, r2, n, tried
    raise ProjectionGuardError(f"{d.family}/seed {d.seed}: v2 projection still differs from its 2x-sample rebuild "
                               f"at {V2_SAMPLES * V2_ESCALATION[-1]} samples: {tried} (> {V2_GUARD_TOL})")


def assemble(d, c, bench_version=DEFAULT_BENCH_VERSION):
    """marine6 + planar dicts from a chain's coefficient dict. ``bench_version``: see BENCH_VERSIONS."""
    bench_version = check_bench_version(bench_version)
    m, I = c["m"], np.asarray(c["I"])
    Mrb = geom.mrb6(m, I)
    Ma = np.asarray(c["Ma"])
    M6 = Mrb + Ma
    cg = c["cg"]
    T6 = geom.allocation6(d.thrusters, cg)
    n = len(d.thrusters)
    W = m * G
    floating = gtype(d) == "hull"
    Bf = W if floating else d.rho * G * c["V"]
    rb = np.zeros(3) if floating else np.asarray(c["cb"]) - cg
    m6 = dict(Mrb=Mrb, Ma=Ma, Dl=np.diag(c["Dl"]), Dq=np.asarray(c["Dq"]), rg=np.zeros(3), rb=rb, W=W, B=Bf,
              cur=np.zeros(3), Tfull=T6, fmax_all=c["fmax"], fmin_all=c["fmin"], tc_all=c["tc"], db_all=c["db"],
              packable=n <= NT, G6=None if c.get("G") is None else np.diag(c["G"]))
    # planar
    sel = [0, 1, 5]
    M3 = M6[np.ix_(sel, sel)].copy()
    M3[0, 1:] = M3[1:, 0] = 0.0              # planar model keeps the sway-yaw coupling only (x_g = 0 at the CG)
    th_cons = _theta_cons(M3)
    scales = speed_scales(d)
    v2_samples = v2_guard = None
    if c["elems"] is not None:
        if bench_version >= 2:
            th_damp, r2, v2_samples, v2_guard = _project_v2(c["elems"], d.rho, scales, d)
        else:
            th_damp, r2 = _project_elements(c["elems"], d.rho, scales, seed=d.seed, n=V1_SAMPLES)
        f = c.get("perturb")
        if f is not None:      # truth perturbation layer: scale each force row's linear / quadratic columns
            lin = [IDX[b] for b in ("u", "v", "r")]
            quad = [IDX[b] for b in DAMP_BASES if b not in ("u", "v", "r")]
            for k, dof in enumerate(sel):
                th_damp[k, lin] *= f["dl"][dof]
                th_damp[k, quad] *= f["dq"][dof]
    else:
        th_damp, r2 = np.zeros((3, K)), np.ones(3)
        for k, (bl, bq) in enumerate((("u", "u|u|"), ("v", "v|v|"), ("r", "r|r|"))):
            j = sel[k]
            th_damp[k, IDX[bl]] = -c["Dl"][j]
            th_damp[k, IDX[bq]] = -c["Dq"][j]
    for (k, b), v in (c["lift"] or {}).items():
        th_damp[k, IDX[b]] += v
    pl = dict(M=M3, Theta=th_cons + th_damp, Theta_cons=th_cons, Theta_damp=th_damp, proj_r2=r2,
              mrb=np.diag([m, m, I[2, 2]]), scales=np.array(scales))
    if v2_samples is not None:
        pl.update(v2_samples=int(v2_samples), v2_guard=v2_guard)
    stern_fin = gtype(d) == "rev" and d.layout == "stern"
    if stern_fin:
        pl.update(kind="fin", kf=c["fmax"][:1], kr=-c["fmin"][:1], Gd=np.asarray(c["Gd"]), lag=np.r_[c["tc"][:1], 0.1],
                  B=np.zeros((3, 0)))
    else:
        B3, keep = geom.planar_alloc(T6)
        pl.update(kind="thr", B=B3, kf=c["fmax"][keep], kr=-c["fmin"][keep], lag=c["tc"][keep], Gd=None)
    return dict(marine6=m6, planar=pl)


def pack_marine6(m6):
    """Flat float64 vector in marine6 FIELDS order (only for <= NT thrusters)."""
    n = m6["Tfull"].shape[1]
    if n > NT:
        raise ValueError("more thrusters than marine6 NT")
    T = np.zeros((6, NT))
    T[:, :n] = m6["Tfull"]
    pad = lambda a: np.r_[a, np.zeros(NT - n)]
    M = m6["Mrb"] + m6["Ma"]
    vals = dict(Minv=np.linalg.inv(M), Mrb=m6["Mrb"], Ma=m6["Ma"], Dl=m6["Dl"], Dq=m6["Dq"], rg=m6["rg"], rb=m6["rb"],
                W=[m6["W"]], B=[m6["B"]], cur=m6["cur"], T=T, Tpinv=np.linalg.pinv(T), fmin=pad(m6["fmin_all"]),
                fmax=pad(m6["fmax_all"]), tc=pad(m6["tc_all"]), db=pad(m6["db_all"]),
                nsub=[max(1, int(np.ceil(0.02 / (2 * max(min(m6["tc_all"]), 1e-3)))))], nthr=[n])
    out = []
    for name, size in FIELDS:
        a = np.asarray(vals[name], float).ravel()
        assert a.size == size, (name, a.size, size)
        out.append(a)
    return np.concatenate(out)


def vehicle_card(d, perturbed=True, l2=False, damping_shift=None, bench_version=DEFAULT_BENCH_VERSION):
    """Both chains assembled. ``perturbed``: truth-only perturbation layer (GEN-V0b default). ``l2``: replace the
    truth chain's added mass by Capytaine BEM (bem.py, cached); the prior chain is never changed.
    ``damping_shift``: P2b stress layer on the TRUTH damping only (perturb.shift_factors: fixed dict, ranges or
    "sample"). ``bench_version``: generator version (BENCH_VERSIONS; 1 = pinned v1 default, 2 = mirror-balanced
    projection); recorded as card["bench_version"]. The prior chain has no element model, so it is the same in both."""
    from lab.gen import filters
    bench_version = check_bench_version(bench_version)
    tb = truth.coefficients(d, CATALOG)
    if l2:
        from lab.gen import bem
        A, meta = bem.added_mass(d)
        tb = dict(tb, Ma=A, Ma_L0L1=tb["Ma"], l2_meta=meta)
    f = perturb.factors(d, perturbed, l2=l2)
    if damping_shift is not None:
        f = perturb.with_shift(f, perturb.shift_factors(d, damping_shift))
    tc = perturb.apply(tb, f)
    pc = prior.coefficients(d, CATALOG)
    card = dict(design=d, truth_base_raw=tb, truth_raw=tc, prior_raw=pc, truth=assemble(d, tc, bench_version),
                prior=assemble(d, pc, bench_version), bench_version=bench_version)
    if bench_version >= 2:          # projection sample count actually used by the truth chain (None: no elements)
        card["v2_samples"] = card["truth"]["planar"].get("v2_samples")
    card["filters"], card["metrics"] = filters.check(d, card)
    return card
