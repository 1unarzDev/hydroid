"""3-DOF occupation-measure bound with a sparse block hierarchy at order 3 (C1-SPARSE task 1).

Same model, admissible set and outer supports as planar3.py, except:
  * the input is the body force tau (3 scaled variables) constrained to the allocation zonotope
    Z = {B T / kf : T in box}, written exactly by its facets (pairs of generator columns); for vehicles whose
    allocation cannot produce a DOF (e.g. sway for a differential-thrust catamaran) that tau component is removed;
  * optional first-order actuator lag on the body force: tau' = (C - tau)/t_a with C in Z (C = command); tau(0)=0,
    and tau stays in Z (convex filter), so Z is an invariant outer support for tau as well.
Blocks (principal submatrices of the full order-3 moment / localizing matrices; any family is a valid relaxation):
  * per-DOF velocity cliques V_u = {t,u,|u|,v,r,tau_u(,C_u)}, V_v, V_r: degree <= 3 (the information moments of
    block j live in V_j);
  * pose clique P = {t,x,y,c,s,u,v,r}: degree <= 3;
  * cross blocks {1,x,y,c,s} x (V_j degree <= 1) and {1,x,y,c,s} x {u,v,r}^2 couple pose and velocity dynamics.
Liouville test functions: g(t,u,v,r[,tau]) degree <= 5; g(t,x,y,c,s) degree <= 5; (x,y,c,s)^{1,2} x h(t,u,v,r),
deg h <= 2. Moments are indexed lazily; unconstrained ones are still bounded by the valid moment box |y_a| <= B_a.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import combinations

import numpy as np

from .moments import Space, Measure, SparseMeasure, basis_of, basis_product, test_monomials, Poly
from .certify import ExactProblem
from .planar3 import energy_bound


def Fr(x):
    return x if isinstance(x, Fraction) else Fraction(x).limit_denominator(10 ** 9)


def zonotope_facets(B, lo, hi, tol=1e-12):
    """Facets n^T tau <= h of {B T : lo <= T <= hi} for B (k x m), k = 2 or 3. Exact enough: computed in float,
    then h is rounded UP to a dyadic (outer)."""
    k, m = B.shape
    normals = []
    if k == 3:
        for i, j in combinations(range(m), 2):
            nvec = np.cross(B[:, i], B[:, j])
            if np.linalg.norm(nvec) > tol:
                normals.append(nvec / np.abs(nvec).max())
    else:
        for i in range(m):
            nvec = np.array([-B[1, i], B[0, i]])
            if np.linalg.norm(nvec) > tol:
                normals.append(nvec / np.abs(nvec).max())
    out = []
    for nvec in normals:
        for sgn in (1, -1):
            nn = sgn * nvec
            g = nn @ B
            h = np.sum(np.where(g > 0, g * hi, g * lo))
            out.append((nn, h))
    # dyadic rounding: normals exact as rounded, h rounded up with margin
    res = []
    for nn, h in out:
        nq = [Fraction(int(round(x * 2 ** 30)), 2 ** 30) for x in nn]
        # recompute support for the rounded normal and round up
        g = np.array([float(x) for x in nq]) @ B
        hh = np.sum(np.where(g > 0, g * hi, g * lo))
        res.append((nq, Fraction(int(np.ceil(hh * 2 ** 30)) + 2, 2 ** 30)))
    return res


def build(veh, Lx, Ly, T, lag=None, order=3, cross=True, Estar=None, dense=False):
    """dense=True: one full order-`order` moment matrix + full localizers (no sparsity) -- the reference
    relaxation, too large for the local 1.5 GB cap at order 3 (run on the cluster)."""
    M, d1, d2, B = veh["M"], veh["d1"], veh["d2"], veh["B"]
    kf = float(veh["hi"].max())
    if Estar is None:
        Estar = energy_bound(veh)
    V = np.sqrt(2 * Estar / M)
    Bs = B / kf
    lo, hi = veh["lo"], veh["hi"]
    act = [j for j in range(3) if np.abs(B[j]).max() > 1e-12]          # actuated DOFs
    tn = {0: "tu", 1: "tv", 2: "tr"}
    cn = {0: "Cu", 1: "Cv", 2: "Cr"}
    names = ["t", "x", "y", "c", "sn", "u", "v", "r", "au", "av", "ar"] + [tn[j] for j in act]
    if lag is not None:
        names += [cn[j] for j in act]
    S = Space(names)
    t, x, y, c, sn, u, v, r, au, av, ar = (S.v(n) for n in names[:11])
    one = Fraction(1)
    tau = {j: (S.v(tn[j]) if j in act else Poly.const(S.n, Fraction(0))) for j in range(3)}
    rules = {"c": one - sn * sn, "au": u * u, "av": v * v, "ar": r * r}
    ri = [S.ix[k] for k in rules]
    # exact data
    Vq = [Fr(z) for z in V]
    Mq, d1q, d2q = [Fr(z) for z in M], [Fr(z) for z in d1], [Fr(z) for z in d2]
    kfq, Lxq, Lyq, Tq = Fr(kf), Fr(Lx), Fr(Ly), Fr(T)
    Esq = Fr(Estar)
    # supports
    facets = zonotope_facets(Bs[act], lo, hi)

    def zono_ineqs(vars_):
        return [Poly.const(S.n, h) - sum((Poly.const(S.n, nq[k]) * vars_[k] for k in range(len(act))),
                                          Poly.const(S.n, Fraction(0))) for nq, h in facets]
    tau_vars = [S.v(tn[j]) for j in act]
    Et = (Poly.const(S.n, Mq[0] * Vq[0] ** 2) * u * u + Poly.const(S.n, Mq[1] * Vq[1] ** 2) * v * v
          + Poly.const(S.n, Mq[2] * Vq[2] ** 2) * r * r) * Poly.const(S.n, one / (2 * Esq))
    cons_by_var = {
        "t": [t * (one - t)], "x": [x * (one - x)], "y": [y * (one - y)], "sn": [one - sn * sn],
        "u": [one - u * u], "v": [one - v * v], "r": [one - r * r],
        "au": [au, one - au], "av": [av, one - av], "ar": [ar, one - ar],
    }
    zon_tau = zono_ineqs(tau_vars)
    zon_cmd = zono_ineqs([S.v(cn[j]) for j in act]) if lag is not None else []
    # cliques
    dof_vars = {0: ["u", "au", "v", "r"], 1: ["v", "av", "u", "r"], 2: ["r", "ar", "u", "v"]}
    Vcl = []
    for j in range(3):
        cl = ["t"] + dof_vars[j] + ([tn[j]] if j in act else []) + ([cn[j]] if (lag is not None and j in act) else [])
        Vcl.append(cl)
    Pcl = ["t", "x", "y", "c", "sn", "u", "v", "r"]
    blocks = []
    rl = list(rules)

    def add_clique(C, extra_ineqs=()):
        blocks.append((Poly.const(S.n, one), basis_of(S, C, order, rules=rl)))
        for vname in C:
            for g in cons_by_var.get(vname, []):
                dd = order - (1 if g.deg() <= 2 else 2)
                blocks.append((g, basis_of(S, C, dd, rules=rl)))
        for g in extra_ineqs:
            blocks.append((g, basis_of(S, C, order - 1, rules=rl)))
    for j in range(3):
        # zonotope facets involve all tau components; impose them on a clique holding all of tau
        add_clique(Vcl[j])
    tau_cl = ["t"] + [tn[j] for j in act] + ([cn[j] for j in act] if lag is not None else [])
    add_clique(tau_cl, extra_ineqs=zon_tau + zon_cmd)
    add_clique(Pcl, extra_ineqs=[one - Et])
    if cross:
        P1 = basis_of(S, ["x", "y", "c", "sn"], 1, rules=rl)
        for j in range(3):
            blocks.append((Poly.const(S.n, one), basis_product(P1, basis_of(S, Vcl[j], 1, rules=rl), ri)))
        blocks.append((Poly.const(S.n, one), basis_product(P1, basis_of(S, ["u", "v", "r"], 2), ri)))
    if dense:
        allv = list(names)
        blocks = [(Poly.const(S.n, one), basis_of(S, allv, order, rules=rl))]
        for vname in allv:
            for g in cons_by_var.get(vname, []):
                blocks.append((g, basis_of(S, allv, order - (1 if g.deg() <= 2 else 2), rules=rl)))
        for g in zon_tau + zon_cmd + [one - Et]:
            blocks.append((g, basis_of(S, allv, order - (1 if g.deg() <= 2 else 2), rules=rl)))
    mu = SparseMeasure(S, names, name="mu", rules=rules, blocks=blocks, order=order)
    pose0 = ["x", "y", "c", "sn"]
    fixed0 = {"t": 0, "u": 0, "v": 0, "r": 0}
    if lag is not None:
        fixed0.update({tn[j]: 0 for j in act})
    mu0 = Measure(S, pose0, order, fixed=fixed0, name="mu0", rules={"c": one - sn * sn},
                  ineq=[x * (one - x), y * (one - y), one - sn * sn])
    freeT = pose0 + ["u", "v", "r"] + ([tn[j] for j in act] if lag is not None else [])
    muT_ineq = [x * (one - x), y * (one - y), one - sn * sn, one - u * u, one - v * v, one - r * r, one - Et]
    if lag is not None:
        muT_ineq += zon_tau
    muT = SparseMeasure(S, freeT, name="muT", fixed={"t": 1}, rules={"c": one - sn * sn},
                        blocks=[(Poly.const(S.n, one), basis_of(S, pose0 + ["u", "v", "r"], order, rules=["c"]))]
                        + [(g, basis_of(S, pose0 + ["u", "v", "r"], order - 1, rules=["c"])) for g in muT_ineq],
                        order=order)
    # vector field (scaled variables, physical time)
    U, Vv, R = Vq
    fu = (Poly.const(S.n, -d1q[0] * U) * u - Poly.const(S.n, d2q[0] * U * U) * u * au
          + Poly.const(S.n, Mq[1] * Vv * R) * v * r + Poly.const(S.n, kfq) * tau[0]) * Poly.const(S.n, one / (Mq[0] * U))
    fv = (Poly.const(S.n, -d1q[1] * Vv) * v - Poly.const(S.n, d2q[1] * Vv * Vv) * v * av
          - Poly.const(S.n, Mq[0] * U * R) * u * r + Poly.const(S.n, kfq) * tau[1]) * Poly.const(S.n, one / (Mq[1] * Vv))
    fr = (Poly.const(S.n, -d1q[2] * R) * r - Poly.const(S.n, d2q[2] * R * R) * r * ar
          - Poly.const(S.n, (Mq[1] - Mq[0]) * U * Vv) * u * v + Poly.const(S.n, kfq) * tau[2]) * Poly.const(S.n, one / (Mq[2] * R))
    f = {"x": (Poly.const(S.n, U) * c * u - Poly.const(S.n, Vv) * sn * v) * Poly.const(S.n, one / Lxq),
         "y": (Poly.const(S.n, U) * sn * u + Poly.const(S.n, Vv) * c * v) * Poly.const(S.n, one / Lyq),
         "c": Poly.const(S.n, -R) * sn * r, "sn": Poly.const(S.n, R) * c * r, "u": fu, "v": fv, "r": fr}
    if lag is not None:
        taq = Fr(lag)
        for j in act:
            f[tn[j]] = (S.v(cn[j]) - S.v(tn[j])) * Poly.const(S.n, one / taq)
    ic = S.ix["c"]
    velstate = ["t", "u", "v", "r"] + ([tn[j] for j in act] if lag is not None else [])
    gens = test_monomials(S, velstate, 2 * order - 1)
    gens += [g for g in test_monomials(S, ["t", "x", "y", "c", "sn"], 2 * order - 1)
             if all(k[ic] <= 1 for k in g.t) and any(sum(k[S.ix[q]] for q in ("x", "y", "c", "sn")) > 0 for k in g.t)]
    if dense:
        st = ["t", "x", "y", "c", "sn", "u", "v", "r"] + ([tn[j] for j in act] if lag is not None else [])
        gens = [g for g in test_monomials(S, st, 2 * order - 1) if all(k[ic] <= 1 for k in g.t)]
    elif cross:
        H = test_monomials(S, ["t", "u", "v", "r"], 2)
        P12 = [g for g in test_monomials(S, ["x", "y", "c", "sn"], 2) if g.deg() >= 1 and all(k[ic] <= 1 for k in g.t)]
        gens += [pp * h for pp in P12 for h in H]
    P = ExactProblem()
    # variable bounds for the moment boxes / certificate: every scaled state is in [-1, 1] except the force (and
    # command) components, bounded by the zonotope's extent max_j |tau_j| = sum_k max(|Bs_jk lo_k|, |Bs_jk hi_k|),
    # rounded up. (Bug found 2026-12-01: a unit bound on tau cut off admissible thrust and made a bound invalid.)
    vb = {nm: 1 for nm in names}
    for j in act:
        ext = float(np.sum(np.maximum(np.abs(Bs[j] * lo), np.abs(Bs[j] * hi))))
        bj = Fraction(int(np.ceil(ext * 2 ** 20)) + 1, 2 ** 20)
        vb[tn[j]] = bj
        if lag is not None:
            vb[cn[j]] = bj
    mi = P.add_measure(mu, vb)
    P.add_measure(mu0, {nm: 1 for nm in pose0})
    P.add_measure(muT, {nm: vb[nm] for nm in freeT})
    P.add_liouville(mu, mu0, muT, gens, f, Tq)
    # regressors (scaled) and scaled true parameters per DOF; unactuated DOFs drop the gain column
    psis, thetas, pnames = [], [], []
    base = [["Xu/m11", "Xuu/m11", "m22/m11"], ["Yv/m22", "Yvv/m22", "-m11/m22"], ["Nr/m33", "Nrr/m33", "-(m22-m11)/m33"]]
    regs = [[u, u * au, v * r], [v, v * av, u * r], [r, r * ar, u * v]]
    Vf = V
    th_base = [[-d1[0] / M[0], -d2[0] * Vf[0] / M[0], M[1] * Vf[1] * Vf[2] / (M[0] * Vf[0])],
               [-d1[1] / M[1], -d2[1] * Vf[1] / M[1], -M[0] * Vf[0] * Vf[2] / (M[1] * Vf[1])],
               [-d1[2] / M[2], -d2[2] * Vf[2] / M[2], -(M[1] - M[0]) * Vf[0] * Vf[1] / (M[2] * Vf[2])]]
    gains = ["kT/m11", "kT/m22", "kT/m33"]
    for j in range(3):
        if j in act:
            psis.append([tau[j]] + regs[j]); thetas.append(np.array([kf / (M[j] * Vf[j])] + th_base[j]))
            pnames.append([gains[j]] + base[j])
        else:
            psis.append(regs[j]); thetas.append(np.array(th_base[j])); pnames.append(base[j])
    return dict(P=P, mu=mu, mi=mi, psis=psis, thetas=thetas, pnames=pnames, T=Tq, V=V, Estar=Estar, act=act)
