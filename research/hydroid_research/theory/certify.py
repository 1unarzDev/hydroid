"""Rounding-safe certificates for the occupation-measure bounds (C1-SPARSE task 3).

Primal (moment side), for a LINEAR objective c^T y:
    max c^T y   s.t.   A y = b,   M_k(y) = sum_a y_a G_{k,a}  >= 0   (moment / localizing blocks)
Weak duality with ANY lambda and ANY PSD Z_k: for every y satisfying the constraints,
    c^T y = b^T lambda + r^T y - sum_k <Z_k, M_k(y)>  <=  b^T lambda + r^T y,
    r := c - A^T lambda + sum_k G_k^*(Z_k),     G_k^*(Z)_a = <Z, G_{k,a}>.
For the moment vector y of a TRUE admissible trajectory, |y_a| <= B_a (sup of |x^a| over the compact support set,
mass 1), hence
    c^T y_traj  <=  beta := b^T lambda + sum_a |r_a| B_a.
beta is computed in exact rational arithmetic from rounded duals: lambda is rounded to dyadic rationals, and
Z_k := Q_k Q_k^T with Q_k a dyadic rounding of V sqrt(max(eig, 0)), so Z_k is PSD *by construction*. The solver's
accuracy only affects how small r is (tightness), never validity. Data (T, Pi1, kappa, bounds) are exact Fractions.

Information certificates derived from a certified linear bound wFw <= beta (w rational):
    var_i = (F^-1)_ii >= w_i^2 / (w^T F w) >= w_i^2 / beta        (Cauchy-Schwarz)
so relSD_i >= |w_i| / (theta_i sqrt(beta)): a certified lower bound on the achievable CRB.
"""
from __future__ import annotations

from fractions import Fraction
from math import ceil

import cvxpy as cp
import numpy as np
import scipy.sparse as sp

from .moments import Poly

SCALE = 2 ** 40


def dyadic(x):
    return Fraction(int(round(float(x) * SCALE)), SCALE)


class ExactProblem:
    def __init__(self):
        self.ms = []          # measures
        self.eqs = []         # (dict (mi, col) -> coef, rhs)
        self.blocks = []      # (mi, nb, G: dict (i, j) -> dict col -> coef), i <= j
        self.vb = []          # per measure: variable bounds (moment bounds computed lazily: sparse measures grow)

    def add_measure(self, mu, var_bounds: dict, mass=Fraction(1)):
        mi = len(self.ms)
        self.ms.append(mu)
        S = mu.S
        one = Poly.const(S.n, Fraction(1))
        self.eqs.append(({(mi, c): v for c, v in mu.row_exact(one).items()}, Fraction(mass)))
        if hasattr(mu, "blocks_spec"):
            specs = [(g, bas) for g, bas in mu.blocks_spec]
        else:
            specs = [(g, mu.basis(dd)) for g, dd in [(one, mu.d)] + [(g, mu.d - ceil(g.deg() / 2)) for g in mu.ineq]
                     if dd >= 0]
        for g, bas in specs:
            G = {}
            for i, a in enumerate(bas):
                for j in range(i, len(bas)):
                    m = Poly(S.n, {tuple(x + z for x, z in zip(a, bas[j])): Fraction(1)})
                    G[(i, j)] = mu.row_exact(g * m)
            self.blocks.append((mi, len(bas), G))
        for h in mu.eq:
            for m in mu.basis(2 * mu.d - h.deg()):
                self.eqs.append(({(mi, c): v for c, v in mu.row_exact(h * Poly(S.n, {m: Fraction(1)})).items()},
                                 Fraction(0)))
        self.vb.append(var_bounds)
        return mi

    def moment_bounds(self):
        self.B = []
        for mu, vb in zip(self.ms, self.vb):
            Bm = []
            for mon in mu.mon:
                b = Fraction(1)
                for i, e in enumerate(mon):
                    if e:
                        b *= Fraction(vb[mu.S.names[i]]) ** e
                Bm.append(b)
            self.B.append(Bm)
        return self.B

    def add_liouville(self, mu, mu0, muT, gens, f, T, tname="t"):
        S = mu.S
        it = S.ix[tname]
        im, i0, iT = (self.ms.index(x) for x in (mu, mu0, muT))
        for g in gens:
            Lg = g.diff(it)
            for nm, fx in f.items():
                dg = g.diff(S.ix[nm])
                if dg.t:
                    Lg = Lg + Poly.const(S.n, Fraction(T)) * (dg * fx)
            row = {}
            for (mi, sgn, p) in ((iT, 1, g), (i0, -1, g), (im, -1, Lg)):
                for c, v in self.ms[mi].row_exact(p).items():
                    row[(mi, c)] = row.get((mi, c), 0) + sgn * v
            self.eqs.append(({k: v for k, v in row.items() if v != 0}, Fraction(0)))

    # ------------------------------------------------------------------ float solve
    def build(self, box=True):
        self.moment_bounds()
        self.y = [cp.Variable(len(m.mon), name=m.name) for m in self.ms]
        off = np.cumsum([0] + [len(m.mon) for m in self.ms])
        self.off = off
        N = off[-1]
        self.yall = cp.hstack(self.y)
        r, c, v, b = [], [], [], []
        for e, (row, rhs) in enumerate(self.eqs):
            for (mi, col), val in row.items():
                r.append(e); c.append(off[mi] + col); v.append(float(val))
            b.append(float(rhs))
        self.A = sp.csr_matrix((v, (r, c)), shape=(len(self.eqs), N))
        self.b = np.array(b)
        self.eqc = self.A @ self.yall == self.b
        self.psd = []
        for (mi, nb, G) in self.blocks:
            rr, cc, vv = [], [], []
            for (i, j), d in G.items():
                for col, val in d.items():
                    for (p, q) in {(i, j), (j, i)}:
                        rr.append(p * nb + q); cc.append(col); vv.append(float(val))
            Ab = sp.csr_matrix((vv, (rr, cc)), shape=(nb * nb, len(self.ms[mi].mon)))
            self.psd.append(cp.reshape(Ab @ self.y[mi], (nb, nb), order="C") >> 0)
        # valid moment boxes |y_a| <= B_a (true measures satisfy them); keeps sparse relaxations bounded. Their
        # duals are not needed by certify(): the residual term sum |r_a| B_a accounts for them exactly.
        self.boxes = [cp.abs(y) <= np.array([float(b) for b in Bm]) for y, Bm in zip(self.y, self.B)] if box else []
        return [self.eqc] + self.psd + self.boxes

    def solve_linear(self, obj: dict, solver="CLARABEL", **kw):
        """obj: dict (mi, col) -> coef (exact). Maximises; returns float value and status."""
        cons = self.build()
        cvec = np.zeros(self.off[-1])
        for (mi, col), val in obj.items():
            cvec[self.off[mi] + col] += float(val)
        pr = cp.Problem(cp.Maximize(cvec @ self.yall), cons)
        pr.solve(solver=solver, **kw)
        self.obj = obj
        return pr.value, pr.status

    # ------------------------------------------------------------------ exact certificate
    def certify(self):
        lam_f = np.asarray(self.eqc.dual_value, float)
        Zs_f = [np.asarray(c.dual_value, float) for c in self.psd]
        N = self.off[-1]
        # determine sign conventions from the float residual (cvxpy's dual signs differ by constraint form)
        cvec = np.zeros(N)
        for (mi, col), val in self.obj.items():
            cvec[self.off[mi] + col] += float(val)
        Gstar = []
        for (mi, nb, G), Z in zip(self.blocks, Zs_f):
            g = np.zeros(N)
            for (i, j), d in G.items():
                w = Z[i, j] if i == j else Z[i, j] + Z[j, i]
                for col, val in d.items():
                    g[self.off[mi] + col] += w * float(val)
            Gstar.append(g)
        best = None
        for sl in (1, -1):
            for sz in (1, -1):
                r = cvec - sl * (self.A.T @ lam_f) + sz * sum(Gstar)
                nr = np.abs(r).max()
                if best is None or nr < best[0]:
                    best = (nr, sl, sz)
        _, sl, sz = best
        # 1) exact PSD multipliers Z_k = Q_k Q_k^T (PSD by construction) and g = c + sum_k G_k^*(Z_k), exact
        g = {}
        for (k, v) in self.obj.items():
            g[k] = g.get(k, 0) + v
        min_eig = []
        for (mi, nb, G), Zf in zip(self.blocks, Zs_f):
            Z = sz * (Zf + Zf.T) / 2
            ev, V = np.linalg.eigh(Z)
            min_eig.append(float(ev.min()))
            Qf = V * np.sqrt(np.clip(ev, 0, None))[None]
            # integer Q with a power-of-two scale chosen so Qi Qi^T is exact in int64 (|entries| * nb < 2^62);
            # Z = Qi Qi^T / sc^2 exactly, PSD by construction
            qmax = max(float(np.abs(Qf).max()), 1e-300)
            ex = int(np.floor(np.log2(np.sqrt(2.0 ** 61 / nb) / qmax)))
            sc = Fraction(2) ** ex
            Qi_np = np.round(Qf * float(sc)).astype(np.int64)
            Zi = Qi_np @ Qi_np.T
            den = sc * sc
            for (i, j), d in G.items():
                zij = int(Zi[i, j])
                if zij == 0:
                    continue
                w = Fraction(zij if i == j else 2 * zij, den)
                for col, val in d.items():
                    k = (mi, col)
                    g[k] = g.get(k, 0) + w * val
        # 2) re-optimise the free multipliers lambda for the fixed Z (LP, float):
        #    min_lambda  b^T lambda + sum_a B_a |g_a - (A^T lambda)_a|
        #    any lambda is valid; this only tightens. Falls back to the solver's lambda if the LP fails.
        Bf = np.concatenate([np.array([float(b) for b in Bm]) for Bm in self.B])
        gf = np.zeros(N)
        for (mi, col), v in g.items():
            gf[self.off[mi] + col] += float(v)
        lam_use = sl * lam_f
        try:
            from scipy.optimize import linprog
            m = self.A.shape[0]
            At = self.A.T.tocsr()
            I = sp.identity(N, format="csr")
            # variables [lambda (m), t (N)]; t >= g - A^T lam, t >= -(g - A^T lam)
            A_ub = sp.vstack([sp.hstack([-At, -I]), sp.hstack([At, -I])]).tocsc()
            b_ub = np.concatenate([-gf, gf])
            cost = np.concatenate([self.b, Bf])
            res = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * m + [(0, None)] * N, method="highs")
            if res.status == 0:
                lam_use = res.x[:m]
        except Exception:  # noqa: BLE001
            pass
        lam = [dyadic(x) for x in lam_use]
        # 3) exact residual r = g - A^T lambda
        r = dict(g)
        for e, (row, rhs) in enumerate(self.eqs):
            if lam[e] == 0:
                continue
            for k, v in row.items():
                r[k] = r.get(k, 0) - lam[e] * v
        beta = sum(l * rhs for l, (row, rhs) in zip(lam, self.eqs))
        slack = sum(abs(v) * self.B[mi][col] for (mi, col), v in r.items())
        return dict(beta=beta + slack, dual_obj=beta, residual_slack=slack,
                    max_abs_residual=float(max((abs(v) for v in r.values()), default=0)),
                    float_residual=float(best[0]), signs=(sl, sz), min_eig_dual=min(min_eig))


def certify_var(P, psi, mu, mi, theta, T, i, solver="SCS", w=None, **kw):
    """Generic: c-optimal float SDP for direction e_i (gives w), then a certified linear bound beta on
    w^T (F/T) w and the certified var_i >= w_i^2 / (T beta). psi: regressor polys on measure mu (index mi)."""
    n = len(psi)
    T = Fraction(T)
    if w is None:
        cons = P.build()
        rows = {}
        for a in range(n):
            for b in range(a, n):
                r = np.zeros(len(mu.mon))
                for c, v in mu.row_exact(psi[a] * psi[b]).items():
                    r[c] += float(v)
                rows[(a, b)] = r
        if len(mu.mon) != P.y[mi].shape[0]:        # sparse measure grew: rebuild with the new monomials
            cons = P.build()
        Fe = cp.bmat([[P.y[mi] @ rows[(min(a, b), max(a, b))] for b in range(n)] for a in range(n)])
        Fe = (Fe + Fe.T) / 2
        e = np.zeros(n); e[i] = 1
        pr = cp.Problem(cp.Minimize(cp.matrix_frac(e, Fe)), cons)
        pr.solve(solver=solver, **kw)
        wf = np.linalg.solve(Fe.value, e)
        wf = wf / np.abs(wf).max()
        num_var, num_status = pr.value / float(T), pr.status
    else:
        wf, num_var, num_status = np.asarray(w, float), np.nan, None
    wq = [dyadic(x) for x in wf]
    poly = None
    for a in range(n):
        for b in range(n):
            term = (psi[a] * psi[b]) * Poly.const(mu.S.n, wq[a] * wq[b])
            poly = term if poly is None else poly + term
    obj = {(mi, c): v for c, v in mu.row_exact(poly).items()}
    val, st = P.solve_linear(obj, solver=solver, **kw)
    cert = P.certify()
    var_lb = wq[i] * wq[i] / (T * cert["beta"])
    return dict(w=[float(x) for x in wq], relsd_lb_cert=float(np.sqrt(float(var_lb))) / abs(theta[i]), var_lb_cert=var_lb,
                relsd_lb_numeric=(float(np.sqrt(max(num_var, 0))) / abs(theta[i])) if num_var == num_var and num_var is not None else np.nan,
                numeric_status=num_status, lin_status=st, lin_value=val, beta=float(cert["beta"]),
                residual_slack=float(cert["residual_slack"]), max_abs_residual=cert["max_abs_residual"],
                n_moments=sum(len(m.mon) for m in P.ms), blocks=[b[1] for b in P.blocks])
