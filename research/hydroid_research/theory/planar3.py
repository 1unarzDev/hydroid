"""3-DOF (surge, sway, yaw) finite-horizon occupation-measure outer bound for thruster vehicles, plus simulation,
random admissible trajectories and direct optimisation for the dominance test.

Model (identifier class of hydroid/planar.py for "thr" vehicles: diagonal M, diagonal linear+quadratic damping,
rigid+added-mass Coriolis for diagonal M; no current, no actuator lag/delay, thrust taken directly as the input):
    m11 du/dt = Xu u + Xuu u|u| + m22 v r + tau_u
    m22 dv/dt = Yv v + Yvv v|v| - m11 u r + tau_v
    m33 dr/dt = Nr r + Nrr r|r| - (m22 - m11) u v + tau_r
    tau = B T,  T_i in [-kr_i, kf_i];   x' = c u - s v, y' = s u + c v, psi' = r, (c, s) = (cos psi, sin psi).
Self-contained: parameters are copied from hydroid/planar.py's vehicle factories when that module imports (it is
read-only for this worker), otherwise from the hard-coded fallback below (same numbers as of 2026-12-01).

Information object: per-DOF equation error with independent white noise of unit intensity on the *scaled*
acceleration (d nu~_j / dt, nu~ = nu / V_j); F is block diagonal, block j = int psi_j psi_j^T dt with scaled
regressors psi_u = (tau_u/kf, u~, u~|u~|, v~ r~), psi_v = (tau_v/kf, v~, v~|v~|, u~ r~),
psi_r = (tau_r/kf, r~, r~|r~|, u~ v~). relSD of each physical ratio parameter is invariant to this scaling.

Admissible set: piecewise-measurable T(t) in the box, nu(0) = 0, any initial pose with the reference point in the
arena, reference point inside [0, Lx] x [0, Ly] for all t in [0, T]. Vehicle extent ignored (outer).

Outer velocity set (valid for every admissible trajectory, numerically verified, see energy_bound):
the Coriolis terms do no work, so dE/dt = -sum_j (d1_j nu_j^2 + d2_j |nu_j|^3) + nu^T B T with E = nu^T M nu / 2.
E* = (1 + margin) * max {E(nu) : sum_j(d1 nu^2 + d2 |nu|^3) <= max_T nu^T B T}; since E(0) = 0 and dE/dt < 0 on
{E = E*}, E(t) < E* for all t. Hence nu^T M nu <= 2 E* and |nu_j| <= V_j := sqrt(2 E* / m_jj).
"""
from __future__ import annotations

import numpy as np
import cvxpy as cp

from .moments import Space, Measure, liouville, test_monomials

PNAMES = [["kT/m11", "Xu/m11", "Xuu/m11", "m22/m11"],
          ["kT/m22", "Yv/m22", "Yvv/m22", "-m11/m22"],
          ["kT/m33", "Nr/m33", "Nrr/m33", "-(m22-m11)/m33"]]


def _alloc(layout):
    B = np.zeros((3, len(layout)))
    for i, (x, y, dx, dy) in enumerate(layout):
        B[:, i] = [dx, dy, x * dy - y * dx]
    return B


FALLBACK = {
    "cat": dict(M=[34.0, 45.8, 5.70], d1=[6.0, 15.05, 9.98], d2=[18.0, 42.50, 19.53], kf=51.75, kr=40.42,
                layout=[(0.343, 0.266, np.cos(np.pi / 4), -np.cos(np.pi / 4)),
                        (0.343, -0.266, np.cos(np.pi / 4), np.cos(np.pi / 4)),
                        (-0.343, 0.266, np.cos(np.pi / 4), np.cos(np.pi / 4)),
                        (-0.343, -0.266, np.cos(np.pi / 4), -np.cos(np.pi / 4))]),
    "rov": dict(M=[13.665 + 6.36, 13.665 + 7.12, 0.3753 + 0.222], d1=[13.7, 2.0, 0.3], d2=[141.0, 217.0, 1.5],
                kf=30.4, kr=23.8,
                layout=[(0.1342, 0.098, 0.7431, -0.6691), (0.1342, -0.0973, 0.7431, 0.6691),
                        (-0.1534, 0.0969, -0.6691, -0.7431), (-0.1534, -0.0963, -0.6691, 0.7431)]),
}


def vehicle(name):
    """Returns dict(M (3,), d1 (3,), d2 (3,), B (3,n), lo (n,), hi (n,), source)."""
    fb = FALLBACK[name]
    out = dict(M=np.array(fb["M"]), d1=np.array(fb["d1"]), d2=np.array(fb["d2"]), B=_alloc(fb["layout"]),
               lo=-np.full(4, fb["kr"]), hi=np.full(4, fb["kf"]), source="fallback (copied from planar.py)")
    try:
        from hydroid_research import planar  # read-only use
        v = {"cat": planar.catamaran, "rov": planar.bluerov2_heavy}[name]()
        p = v.params
        I = planar.IDX
        M = np.diag(p["M"])
        d1 = -np.array([p["Theta"][0, I["u"]], p["Theta"][1, I["v"]], p["Theta"][2, I["r"]]])
        d2 = -np.array([p["Theta"][0, I["u|u|"]], p["Theta"][1, I["v|v|"]], p["Theta"][2, I["r|r|"]]])
        same = (np.allclose(M, out["M"]) and np.allclose(d1, out["d1"]) and np.allclose(d2, out["d2"])
                and np.allclose(p["B"], out["B"]) and np.allclose(p["kf"], out["hi"]) and np.allclose(p["kr"], -out["lo"]))
        out.update(M=M, d1=d1, d2=d2, B=np.asarray(p["B"]), lo=-np.asarray(p["kr"]), hi=np.asarray(p["kf"]),
                   source="hydroid_research.planar (identifier-class diagonal terms; truth-only coupling dropped)"
                          + ("" if same else " [differs from fallback]"))
    except Exception as ex:  # noqa: BLE001
        out["source"] += f"; planar import failed: {ex!r}"[:200]
    return out


def energy_bound(veh, n_dirs=200000, margin=0.10, seed=0):
    """E* (see module doc). Max over directions w on the M-unit sphere of rho_max(w)^2/2, where rho_max solves
    b rho^2 + a rho - h = 0 (a = sum d1 w^2, b = sum d2 |w|^3, h = max_T w^T B T, all homogeneous); dense random
    sampling + coordinate refinement, then a relative margin. Numerically verified, not interval-certified."""
    rng = np.random.default_rng(seed)
    M, d1, d2, B, lo, hi = veh["M"], veh["d1"], veh["d2"], veh["B"], veh["lo"], veh["hi"]

    def rho(W):
        W = W / np.sqrt((W * W * M).sum(1, keepdims=True))     # nu^T M nu = 1
        a = (d1 * W * W).sum(1)
        b = (d2 * np.abs(W) ** 3).sum(1)
        g = W @ B
        h = np.where(g > 0, g * hi, g * lo).sum(1)
        h = np.maximum(h, 0)
        return (-a + np.sqrt(a * a + 4 * b * h)) / (2 * b)
    W = rng.normal(size=(n_dirs, 3))
    r = rho(W)
    best = W[np.argsort(r)[-50:]]
    for scale in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3):
        cand = np.repeat(best, 200, 0) + scale * rng.normal(size=(best.shape[0] * 200, 3))
        cand = np.vstack([best, cand])
        rc = rho(cand)
        best = cand[np.argsort(rc)[-50:]]
    rmax = max(r.max(), rho(best).max())
    return (1 + margin) * 0.5 * rmax ** 2      # E* (rho^2/2 with nu^T M nu = rho^2)


class Planar3Bound:
    def __init__(self, veh, Lx, Ly, T, order=2, eps=1e-7):
        self.eps = eps
        self.veh, self.Lx, self.Ly, self.T, self.order = veh, float(Lx), float(Ly), float(T), order
        M, d1, d2, B = veh["M"], veh["d1"], veh["d2"], veh["B"]
        kf = float(veh["hi"].max())
        self.Estar = energy_bound(veh)
        V = np.sqrt(2 * self.Estar / M)            # velocity scales (outer bounds) per DOF
        self.V, self.kf = V, kf
        S = Space(["t", "x", "y", "c", "sn", "u", "v", "r", "au", "av", "ar", "T1", "T2", "T3", "T4"])
        t, x, y, c, sn, u, v, r, au, av, ar = (S.v(n) for n in S.names[:11])
        Ts = [S.v(f"T{i + 1}") for i in range(4)]
        lo, hi = veh["lo"] / kf, veh["hi"] / kf
        tau = [sum(B[j, i] * Ts[i] for i in range(4)) for j in range(3)]     # scaled forces (tau / kf)
        rules = {"c": 1 - sn * sn, "au": u * u, "av": v * v, "ar": r * r}
        Et = 0.5 * (M[0] * V[0] ** 2 * u * u + M[1] * V[1] ** 2 * v * v + M[2] * V[2] ** 2 * r * r) * (1 / self.Estar)
        vel_ineq = [1 - u * u, 1 - v * v, 1 - r * r, 1 - Et]
        mu = Measure(S, S.names, order, name="mu", rules=rules,
                     ineq=[t * (1 - t), x * (1 - x), y * (1 - y), 1 - sn * sn] + vel_ineq
                     + [au, av, ar, 1 - au, 1 - av, 1 - ar]
                     + [(Ts[i] - lo[i]) * (hi[i] - Ts[i]) for i in range(4)])
        mu0 = Measure(S, ["x", "y", "c", "sn"], order, fixed={"t": 0.0, "u": 0.0, "v": 0.0, "r": 0.0},
                      name="mu0", rules={"c": 1 - sn * sn}, ineq=[x * (1 - x), y * (1 - y), 1 - sn * sn])
        muT = Measure(S, ["x", "y", "c", "sn", "u", "v", "r"], order, fixed={"t": 1.0}, name="muT",
                      rules={"c": 1 - sn * sn}, ineq=[x * (1 - x), y * (1 - y), 1 - sn * sn] + vel_ineq)
        # vector field in scaled variables (physical time)
        U, Vv, R = V
        fu = (-d1[0] * U * u - d2[0] * U * U * u * au + M[1] * Vv * R * v * r + kf * tau[0]) * (1 / (M[0] * U))
        fv = (-d1[1] * Vv * v - d2[1] * Vv * Vv * v * av - M[0] * U * R * u * r + kf * tau[1]) * (1 / (M[1] * Vv))
        fr = (-d1[2] * R * r - d2[2] * R * R * r * ar - (M[1] - M[0]) * U * Vv * u * v + kf * tau[2]) * (1 / (M[2] * R))
        f = {"x": (U * c * u - Vv * sn * v) * (1 / self.Lx), "y": (U * sn * u + Vv * c * v) * (1 / self.Ly),
             "c": -R * sn * r, "sn": R * c * r, "u": fu, "v": fv, "r": fr}
        gens = test_monomials(S, ["t", "x", "y", "c", "sn", "u", "v", "r"], 2 * order - 1)
        # drop generators that are not independent modulo c^2 = 1 - sn^2 (keep c-degree <= 1)
        ic = S.ix["c"]
        gens = [g for g in gens if all(k[ic] <= 1 for k in g.t)]
        self.cons = (mu.constraints() + mu0.constraints() + muT.constraints()
                     + liouville(S, mu, mu0, muT, gens, f, self.T))
        psis = [[tau[0], u, u * au, v * r], [tau[1], v, v * av, u * r], [tau[2], r, r * ar, u * v]]
        self.Fn = [cp.bmat([[mu.E(p[i] * p[j]) for j in range(4)] for i in range(4)]) for p in psis]
        self.Fn = [(F + F.T) / 2 for F in self.Fn]     # = F / T
        # scaled true parameters (coefficients on the scaled regressors) per block
        th = []
        th.append(np.array([kf / (M[0] * U), -d1[0] / M[0], -d2[0] * U / M[0], M[1] * Vv * R / (M[0] * U)]))
        th.append(np.array([kf / (M[1] * Vv), -d1[1] / M[1], -d2[1] * Vv / M[1], -M[0] * U * R / (M[1] * Vv)]))
        th.append(np.array([kf / (M[2] * R), -d1[2] / M[2], -d2[2] * R / M[2], -(M[1] - M[0]) * U * Vv / (M[2] * R)]))
        self.theta = th
        self.nmom = len(mu.mon)

    def _solve(self, obj):
        # Clarabel's KKT factorisation exceeds the 1.5 GB RAM cap at this size (15 variables, order 2); SCS
        # (first-order, ~0.3 GB) is used instead. Its accuracy (eps) is covered by the reporting margin.
        pr = cp.Problem(obj, self.cons)
        pr.solve(solver="SCS", eps=self.eps, max_iters=100000)
        return pr

    def logdet(self):
        pr = self._solve(cp.Maximize(sum(cp.log_det(F) for F in self.Fn)))
        return (pr.value + 12 * np.log(self.T)) if pr.value is not None else np.nan, pr.status

    def var_lb(self, blk, i):
        e = np.zeros(4)
        e[i] = 1.0
        pr = self._solve(cp.Minimize(cp.matrix_frac(e, self.Fn[blk])))
        v = pr.value / self.T if pr.value is not None else np.nan
        return v, float(np.sqrt(max(v, 0)) / abs(self.theta[blk][i])), pr.status


# --------------------------------------------------------------------------------------------------------------- #
# Simulation (numpy, batched) in the same scaled coordinates
# --------------------------------------------------------------------------------------------------------------- #
class Sim3:
    def __init__(self, veh, Lx, Ly, V):
        self.veh, self.Lx, self.Ly, self.V = veh, Lx, Ly, np.asarray(V)

    def deriv(self, X, Tq):
        """X (B,6) physical [x,y,psi,u,v,r]; Tq (B,4) thrust [N]."""
        M, d1, d2, B = self.veh["M"], self.veh["d1"], self.veh["d2"], self.veh["B"]
        psi, u, v, r = X[:, 2], X[:, 3], X[:, 4], X[:, 5]
        tau = Tq @ B.T
        c, s = np.cos(psi), np.sin(psi)
        du = (-d1[0] * u - d2[0] * u * np.abs(u) + M[1] * v * r + tau[:, 0]) / M[0]
        dv = (-d1[1] * v - d2[1] * v * np.abs(v) - M[0] * u * r + tau[:, 1]) / M[1]
        dr = (-d1[2] * r - d2[2] * r * np.abs(r) - (M[1] - M[0]) * u * v + tau[:, 2]) / M[2]
        return np.stack([c * u - s * v, s * u + c * v, r, du, dv, dr], 1)

    def run(self, Tseg, X0, T, sub=2):
        """Tseg (B,K,4) piecewise constant thrust. Returns pos (B,N,2) at nodes, F blocks (B,3,4,4)."""
        Bn, K, _ = Tseg.shape
        n = 2 * sub
        h = T / (K * n)
        X = X0.copy()
        V, kf = self.V, self.veh["hi"].max()
        Bm = self.veh["B"]
        w_s = np.array([1.0, 4.0, 1.0]) * h / 3
        F = np.zeros((Bn, 3, 4, 4))
        pos = np.empty((Bn, K * n + 1, 2))
        pos[:, 0] = X[:, :2]
        j = 0

        def psis(X, tau):
            u, v, r = X[:, 3] / V[0], X[:, 4] / V[1], X[:, 5] / V[2]
            ts = tau / kf
            return [np.stack([ts[:, 0], u, u * np.abs(u), v * r], 1), np.stack([ts[:, 1], v, v * np.abs(v), u * r], 1),
                    np.stack([ts[:, 2], r, r * np.abs(r), u * v], 1)]
        for k in range(K):
            Tq = Tseg[:, k]
            tau = Tq @ Bm.T
            for pair in range(sub):
                P0 = psis(X, tau)
                Xs = [X]
                for _ in range(2):
                    k1 = self.deriv(X, Tq)
                    k2 = self.deriv(X + 0.5 * h * k1, Tq)
                    k3 = self.deriv(X + 0.5 * h * k2, Tq)
                    k4 = self.deriv(X + h * k3, Tq)
                    X = X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                    j += 1
                    pos[:, j] = X[:, :2]
                    Xs.append(X)
                P1, P2 = psis(Xs[1], tau), psis(Xs[2], tau)
                for b in range(3):
                    F[:, b] += (w_s[0] * np.einsum("ni,nj->nij", P0[b], P0[b])
                                + w_s[1] * np.einsum("ni,nj->nij", P1[b], P1[b])
                                + w_s[2] * np.einsum("ni,nj->nij", P2[b], P2[b]))
        return pos, F, X

    def admissible(self, pos):
        return ((pos[..., 0] >= 0) & (pos[..., 0] <= self.Lx) & (pos[..., 1] >= 0) & (pos[..., 1] <= self.Ly)).all(1)


def crit3(F, theta):
    """F (B,3,4,4); returns total logdet and relSD (B,3,4)."""
    sign, ld = np.linalg.slogdet(F)
    ldt = np.where((sign > 0).all(1), ld.sum(1), -np.inf)
    rel = np.full(F.shape[:3], np.inf)
    for b in range(3):
        ok = sign[:, b] > 0
        if ok.any():
            Fi = np.linalg.inv(F[ok, b])
            rel[ok, b] = np.sqrt(np.clip(np.diagonal(Fi, axis1=1, axis2=2), 0, None)) / np.abs(theta[b])[None]
    return ldt, rel


def random_controls3(rng, B, K, lo, hi, X_center_gain=None):
    fam = rng.integers(0, 4, B)
    nT = len(lo)
    out = np.empty((B, K, nT))
    for b in range(B):
        f = fam[b]
        if f == 0:
            out[b] = rng.uniform(lo, hi, (K, nT))
        elif f == 1:
            hold = int(rng.integers(1, max(2, K // 3)))
            lv = rng.choice([0, 1], (K // hold + 1, nT))
            lv = np.where(lv == 1, hi, lo)
            out[b] = np.repeat(lv, hold, 0)[:K] * rng.uniform(0.2, 1.0)
        elif f == 2:
            hold = int(rng.integers(1, max(2, K // 4)))
            lv = rng.uniform(lo, hi, (K // hold + 1, nT))
            out[b] = np.repeat(lv, hold, 0)[:K]
        else:
            tg = np.arange(K) / K
            fr = rng.uniform(0.5, K / 4, (nT, 3))
            ph = rng.uniform(0, 2 * np.pi, (nT, 3))
            x = np.sin(2 * np.pi * fr[..., None] * tg + ph[..., None]).sum(1).T
            x = x / np.abs(x).max(0, keepdims=True)
            out[b] = np.where(x > 0, x * hi, -x * lo) * rng.uniform(0.2, 1.0)
    return out


def random_admissible3(rng, veh, Lx, Ly, T, V, B, K=150, sub=1):
    """Random thrust sequences mixed with a pose-keeping supervisor (PD to the arena centre, saturated), then
    rejection on the reporting grid (admissibility decided only by the grid check)."""
    lo, hi = veh["lo"], veh["hi"]
    sim = Sim3(veh, Lx, Ly, V)
    raw = random_controls3(rng, B, K, lo, hi)
    X = np.zeros((B, 6))
    X[:, 0] = rng.uniform(0.3, 0.7, B) * Lx
    X[:, 1] = rng.uniform(0.3, 0.7, B) * Ly
    X[:, 2] = rng.uniform(-np.pi, np.pi, B)
    X0 = X.copy()
    gain = rng.uniform(0.0, 1.0, B)          # how strongly the supervisor overrides
    Binv = np.linalg.pinv(veh["B"])
    M, d2 = veh["M"], veh["d2"]
    applied = np.empty_like(raw)
    dtk = T / K
    for k in range(K):
        # supervisor: if the predicted position after a braking horizon leaves a shrunk box, push back
        c, s = np.cos(X[:, 2]), np.sin(X[:, 2])
        vx = c * X[:, 3] - s * X[:, 4]
        vy = s * X[:, 3] + c * X[:, 4]
        tb = 1.5 + 3 * gain
        px, py = X[:, 0] + vx * tb, X[:, 1] + vy * tb
        ex = np.clip(px, 0.2 * Lx, 0.8 * Lx) - px
        ey = np.clip(py, 0.2 * Ly, 0.8 * Ly) - py
        out = (np.abs(ex) + np.abs(ey)) > 0
        Fw = np.stack([ex, ey], 1) * 1e3
        Fb = np.stack([c * Fw[:, 0] + s * Fw[:, 1], -s * Fw[:, 0] + c * Fw[:, 1], -2.0 * X[:, 5] * M[2]], 1)
        Tsup = Fb @ Binv.T
        Tq = np.where(out[:, None], Tsup, raw[:, k])
        Tq = np.clip(Tq, lo, hi)
        applied[:, k] = Tq
        _, _, X = sim.run(Tq[:, None, :], X, dtk, sub=sub)
    pos, F, _ = sim.run(applied, X0, T, sub=sub)
    ok = sim.admissible(pos)
    return applied, X0, F, ok


# --------------------------------------------------------------------------------------------------------------- #
# Direct optimisation (JAX + SLSQP); verification by Sim3 on a finer grid
# --------------------------------------------------------------------------------------------------------------- #
def make_optimizer3(veh, Lx, Ly, T, V, K, sub=2, margin=5e-3, keep=None):
    """keep: optional dict block -> kept regressor indices (e.g. {1: [1, 2, 3]} drops the sway gain column of an
    underactuated vehicle whose sway force is identically zero)."""
    keep = keep or {}
    nT = len(veh["lo"])
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    M, d1, d2, B = (jnp.asarray(veh[k]) for k in ("M", "d1", "d2", "B"))
    lo, hi = np.asarray(veh["lo"]), np.asarray(veh["hi"])
    kf = float(hi.max())
    Vj = jnp.asarray(V)
    n = 2 * sub
    h = T / (K * n)

    def deriv(X, Tq):
        psi, u, v, r = X[2], X[3], X[4], X[5]
        tau = B @ Tq
        c, s = jnp.cos(psi), jnp.sin(psi)
        du = (-d1[0] * u - d2[0] * u * jnp.abs(u) + M[1] * v * r + tau[0]) / M[0]
        dv = (-d1[1] * v - d2[1] * v * jnp.abs(v) - M[0] * u * r + tau[1]) / M[1]
        dr = (-d1[2] * r - d2[2] * r * jnp.abs(r) - (M[1] - M[0]) * u * v + tau[2]) / M[2]
        return jnp.array([c * u - s * v, s * u + c * v, r, du, dv, dr])

    def psis(X, tau):
        u, v, r = X[3] / Vj[0], X[4] / Vj[1], X[5] / Vj[2]
        ts = tau / kf
        return [jnp.array([ts[0], u, u * jnp.abs(u), v * r]), jnp.array([ts[1], v, v * jnp.abs(v), u * r]),
                jnp.array([ts[2], r, r * jnp.abs(r), u * v])]

    def unpack(z):
        Tq = z[:nT * K].reshape(K, nT)
        X0 = jnp.array([z[nT * K] * Lx, z[nT * K + 1] * Ly, z[nT * K + 2], 0.0, 0.0, 0.0])
        return Tq, X0

    def rollout(z):
        Tq, X0 = unpack(z)

        def rk(X, Tk):
            k1 = deriv(X, Tk)
            k2 = deriv(X + 0.5 * h * k1, Tk)
            k3 = deriv(X + 0.5 * h * k2, Tk)
            k4 = deriv(X + h * k3, Tk)
            return X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        def pair(carry, Tk):
            X, F = carry
            tau = B @ Tk
            X1 = rk(X, Tk)
            X2 = rk(X1, Tk)
            P0, P1, P2 = psis(X, tau), psis(X1, tau), psis(X2, tau)
            F = F + jnp.stack([(jnp.outer(P0[b], P0[b]) + 4 * jnp.outer(P1[b], P1[b]) + jnp.outer(P2[b], P2[b]))
                               for b in range(3)]) * h / 3
            return (X2, F), jnp.stack([X1[:2], X2[:2]])
        Tpairs = jnp.repeat(Tq, sub, axis=0)
        (Xe, F), P = jax.lax.scan(pair, (X0, jnp.zeros((3, 4, 4))), Tpairs)
        return F, jnp.concatenate([X0[None, :2], P.reshape(-1, 2)], 0)

    def obj(z, which):
        F, _ = rollout(z)
        F = F + 1e-12 * jnp.eye(4)[None]
        Fb = [F[b][jnp.ix_(jnp.array(keep[b]), jnp.array(keep[b]))] if b in keep else F[b] for b in range(3)]
        if which == "logdet":
            return -sum(jnp.linalg.slogdet(Fb[b])[1] for b in range(3))
        b, i = which
        ii = keep[b].index(i) if b in keep else i
        e = jnp.zeros(Fb[b].shape[0]).at[ii].set(1.0)
        return jnp.log(e @ jnp.linalg.solve(Fb[b], e))

    def pos(z):
        _, P = rollout(z)
        return jnp.concatenate([P[:, 0] / Lx, 1 - P[:, 0] / Lx, P[:, 1] / Ly, 1 - P[:, 1] / Ly]) - margin

    fns = (jax.jit(obj, static_argnums=1), jax.jit(jax.grad(obj), static_argnums=1), jax.jit(pos),
           jax.jit(jax.jacfwd(pos)))
    bounds = [(lo[i % nT], hi[i % nT]) for i in range(nT * K)] + [(0, 1), (0, 1), (-np.pi, np.pi)]
    return fns, bounds


def optimise3(veh, Lx, Ly, T, V, which, rng, K=30, sub=2, restarts=4, inits=(), maxiter=200, fb=None, keep=None):
    from scipy.optimize import minimize
    (obj, gobj, pos, jpos), bounds = fb or make_optimizer3(veh, Lx, Ly, T, V, K, sub, keep=keep)
    keep = keep or {}
    nT = len(veh["lo"])
    lo, hi = veh["lo"], veh["hi"]
    cands = [np.asarray(z, float) for z in inits]
    while len(cands) < restarts:
        Tq = random_controls3(rng, 1, K, lo, hi)[0] * 0.05     # near-hover start: SLSQP begins feasible
        cands.append(np.concatenate([Tq.ravel(), [rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7), rng.uniform(-3, 3)]]))
    sim = Sim3(veh, Lx, Ly, V)
    best, nfail = None, 0
    for z0 in cands:
        try:
            r = minimize(lambda z: float(obj(z, which)), z0, jac=lambda z: np.asarray(gobj(z, which)),
                         bounds=bounds, method="SLSQP",
                         constraints=[{"type": "ineq", "fun": lambda z: np.asarray(pos(z)),
                                       "jac": lambda z: np.asarray(jpos(z))}],
                         options={"maxiter": maxiter, "ftol": 1e-9})
        except Exception as ex:  # noqa: BLE001
            print("optimise3: restart failed:", repr(ex)[:200])
            nfail += 1
            continue
        z = r.x
        Tq = np.clip(z[:nT * K].reshape(1, K, nT), lo, hi)
        X0 = np.array([[np.clip(z[nT * K], 0, 1) * Lx, np.clip(z[nT * K + 1], 0, 1) * Ly, z[nT * K + 2], 0, 0, 0]])
        P, F, _ = sim.run(Tq, X0, T, sub=4 * sub)
        if not sim.admissible(P)[0]:
            nfail += 1
            continue
        best_val = None
        ld, rel = crit3(F, None) if False else (None, None)
        Fk = [F[0, b][np.ix_(keep[b], keep[b])] if b in keep else F[0, b] for b in range(3)]
        if which == "logdet":
            val = -sum(np.linalg.slogdet(Fb)[1] for Fb in Fk)
        else:
            b, i = which
            ii = keep[b].index(i) if b in keep else i
            val = np.log(np.linalg.inv(Fk[b])[ii, ii])
        if best is None or val < best["val"]:
            best = dict(val=val, T=Tq[0], X0=X0[0], F=F[0], nit=r.nit)
    if best is not None:
        best["nfail"] = nfail
    return best
