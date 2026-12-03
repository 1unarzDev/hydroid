"""1-DOF surge: finite-horizon occupation-measure outer bound on equation-error Fisher information, plus the
trajectory machinery used to test it (simulation, random admissible trajectories, direct optimisation).

Nondimensional model (exact; theory.md §2, R16: the 1-DOF ODE collapses to (Pi1, kappa, Pi4)):
    dp/dt = u / Pi1                      p in [0, 1]   (position / track length)
    du/dt = beta*a - kappa*u - gamma*u|u|, a in [-1, 1] (thrust / thrust limit)
with time unit t0 = m_e / sqrt(tau_max d2), velocity unit U = sqrt(tau_max / d2), length unit l_D = m_e / d2;
Pi1 = L / l_D, kappa = (d1/d2) / U (crossover speed / quadratic terminal speed), Pi4 = T / t0.
True nondimensional parameters theta = (beta, kappa, gamma) = (1, kappa, 1) (identifiable ratios k_T/m, d1/m, d2/m).

Information object (theory.md §2): equation error with white acceleration noise of nondimensional intensity q,
    F = (1/q) int_0^T psi psi^T dt,  psi = (a, -u, -u|u|).
All quantities here are at q = 1; relSD scales exactly as sqrt(q) = 1 / Pi3_eff.

Admissible set A(theta): measurable a(t) in [-1,1], u(0) = 0, p(0) in [0,1], p(t) in [0,1] for all t in [0,T].
Terminal state free (any stricter admissible set, e.g. "must also be able to stop after T", is a subset, so the
bound stays valid for it).

Outer supports used by the relaxation (all valid for every trajectory in A(theta)):
    t in [0,1]; p in [0,1]; |u| <= ubar (since u(0)=0 and beta*1 = kappa*ubar + gamma*ubar^2 is the terminal speed,
    |u(t)| < ubar by comparison); s = |u| lifted by s >= 0, s^2 = u^2, s <= ubar; a^2 <= 1.
mu0 on {t=0, u=0} x [0,1]; muT on {t=1} x [0,1] x [-ubar, ubar].
"""
from __future__ import annotations

import numpy as np
import cvxpy as cp

from .moments import Space, Measure, Poly, liouville, test_monomials

THETA_NAMES = ("beta", "kappa", "gamma")


def ubar(kappa, beta=1.0, gamma=1.0):
    return (-kappa + np.sqrt(kappa ** 2 + 4 * gamma * beta)) / (2 * gamma)


# --------------------------------------------------------------------------------------------------------------- #
# Relaxation
# --------------------------------------------------------------------------------------------------------------- #
class Surge1DBound:
    def __init__(self, Pi1, kappa, T, order=2, beta=1.0, gamma=1.0):
        self.Pi1, self.kappa, self.T, self.order = float(Pi1), float(kappa), float(T), order
        self.theta = np.array([beta, kappa, gamma])
        S = Space(["t", "p", "u", "s", "a"])
        t, p, u, s, a = (S.v(n) for n in S.names)
        ub = ubar(kappa, beta, gamma)
        self.ub = ub
        mu = Measure(S, ["t", "p", "u", "s", "a"], order, name="mu",
                     ineq=[t * (1 - t), p * (1 - p), ub ** 2 - u * u, s, ub - s, 1 - a * a],
                     rules={"s": u * u})                  # s^2 = u^2 imposed exactly by reduction
        mu0 = Measure(S, ["p"], order, fixed={"t": 0.0, "u": 0.0}, name="mu0", ineq=[p * (1 - p)])
        muT = Measure(S, ["p", "u"], order, fixed={"t": 1.0}, name="muT", ineq=[p * (1 - p), ub ** 2 - u * u])
        f = {"p": u * (1.0 / self.Pi1), "u": beta * a - kappa * u - gamma * u * s}
        gens = test_monomials(S, ["t", "p", "u"], 2 * order - 1)
        cons = mu.constraints() + mu0.constraints() + muT.constraints()
        cons += liouville(S, mu, mu0, muT, gens, f, self.T)
        self.cons = cons
        psi = [a, -u, -u * s]
        self.F = cp.bmat([[self.T * mu.E(psi[i] * psi[j]) for j in range(3)] for i in range(3)])
        self.F = (self.F + self.F.T) / 2
        self.mu = mu

    def _solve(self, obj, solver="CLARABEL"):
        pr = cp.Problem(obj, self.cons)
        try:
            pr.solve(solver=solver)
        except cp.SolverError:
            pr.solve(solver="SCS", eps=1e-9, max_iters=200000)
        return pr

    # objectives are posed on Fn = F / T (O(1) scaling) and mapped back exactly
    def logdet(self):
        Fn = self.F / self.T
        pr = self._solve(cp.Maximize(cp.log_det(Fn)))
        return (pr.value + 3 * np.log(self.T)) if pr.value is not None else np.nan, pr.status

    def var_lb(self, i):
        """Lower bound on (F^-1)_ii over the relaxation (c-optimality); CRB variance at q = 1."""
        e = np.zeros(3)
        e[i] = 1.0
        pr = self._solve(cp.Minimize(cp.matrix_frac(e, self.F / self.T)))
        return (pr.value / self.T) if pr.value is not None else np.nan, pr.status

    def support(self, c):
        """max c^T F c over the relaxation (upper bound on the directional information)."""
        c = np.asarray(c, float)
        pr = self._solve(cp.Maximize(c @ (self.F / self.T) @ c))
        return (pr.value * self.T) if pr.value is not None else np.nan, pr.status

    def all(self, dirs=(), params=(0, 1, 2)):
        out = {}
        out["logdet_ub"], out["logdet_status"] = self.logdet()
        for i, nm in enumerate(THETA_NAMES):
            if i not in params:
                out[f"var_lb_{nm}"] = out[f"relsd_lb_{nm}"] = out[f"var_status_{nm}"] = np.nan
                continue
            v, st = self.var_lb(i)
            out[f"var_lb_{nm}"] = v
            out[f"relsd_lb_{nm}"] = float(np.sqrt(max(v, 0.0)) / self.theta[i]) if v is not None else np.nan
            out[f"var_status_{nm}"] = st
        out["support"] = [self.support(c)[0] for c in dirs]
        return out


# --------------------------------------------------------------------------------------------------------------- #
# Trajectory simulation (numpy, vectorised over a batch)
# --------------------------------------------------------------------------------------------------------------- #
def _f(p, u, a, Pi1, kappa):
    return u / Pi1, a - kappa * u - u * np.abs(u)


def info_from_traj(u_nodes, a_seg, h):
    """Simpson integration of psi psi^T. u_nodes: (B, 2K+1) at spacing h; a_seg: (B, K) constant over each pair
    of sub-intervals [2k, 2k+2]. Returns F (B,3,3)."""
    B = u_nodes.shape[0]
    w = np.ones(u_nodes.shape[1])
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    w *= h / 3.0
    # psi components per node; a is piecewise constant on [2k,2k+2]: integrate a-terms segment-wise
    u = u_nodes
    us = u * np.abs(u)
    F = np.zeros((B, 3, 3))
    F[:, 1, 1] = (u * u) @ w
    F[:, 1, 2] = F[:, 2, 1] = (u * us) @ w
    F[:, 2, 2] = (us * us) @ w
    # a-terms: per segment Simpson on 3 nodes
    u0, u1, u2 = u[:, 0:-1:2], u[:, 1::2], u[:, 2::2]
    s0, s1, s2 = us[:, 0:-1:2], us[:, 1::2], us[:, 2::2]
    iu = h / 3.0 * (u0 + 4 * u1 + u2)
    ius = h / 3.0 * (s0 + 4 * s1 + s2)
    F[:, 0, 0] = (a_seg ** 2).sum(1) * 2 * h
    F[:, 0, 1] = F[:, 1, 0] = -(a_seg * iu).sum(1)
    F[:, 0, 2] = F[:, 2, 0] = -(a_seg * ius).sum(1)
    return F


def simulate(a_seg, p0, Pi1, kappa, T, sub=2):
    """a_seg (B, K) piecewise-constant controls on K equal segments of [0,T]; each segment integrated with
    2*sub RK4 steps (exact for a constant within the segment up to RK4 error). Returns p, u at the (2*sub*K+1)
    nodes and F computed by Simpson on the nodes."""
    a_seg = np.atleast_2d(a_seg)
    B, K = a_seg.shape
    n = 2 * sub
    h = T / (K * n)
    p = np.empty((B, K * n + 1))
    u = np.empty((B, K * n + 1))
    p[:, 0] = p0
    u[:, 0] = 0.0
    pc, uc = p[:, 0].copy(), u[:, 0].copy()
    j = 0
    for k in range(K):
        a = a_seg[:, k]
        for _ in range(n):
            k1p, k1u = _f(pc, uc, a, Pi1, kappa)
            k2p, k2u = _f(pc + 0.5 * h * k1p, uc + 0.5 * h * k1u, a, Pi1, kappa)
            k3p, k3u = _f(pc + 0.5 * h * k2p, uc + 0.5 * h * k2u, a, Pi1, kappa)
            k4p, k4u = _f(pc + h * k3p, uc + h * k3u, a, Pi1, kappa)
            pc = pc + h / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
            uc = uc + h / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
            j += 1
            p[:, j] = pc
            u[:, j] = uc
    # Simpson pairs: repeat a for each of the sub pairs within a segment
    a_pairs = np.repeat(a_seg, sub, axis=1)
    F = info_from_traj(u, a_pairs, h)
    return p, u, F


def crit(F, theta):
    """logdet, relSD per parameter (inf if singular)."""
    F = np.atleast_3d(F) if F.ndim == 3 else F[None]
    sign, ld = np.linalg.slogdet(F)
    ld = np.where(sign > 0, ld, -np.inf)
    rel = np.full((F.shape[0], 3), np.inf)
    ok = sign > 0
    if ok.any():
        Fi = np.linalg.inv(F[ok])
        d = np.clip(np.diagonal(Fi, axis1=1, axis2=2), 0, None)
        rel[ok] = np.sqrt(d) / theta[None, :]
    return ld, rel


# --------------------------------------------------------------------------------------------------------------- #
# Random admissible trajectories (safety supervisor + rejection on a fine grid)
# --------------------------------------------------------------------------------------------------------------- #
def braking_table(kappa, n=4001):
    ub = ubar(kappa)
    v = np.linspace(0, ub, n)
    integrand = v / (1 + kappa * v + v * v)
    D = np.concatenate([[0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(v))])
    return v, D   # braking distance (nondim, in units of l_D) from speed v under full reverse thrust


def random_controls(rng, B, K):
    """Mixture of excitation families on a K-segment grid, values in [-1,1]."""
    fam = rng.integers(0, 6, B)
    a = np.empty((B, K))
    tgrid = np.arange(K) / K
    for b in range(B):
        f = fam[b]
        if f == 0:      # random levels with random hold lengths
            out, i = [], 0
            while i < K:
                L = int(rng.integers(1, max(2, K // 4)))
                out += [rng.uniform(-1, 1)] * L
                i += L
            a[b] = out[:K]
        elif f == 1:    # bang-bang random holds
            out, i = [], 0
            while i < K:
                L = int(rng.integers(1, max(2, K // 3)))
                out += [rng.choice([-1.0, 1.0])] * L
                i += L
            a[b] = out[:K]
        elif f == 2:    # chattering
            a[b] = rng.choice([-1.0, 1.0], K) * rng.uniform(0.3, 1.0)
        elif f == 3:    # multisine
            nf = int(rng.integers(1, 6))
            fr = rng.uniform(0.5, K / 4, nf)
            ph = rng.uniform(0, 2 * np.pi, nf)
            x = np.sin(2 * np.pi * fr[:, None] * tgrid[None] + ph[:, None]).sum(0)
            a[b] = np.clip(x / max(1e-9, np.abs(x).max()) * rng.uniform(0.5, 1.5), -1, 1)
        elif f == 4:    # full ahead (supervisor turns it into out-and-back runs)
            a[b] = rng.choice([-1.0, 1.0]) * np.ones(K)
        else:           # uniform iid
            a[b] = rng.uniform(-1, 1, K)
    return a


def random_admissible(rng, B, Pi1, kappa, T, K=400, sub=1, margin_steps=3.0):
    """Random control sequences passed through a braking supervisor (exact braking distance for this theta), then
    simulated on the reporting grid; trajectories that leave [0,1] anywhere on the grid are rejected (not clipped).
    The supervisor only produces candidates; admissibility is decided by the grid check alone."""
    a_raw = random_controls(rng, B, K)
    v, D = braking_table(kappa)
    p0 = rng.uniform(0, 1, B)
    # supervised rollout at segment resolution (fine RK4 within segment) to decide the applied control
    n = 2 * sub
    h = T / (K * n)
    a_app = np.empty_like(a_raw)
    pc, uc = p0.copy(), np.zeros(B)
    for k in range(K):
        a = a_raw[:, k].copy()
        dwall = np.where(uc > 0, (1 - pc) * Pi1, pc * Pi1)          # distance to the wall ahead, in l_D units
        brake = np.interp(np.abs(uc), v, D)
        need = brake + margin_steps * np.abs(uc) * (T / K) + 1e-6
        a = np.where(need >= dwall, -np.sign(uc), a)
        a_app[:, k] = a
        for _ in range(n):
            k1p, k1u = _f(pc, uc, a, Pi1, kappa)
            k2p, k2u = _f(pc + 0.5 * h * k1p, uc + 0.5 * h * k1u, a, Pi1, kappa)
            k3p, k3u = _f(pc + 0.5 * h * k2p, uc + 0.5 * h * k2u, a, Pi1, kappa)
            k4p, k4u = _f(pc + h * k3p, uc + h * k3u, a, Pi1, kappa)
            pc = pc + h / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
            uc = uc + h / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
    p, u, F = simulate(a_app, p0, Pi1, kappa, T, sub=sub)
    ok = (p.min(1) >= 0) & (p.max(1) <= 1)
    return a_app, p0, F, ok


# --------------------------------------------------------------------------------------------------------------- #
# Direct optimisation of the design criterion (JAX + SLSQP)
# --------------------------------------------------------------------------------------------------------------- #
def make_optimizer(K, sub=4, margin=2e-3):
    """JIT-compiled objective/constraint functions; physical cell parameters prm = (Pi1, kappa, T) are runtime
    arguments so one compilation serves the whole grid."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    n = 2 * sub

    def rollout(z, prm):
        Pi1, kappa, T = prm[0], prm[1], prm[2]
        h = T / (K * n)
        a_seg, p0 = z[:K], z[K]

        def f(x, a):
            return jnp.array([x[1] / Pi1, a - kappa * x[1] - x[1] * jnp.abs(x[1])])

        def seg(x, a):
            def step(x, _):
                k1 = f(x, a)
                k2 = f(x + 0.5 * h * k1, a)
                k3 = f(x + 0.5 * h * k2, a)
                k4 = f(x + h * k3, a)
                xn = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                return xn, xn
            return jax.lax.scan(step, x, None, length=n)
        x0 = jnp.array([p0, 0.0])
        _, xs = jax.lax.scan(seg, x0, a_seg)
        xs = jnp.concatenate([x0[None], xs.reshape(-1, 2)], 0)
        return xs, a_seg, h

    def info(z, prm):
        xs, a_seg, h = rollout(z, prm)
        u = xs[:, 1]
        us = u * jnp.abs(u)
        w = jnp.ones(u.shape[0]).at[1:-1:2].set(4.0).at[2:-1:2].set(2.0) * h / 3
        a_pairs = jnp.repeat(a_seg, sub)
        u0, u1, u2 = u[0:-1:2], u[1::2], u[2::2]
        s0, s1, s2 = us[0:-1:2], us[1::2], us[2::2]
        iu = h / 3 * (u0 + 4 * u1 + u2)
        ius = h / 3 * (s0 + 4 * s1 + s2)
        F00 = (a_pairs ** 2).sum() * 2 * h
        F01 = -(a_pairs * iu).sum()
        F02 = -(a_pairs * ius).sum()
        F11 = (u * u) @ w
        F12 = (u * us) @ w
        F22 = (us * us) @ w
        return jnp.array([[F00, F01, F02], [F01, F11, F12], [F02, F12, F22]])

    def obj(z, prm, which):
        F = info(z, prm) + 1e-12 * jnp.eye(3)
        if which == "logdet":
            return -jnp.linalg.slogdet(F)[1]
        e = jnp.zeros(3).at[which].set(1.0)
        return jnp.log(e @ jnp.linalg.solve(F, e))

    def pos(z, prm):
        xs, _, _ = rollout(z, prm)
        p = xs[:, 0]
        return jnp.concatenate([p, 1.0 - p]) - margin   # inner margin so the finer-grid check passes

    return (jax.jit(obj, static_argnums=2), jax.jit(jax.grad(obj), static_argnums=2), jax.jit(pos),
            jax.jit(jax.jacfwd(pos)))


def optimise(Pi1, kappa, T, which, rng, K=60, sub=4, restarts=6, inits=None, maxiter=300, fns=None):
    """Direct transcription with piecewise-constant thrust; SLSQP; position constraints at every RK4 node.
    Returns the best design (a_seg, p0) by the criterion after admissibility verification on a finer grid."""
    from scipy.optimize import minimize
    obj, gobj, pos, jpos = fns or make_optimizer(K, sub)
    prm = np.array([Pi1, kappa, T], float)
    cands = list(inits or [])
    while len(cands) < restarts:
        cands.append(np.concatenate([random_controls(rng, 1, K)[0] * 0.9, [rng.uniform(0.05, 0.95)]]))
    best, designs, nrej = None, [], 0
    bounds = [(-1, 1)] * K + [(0, 1)]
    for z0 in cands:
        z0 = np.asarray(z0, float)
        try:
            r = minimize(lambda z: float(obj(z, prm, which)), z0, jac=lambda z: np.asarray(gobj(z, prm, which)),
                         bounds=bounds, method="SLSQP",
                         constraints=[{"type": "ineq", "fun": lambda z: np.asarray(pos(z, prm)),
                                       "jac": lambda z: np.asarray(jpos(z, prm))}],
                         options={"maxiter": maxiter, "ftol": 1e-10})
            z = r.x
        except Exception as ex:  # noqa: BLE001  (a failed restart is skipped and counted)
            print("optimise: restart failed:", repr(ex)[:200])
            nrej += 1
            continue
        a_seg = np.clip(z[:K], -1, 1)
        p0 = float(np.clip(z[K], 0, 1))
        # verification on a 4x finer grid; admissibility = stays in [0,1] everywhere on that grid
        p, u, F = simulate(a_seg[None], p0, Pi1, kappa, T, sub=4 * sub)
        viol = max(0.0, -p.min(), p.max() - 1)
        if viol > 0:      # not admissible on the fine grid: rejected (never clipped into the test set)
            nrej += 1
            continue
        ld, rel = crit(F, np.array([1.0, kappa, 1.0]))
        designs.append(dict(a=a_seg, p0=p0, F=F[0]))
        val = -ld[0] if which == "logdet" else np.log(rel[0, which])
        if best is None or val < best["val"]:
            best = dict(val=val, a=a_seg, p0=p0, F=F[0], logdet=ld[0], rel=rel[0], nit=r.nit)
    if best is not None:
        best["designs"], best["nrej"] = designs, nrej
    return best


# --------------------------------------------------------------------------------------------------------------- #
# Exact (rational) formulation for certification, with optional first-order actuator lag
# --------------------------------------------------------------------------------------------------------------- #
def ubar_rational(kappa: "Fraction"):
    """Smallest dyadic r with kappa r + r^2 >= 1 checked exactly (so |u| <= r is a valid outer bound)."""
    from fractions import Fraction
    r = Fraction(int(np.ceil(ubar(float(kappa)) * 2 ** 30)) + 1, 2 ** 30)
    assert kappa * r + r * r >= 1
    return r


def build_exact(Pi1, kappa, T, order=3, lag=None):
    """Exact 1-DOF relaxation. Inputs are converted with Fraction(str(x)) so decimal grid values are exact.
    lag=None: thrust a is the input (relaxed controls = chattering admissible).
    lag=t_a (nondim): thrust is a state tau with tau' = (c - tau)/t_a, |c| <= 1, tau(0) = 0; |tau| <= 1 is invariant.
    Returns (ExactProblem, psi polys (list of Poly), measure mu, mi of mu, theta)."""
    from fractions import Fraction
    from .certify import ExactProblem
    F_ = lambda x: x if isinstance(x, Fraction) else Fraction(str(x))
    Pi1, kappa, T = F_(Pi1), F_(kappa), F_(T)
    ub = ubar_rational(kappa)
    one = Fraction(1)
    if lag is None:
        S = Space(["t", "p", "u", "s", "a"])
        t, p, u, s, a = (S.v(n) for n in S.names)
        mu = Measure(S, S.names, order, name="mu", rules={"s": u * u},
                     ineq=[t * (one - t), p * (one - p), ub * ub - u * u, s, ub - s, one - a * a])
        mu0 = Measure(S, ["p"], order, fixed={"t": 0, "u": 0}, name="mu0", ineq=[p * (one - p)])
        muT = Measure(S, ["p", "u"], order, fixed={"t": 1}, name="muT", ineq=[p * (one - p), ub * ub - u * u])
        f = {"p": u * (one / Pi1), "u": a - kappa * u - u * s}
        gens = test_monomials(S, ["t", "p", "u"], 2 * order - 1)
        psi = [a, -u, -(u * s)]
        bnd = dict(t=1, p=1, u=ub, s=ub, a=1)
        bnd0 = dict(p=1)
        bndT = dict(p=1, u=ub)
    else:
        ta = F_(lag)
        S = Space(["t", "p", "u", "s", "q", "c"])       # q = actual thrust (state), c = command (input)
        t, p, u, s, q, c = (S.v(n) for n in S.names)
        mu = Measure(S, S.names, order, name="mu", rules={"s": u * u},
                     ineq=[t * (one - t), p * (one - p), ub * ub - u * u, s, ub - s, one - q * q, one - c * c])
        mu0 = Measure(S, ["p"], order, fixed={"t": 0, "u": 0, "q": 0}, name="mu0", ineq=[p * (one - p)])
        muT = Measure(S, ["p", "u", "q"], order, fixed={"t": 1}, name="muT",
                      ineq=[p * (one - p), ub * ub - u * u, one - q * q])
        f = {"p": u * (one / Pi1), "u": q - kappa * u - u * s, "q": (c - q) * (one / ta)}
        gens = test_monomials(S, ["t", "p", "u", "q"], 2 * order - 1)
        psi = [q, -u, -(u * s)]
        bnd = dict(t=1, p=1, u=ub, s=ub, q=1, c=1)
        bnd0 = dict(p=1)
        bndT = dict(p=1, u=ub, q=1)
    P = ExactProblem()
    mi = P.add_measure(mu, bnd)
    P.add_measure(mu0, bnd0)
    P.add_measure(muT, bndT)
    P.add_liouville(mu, mu0, muT, gens, f, T)
    return P, psi, mu, mi, np.array([1.0, float(kappa), 1.0]), T


def certified_var_lb(Pi1, kappa, T, i, order=3, lag=None, solver="CLARABEL", w=None, **kw):
    """Certified lower bound on (F^-1)_ii (unit noise) for every admissible trajectory.
    Step 1 (float): c-optimal SDP -> F*; w = F*^-1 e_i (direction of the supporting hyperplane), rounded to dyadic.
    Step 2: maximise w^T (F/T) w on the same constraint set; certify beta exactly; var_i >= w_i^2 / (T beta)."""
    from fractions import Fraction
    from .certify import dyadic
    P, psi, mu, mi, theta, Tf = build_exact(Pi1, kappa, T, order, lag)
    n = len(psi)
    if w is None:
        cons = P.build()
        Fexpr = cp.bmat([[P.y[mi] @ _dense_row(mu, psi[a] * psi[b]) for b in range(n)] for a in range(n)])
        Fexpr = (Fexpr + Fexpr.T) / 2
        e = np.zeros(n); e[i] = 1
        pr = cp.Problem(cp.Minimize(cp.matrix_frac(e, Fexpr)), cons)
        pr.solve(solver=solver, **kw)
        Fstar = Fexpr.value
        wf = np.linalg.solve(Fstar, e)
        wf = wf / np.abs(wf).max()
        num_var = pr.value / float(Tf)
    else:
        wf, num_var = np.asarray(w, float), np.nan
    wq = [dyadic(x) for x in wf]
    # objective w^T (F/T) w = sum_ab w_a w_b E[psi_a psi_b]
    poly = None
    for a in range(n):
        for b in range(n):
            term = (psi[a] * psi[b]) * Poly.const(mu.S.n, wq[a] * wq[b])
            poly = term if poly is None else poly + term
    obj = {(mi, c): v for c, v in mu.row_exact(poly).items()}
    val, st = P.solve_linear(obj, solver=solver, **kw)
    cert = P.certify()
    beta = cert["beta"]
    var_lb = wq[i] * wq[i] / (Tf * beta)                    # exact Fraction
    rel_lb = float(np.sqrt(float(var_lb))) / theta[i]
    return dict(var_lb_cert=var_lb, relsd_lb_cert=rel_lb, var_lb_numeric=num_var,
                relsd_lb_numeric=float(np.sqrt(num_var)) / theta[i] if num_var == num_var else np.nan,
                lin_value=val, lin_status=st, beta=float(beta), w=[float(x) for x in wq], **{k: (float(v) if isinstance(v, Fraction) else v) for k, v in cert.items() if k != "beta"})


def _dense_row(mu, poly):
    r = np.zeros(len(mu.mon))
    for c, v in mu.row_exact(poly).items():
        r[c] += float(v)
    return r


# --------------------------------------------------------------------------------------------------------------- #
# Lag model trajectories (state p, u, q = actual thrust; command c piecewise constant)
# --------------------------------------------------------------------------------------------------------------- #
def simulate_lag(c_seg, p0, Pi1, kappa, T, ta, sub=2):
    c_seg = np.atleast_2d(c_seg)
    B, K = c_seg.shape
    n = 2 * sub
    h = T / (K * n)
    N = K * n + 1
    P = np.empty((B, N)); U = np.empty((B, N)); Q = np.empty((B, N))
    P[:, 0], U[:, 0], Q[:, 0] = p0, 0.0, 0.0
    x = np.stack([P[:, 0], U[:, 0], Q[:, 0]], 1)

    def f(x, cc):
        return np.stack([x[:, 1] / Pi1, x[:, 2] - kappa * x[:, 1] - x[:, 1] * np.abs(x[:, 1]), (cc - x[:, 2]) / ta], 1)
    j = 0
    for k in range(K):
        cc = c_seg[:, k]
        for _ in range(n):
            k1 = f(x, cc); k2 = f(x + 0.5 * h * k1, cc); k3 = f(x + 0.5 * h * k2, cc); k4 = f(x + h * k3, cc)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            j += 1
            P[:, j], U[:, j], Q[:, j] = x[:, 0], x[:, 1], x[:, 2]
    w = np.ones(N); w[1:-1:2] = 4.0; w[2:-1:2] = 2.0; w *= h / 3.0
    psi = np.stack([Q, -U, -U * np.abs(U)], 1)          # (B,3,N)
    F = np.einsum("bin,bjn,n->bij", psi, psi, w)
    return P, U, Q, F


def random_admissible_lag(rng, B, Pi1, kappa, T, ta, K=360, sub=1, margin_steps=3.0):
    """As random_admissible, with the braking supervisor acting on the command (lag makes braking later, so the
    margin is larger: distance covered during ~2 ta is added). Rejection on the grid decides admissibility."""
    c_raw = random_controls(rng, B, K)
    v, D = braking_table(kappa)
    p0 = rng.uniform(0, 1, B)
    c_app = np.empty_like(c_raw)
    x = np.stack([p0, np.zeros(B), np.zeros(B)], 1)
    n = 2 * sub
    h = T / (K * n)

    def f(x, cc):
        return np.stack([x[:, 1] / Pi1, x[:, 2] - kappa * x[:, 1] - x[:, 1] * np.abs(x[:, 1]), (cc - x[:, 2]) / ta], 1)
    for k in range(K):
        cc = c_raw[:, k].copy()
        pc, uc = x[:, 0], x[:, 1]
        dwall = np.where(uc > 0, (1 - pc) * Pi1, pc * Pi1)
        need = np.interp(np.abs(uc), v, D) + np.abs(uc) * (margin_steps * T / K + 3 * ta) + 1e-6
        cc = np.where(need >= dwall, -np.sign(uc), cc)
        c_app[:, k] = cc
        for _ in range(n):
            k1 = f(x, cc); k2 = f(x + 0.5 * h * k1, cc); k3 = f(x + 0.5 * h * k2, cc); k4 = f(x + h * k3, cc)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    P, U, Q, F = simulate_lag(c_app, p0, Pi1, kappa, T, ta, sub=sub)
    ok = (P.min(1) >= 0) & (P.max(1) <= 1)
    return c_app, p0, F, ok


def make_optimizer_lag(K, sub=4, margin=2e-3):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    n = 2 * sub

    def rollout(z, prm):
        Pi1, kappa, T, ta = prm[0], prm[1], prm[2], prm[3]
        h = T / (K * n)
        c_seg, p0 = z[:K], z[K]

        def f(x, cc):
            return jnp.array([x[1] / Pi1, x[2] - kappa * x[1] - x[1] * jnp.abs(x[1]), (cc - x[2]) / ta])

        def seg(x, cc):
            def step(x, _):
                k1 = f(x, cc); k2 = f(x + 0.5 * h * k1, cc); k3 = f(x + 0.5 * h * k2, cc); k4 = f(x + h * k3, cc)
                xn = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                return xn, xn
            return jax.lax.scan(step, x, None, length=n)
        x0 = jnp.array([p0, 0.0, 0.0])
        _, xs = jax.lax.scan(seg, x0, c_seg)
        return jnp.concatenate([x0[None], xs.reshape(-1, 3)], 0), h

    def info(z, prm):
        xs, h = rollout(z, prm)
        u, q = xs[:, 1], xs[:, 2]
        psi = jnp.stack([q, -u, -u * jnp.abs(u)], 0)
        w = jnp.ones(u.shape[0]).at[1:-1:2].set(4.0).at[2:-1:2].set(2.0) * h / 3
        return (psi * w) @ psi.T

    def obj(z, prm, which):
        F = info(z, prm) + 1e-12 * jnp.eye(3)
        if which == "logdet":
            return -jnp.linalg.slogdet(F)[1]
        e = jnp.zeros(3).at[which].set(1.0)
        return jnp.log(e @ jnp.linalg.solve(F, e))

    def pos(z, prm):
        xs, _ = rollout(z, prm)
        p = xs[:, 0]
        return jnp.concatenate([p, 1.0 - p]) - margin
    return (jax.jit(obj, static_argnums=2), jax.jit(jax.grad(obj), static_argnums=2), jax.jit(pos),
            jax.jit(jax.jacfwd(pos)))


def optimise_lag(Pi1, kappa, T, ta, which, rng, K=60, sub=4, restarts=5, inits=None, maxiter=300, fns=None):
    from scipy.optimize import minimize
    obj, gobj, pos, jpos = fns or make_optimizer_lag(K, sub)
    prm = np.array([Pi1, kappa, T, ta], float)
    cands = list(inits or [])
    while len(cands) < restarts:
        cands.append(np.concatenate([random_controls(rng, 1, K)[0] * 0.9, [rng.uniform(0.05, 0.95)]]))
    designs, nrej = [], 0
    for z0 in cands:
        try:
            r = minimize(lambda z: float(obj(z, prm, which)), np.asarray(z0, float),
                         jac=lambda z: np.asarray(gobj(z, prm, which)), bounds=[(-1, 1)] * K + [(0, 1)],
                         method="SLSQP", constraints=[{"type": "ineq", "fun": lambda z: np.asarray(pos(z, prm)),
                                                       "jac": lambda z: np.asarray(jpos(z, prm))}],
                         options={"maxiter": maxiter, "ftol": 1e-10})
        except Exception as ex:  # noqa: BLE001
            print("optimise_lag: restart failed", repr(ex)[:200]); nrej += 1; continue
        c_seg = np.clip(r.x[:K], -1, 1); p0 = float(np.clip(r.x[K], 0, 1))
        P, U, Q, F = simulate_lag(c_seg[None], p0, Pi1, kappa, T, ta, sub=4 * sub)
        if P.min() < 0 or P.max() > 1:
            nrej += 1; continue
        designs.append(dict(c=c_seg, p0=p0, F=F[0]))
    return designs, nrej
