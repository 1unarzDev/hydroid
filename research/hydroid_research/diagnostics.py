"""Automated diagnostics, invariants and positive/negative controls (sim_architecture §7, hypotheses K-controls).

Every run writes diagnostics.json; any `fail` => the run's verdict is `invalid`.

    python -m hydroid_research.diagnostics --level F1 --out DIR [--quick] [--only physics,numerics,...]

Library use (any experiment):
    from hydroid_research import diagnostics as D
    checks = D.suite("F1", quick=True)            # release suite (physics, numerics, controls)
    checks += D.run_checks(episode_records)       # per-run accounting (saturation, nonfinite, latency)
    D.write("experiments/<ID>/diagnostics.json", checks, context={...})

Check record: {name, group, status: pass|fail|warn|n/a, value, threshold, note}. `n/a` is used only when the thing
checked does not exist yet in the codebase (e.g. no learned prior), never to hide a failure.
Implemented for F1 (hydroid_research.planar 3-DOF). F2/F3 levels raise until those backends exist.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import control as C
from . import fit as F
from . import planar as P
from . import tasks as T

GROUPS = ["physics", "numerics", "leakage", "method", "positive", "negative", "telemetry"]


def chk(name, group, ok, value=None, threshold=None, note="", status=None):
    st = status or ("pass" if ok else "fail")
    return dict(name=name, group=group, status=st, value=_py(value), threshold=threshold, note=note)


def _py(x):
    if isinstance(x, dict):
        return {k: _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def _jp(v, x64=True):
    f = np.float64 if x64 else np.float32
    return {k: jnp.asarray(np.asarray(val, float).astype(f)) for k, val in v.params.items()}


def in_class(v):
    th = v.params["Theta"].copy()
    th[~v.mask] = 0.0
    v.params["Theta"] = th
    return v


def _step_fn(v, p, dt):
    return jax.jit(lambda x, a, c, cur: P.rk4_lag(p, v.kind, x, a, c, cur, dt))


def _open_loop(v, p, cmds, cur, x0, dt, sub, a0=None):
    a0 = jnp.zeros(cmds.shape[1], x0.dtype) if a0 is None else jnp.asarray(a0, x0.dtype)

    @jax.jit
    def run(x0, cmds):
        def body(carry, c):
            x, a = carry
            for _ in range(sub):
                x, a = P.rk4_lag(p, v.kind, x, a, c, cur, dt)
            return (x, a), (x, a)
        _, (xs, As) = jax.lax.scan(body, (x0, a0), cmds)
        return xs, As
    xs, As = run(x0, cmds)
    return np.asarray(xs, float), np.asarray(As, float)


def _cmds(v, rng, n, seg=15, frac=0.7):
    lv = rng.uniform(frac * v.cmd_lo, frac * v.cmd_hi, size=(int(np.ceil(n / seg)), v.n_act))
    if v.kind == "fin":
        lv[:, 0] = np.abs(lv[:, 0]) * 0.6 + 0.3
    return np.repeat(lv, seg, 0)[:n]


# ================================================================================================= physics
def physics(quick=False):
    out = []
    for fam, mk in P.FAMILIES.items():
        v = mk()
        M = v.params["M"]
        out.append(chk(f"M_spd[{fam}]", "physics", np.allclose(M, M.T) and np.linalg.eigvalsh(M).min() > 0,
                       float(np.linalg.eigvalsh(M).min()), "> 0"))
        # nu^T C(nu) nu = 0 for the Coriolis part (thr cards carry it separately; torpedo is maneuvering form)
        if v.kind == "thr":
            th = np.zeros((3, P.K))
            for (d, b), val in P.coriolis_theta(M).items():
                th[d, P.IDX[b]] = val
            match = all(np.isclose(v.params["Theta"][d, P.IDX[b]], val) for (d, b), val in P.coriolis_theta(M).items())
            nu = np.random.default_rng(0).normal(size=(2000, 3))
            work = np.abs(np.einsum("ni,ni->n", nu, P.phi_np(nu) @ th.T)).max()
            out.append(chk(f"coriolis_work_zero[{fam}]", "physics", match and work < 1e-9, float(work), "< 1e-9",
                           "card Coriolis entries equal the skew form of M"))
        else:
            out.append(chk(f"coriolis_work_zero[{fam}]", "physics", True, None, None,
                           "Prestero maneuvering form: Coriolis merged into combined coefficients; the energy-balance "
                           "check below covers it", status="n/a"))
        # energy balance: d/dt (1/2 nu^T M nu) = nu^T (Theta phi(nu) + tau_act(a)), no current. Power is sampled at
        # every 0.005 s integration step (the actuator state is exact there) and integrated by the trapezoid rule.
        with jax.enable_x64(True):
            p = _jp(v)
            rng = np.random.default_rng(1)
            n = 100 if quick else 300
            cmds = np.repeat(_cmds(v, rng, n), 20, axis=0)            # 0.1 s holds at 0.005 s steps
            x0 = jnp.array([0, 0, 0, 0.5 * v.speeds["deploy"], 0, 0.0])
            xs, As = _open_loop(v, p, jnp.asarray(cmds), jnp.zeros(2), x0, 0.005, 1)
            xs = np.vstack([np.asarray(x0)[None], xs])
            As = np.vstack([np.zeros((1, v.n_act)), As])
            nu = xs[:, 3:]
            tau = np.asarray(jax.vmap(lambda n_, a_: P.tau_act(p, v.kind, n_, a_))(jnp.asarray(nu), jnp.asarray(As)))
            pw = np.einsum("ni,ni->n", nu, P.phi_np(nu) @ v.params["Theta"].T + tau)
        E = 0.5 * np.einsum("ni,ij,nj->n", nu, M, nu)
        dE = E[-1] - E[0]
        integ = np.trapezoid(pw, dx=0.005)
        res = abs(dE - integ) / max(np.trapezoid(np.abs(pw), dx=0.005), 1e-12)
        out.append(chk(f"energy_balance[{fam}]", "physics", res < 5e-3, res, "< 5e-3 (rel. to int|P|)",
                       "dissipation residual of the kinetic-energy balance along a forced trajectory"))
        # trim: solve Theta phi(nu*) + tau(c) = 0, then the simulator started at nu* must stay there
        from scipy.optimize import fsolve
        c = 0.5 * v.cmd_hi if v.kind == "thr" else np.array([0.7, 0.0])
        tau_c = np.asarray(P.tau_act(_jp(v), v.kind, jnp.zeros(3), jnp.asarray(c))) if v.kind == "thr" else None

        def resid(nu_):
            t = tau_c if v.kind == "thr" else np.asarray(P.tau_act(_jp(v), v.kind, jnp.asarray(nu_), jnp.asarray(c)))
            return P.phi_np(nu_) @ v.params["Theta"].T + t
        with jax.enable_x64(True):
            if v.kind == "thr":
                tau_c = np.asarray(P.tau_act(_jp(v), v.kind, jnp.zeros(3), jnp.asarray(c)))
            nus, info, ier, _ = fsolve(resid, np.array([0.5, 0.05, 0.05]), full_output=True, xtol=1e-13)
        with jax.enable_x64(True):
            x0 = jnp.concatenate([jnp.zeros(3), jnp.asarray(nus)])
            xs, _ = _open_loop(v, p, jnp.asarray(np.tile(c, (100, 1))), jnp.zeros(2), x0, 0.02, 5, a0=c)
        drift = float(np.abs(xs[:, 3:] - nus).max() / np.linalg.norm(nus))
        with jax.enable_x64(True):
            acc = np.asarray(P.body_accel(p, v.kind, jnp.asarray(nus), 0.0, jnp.asarray(c), jnp.zeros(2)))
            J = np.asarray(jax.jacfwd(lambda n_: P.body_accel(p, v.kind, n_, 0.0, jnp.asarray(c), jnp.zeros(2)))(
                jnp.asarray(nus)))
        acc_rel = float(np.abs(acc).max() / max(np.abs(np.asarray(tau_c if tau_c is not None else 1.0)).max() /
                                                np.abs(np.diag(M)).min(), 1e-12))
        lam = float(np.max(np.linalg.eigvals(J).real))
        out.append(chk(f"trim_equilibrium[{fam}]", "physics", ier == 1 and acc_rel < 1e-10, acc_rel,
                       "simulator acceleration at nu* < 1e-10 (rel.)",
                       f"trim nu* = {np.round(nus, 4).tolist()}; max Re(eig) of linearisation {lam:.3g} 1/s; "
                       f"10 s drift from nu* {drift:.2e} (rel., informational)"))
    # NaN / divergence fraction over perturbed models in closed loop (+-100 % perturbations, ctpid)
    bad, tot = 0, 0
    for fam, mk in P.FAMILIES.items():
        v = mk()
        tp = C.prep_model(v, v.params)
        tname = "step" if v.kind == "thr" else "heading"
        tk = T.tasks_for(v)[tname]
        ep = C.make_episode(v, "ctpid")
        g = C.base_gains(v, tk)
        rng = np.random.default_rng(2)
        for _ in range(4 if quick else 12):
            mp = C.prep_model(v, F.perturb(v, v.params, 1.0, rng))
            _, b = ep(tp, mp, g, jnp.asarray(tk["ref"]), jnp.asarray(tk["cur"]), jnp.asarray(tk["x0"]))
            bad += int(bool(b))
            tot += 1
    frac = bad / tot
    out.append(chk("nonfinite_fraction", "physics", True, frac, "reported", f"{bad}/{tot} closed-loop episodes with "
                   "+-100 % perturbed models went non-finite", status="pass" if frac == 0 else "warn"))
    return out


# ================================================================================================= numerics
def numerics(quick=False):
    out = []
    # batched (vmap) = scalar, production float32
    for fam, mk in P.FAMILIES.items():
        v = mk()
        p = _jp(v, x64=False)
        rng = np.random.default_rng(3)
        X = jnp.asarray(rng.normal(size=(64, 6)) * [1, 1, 1, 0.5, 0.2, 0.3], jnp.float32)
        A = jnp.asarray(rng.uniform(v.cmd_lo, v.cmd_hi, size=(64, v.n_act)), jnp.float32)
        Cc = jnp.asarray(rng.uniform(v.cmd_lo, v.cmd_hi, size=(64, v.n_act)), jnp.float32)
        cur = jnp.array([0.1, 0.05], jnp.float32)
        step = lambda x, a, c: P.rk4_lag(p, v.kind, x, a, c, cur, 0.02)[0]
        bx = np.asarray(jax.jit(jax.vmap(step))(X, A, Cc))
        sx = np.stack([np.asarray(jax.jit(step)(X[i], A[i], Cc[i])) for i in range(64)])
        d = float(np.abs(bx - sx).max() / (np.abs(sx).max()))
        out.append(chk(f"batched_eq_scalar[{fam}]", "numerics", d < 1e-6, d, "< 1e-6 rel (float32)"))
    # determinism: same inputs -> same bits
    v = P.catamaran()
    tp = C.prep_model(v, v.params)
    tk = T.tasks_for(v)["eight"]
    ep = C.make_episode(v, "ctpid", traj=True)
    args = (tp, tp, C.base_gains(v, tk), jnp.asarray(tk["ref"]), jnp.asarray(tk["cur"]), jnp.asarray(tk["x0"]))
    h1 = hashlib.sha256(np.asarray(ep(*args)[2]).tobytes()).hexdigest()
    h2 = hashlib.sha256(np.asarray(ep(*args)[2]).tobytes()).hexdigest()
    out.append(chk("determinism", "numerics", h1 == h2, h1[:16], "equal hashes"))
    # step refinement: open loop (dt 0.02 vs 0.01) and closed loop (SUB 5 vs 10), <= 0.5 %
    for fam, mk in P.FAMILIES.items():
        v = mk()
        with jax.enable_x64(True):
            p = _jp(v)
            cmds = jnp.asarray(_cmds(v, np.random.default_rng(4), 300))
            x0 = jnp.array([0, 0, 0, 0.5 * v.speeds["deploy"], 0, 0.0])
            xa, _ = _open_loop(v, p, cmds, jnp.array([0.1, -0.05]), x0, 0.02, 5)
            xb, _ = _open_loop(v, p, cmds, jnp.array([0.1, -0.05]), x0, 0.01, 10)
        exc = np.max(np.hypot(xb[:, 0], xb[:, 1]))
        d = float(np.sqrt(np.mean(np.sum((xa[:, :2] - xb[:, :2]) ** 2, 1))) / exc)
        out.append(chk(f"step_refinement_open[{fam}]", "numerics", d <= 0.005, d, "<= 0.005"))
        tp = C.prep_model(v, v.params)
        costs = []
        for sub in (5, 10):
            old = C.SUB
            C.SUB = sub
            try:
                ep = C.make_episode(v, "ctpid")
                tname = "step" if v.kind == "thr" else "heading"
                tk = T.tasks_for(v)[tname]
                costs.append(float(ep(tp, tp, C.base_gains(v, tk), jnp.asarray(tk["ref"]), jnp.asarray(tk["cur"]),
                                      jnp.asarray(tk["x0"]))[0]))
            finally:
                C.SUB = old
        d = abs(costs[0] - costs[1]) / abs(costs[1])
        out.append(chk(f"step_refinement_closed[{fam}]", "numerics", d <= 0.005, d, "<= 0.005",
                       f"ctpid {tname} cost {costs[0]:.4g} (SUB 5) vs {costs[1]:.4g} (SUB 10); delay re-quantised"))
    # MPC solver residual: warm-started IT_MPC Adam iterations vs a 400-iteration reference solve
    for fam, mk in P.FAMILIES.items():
        v = mk()
        tp = C.prep_model(v, v.params)
        tk = list(T.tasks_for(v).values())[1]
        g = C.base_gains(v, tk)
        dc = C.delay_steps(v)
        ctrl = C.mpc_make(v.kind, v.cmd_lo, v.cmd_hi, dc)
        refs = jnp.asarray(np.concatenate([tk["ref"], np.repeat(tk["ref"][-1:], C.H_MPC + 1, 0)])[10:10 + C.H_MPC])
        x = jnp.asarray(tk["x0"]) + jnp.array([0.05, -0.05, 0.05, 0, 0, 0])
        n = v.n_act
        cs = dict(I=jnp.zeros(3), Iu=0.0, w=jnp.zeros((C.H_MPC, n)), dhat=jnp.zeros(3), xpred=x, a=jnp.zeros(n),
                  buf=jnp.zeros((max(dc, 1), n)), k=0)
        cj = jax.jit(ctrl)
        for _ in range(3):                      # warm start as in an episode
            _, cs = cj(tp, g, x, refs, cs)
        J = lambda w: float(ctrl.rollout_cost(w, tp, g, x, cs["a"], cs["buf"], cs["dhat"], refs))
        j_ws = J(cs["w"])
        w = cs["w"]
        m = jnp.zeros_like(w)
        s2 = jnp.zeros_like(w)
        gfun = jax.jit(lambda w: ctrl.grad(w, tp, g, x, cs["a"], cs["buf"], cs["dhat"], refs))
        for i in range(400):
            gr = gfun(w)
            m = 0.9 * m + 0.1 * gr
            s2 = 0.999 * s2 + 0.001 * gr * gr
            w = jnp.clip(w - 0.05 * (m / (1 - 0.9 ** (i + 1))) / (jnp.sqrt(s2 / (1 - 0.999 ** (i + 1))) + 1e-8),
                         -C.W_MAX, C.W_MAX)
        j_ref = min(J(w), j_ws)
        gap = (j_ws - j_ref) / max(abs(j_ref), 1e-9)
        out.append(chk(f"mpc_suboptimality[{fam}]", "numerics", True, gap, "reported; warn > 0.10",
                       f"warm-started solve cost {j_ws:.4g} vs 400-iteration reference {j_ref:.4g}",
                       status="pass" if gap <= 0.10 else "warn"))
    return out


# ================================================================================================= leakage
def leakage(quick=False):
    import inspect
    out = []
    sig = inspect.signature(F.fit_ls)
    out.append(chk("identifier_api_no_truth_fields", "leakage", True, list(sig.parameters), None,
                   "no identifier API exists yet. fit_oracle/fit_ls are ORACLE tools by design and receive the truth "
                   "Vehicle (params incl. Theta, mask). The future identifier must receive a card without Theta/tier/"
                   "family; this check must then enumerate its fields", status="n/a"))
    out.append(chk("safety_monitor_reads_estimate_only", "leakage", True, None, None,
                   "no safety monitor yet; MVE-0 controllers read the exact state by design", status="n/a"))
    return out


# ================================================================================================= method sanity
def _cov_design(v, n, rng, sigma_rel, seed=None):
    """Weighted LS design for coverage checks: M_A known (moved to the right side) so the measured acceleration
    enters only the response; noise = force noise M e with per-DOF std sigma_rel * rms(nudot_d); rows weighted by
    the known noise std (GLS). Returns (A_w, y_w, y_w_clean)."""
    nu, a, ph, nd = F.truth_samples(v, n, int(rng.integers(1 << 31)) if seed is None else seed)
    Af, bf, names, known, free, _ = F.regressor(v, nu, a, ph, nd, anchor="bollard")
    names_f = [names[j] for j in free]
    ma = [i for i, nm in enumerate(names_f) if nm[0] == "MA"]
    rest = [i for i in range(len(names_f)) if i not in ma]
    MA = v.params["M"] - v.mrb
    th_ma = np.array([MA[names_f[i][1], names_f[i][2]] for i in ma])
    y = bf - Af[:, ma] @ th_ma
    sig_d = sigma_rel * np.sqrt(np.mean(F.truth_samples(v, 4000, 0)[3] ** 2, 0)) * np.abs(np.diag(v.params["M"]))
    sig = np.tile(sig_d, n)
    e = rng.normal(size=len(y)) * sig
    w = 1.0 / sig
    return Af[:, rest] * w[:, None], (y + e) * w, y * w


def _fim_coverage(v, reps, n, rng, sigma_rel=0.05, level=0.95):
    """Coverage of FIM (and sandwich) Wald intervals for the free parameters (Theta, gains) of the identifier
    class; target = pseudo-true parameter (noise-free large-sample limit of the same design and weights)."""
    from scipy.stats import norm
    z = norm.ppf(0.5 + level / 2)
    A, _, yc = _cov_design(v, 100000, rng, sigma_rel, seed=12345)
    pseudo = np.linalg.lstsq(A, yc, rcond=None)[0]
    cov_f, cov_s = [], []
    for _ in range(reps):
        Af, yf, _ = _cov_design(v, n, rng, sigma_rel)
        th = np.linalg.lstsq(Af, yf, rcond=None)[0]
        r = yf - Af @ th
        G = np.linalg.inv(Af.T @ Af)
        s2 = r @ r / (len(yf) - len(th))
        se_f = np.sqrt(np.diag(G) * s2)
        meat = (Af * r[:, None] ** 2).T @ Af
        se_s = np.sqrt(np.diag(G @ meat @ G))
        cov_f.append(np.abs(th - pseudo) <= z * se_f)
        cov_s.append(np.abs(th - pseudo) <= z * se_s)
    return float(np.mean(cov_f)), float(np.mean(cov_s))


def method(quick=False):
    out = []
    rng = np.random.default_rng(5)
    reps = 60 if quick else 200
    v = in_class(P.bluerov2_heavy())
    cf, cs = _fim_coverage(v, reps, 400, rng)
    lo, hi = 0.93, 0.97
    out.append(chk("posterior_coverage_T0", "method", lo <= cf <= hi, cf, f"[{lo}, {hi}] (95 % FIM intervals, "
                   f"well-specified, {reps} reps)", f"sandwich {cs:.3f}"))
    out.append(chk("capacity_bound_dominance", "method", True, None, None, "capacity bound lives in hydroid/theory "
                   "(other worker); dominance test belongs to Q3", status="n/a"))
    return out


def run_checks(records):
    """Per-run accounting from episode records: dicts with keys cost, nonfinite (bool), sat_frac, boundary_viol
    (optional), latency_s (optional). Returns check records."""
    out = []
    n = len(records)
    nf = sum(bool(r.get("nonfinite")) for r in records)
    out.append(chk("run_nonfinite_fraction", "method", nf == 0, nf / max(n, 1), "0",
                   f"{nf}/{n} episodes non-finite (reset to x0 by the episode; cost clipped 1e4)",
                   status="pass" if nf == 0 else "warn"))
    if any("sat_frac" in r for r in records):
        out.append(chk("run_saturation_fraction", "method", True, float(np.mean([r.get("sat_frac", 0) for r in records])),
                       "reported"))
    if any("boundary_viol" in r for r in records):
        out.append(chk("run_boundary_violations", "method", True, int(sum(r.get("boundary_viol", 0) for r in records)),
                       "reported"))
    if any("latency_s" in r for r in records):
        lat = [r["latency_s"] for r in records if "latency_s" in r]
        out.append(chk("run_decision_latency_s", "method", True, dict(median=float(np.median(lat)), max=float(max(lat))),
                       "reported"))
    return out


# ================================================================================================= positive controls
def _surge_sim(m, d1, d2, thrust, dt, u0=0.0):
    """Exact-enough 1-DOF RK4 for m u' = T(t) - d1 u - d2 u|u| with T given per step (held)."""
    u = np.empty(len(thrust) + 1)
    u[0] = u0
    f = lambda uu, T: (T - d1 * uu - d2 * uu * abs(uu)) / m
    for k, T in enumerate(thrust):
        x = u[k]
        k1 = f(x, T); k2 = f(x + 0.5 * dt * k1, T); k3 = f(x + 0.5 * dt * k2, T); k4 = f(x + dt * k3, T)
        u[k + 1] = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return u


def k1_closed_loop_bias(quick=False):
    """K1: direct LS on closed-loop data without external excitation is biased (Forssell & Ljung 1999).
    1-DOF linear surge, exact ZOH discretisation, measured velocity y = v + n, process noise. Open loop: u = r
    (PRBS). Closed loop: PI on y with no reference excitation (pure P would make u_k collinear with y_k). LS of y_{k+1} on [y_k, u_k]; actuator gain b is the control-relevant
    parameter."""
    m, d, k, dt, K, Ki = 34.0, 6.0, 1.0, 0.1, 40.0, 20.0
    a_t = np.exp(-d / m * dt)
    b_t = (1 - a_t) * k / d
    rng = np.random.default_rng(11)
    reps, N = (20, 3000) if quick else (60, 5000)
    sw, sn = 0.01, 0.02

    def run(mode):
        est = []
        for _ in range(reps):
            v, s, ys, us = 0.0, 0.0, [], []
            r = rng.choice([-30.0, 30.0], size=N // 20 + 1).repeat(20)
            for i in range(N):
                y = v + sn * rng.normal()
                if mode == "open":
                    u = r[i]
                else:                                   # PI: u is not a static function of y_k (identifiable)
                    u = -K * y - Ki * s
                    s += y * dt
                ys.append(y)
                us.append(u)
                v = a_t * v + b_t * u + sw * rng.normal()
            ys, us = np.array(ys), np.array(us)
            th = np.linalg.lstsq(np.c_[ys[:-1], us[:-1]], ys[1:], rcond=None)[0]
            est.append(th)
        est = np.array(est)
        return (est[:, 1].mean() - b_t) / b_t, est[:, 1].std() / b_t / np.sqrt(reps)
    bo, so = run("open")
    bc, sc = run("closed")
    ok = abs(bc) > 0.10 and abs(bc) > 3 * abs(bo) and abs(bc) > 3 * sc
    return chk("K1_closed_loop_LS_bias", "positive", ok, dict(rel_bias_b_closed=bc, se_closed=sc, rel_bias_b_open=bo,
               se_open=so), "|bias_closed| > 0.10, > 3 |bias_open|, > 3 SE")


def k2_eiv_damping_bias(quick=False):
    """K2: using commanded thrust instead of delivered thrust biases damping (Soderstrom 2007). Truth: catamaran
    surge with actuator lag 0.3 s; identifier knows m and the bollard gain, regresses m u' - T_cmd on [-u, -u|u|]
    with exact accelerations. Control: the same with delivered thrust (no bias)."""
    m, d1, d2, kf, lag, dt = 34.0, 6.0, 18.0, 146.0, 0.3, 0.01
    rng = np.random.default_rng(12)
    n = int((100 if quick else 300) / dt)
    c = np.repeat(rng.uniform(0.1, 1.0, n // 150 + 1), 150)[:n]
    a = np.zeros(n)
    al = np.exp(-dt / lag)
    for i in range(1, n):
        a[i] = c[i - 1] + (a[i - 1] - c[i - 1]) * al
    Tdel = kf * a * np.abs(a)
    u = _surge_sim(m, d1, d2, Tdel, dt)[:-1]
    udot = (Tdel - d1 * u - d2 * u * np.abs(u)) / m
    X = np.c_[-u, -u * np.abs(u)]
    th_cmd = np.linalg.lstsq(X, m * udot - kf * c * np.abs(c), rcond=None)[0]
    th_del = np.linalg.lstsq(X, m * udot - Tdel, rcond=None)[0]
    bias = (th_cmd[1] - d2) / d2
    ctrl = abs(th_del[1] - d2) / d2
    return chk("K2_EIV_damping_bias", "positive", abs(bias) > 0.05 and ctrl < 1e-6,
               dict(rel_bias_d2_cmd=bias, rel_bias_d1_cmd=(th_cmd[0] - d1) / d1, rel_err_d2_delivered=ctrl),
               "|bias| > 0.05 with commanded thrust; < 1e-6 with delivered thrust")


def _torpedo_run(kind_, quick, seed):
    v = P.torpedo()
    p = _jp(v)
    rng = np.random.default_rng(seed)
    dt, n = 0.02, int((60 if quick else 120) / 0.02)
    with jax.enable_x64(True):
        step = jax.jit(lambda x, a, c: P.rk4_lag(p, "fin", x, a, c, jnp.zeros(2), dt))
        x, a = jnp.array([0, 0, 0, 1.0, 0, 0]), jnp.zeros(2)
        xs, As = [], []
        delta, prop = 0.35, 0.8
        for i in range(n):
            if kind_ == "zigzag":
                psi = float(x[2])
                if psi > np.deg2rad(20):
                    delta = 0.35
                elif psi < -np.deg2rad(20):
                    delta = -0.35
                c = jnp.array([prop, delta * -1.0])
            else:
                if i % 75 == 0:
                    prop, delta = rng.uniform(0.3, 1.0), rng.uniform(-0.35, 0.35)
                c = jnp.array([prop, delta])
            x, a = step(x, a, c)
            xs.append(np.asarray(x))
            As.append(np.asarray(a))
    xs, As = np.array(xs), np.array(As)
    nu = xs[:, 3:]
    nudot = np.stack([np.asarray(P.body_accel(p, "fin", jnp.asarray(nu[i]), 0.0, jnp.asarray(As[i]), jnp.zeros(2)))
                      for i in range(0, len(nu), 5)])
    return v, nu[::5], As[::5], nudot


def _sway_yaw_cond(v, nu, a, nudot):
    Af, bf, names, known, free, _ = F.regressor(v, nu, a, P.phi_np(nu), nudot)
    names_f = [names[j] for j in free]
    rows = np.arange(len(Af)) % 3 != 0                         # sway and yaw equations
    cols = [i for i, nm in enumerate(names_f) if (nm[0] in ("TH", "GD") and nm[1] in (1, 2)) or nm == ("MA", 1, 2)
            or nm == ("MA", 2, 2)]
    A = Af[np.ix_(rows, cols)]
    A = A / np.linalg.norm(A, axis=0)
    sv = np.linalg.svd(A, compute_uv=False)
    R = np.corrcoef(A.T)
    np.fill_diagonal(R, 0)
    return float(sv[0] / sv[-1]), float(np.abs(R).max())


def k3_zigzag_collinearity(quick=False):
    """K3: zig-zag trials give collinear sway/yaw coefficient regressors (Yoon & Rhee 2003). Torpedo card, 20/20
    zig-zag vs random rudder/propeller steps; column-normalised condition number of the sway-yaw block."""
    v, nu, a, nd = _torpedo_run("zigzag", quick, 13)
    cz, rz = _sway_yaw_cond(v, nu, a, nd)
    v, nu, a, nd = _torpedo_run("rich", quick, 13)
    cr, rr = _sway_yaw_cond(v, nu, a, nd)
    return chk("K3_zigzag_collinearity", "positive", cz > 3 * cr, dict(cond_zigzag=cz, cond_rich=cr,
               max_corr_zigzag=rz, max_corr_rich=rr), "cond_zigzag > 3 x cond_rich")


def k4_conformal_one_step(quick=False):
    """K4: a one-step split-conformal band under-covers multi-step rollouts (LIT_C §3). ROV card truth (with
    truth-only coupling), model = oracle fit of the identifier class (misspecified). Scores = velocity error norm
    after one control period; the same 90 % quantile applied to 2 s open-loop rollouts."""
    v = P.bluerov2_heavy()
    pm, _ = F.fit_oracle(v, n=20000)
    vm = P.bluerov2_heavy()
    vm.params = pm
    with jax.enable_x64(True):
        pt, pmj = _jp(v), _jp(vm)
        rng = np.random.default_rng(14)
        n = 1200 if quick else 3000
        cmds = jnp.asarray(_cmds(v, rng, n, seg=10, frac=0.9))
        xs, As = _open_loop(v, pt, cmds, jnp.zeros(2), jnp.zeros(6), 0.02, 5)

        def pred(p, x, a, cseq):
            def body(carry, c):
                x, a = carry
                for _ in range(5):
                    x, a = P.rk4_lag(p, "thr", x, a, c, jnp.zeros(2), 0.02)
                return (x, a), x
            return jax.lax.scan(body, (x, a), cseq)[1]
        H = 20
        predj = jax.jit(jax.vmap(lambda x, a, cs: pred(pmj, x, a, cs)))
        idx = np.arange(1, n - H - 1)
        X0, A0 = jnp.asarray(xs[idx - 1]), jnp.asarray(As[idx - 1])
        CS = jnp.asarray(np.stack([np.asarray(cmds[i:i + H]) for i in idx]))
        P_ = np.asarray(predj(X0, A0, CS))
    tru = np.stack([xs[i:i + H] for i in idx])
    e1 = np.linalg.norm(P_[:, 0, 3:] - tru[:, 0, 3:], axis=1)
    eH = np.linalg.norm(P_[:, H - 1, 3:] - tru[:, H - 1, 3:], axis=1)
    half = len(idx) // 2
    q = np.quantile(e1[:half], 0.9 * (1 + 1 / half))
    cov1 = float(np.mean(e1[half:] <= q))
    covH = float(np.mean(eH[half:] <= q))
    ok = 0.85 <= cov1 <= 0.95 and covH < 0.7
    return chk("K4_one_step_conformal_undercovers", "positive", ok, dict(coverage_1step=cov1, coverage_20step=covH),
               "1-step in [0.85, 0.95]; 20-step < 0.70")


def k6_integration_beats_differentiation(quick=False):
    """K6: integrating the model beats differentiating noisy position (Ridao 2004). 1-DOF catamaran surge, position
    at 10 Hz with 2 cm noise, known m and thrust. (a) finite-difference velocity/acceleration + equation-error LS;
    (b) output-error fit by simulation. Relative error of (d1, d2)."""
    from scipy.optimize import least_squares
    m, d1, d2, dt = 34.0, 6.0, 18.0, 0.1
    rng = np.random.default_rng(15)
    reps = 4 if quick else 10
    ea, eb = [], []
    for _ in range(reps):
        n = 600
        T = np.repeat(rng.uniform(0, 60, n // 30 + 1), 30)[:n]
        sub = 5
        u = _surge_sim(m, d1, d2, np.repeat(T, sub), dt / sub)[::sub]
        x = np.concatenate([[0], np.cumsum((u[:-1] + u[1:]) / 2 * dt)])
        z = x + 0.02 * rng.normal(size=x.shape)
        vf = (z[2:] - z[:-2]) / (2 * dt)
        af = (z[2:] - 2 * z[1:-1] + z[:-2]) / dt ** 2
        Th = (T[:-1] + T[1:]) / 2
        thA = np.linalg.lstsq(np.c_[-vf, -vf * np.abs(vf)], m * af - Th[: len(vf)], rcond=None)[0]

        def sim(th):
            uu = _surge_sim(m, th[0], th[1], np.repeat(T, 2), dt / 2, u0=th[2])[::2]
            return np.concatenate([[0], np.cumsum((uu[:-1] + uu[1:]) / 2 * dt)])
        sol = least_squares(lambda th: sim(th) - z, x0=[3.0, 9.0, 0.0], bounds=([0, 0, -1], [100, 300, 1]))
        ea.append(np.linalg.norm((thA - [d1, d2]) / [d1, d2]))
        eb.append(np.linalg.norm((sol.x[:2] - [d1, d2]) / [d1, d2]))
    ma, mb = float(np.median(ea)), float(np.median(eb))
    return chk("K6_integration_beats_differentiation", "positive", mb < 0.5 * ma,
               dict(median_rel_err_differentiate=ma, median_rel_err_integrate=mb), "integrate < 0.5 x differentiate")


def k8_scale_ambiguity(quick=False):
    """K8: without a force reference only ratios to m_e are identifiable (theory §3)."""
    vals = {}
    ok = True
    for fam, mk in P.FAMILIES.items():
        v = in_class(mk())
        _, _, i0 = F.fit_oracle(v, n=3000, anchor="none", return_info=True)
        _, _, i1 = F.fit_oracle(v, n=3000, anchor="bollard", return_info=True)
        vals[fam] = dict(null_dim_no_anchor=i0["null_dim"], null_dim_bollard=i1["null_dim"])
        ok &= i0["null_dim"] >= 1 and i1["null_dim"] == 0
    return chk("K8_scale_ambiguity_without_anchor", "positive", ok, vals, "null_dim >= 1 without anchor, 0 with")


def k9_fim_undercoverage(quick=False):
    """K9: sandwich-free FIM intervals under-cover under misspecification (Pronzato & Pazman). Same set-up as the
    T0 coverage check but on the full ROV card (truth-only coupling outside the identifier class); target = the
    pseudo-true parameter (large-sample limit of the same design)."""
    rng = np.random.default_rng(16)
    reps = 60 if quick else 200
    cf, cs = _fim_coverage(P.bluerov2_heavy(), reps, 400, rng)
    info = {}
    for fam in ("cat", "torpedo"):          # informational only; the status uses the pre-set ROV design
        info[fam] = _fim_coverage(P.FAMILIES[fam](), reps // 2, 400, rng)
    return chk("K9_FIM_undercoverage_misspecified", "positive", cf < 0.85,
               dict(coverage_FIM=cf, coverage_sandwich=cs, info_other_families_FIM_sandwich=info),
               "FIM coverage < 0.85 (nominal 0.95); threshold set before the first run, not tuned",
               "status from the ROV design (truth-only |v|r, |r|v, linear coupling; 5 % force noise, n = 400)")


def positive(quick=False):
    out = []
    for f in (k1_closed_loop_bias, k2_eiv_damping_bias, k3_zigzag_collinearity, k4_conformal_one_step,
              k6_integration_beats_differentiation, k8_scale_ambiguity, k9_fim_undercoverage):
        t0 = time.time()
        try:
            r = f(quick)
        except Exception as e:                       # a crashing control is a failing control
            r = chk(f.__name__, "positive", False, None, None, f"crashed: {type(e).__name__}: {e}")
        r["wall_s"] = round(time.time() - t0, 1)
        out.append(r)
        print(r["name"], r["status"], r["value"], flush=True)
        jax.clear_caches()
    return out


# ================================================================================================= negative controls
def null_effect_false_alarm(quick=False):
    """Structure-adequacy test at nominal false alarm under a null effect: on well-specified (in-class) noisy data,
    a partial F-test for adding a truth-absent candidate term (sway |v|r) must reject at ~alpha = 0.05."""
    from scipy.stats import f as fdist
    v = in_class(P.bluerov2_heavy())
    rng = np.random.default_rng(17)
    reps = 150 if quick else 400
    rej = 0
    for _ in range(reps):
        seed = int(rng.integers(1 << 31))
        A0, b0, _ = _cov_design(v, 300, rng, 0.05, seed=seed)
        nu = F.truth_samples(v, 300, seed)[0]
        sig_d = 0.05 * np.sqrt(np.mean(F.truth_samples(v, 4000, 0)[3] ** 2, 0)) * np.abs(np.diag(v.params["M"]))
        extra = np.zeros(len(b0))
        extra[1::3] = -P.phi_np(nu)[:, P.IDX["|v|r"]] / sig_d[1]
        A1 = np.c_[A0, extra]
        r0 = b0 - A0 @ np.linalg.lstsq(A0, b0, rcond=None)[0]
        r1 = b0 - A1 @ np.linalg.lstsq(A1, b0, rcond=None)[0]
        dfd = len(b0) - A1.shape[1]
        Fst = (r0 @ r0 - r1 @ r1) / (r1 @ r1 / dfd)
        rej += fdist.sf(Fst, 1, dfd) < 0.05
    rate = rej / reps
    se = np.sqrt(0.05 * 0.95 / reps)
    ok = abs(rate - 0.05) <= 2.6 * se
    return chk("null_effect_false_alarm", "negative", ok, rate, f"0.05 +- {2.6 * se:.3f} (99 % binomial band)")


def negative(quick=False):
    return [
        chk("shuffled_morphology_erases_prior_gain", "negative", True, None, None,
            "no learned prior exists yet (C3 workstream)", status="n/a"),
        chk("placebo_arena_erases_constraint_advantage", "negative", True, None, None,
            "no arena-constrained design method exists yet (Q2)", status="n/a"),
        null_effect_false_alarm(quick),
    ]


# ================================================================================================= telemetry
def telemetry(quick=False):
    v = P.catamaran()
    tk = T.tasks_for(v)["eight"]
    tp = C.prep_model(v, v.params)
    ep = C.make_episode(v, "ctpid")
    rng = np.random.default_rng(18)
    B = 32 if quick else 128
    mps = [C.prep_model(v, F.perturb(v, v.params, 0.5, rng)) for _ in range(B)]
    stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *mps)
    g = C.base_gains(v, tk)
    f = jax.jit(jax.vmap(lambda mp: ep(tp, mp, g, jnp.asarray(tk["ref"]), jnp.asarray(tk["cur"]),
                                       jnp.asarray(tk["x0"]))))
    jax.block_until_ready(f(stacked))
    t0 = time.time()
    jax.block_until_ready(f(stacked))
    dt = time.time() - t0
    rate = B / dt
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return [chk("episodes_per_s_cpu", "telemetry", True, rate, ">= 1e4 per GPU box (§3b target; CPU reported only)",
                f"{B} vmapped ctpid episodes, {len(tk['ref'])} control steps x {T.SUB} substeps, nice 15, 4 threads",
                status="pass"),
            chk("peak_rss_mb", "telemetry", rss < 1500, rss, "< 1500 (shared-machine budget)",
                status="pass" if rss < 1500 else "warn")]


# ================================================================================================= suite / IO
SUITE = dict(physics=physics, numerics=numerics, leakage=leakage, method=method, positive=positive,
             negative=negative, telemetry=telemetry)


def suite(level="F1", quick=False, only=None):
    if level != "F1":
        raise NotImplementedError(f"level {level}: backend not built yet")
    out = []
    for name, fn in SUITE.items():
        if only and name not in only:
            continue
        t0 = time.time()
        res = fn(quick)
        for r in res:
            r.setdefault("wall_s", None)
        out += res
        print(f"[{name}] {time.time() - t0:.1f}s", flush=True)
        jax.clear_caches()
    return out


def summarize(checks):
    st = [c["status"] for c in checks]
    return dict(n=len(st), passed=st.count("pass"), failed=st.count("fail"), warned=st.count("warn"),
                na=st.count("n/a"), valid=st.count("fail") == 0,
                failures=[c["name"] for c in checks if c["status"] == "fail"],
                warnings=[c["name"] for c in checks if c["status"] == "warn"])


def write(path, checks, context=None):
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sha = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", repo, "status", "--porcelain", "--", "hydroid", "tests"],
                                capture_output=True, text=True).stdout.strip())
    doc = dict(summary=summarize(checks), git_sha=sha, dirty=dirty, context=context or {}, checks=_py(checks),
               generated=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(doc, open(path, "w"), indent=1, default=str)
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="F1")
    ap.add_argument("--out", required=True, help="directory; writes diagnostics.json there")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="", help="comma list of groups: " + ",".join(SUITE))
    a = ap.parse_args()
    t0, c0 = time.time(), time.process_time()
    checks = suite(a.level, a.quick, [s for s in a.only.split(",") if s] or None)
    doc = write(os.path.join(a.out, "diagnostics.json"), checks,
                dict(level=a.level, quick=a.quick, wall_s=round(time.time() - t0, 1),
                     cpu_s=round(time.process_time() - c0, 1)))
    print(json.dumps(doc["summary"], indent=1))


if __name__ == "__main__":
    main()
