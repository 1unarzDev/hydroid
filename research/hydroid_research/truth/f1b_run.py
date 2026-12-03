"""F1B experiment: K9 re-run on the out-of-class truth and the oracle floor of the rich class.

    python -m hydroid_research.truth.f1b_run OUT --part k9|k9traj|pred|regret|all [--reps 200] [--seeds 5]

Parts
  k9      K9 exactly as hydroid_research.diagnostics.k9_fim_undercoverage (same rng seed 16, n = 400, 5 % force noise, GLS
          weights, M_A known, pseudo-true from 100k samples of the same design, mask identifier class, bollard
          anchor), with fit.truth_samples replaced by Truth.truth_samples. F1 (replication), F1b defaults, per-effect
          ablations, top-of-range. Status from the ROV (pre-set); cat/torpedo informational.
  k9traj  supplementary: the same estimator and noise, but the n = 400 samples are one 40 s trajectory at the
          control rate under random piecewise-constant commands (states and hidden states consistent).
  pred    oracle floor of M*_rich = rich-class LS on 20k F1b samples (= fit_oracle(cls="rich") on F1b): one-step
          (0.1 s) and multi-step (2 s, 10 s) velocity prediction error on held-out in-pool trajectories.
  regret  lqr(M*) and mpc(M*) vs mpc on the true F1b dynamics, frozen in-envelope suites, Q1 rule for lqr
          hyperparameters (tuned with M* on F1b, tuning seeds 1000/1001, 6x6 grid); MPC hyperparameters frozen
          (torpedo MVE-Q1 values, otherwise (1, 1)) and shared by both MPCs.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from .. import control as C
from .. import fit as F
from .. import planar as P
from .. import tasks as TK
from . import KNOBS, RANGES, factory

FROZEN = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                      "docs", "experiments", "MVE-Q1", "frozen_tasks.json")


# ------------------------------------------------------------------------------------------------ K9 (exact)
def _design(T, n, rng, sig_d, seed=None, sampler=None):
    v = T.v
    sampler = sampler or T.truth_samples
    nu, a, ph, nd = sampler(n, int(rng.integers(1 << 31)) if seed is None else seed)
    Af, bf, names, known, free, _ = F.regressor(v, nu, a, ph, nd, anchor="bollard")
    names_f = [names[j] for j in free]
    ma = [i for i, nm in enumerate(names_f) if nm[0] == "MA"]
    rest = [i for i in range(len(names_f)) if i not in ma]
    MA = v.params["M"] - v.mrb
    th_ma = np.array([MA[names_f[i][1], names_f[i][2]] for i in ma])
    y = bf - Af[:, ma] @ th_ma
    sig = np.tile(sig_d, len(nu))
    e = rng.normal(size=len(y)) * sig
    w = 1.0 / sig
    return Af[:, rest] * w[:, None], (y + e) * w, y * w


def fim_coverage(T, reps, n, rng, sigma_rel=0.05, level=0.95, sampler=None, n_pseudo=100000):
    """diagnostics._fim_coverage with the truth's sampler. Returns dict(FIM, sandwich, misfit_over_noise)."""
    from scipy.stats import norm
    z = norm.ppf(0.5 + level / 2)
    sampler = sampler or T.truth_samples
    sig_d = sigma_rel * np.sqrt(np.mean(sampler(4000, 0)[3] ** 2, 0)) * np.abs(np.diag(T.v.params["M"]))
    A, _, yc = _design(T, n_pseudo, rng, sig_d, seed=12345, sampler=sampler)
    keep = np.linalg.norm(A, axis=0) > 1e-9 * np.linalg.norm(A)       # unexcited columns (e.g. torpedo reverse
    A = A[:, keep]                                                    # thrust in trajectory designs) are dropped
    pseudo = np.linalg.lstsq(A, yc, rcond=None)[0]
    misfit = float(np.sqrt(np.mean((yc - A @ pseudo) ** 2)))          # noise-free residual, units of noise sd
    cf, cs = [], []
    for _ in range(reps):
        Af, yf, _ = _design(T, n, rng, sig_d, sampler=sampler)
        Af = Af[:, keep]
        th = np.linalg.lstsq(Af, yf, rcond=None)[0]
        r = yf - Af @ th
        G = np.linalg.inv(Af.T @ Af)
        s2 = r @ r / (len(yf) - len(th))
        se_f = np.sqrt(np.diag(G) * s2)
        meat = (Af * r[:, None] ** 2).T @ Af
        se_s = np.sqrt(np.diag(G @ meat @ G))
        cf.append(np.abs(th - pseudo) <= z * se_f)
        cs.append(np.abs(th - pseudo) <= z * se_s)
    return dict(FIM=float(np.mean(cf)), sandwich=float(np.mean(cs)), misfit_over_noise=misfit)


def k9_configs():
    off = {k: 0.0 for k in KNOBS}
    cfg = [("F1", "F1", None), ("F1b_default", "F1b", {})]
    cfg += [(f"F1b_only_{k}", "F1b", dict(off, **{k: 1.0})) for k in KNOBS]
    cfg += [("F1b_top_of_range", "F1b", {k: RANGES[k][1] for k in KNOBS})]
    return cfg


def _in_class(v):
    th = v.params["Theta"].copy()
    th[~v.mask] = 0.0
    v.params["Theta"] = th
    return v


def part_k9(out, reps, log, traj=False, control_only=False):
    """control_only: the well-specified T0 control (F1 restricted to the identifier class), ROV."""
    rows = []
    cfgs = [("T0_inclass", "T0", None)] if control_only else k9_configs()
    for name, tier, kn in cfgs:
        for fam in (["rov", "cat", "torpedo"] if name in ("F1", "F1b_default", "F1b_top_of_range") else ["rov"]):
            if tier == "T0":
                T = factory("F1", _in_class(P.FAMILIES[fam]()))
            else:
                T = factory(tier, P.FAMILIES[fam](), **(kn or {}))
            if tier == "F1b" and not any(T.flags.values()):
                continue
            r_ = reps if fam == "rov" else reps // 2
            rng = np.random.default_rng(16)
            t0 = time.time()
            if traj:
                smp = TrajSampler(T, seg_T=400 if T.kind == "thr" else 100)
                res = fim_coverage(T, r_, 400, rng, sampler=smp, n_pseudo=100000)
            else:
                res = fim_coverage(T, r_, 400, rng)
            row = dict(part="k9traj" if traj else "k9", config=name, family=fam, reps=r_, n=400,
                       coverage_FIM=res["FIM"], coverage_sandwich=res["sandwich"],
                       misfit_over_noise=res["misfit_over_noise"], k9_pass=res["FIM"] < 0.85,
                       knobs=json.dumps(kn if kn is not None else "F1"), wall_s=round(time.time() - t0, 1))
            rows.append(row)
            log(f"{row['part']} {name} {fam}: FIM {res['FIM']:.3f} sandwich {res['sandwich']:.3f} "
                f"misfit/noise {res['misfit_over_noise']:.2f}")
    return rows


class TrajSampler:
    """sampler(n, seed) -> (nu, a, phi, nudot): consecutive control-rate samples of in-pool trajectories under
    random piecewise-constant commands (1.5 s holds, 70 % authority), seg_T samples each (40 s; torpedo 10 s); trajectories that leave the pool
    shrunk by half a body length + 0.5 m are redrawn. Zero current."""

    def __init__(self, T, seg_T=400):
        self.T, self.seg_T = T, seg_T
        v = T.v
        self.sim = None
        Lx, Ly = T.tp_np["pool_half"]
        from .f1b import geom_of
        m = geom_of(v)["length"] / 2 + 0.5
        self.box = (Lx - m, Ly - m)
        tp = T.params()
        sub, dt = TK.SUB, TK.DT_C / TK.SUB

        def roll(X0, cmds):
            def body(carry, c):
                X, a = carry
                for _ in range(sub):
                    X, a = T.step(tp, X, a, c, jnp.zeros(2), dt)
                nd = T.body_accel(tp, X, a, jnp.zeros(2))
                return (X, a), (X, a, nd)
            _, out = jax.lax.scan(body, (X0, jnp.zeros(v.n_act, X0.dtype)), cmds)
            return out
        self.roll = jax.jit(jax.vmap(roll))

    def __call__(self, n, seed):
        d = self.draw(n, seed)
        nu = d["X"][:, 3:6]
        return nu, d["A"], P.phi_np(nu), d["ND"]

    def draw(self, n, seed):
        v = self.T.v
        rng = np.random.default_rng([int(seed), 77])
        nseg = int(np.ceil(n / self.seg_T))
        got = []
        tries = 0
        while len(got) < nseg:
            B = 16                                   # fixed batch: one compilation (varying B leaked jit caches)
            tries += B
            lv = rng.uniform(0.7 * v.cmd_lo, 0.7 * v.cmd_hi, size=(B, self.seg_T // 15 + 2, v.n_act))
            if v.kind == "fin":
                lv[..., 0] = np.abs(lv[..., 0]) * 0.6 + 0.3
            cmds = np.repeat(lv, 15, 1)[:, :self.seg_T]
            psi0 = rng.uniform(0, 2 * np.pi, B)
            x0 = np.zeros((B, 9))
            x0[:, 0] = rng.uniform(-0.5, 0.5, B) * self.box[0]
            x0[:, 1] = rng.uniform(-0.5, 0.5, B) * self.box[1]
            x0[:, 2] = psi0
            if v.kind == "fin":
                x0[:, 3] = x0[:, 6] = v.speeds["pool"]
            X, A, ND = self.roll(jnp.asarray(x0), jnp.asarray(cmds))
            X, A, ND = np.asarray(X, float), np.asarray(A, float), np.asarray(ND, float)
            ok = (np.abs(X[:, :, 0]).max(1) < self.box[0]) & (np.abs(X[:, :, 1]).max(1) < self.box[1]) & \
                np.isfinite(X).all((1, 2))
            for i in np.flatnonzero(ok):
                got.append((X[i], A[i], ND[i], cmds[i]))
            if tries > 200 * nseg:
                raise RuntimeError("trajectories keep leaving the pool")
        X = np.concatenate([g[0] for g in got[:nseg]])[:n]
        A = np.concatenate([g[1] for g in got[:nseg]])[:n]
        ND = np.concatenate([g[2] for g in got[:nseg]])[:n]
        Cm = np.concatenate([g[3] for g in got[:nseg]])[:n]
        return dict(X=X, A=A, ND=ND, C=Cm, tries=tries)


# ------------------------------------------------------------------------------------------------ prediction
def m_star(T, n=20000, seed=0):
    p, _ = T.fit_oracle(n=n, seed=seed, cls="rich")
    return p


def part_pred(out, log, n_traj=24):
    rows = []
    for fam in ("rov", "cat", "torpedo"):
        v = P.FAMILIES[fam]()
        for tier in ("F1", "F1b"):
            T = factory(tier, v)
            with jax.enable_x64(True):
                ps = m_star(T)
                pm, _ = T.fit_oracle(n=20000, seed=0, cls="mask")
                Lseg = 300 if v.kind == "thr" else 150     # the torpedo cruises at ~1 m/s: 15 s fits the pool
                smp = TrajSampler(T, seg_T=Lseg)
                d = smp.draw(n_traj * Lseg, 555)
            for mname, pmod in (("Mstar_rich", ps), ("Mstar_mask", pm)):
                with jax.enable_x64(True):
                    res = _pred_errors(T, pmod, d, n_traj, Lseg)
                row = dict(part="pred", family=fam, truth=tier, model=mname, **res)
                rows.append(row)
                log(f"pred {fam} {tier} {mname}: " + " ".join(f"{k}={v_:.3g}" for k, v_ in res.items()))
    return rows


def _pred_errors(T, pmod, d, n_traj, L):
    """Velocity prediction H control steps ahead from the true (nu, actuator state), driven by the same commands
    through the same exact lag (planar.rk4_lag with the model's parameters). Planar body-frame velocity dynamics do
    not depend on pose, so pose is irrelevant to the model. NRMSE per DOF normalised by the velocity std (vs_std)
    and, pooled, by the rms true velocity change over the horizon (vs_increment)."""
    v = T.v
    pj = {k: jnp.asarray(np.asarray(val, float)) for k, val in pmod.items()}
    dt, sub = TK.DT_C / TK.SUB, TK.SUB

    def f(x0, a0, cs):
        def body(carry, c):
            x, a = carry
            for _ in range(sub):
                x, a = P.rk4_lag(pj, v.kind, x, a, c, jnp.zeros(2), dt)
            return (x, a), x
        _, xs = jax.lax.scan(body, (x0, a0), cs)
        return xs[-1, 3:6]
    fj = {}
    X = d["X"].reshape(n_traj, L, -1)
    A = d["A"].reshape(n_traj, L, -1)
    Cm = d["C"].reshape(n_traj, L, -1)
    nu = X[:, :, 3:6]
    sd = nu.reshape(-1, 3).std(0)
    out = {}
    for H, key in ((1, "1step"), (20, "2s"), (100, "10s")):
        fj = jax.jit(jax.vmap(f))
        starts = [(i, k0) for i in range(n_traj) for k0 in range(0, L - H - 1, max(H // 2, 3))]
        x0 = np.stack([np.r_[np.zeros(3), nu[i, k0]] for i, k0 in starts])
        a0 = np.stack([A[i, k0] for i, k0 in starts])
        cs = np.stack([Cm[i, k0 + 1:k0 + 1 + H] for i, k0 in starts])
        pred = np.asarray(fj(jnp.asarray(x0), jnp.asarray(a0), jnp.asarray(cs)))
        tru = np.stack([nu[i, k0 + H] for i, k0 in starts])
        inc = np.stack([nu[i, k0 + H] - nu[i, k0] for i, k0 in starts])
        err = pred - tru
        out[f"nrmse_{key}_vs_std"] = float(np.sqrt(np.mean((err / sd) ** 2)))
        out[f"nrmse_{key}_vs_increment"] = float(np.sqrt(np.mean(err ** 2)) / np.sqrt(np.mean(inc ** 2)))
    return out


# ------------------------------------------------------------------------------------------------ regret
def part_regret(out, log, seeds, grid_n=6, fams=("torpedo", "rov", "cat"), path=None, tiers=("F1b", "F1"),
                tasks=None, frozen=None):
    fr = frozen if frozen is not None else json.load(open(FROZEN))   # docs/ is not shipped to cluster boxes
    rows = []
    done = set()
    if path and os.path.exists(path):
        with open(path) as fh:
            for r in csv.DictReader(fh):
                done.add((r["family"], r["truth"], r["task"], r["arm"], int(r["seed"])))
    for fam in fams:
        v = P.FAMILIES[fam]()
        suite = fr["families"][fam]["in_envelope"]
        hyp = fr["families"][fam]["frozen_hyperparameters"]
        for tier in tiers:
            T = factory(tier, v)
            ps = m_star(T)
            mp_star = C.prep_model(v, ps)
            for tname in suite:
                if tasks is not None and tname not in tasks:
                    continue
                task = TK.tasks_for(v)[tname]
                tp = T.params(task)
                eps = {r: T.make_episode(r, noisy=True) for r in ("lqr", "mpc", "mpc_true")}

                def J(rec, h, var):
                    mp_, g = C.recipe_setup(v, mp_star, task, tname, "mpc" if rec == "mpc_true" else rec, h)
                    c, b = eps[rec](tp, mp_, g, jnp.asarray(task["ref"]), jnp.asarray(var["cur"]),
                                    jnp.asarray(task["x0"]), jnp.asarray(var["noise"]))
                    return np.inf if bool(b) else float(c)
                # lqr: Q1 tuning rule with M* on this truth
                t0 = time.time()
                grid = C.hyper_grid("lqr", grid_n)
                tv = [TK.variant(task, s) for s in (1000, 1001)]
                gc = [np.mean([J("lqr", h, var) for var in tv]) for h in grid]
                h_lqr = grid[int(np.argmin(gc))]
                mh = hyp.get(tname, {}).get("mpc")
                h_mpc = (mh["effort"], mh["dist_gain"]) if mh else (1.0, 1.0)
                log(f"regret {fam} {tier} {tname}: lqr tuned {tuple(round(x, 4) for x in h_lqr)} "
                    f"({time.time() - t0:.0f}s); mpc h {h_mpc}")
                for s in (range(seeds) if isinstance(seeds, int) else seeds):
                    var = TK.variant(task, s)
                    for arm, rec, h in (("lqr_Mstar", "lqr", h_lqr), ("mpc_Mstar", "mpc", h_mpc),
                                        ("mpc_true", "mpc_true", h_mpc)):
                        if (fam, tier, tname, arm, s) in done:
                            continue
                        t1 = time.time()
                        row = dict(part="regret", family=fam, truth=tier, task=tname, arm=arm, seed=s,
                                   h=json.dumps(list(map(float, h))), J=J(rec, h, var),
                                   wall_s=round(time.time() - t1, 1))
                        rows.append(row)
                        if path:
                            _append(path, [row])
                        log(f"  {fam} {tier} {tname} {arm} s{s}: J={row['J']:.4g} ({row['wall_s']}s)")
    return rows


def _append(path, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--part", default="all")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--fams", default="torpedo,rov,cat")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, f"log_{a.part}.txt"), "a")

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()
    parts = ["k9", "k9traj", "pred", "regret"] if a.part == "all" else a.part.split(",")
    for part in parts:
        t0 = time.time()
        if part == "k9":
            rows = part_k9(a.out, a.reps, log)
        elif part == "k9traj":
            rows = part_k9(a.out, a.reps, log, traj=True)
        elif part == "k9ctl":
            rows = part_k9(a.out, a.reps, log, control_only=True) + part_k9(a.out, a.reps, log, traj=True,
                                                                           control_only=True)
        elif part == "pred":
            rows = part_pred(a.out, log)
        elif part == "regret":
            part_regret(a.out, log, a.seeds, fams=a.fams.split(","), path=os.path.join(a.out, "regret_raw.csv"))
            rows = None
        if rows:
            with open(os.path.join(a.out, f"results_{part}.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        log(f"part {part} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()


def cell_main(argv=None):
    """Cluster cell runner (hydroid/cluster/RECIPE.txt): cells = [{"fam", "tier", "task", "seeds"}]."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    raw = json.load(open(a.cells))
    cells = raw.get("jobs") if isinstance(raw, dict) else raw
    c = cells[a.job]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(m):
        logf.write(f"[{time.strftime('%H:%M:%S')}] {m}\n")
        logf.flush()
        print(m, flush=True)
    part_regret(a.out, log, list(c["seeds"]), fams=(c["fam"],), path=os.path.join(a.out, "regret_raw.csv"),
                tiers=(c["tier"],), tasks=(c["task"],), frozen=c["frozen"])
    with open(os.path.join(a.out, "metrics.json"), "w") as fh:
        json.dump(dict(wall_s=time.time() - t0), fh)
