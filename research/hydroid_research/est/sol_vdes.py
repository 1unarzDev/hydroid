"""SOL-VDES (SOLUTIONS.md S2), DEV feasibility: validation-driven experiment selection.

At every decision the next primitive (motion primitive of the protocol library or a bollard pull) maximises the
expected reduction, per second of water, of the DISAGREEMENT IN PREDICTED CLOSED-LOOP COST across an ensemble of
plausible cards:
  ensemble  NB bootstrap refits of plain LS (segment multiplicities ~ Poisson(1), bollard pulls kept) + structure
            variants on the full data (Coriolis entries tied to the added mass; quadratic damping fixed at the prior;
            plain LS with a unit prior ridge), each projected onto the prior-informed constraint box;
  cost      J_m = nominal closed-loop cost (step + eight, frozen LQR recipe) of the controller synthesised from the
            CURRENT LS card, flown on ensemble member m as the plant; disagreement = sum over tasks of Var_m log J_m;
  data      y_{i,m} = predicted measurement of primitive i on member m (open-loop velocity trace, every 5th sample,
            R = (0.02 m/s)^2; bollard pull: reverse gains, R = (3 % kr)^2);
  score     expected variance reduction of log J under a linear-Gaussian ensemble update (ensemble-space Kalman
            formula, exact for the ensemble), divided by the primitive's water time (setup + duration + prior-
            predicted reset + 1-s decision latency).
It uses neither parameter information nor self-predicted regret. The deployed card is plain LS (same estimator as
protocol_ls), so the comparison isolates the data.

  python -m hydroid_research.est.sol_vdes pilot --seed 800 --max-steps 3
  cluster runner: main(["--job", J, "--cells", C, "--out", D])
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from . import core_ttr as CT

NBOOT = 12
R_VEL = 0.02
SUBS = 5
WARM = 4                    # warm start: the first WARM protocol_ls choices (bollard + the three free decays)
DEFAULT = dict(nboot=NBOOT, r_vel=R_VEL, warm=WARM)


def _rec_post(card):
    """Plain LS CorePosterior that also records each credited segment's rows (for bootstrap refits)."""
    from .design_adapter import CorePosterior
    from . import core as EC

    class RecLS(CorePosterior):
        def __init__(self, card):
            super().__init__(card, "ls")
            self.segs, self.direct = [], []

        def update(self, ctx, executed_cmds, meas):
            self.configure(ctx)
            se = self.est
            st, o, va = se.st, se.opts, se.anchors.vehicle
            nu, nudot = np.asarray(meas["nu"], float), np.asarray(meas["nudot"], float)
            a_est, _ = EC.reconstruct_actuator(st.delay_s, np.asarray(st.lag_value, float), np.asarray(executed_cmds, float))
            Af, bf = EC.anchored_rows(va, nu, nudot, a_est)
            w = 1.0 / np.tile(np.asarray(o.eq_sd) ** 2, len(nu))
            se.post.add_rows(Af, bf, w, None, None, block=se.n_seg)
            se.n_seg += 1
            se.segments.append(dict(kind="executed", n=len(nu)))
            self.segs.append((Af, bf, w))

        def add_direct(self, idx, values, sds):
            super().add_direct(idx, values, sds)
            self.direct.append((list(idx), list(values), list(sds)))
    return RecLS(card)


def ls_solve(card, segs, direct, mult=None, ridge=1e-6, fix=None):
    """Weighted LS in psi coordinates; mult = per-segment multiplicities; fix = {index: value} pinned coordinates
    (or callable phi -> pinned values)."""
    mu0, sd0 = card.mu0, card.sd0
    p = len(mu0)
    H = ridge * np.eye(p)
    g = np.zeros(p)
    for s, (A, b, w) in enumerate(segs):
        c = 1.0 if mult is None else mult[s]
        if c == 0:
            continue
        As = A * sd0[None, :]
        r = b - A @ mu0
        H += c * (As.T * w) @ As
        g += c * (As.T * w) @ r
    for idx, vals, sds in direct:
        for j, v, s in zip(idx, vals, sds):
            H[j, j] += (sd0[j] / s) ** 2
            g[j] += (sd0[j] / s) ** 2 * (v - mu0[j]) / sd0[j]
    free = np.ones(p, bool)
    z_fix = np.zeros(p)
    if fix:
        for j, v in fix.items():
            free[j] = False
            z_fix[j] = (v - mu0[j]) / sd0[j]
    z = z_fix.copy()
    Hf = H[np.ix_(free, free)]
    gf = g[free] - H[np.ix_(free, ~free)] @ z_fix[~free]
    z[free] = np.linalg.solve(Hf, gf)
    return mu0 + sd0 * z


class VDES:
    def __init__(self, cell, lab_aff, nboot=NBOOT, r_vel=R_VEL):
        import jax
        import jax.numpy as jnp
        from .. import control as C, tasks as T, planar as P
        from ..design import q1regret as Q
        self.cell, self.card, self.v, self.C, self.P = cell, cell.card, cell.truth, C, P
        self.aff, self.nboot, self.r_vel = lab_aff, nboot, r_vel
        allt = T.tasks_for(self.v)
        self.tasks = {k: allt[k] for k in CT.SUITE}
        hp = Q.hyper_path(cell.T_exec.tier)
        hyper = Q.load_hyper(hp if os.path.exists(hp) else Q.HYPER_PATH)
        self.h = {k: tuple(hyper.get(cell.fam, {}).get(k, {}).get("lqr", (1.0, 1.0))) for k in self.tasks}
        ep = C.make_episode(self.v, "lqr")
        self.epv = jax.jit(jax.vmap(ep, in_axes=(0, None, None, None, None, None)))
        lib = cell.lib
        self.lib = lib
        self.motion = [i for i, pr in enumerate(lib.prims) if not pr.bollard]
        self.bollard = [i for i, pr in enumerate(lib.prims) if pr.bollard]
        kind = self.v.kind
        Lmax = max(lib.prims[i].L for i in self.motion)
        cm = np.zeros((len(self.motion), Lmax, self.v.n_act))
        self.mask = np.zeros((len(self.motion), Lmax + 1), bool)
        x0 = np.zeros((len(self.motion), 6))
        for q, i in enumerate(self.motion):
            pr = lib.prims[i]
            cm[q, :pr.L] = pr.cmds
            self.mask[q, :pr.L + 1] = True
            x0[q, 2] = pr.psi0
        self.cm, self.x0 = jnp.asarray(cm), jnp.asarray(x0)

        def roll(tp, x0_, c_):
            def body(carry, c):
                x, a = carry
                for _ in range(5):
                    x, a = P.rk4_lag(tp, kind, x, a, c, jnp.zeros(2), 0.02)
                return (x, a), x[3:6]
            _, vs = jax.lax.scan(body, (x0_, jnp.zeros(self.v.n_act)), c_)
            return jnp.concatenate([jnp.zeros((1, 3)), vs], 0)
        self.rollv = jax.jit(jax.vmap(jax.vmap(roll, in_axes=(None, 0, 0)), in_axes=(0, None, None)))
        self.idx_cor = [j for j, nm in enumerate(self.card.free_names) if nm[0] == "TH" and nm[2] in (P.IDX["vr"], P.IDX["ur"], P.IDX["uv"])]
        self.idx_quad = [j for j, nm in enumerate(self.card.free_names) if nm[0] == "TH" and nm[2] in (P.IDX["u|u|"], P.IDX["v|v|"], P.IDX["r|r|"])]
        self.kr_idx = [j for j, nm in enumerate(self.card.free_names) if nm[0] == "KR"]

    def ensemble(self, post, rng):
        card = self.card
        segs, direct = post.segs, post.direct
        mem = []
        for _ in range(self.nboot):
            mult = rng.poisson(1.0, len(segs)) if segs else None
            mem.append(ls_solve(card, segs, direct, mult))
        base = ls_solve(card, segs, direct)
        # Coriolis tied to added mass: refit with the Coriolis entries pinned at the values implied by the base MA
        pc = self.aff.np_params(base)
        m11, m22 = pc["M"][0, 0], pc["M"][1, 1]
        cor_val = {}
        for j in self.idx_cor:
            k = self.card.free_names[j][2]
            cor_val[j] = {self.P.IDX["vr"]: m22, self.P.IDX["ur"]: -m11, self.P.IDX["uv"]: -(m22 - m11)}[k]
        mem.append(ls_solve(card, segs, direct, fix=cor_val))
        mem.append(ls_solve(card, segs, direct, fix={j: card.mu0[j] for j in self.idx_quad}))
        mem.append(ls_solve(card, segs, direct, ridge=1.0))
        return [self.aff.project(m) for m in mem]

    def score(self, post, phi_ls, rng, remaining, ok, prior_pred):
        import jax
        import jax.numpy as jnp
        from ..design import run as R, primitives as PR, info as I
        mem = self.ensemble(post, rng)
        M_ = len(mem)
        tps = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *[self.aff.jax_params(jnp.asarray(m)) for m in mem])
        p = R.model_params(self.cell, phi_ls)
        mp = self.C.prep_model(self.v, p)
        logJ = []
        for tn, task in self.tasks.items():
            mp_, g = self.C.recipe_setup(self.v, mp, task, tn, "lqr", self.h[tn])
            J, bad = self.epv(tps, mp_, g, jnp.asarray(task["ref"]), jnp.zeros_like(jnp.asarray(task["cur"])), jnp.asarray(task["x0"]))
            J = np.where(np.asarray(bad) | ~np.isfinite(np.asarray(J)), 1e4, np.asarray(J))
            logJ.append(np.log(J + 1e-6))
        jA = np.stack(logJ, 1)                         # (M, ntasks)
        jA = jA - jA.mean(0)
        disagreement = float(np.sum(jA ** 2) / (M_ - 1))
        V = np.asarray(self.rollv(tps, self.x0, self.cm))   # (M, Nprim, Lmax+1, 3)
        V = np.where(np.isfinite(V), V, 0.0)
        Y = V - V.mean(0, keepdims=True)
        scores = {}
        for q, i in enumerate(self.motion):
            if not ok[i]:
                continue
            pr = self.lib.prims[i]
            tcost = R.L_DEC + PR.setup_time(pr, self.card.v.speeds) + pr.duration + self._reset(prior_pred, i)
            if tcost > remaining:
                continue
            yy = Y[:, q][:, self.mask[q]][:, ::SUBS].reshape(M_, -1) / self.r_vel
            scores[i] = (self._red(yy, jA), tcost)
        for i in self.bollard:
            tcost = R.L_DEC + I.bollard_cost(self.card)
            if tcost > remaining:
                continue
            kr = np.array([m[self.kr_idx] for m in mem])
            yy = (kr - kr.mean(0)) / (PR.BOLLARD_SD * np.maximum(np.abs(kr.mean(0)), 1e-6))
            scores[i] = (self._red(yy, jA), tcost)
        return scores, disagreement

    @staticmethod
    def _red(Yw, jA):
        M_ = Yw.shape[0]
        Yw = np.clip(np.nan_to_num(Yw, nan=0.0, posinf=1e3, neginf=-1e3), -1e3, 1e3)
        G = Yw @ Yw.T
        try:
            S = np.linalg.lstsq(G + (M_ - 1) * np.eye(M_), jA, rcond=None)[0]
        except np.linalg.LinAlgError:
            return 0.0
        return float(np.sum(jA * (G @ S)) / (M_ - 1))

    def _reset(self, prior_pred, i):
        for key in ("reset", "t_reset", "reset_s"):
            if key in prior_pred:
                return float(np.asarray(prior_pred[key])[i])
        return 10.0


def run(c, out, max_steps=None):
    from ..design import run as R
    from .design_adapter import patched_design
    from ..design import primitives as PR, info as I
    from .sol_clid import Affine, refs
    t_start = time.time()
    seed = int(c["seed"])
    cfg = dict(DEFAULT, **c.get("cfg", {}))
    cell = R.Cell("rov", CT.ARENA, seed, source="gen", truth="F1b")
    cell.suite = list(CT.SUITE)
    card, lib = cell.card, cell.lib
    aff = Affine(cell)
    vd = VDES(cell, aff, nboot=int(cfg["nboot"]), r_vel=float(cfg["r_vel"]))
    post = _rec_post(card)
    lat = R.L_DEC
    ctx = dict(card=card, lib=lib, post=post, v_anchor=cell.truth, budget=R.BUDGET, prior_pred=cell.prior_pred[lat],
               latency=lat, arm_seed=[seed, 1, 1, 777, 2], w_params=cell.w_params, cell=cell)
    rng = np.random.default_rng([seed, 1, 1, 777, 1])
    brng = np.random.default_rng([seed, 1, 1, 777, 3])
    ok = np.asarray(ctx["prior_pred"]["ok"], bool)
    phis, ts, prims, dis, wall_sel = [post.mean()], [0.0], [""], [], 0.0
    t, k = 0.0, 0
    from ..design import baselines as BL
    proto = BL.make_arm("protocol_ls", cell.truth, card, CT.H_FROZEN["protocol_ls"])
    with patched_design():
        proto.prepare(dict(ctx))
        while True:
            if max_steps is not None and k >= max_steps:
                break
            w0 = time.perf_counter()
            if k < int(cfg["warm"]):
                i = proto.choose(ctx, R.BUDGET - t)
                D = None
                if i is None:
                    break
                dis.append(dict(D=None, pick=int(i), warm=True))
            else:
                sc, D = vd.score(post, post.mean(), brng, R.BUDGET - t, ok, ctx["prior_pred"])
                if not sc:
                    break
                i = max(sc, key=lambda j: (sc[j][0] / sc[j][1], -j))
                dis.append(dict(D=D, pick=int(i), red=sc[i][0], tcost=sc[i][1]))
            wall_sel += time.perf_counter() - w0
            k += 1
            pr = lib.prims[i]
            if pr.bollard:
                idx = I.kr_index(card)
                vals = [cell.truth.params["kr"][card.free_names[j][1]] * (1 + PR.BOLLARD_SD * rng.normal()) for j in idx]
                post.add_direct(idx, vals, [PR.BOLLARD_SD * abs(vv) for vv in vals])
                used = I.bollard_cost(card)
            else:
                st = pr.extra.get("start", np.zeros(2))
                ex = cell.T_exec.execute(pr.cmds, pr.psi0, rng, start_sd=PR.START_SD, start=st)
                R.arm_credit(ctx, pr.cmds, ex)
                xs = ex["xs"]
                spd = float(np.hypot(xs[-1, 3], xs[-1, 4]))
                used = (PR.setup_time(pr, card.v.speeds) + pr.duration +
                        PR.reset_time(card, xs[-1, :2], xs[-1, 2], spd, lib.a_brake, card.v.speeds))
            t += lat + used
            ts.append(t); prims.append(pr.label)
            phis.append(post.mean())
            if os.environ.get("CLID_VERBOSE"):
                print(f"k={k} t={t:.0f} {pr.label} D={D} sel={wall_sel:.1f}s", flush=True)
    n = len(ts)
    w0 = time.perf_counter()
    reg = R.regret_q1(cell, phis, tasks=tuple(CT.SUITE), recipes=CT.RECIPES)
    w_reg = time.perf_counter() - w0
    rf = refs(cell)
    pproj = aff.project(cell.phi_star)
    regret = [dict(t=float(ts[j]), k=j, prim=prims[j], lqr=float(reg["lqr"][j]), lqr_signed=float(reg["lqr_signed"][j]),
                   rk=[float(reg[f"lqr@{tn}"][j]) for tn in CT.SUITE]) for j in range(n)]
    perr = [dict(raw=float(np.sqrt(np.mean(((np.asarray(ph) - cell.phi_star) / card.sd0) ** 2))),
                 proj=float(np.sqrt(np.mean(((np.asarray(ph) - pproj) / card.sd0) ** 2)))) for ph in phis]
    res = dict(experiment="SOL-VDES", seed=seed, cfg=cfg, ts=ts, prims=prims, regret={"vdes_ls": regret},
               perr={"vdes_ls": perr}, phis={"vdes_ls": [np.asarray(p).tolist() for p in phis]}, refs=rf, select=dis,
               wall_select_s=wall_sel, wall_regret_s=w_reg, wall_s=time.time() - t_start)
    os.makedirs(out, exist_ok=True)
    json.dump(CT._jsonable(res), open(os.path.join(out, f"vdes_s{seed}.json"), "w"))
    return {"final_vdes": regret[-1]["lqr"], "n_steps": float(n - 1), "wall_select_s": wall_sel, "wall_s": time.time() - t_start}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from ..design.cluster_runner import _threads
    _threads()
    raw = json.load(open(a.cells))
    c = (raw.get("jobs") if isinstance(raw, dict) else raw)[a.job]
    os.makedirs(a.out, exist_ok=True)
    m = run(c, a.out)
    json.dump({k: float(v) for k, v in m.items() if np.isfinite(v)}, open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps(m))


if __name__ == "__main__":
    if "--job" in sys.argv:
        main()
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--seed", type=int, default=800)
        ap.add_argument("--max-steps", type=int, default=3)
        ap.add_argument("--out", default=os.path.expanduser("~/.cache/solclid/vdes_pilot"))
        a = ap.parse_args()
        t0 = time.time()
        print(run(dict(seed=a.seed), a.out, max_steps=a.max_steps), time.time() - t0)
