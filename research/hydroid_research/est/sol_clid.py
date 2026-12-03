"""SOL-CLID (SOLUTIONS.md S3): closed-loop-consistent identification.

Same protocol_ls data stream as CORE-TTR / CTRL-EST (ctrl_est.run_design loop: same cell, design, rng draw order,
credited segments, bollard pulls, checkpoints), Case P sensing, prior-informed constraints (SANITIZE = "prior"),
frozen Q1-F1B LQR regret (step + eight) on the F1b truth.

Arms
  ls     plain LS card (CORE-TTR / CTRL-EST "ls"), deployed latest.
  clid   at every checkpoint: start from the LS card projected onto the prior-informed constraint box (the sanitize
         clamps written as bounds on phi) and refit phi (all 16 identifier-class coordinates, psi = (phi - mu0)/sd0)
         by L-BFGS-B (JAX gradients) to minimise
             mean_f  traj_f(psi)  +  wJ * mean_f (log Jpred_f - log Jmeas_f)^2
             + lam_ls * mean((psi - psi_ls)^2) + lam0 * mean(psi^2)
         over the in-pool validation flights f collected so far (the most recent NF per task). Flight f is a short
         LQR flight (task prefix FRAC, frozen recipe hyperparameters, fresh current + sensor-noise realisation) on the
         POOL truth (cell.T_exec) with the controller synthesised from the card flown at that time; it logs the
         MEASURED navigation state (true + sensor noise) and the commands. The prediction of flight f is the closed
         loop of THE SAME controller (same gains, same feedforward model) on the candidate model as the plant
         (control.make_episode on the planar model, no current, no sensor noise). traj_f = mean over samples of the
         Cauchy loss log(1 + (measured - predicted)^2 / SCALE^2) per state. Never the truth parameters or the true
         regret.
  Flight policy: "ls" flies the LS card of the checkpoint (shared by every clid variant with the same flight key),
  "self" flies the clid card deployed at the previous checkpoint (LS card before the first refit).
  Water: every flight is charged FLIGHT_S + OVERHEAD_S (C4B reposition / run-up overhead, 10 s).

  python -m hydroid_research.est.sol_clid pilot --seed 800 --max-steps 3
  cluster runner: main(["--job", J, "--cells", C, "--out", D])
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

from . import core_ttr as CT

FRAC = 0.33
OVERHEAD_S = 10.0
VAL_BASE = 920_000            # flight realisations: default_rng([VAL_BASE, seed, k, task_id]) via tasks.variant
SCALE = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])          # x, y, psi, u, v, r (m, rad, m/s, rad/s); Cauchy scale
NF = 8                        # most recent flights per task used by a refit
MAXITER = 60
DEFAULT = dict(lam_ls=0.1, lam0=0.01, wJ=1.0, fly="ls", every=1, tasks=("step",))
TASK_ID = {"step": 1, "eight": 2, "station": 3}


# ============================================================================= affine card -> plant params
class Affine:
    """phi (16 free coordinates) -> planar plant params dict (M, Theta, B, kf, kr, lag): affine (fit._assemble)."""

    KEYS = ("M", "Theta", "kr")

    def __init__(self, cell):
        from ..design import model as M
        self.cell, self.card, v = cell, cell.card, cell.truth
        p = len(self.card.mu0)
        z = np.zeros(p)
        p0 = M.assemble(v, self.card, z)
        self.const = {k: np.asarray(val, float) for k, val in p0.items()}
        self.lin = {k: np.stack([np.asarray(M.assemble(v, self.card, np.eye(p)[i])[k], float) - self.const[k]
                                 for i in range(p)], 0) for k in self.KEYS}
        rng = np.random.default_rng(0)
        x = self.card.mu0 + self.card.sd0 * rng.normal(size=p)
        q = M.assemble(v, self.card, x)
        self.affine_err = max(float(np.max(np.abs(self.np_params(x)[k] - np.asarray(q[k], float)))) for k in self.KEYS)
        assert self.affine_err < 1e-8, self.affine_err
        self.lo, self.hi = self._bounds()

    def np_params(self, phi):
        out = {k: np.array(v, float, copy=True) for k, v in self.const.items()}
        for k in self.KEYS:
            out[k] = self.const[k] + np.tensordot(np.asarray(phi, float), self.lin[k], 1)
        return out

    def jax_params(self, phi):
        import jax.numpy as jnp
        out = {k: jnp.asarray(v) for k, v in self.const.items()}
        for k in self.KEYS:
            out[k] = jnp.asarray(self.const[k]) + jnp.tensordot(phi, jnp.asarray(self.lin[k]), 1)
        return out

    def _bounds(self):
        """sanitize (design.model) as box bounds on phi: M_ii >= 0.5 M_RB,ii; diagonal damping <= 0.1 nominal (when
        the nominal is negative); kr >= 0.2 nominal."""
        from .. import planar as P
        card, v = self.card, self.card.v
        p = len(card.mu0)
        lo, hi = np.full(p, -np.inf), np.full(p, np.inf)
        for j, nm in enumerate(card.free_names):
            if nm[0] == "MA" and nm[1] == nm[2]:
                lo[j] = 0.5 * v.mrb[nm[1], nm[1]] - self.cell.truth.mrb[nm[1], nm[1]]
            elif nm[0] == "TH":
                d, k = nm[1], nm[2]
                diag = {0: ("u", "u|u|"), 1: ("v", "v|v|"), 2: ("r", "r|r|")}[d]
                if k in [P.IDX[b] for b in diag]:
                    nom = v.params["Theta"][d, k]
                    if nom < 0:
                        hi[j] = 0.1 * nom
            elif nm[0] == "KR":
                lo[j] = 0.2 * v.params["kr"][nm[1]]
        return lo, hi

    def project(self, phi):
        return np.clip(np.asarray(phi, float), self.lo, self.hi)


# ============================================================================= differentiable model episode
def make_model_episode(v):
    """control.make_episode(v, "lqr", traj=True, noisy=True) twin for thr vehicles with a gradient-safe allocation
    square root (same value; derivative of sqrt clipped at |f|/k = 1e-6, where control.allocate's is infinite)."""
    import jax
    import jax.numpy as jnp
    from .. import control as C, planar as P
    from ..tasks import DT_C
    assert v.kind == "thr"

    @jax.custom_jvp
    def ssqrt(x):
        return jnp.sqrt(x)

    @ssqrt.defjvp
    def _ssqrt_jvp(pr, tg):
        (x,), (t,) = pr, tg
        return jnp.sqrt(x), 0.5 * t / jnp.sqrt(jnp.maximum(x, 1e-6))

    lo, hi = jnp.asarray(v.cmd_lo), jnp.asarray(v.cmd_hi)
    D = C.delay_substeps(v)
    SUB = C.SUB
    dct, rem = D // SUB, D % SUB
    n = v.n_act

    def ctrl(mp, g, x, ref, I):
        Rt = C._rt(x[2])
        E = jnp.concatenate([Rt @ (ref[0:2] - x[0:2]), P.wrap(ref[2:3] - x[2:3])])
        nud = jnp.concatenate([Rt @ ref[3:5], ref[5:6]])
        nudd = jnp.concatenate([Rt @ ref[6:8], ref[8:9]])
        integ = jnp.clip(I + E * DT_C, -g["Ilim"], g["Ilim"])
        z = jnp.concatenate([E, nud - x[3:6], integ])
        tau = mp["M"] @ nudd - mp["Theta"] @ P.phi(nud) - g["K"] @ z
        f = mp["Bp"] @ tau
        k = jnp.where(f >= 0, mp["kf"], mp["kr"])
        c = jnp.sign(f) * ssqrt(jnp.abs(f) / k)
        return jnp.clip(c, lo, hi), integ

    def episode(tp, mp, g, ref, cur, x0, noise):
        T = ref.shape[0]
        refpad = jnp.concatenate([ref, jnp.repeat(ref[-1:], 2, 0)], 0)
        hist0 = jnp.zeros((dct + 1, n))

        def step(carry, k):
            x, a, hist, I = carry
            c, I = ctrl(mp, g, x + noise[k], refpad[k], I)
            full = jnp.concatenate([hist, c[None]], 0)
            for j in range(SUB):
                applied = full[-2 - dct] if j < rem else full[-1 - dct]
                x, a = P.rk4_lag(tp, "thr", x, a, applied, cur[k], DT_C / SUB)
            hist = full[1:]
            stage = C._stage_cost("thr", g, x, refpad[k + 1]) + C.LAM_U * jnp.sum(c ** 2) / n
            bad = ~jnp.all(jnp.isfinite(x))
            xo = x
            x = jnp.where(bad, x0, x)
            return (x, a, hist, I), (jnp.where(bad, 1e4, jnp.minimum(stage, 1e4)), bad, xo, c)
        _, (st, bad, xs, cmds) = jax.lax.scan(step, (x0, jnp.zeros(n), hist0, jnp.zeros(3)), jnp.arange(T))
        return jnp.mean(st), jnp.any(bad), xs, cmds
    return jax.jit(episode)


# ============================================================================= flights + predictor
class FlightLab:
    def __init__(self, cell, tasks):
        import jax
        from .. import control as C, tasks as T
        from ..design import q1regret as Q
        self.cell, self.v, self.C, self.T = cell, cell.truth, C, T
        allt = T.tasks_for(self.v)
        self.tasks = {k: allt[k] for k in tasks}
        hp = Q.hyper_path(cell.T_exec.tier)
        self.hyper = Q.load_hyper(hp if os.path.exists(hp) else Q.HYPER_PATH)
        self.kk = {k: int(math.ceil(FRAC * len(t["ref"]))) for k, t in self.tasks.items()}
        self.TX = cell.T_exec
        self.ep_true = jax.jit(self.TX.make_episode("lqr", traj=True, noisy=True))
        self.ep_model = make_model_episode(self.v)
        self.ep_check = C.make_episode(self.v, "lqr", traj=True, noisy=True)
        self.aff = Affine(cell)
        self._loss = {}

    def h(self, tn):
        return tuple(self.hyper.get(self.cell.fam, {}).get(tn, {}).get("lqr", (1.0, 1.0)))

    def flight_s(self, tn):
        return self.kk[tn] * self.T.DT_C

    def controller(self, phi, tn):
        from ..design import run as R
        p = R.model_params(self.cell, phi)
        mp = self.C.prep_model(self.v, p)
        return self.C.recipe_setup(self.v, mp, self.tasks[tn], tn, "lqr", self.h(tn))

    def fly(self, phi, tn, seed, k):
        """One pool flight of the card phi's LQR on task prefix tn; measured states + commands (truth only inside the
        simulator of the pool)."""
        import jax.numpy as jnp
        from ..stop.validate import measured_stage
        task = self.tasks[tn]
        kk = self.kk[tn]
        var = self.T.variant(task, [VAL_BASE, int(seed), int(k), TASK_ID[tn]])
        mp_, g = self.controller(phi, tn)
        ref = np.asarray(task["ref"])[:kk]
        _, bad, xs, cmds = self.ep_true(self.TX.params(), mp_, g, jnp.asarray(ref), jnp.asarray(var["cur"][:kk]),
                                        jnp.asarray(task["x0"]), jnp.asarray(var["noise"][:kk]))
        xs, cmds = np.asarray(xs, float), np.asarray(cmds, float)
        nz = np.asarray(var["noise"][:kk])
        xm = xs + np.concatenate([nz[1:], nz[:1]], 0)
        ref_next = np.concatenate([ref[1:], ref[-1:]], 0)
        st = measured_stage(g, xm, ref_next, cmds, self.v.n_act, self.C.LAM_U)
        bad = bool(bad) or not np.all(np.isfinite(xs))
        return dict(task=tn, k=int(k), mp=mp_, g=g, xm=xm, cmds=cmds, J=float(np.mean(st)) if not bad else 1e4,
                    bad=bad, phi=np.asarray(phi, float))

    def predict(self, phi_model, fl):
        """Predicted closed loop of flight fl's controller on the model phi_model (no current, no noise)."""
        import jax.numpy as jnp
        tn = fl["task"]
        kk = self.kk[tn]
        task = self.tasks[tn]
        tp = self.aff.jax_params(jnp.asarray(phi_model))
        J, bad, xs, cmds = self.ep_model(tp, fl["mp"], fl["g"], jnp.asarray(np.asarray(task["ref"])[:kk]),
                                         jnp.zeros((kk, 2)), jnp.asarray(task["x0"]), jnp.zeros((kk, 6)))
        return float(J), bool(bad), np.asarray(xs)

    def _make_loss(self, tn):
        import jax
        import jax.numpy as jnp
        from .. import planar as P
        task, kk = self.tasks[tn], self.kk[tn]
        ref = jnp.asarray(np.asarray(task["ref"])[:kk])
        x0 = jnp.asarray(task["x0"])
        sc = jnp.asarray(SCALE)
        mu0, sd0 = jnp.asarray(self.cell.card.mu0), jnp.asarray(self.cell.card.sd0)
        ep = self.ep_model

        def one(tp, mp, g, xm, Jm):
            J, bad, xs, _ = ep(tp, mp, g, ref, jnp.zeros((kk, 2)), x0, jnp.zeros((kk, 6)))
            d = xs - xm
            d = d.at[:, 2].set(P.wrap(d[:, 2]))
            tr = jnp.mean(jnp.log1p((d / sc) ** 2))          # Cauchy (robust) trajectory mismatch
            cj = (jnp.log(J + 1e-3) - jnp.log(Jm + 1e-3)) ** 2
            return tr, cj, bad

        def loss(z, mp, g, xm, Jm, mask, wJ):
            tp = self.aff.jax_params(mu0 + sd0 * z)
            tr, cj, bad = jax.vmap(one, in_axes=(None, 0, 0, 0, 0))(tp, mp, g, xm, Jm)
            tr = jnp.where(bad, 1e2, tr)
            cj = jnp.where(bad, 1e2, jnp.minimum(cj, 1e2))
            n = jnp.maximum(jnp.sum(mask), 1.0)
            return jnp.sum(mask * (tr + wJ * cj)) / n
        return jax.jit(jax.value_and_grad(loss))

    def pack(self, flights, tn):
        import jax
        import jax.numpy as jnp
        fs = [f for f in flights if f["task"] == tn and not f["bad"]][-NF:]
        if not fs:
            return None
        m = len(fs)
        pad = fs + [fs[-1]] * (NF - m)
        st = lambda xs: jax.tree_util.tree_map(lambda *a: jnp.stack([jnp.asarray(x) for x in a]), *xs)
        return (st([f["mp"] for f in pad]), st([f["g"] for f in pad]), jnp.asarray(np.stack([f["xm"] for f in pad])),
                jnp.asarray(np.array([f["J"] for f in pad])), jnp.asarray(np.r_[np.ones(m), np.zeros(NF - m)]))

    def refit(self, phi_ls, flights, lam_ls, lam0, wJ):
        """CLID card from the LS card and the flights so far. Returns (phi, info)."""
        from scipy.optimize import minimize
        card = self.cell.card
        mu0, sd0 = card.mu0, card.sd0
        start = self.aff.project(phi_ls)
        z_ls = (start - mu0) / sd0
        packs = {}
        for tn in self.tasks:
            pk = self.pack(flights, tn)
            if pk is not None:
                packs[tn] = pk
                if tn not in self._loss:
                    self._loss[tn] = self._make_loss(tn)
        if not packs:
            return start, dict(n_fl=0, nit=0, f0=None, f1=None)
        nt = len(packs)

        def fg(z):
            zz = np.asarray(z, float)
            val, grad = 0.0, np.zeros_like(zz)
            for tn, pk in packs.items():
                v, gr = self._loss[tn](zz.astype(np.float32), *pk, float(wJ))
                val += float(v) / nt
                grad += np.asarray(gr, float) / nt
            dz, p = zz - z_ls, len(zz)
            val += lam_ls * float(dz @ dz) / p + lam0 * float(zz @ zz) / p
            grad += 2 * lam_ls * dz / p + 2 * lam0 * zz / p
            if not np.isfinite(val) or not np.all(np.isfinite(grad)):
                return 1e6, np.zeros_like(zz)
            return val, grad
        lo = (self.aff.lo - mu0) / sd0
        hi = (self.aff.hi - mu0) / sd0
        f0 = fg(z_ls)[0]
        r = minimize(fg, z_ls, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                     options=dict(maxiter=MAXITER))
        z = r.x if r.fun <= f0 else z_ls
        return self.aff.project(mu0 + sd0 * z), dict(n_fl=int(sum(int(np.sum(np.asarray(pk[4]))) for pk in packs.values())),
                                                     nit=int(r.nit), f0=float(f0), f1=float(min(r.fun, f0)))


# ============================================================================= projected reference
def refs(cell, suite=None):
    """J of LQR(M*_rich raw) and LQR(sanitize(M*_rich)) per suite task (mean over the 3 regret variants) -- the
    REFSCORE-ALL (a) reference."""
    from ..design import q1regret as Q, model as M
    from ..design.refall_runner import per_variant
    ev = Q.RegretEval("rov", cell.truth, cell.p_rich, recipes=("lqr",), n_var=3, truth_obj=cell.T_eval,
                      tasks=tuple(suite or CT.SUITE))
    p_san = M.sanitize(cell.card, cell.p_rich)
    J = {k: per_variant(ev, k, [cell.p_rich, p_san], "lqr", ev.h("lqr", k)) for k in ev.tasks}
    return dict(tasks=list(ev.tasks), J_raw=[float(J[k][0].mean()) for k in ev.tasks],
                J_san=[float(J[k][1].mean()) for k in ev.tasks], J_star=[float(ev.J_star["lqr"][k]) for k in ev.tasks])


# ============================================================================= design run
def run(c, out, max_steps=None):
    """protocol_ls stream; arms ls + every clid variant in c["variants"] ({name: overrides of DEFAULT})."""
    from ..design import run as R, baselines as BL
    from .design_adapter import patched_design, CorePosterior
    from ..design import primitives as PR, info as I
    t_start = time.time()
    seed = int(c["seed"])
    kind = c.get("kind", "f1b")
    if kind == "t3":
        from ..truth import t3_rov as T3
        cell = R.Cell("rov", CT.ARENA, seed, source=T3.SOURCE, truth=T3.TRUTH)
        suite = ("step",)
    else:
        cell = R.Cell("rov", CT.ARENA, seed, source="gen", truth="F1b")
        suite = tuple(CT.SUITE)
    cell.suite = list(suite)
    card, lib = cell.card, cell.lib
    name = "protocol_ls"
    variants = {k: dict(DEFAULT, **v) for k, v in c.get("variants", {"clid": {}}).items()}
    for v in variants.values():
        v["tasks"] = tuple(v["tasks"])
    all_tasks = sorted({t for v in variants.values() for t in v["tasks"]})
    lab = FlightLab(cell, all_tasks)
    if os.environ.get("CLID_VERBOSE"):
        print(f"cell+lab {time.time()-t_start:.0f}s", flush=True)
    arm = BL.make_arm(name, cell.truth, card, c.get("h", CT.H_FROZEN[name]))
    post = CorePosterior(card, "ls")
    lat = R.L_DEC if arm.adaptive else 0.0
    arm_seed = [cell.seed, R.FAM_ID["rov"], R.ARENA_ID[CT.ARENA],
                R.ARM_ID.get(arm.name, __import__("zlib").crc32(arm.name.encode()) % 100000)]
    ctx = dict(card=card, lib=lib, post=post, v_anchor=cell.truth, budget=R.BUDGET, prior_pred=cell.prior_pred[lat],
               latency=lat, arm_seed=arm_seed + [2], w_params=cell.w_params, cell=cell)
    rng = np.random.default_rng(arm_seed + [1])
    ctx["rng"] = rng
    phis = {"ls": [post.mean()]} | {v: [lab.aff.project(post.mean())] for v in variants}
    nfl = {v: [0] for v in variants}
    fl_shared = {}                      # flight key (every, tasks) -> list of flights (ls policy)
    fl_own = {v: [] for v in variants}
    info = {v: [None] for v in variants}
    ts, prims = [0.0], [""]
    wall_fit = 0.0
    k = 0
    with patched_design():
        arm.prepare(ctx)
        t = 0.0
        while True:
            i = arm.choose(ctx, R.BUDGET - t)
            if i is None or (max_steps is not None and k >= max_steps):
                break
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
            phi_ls = post.mean()
            phis["ls"].append(phi_ls)
            for vn, vc in variants.items():
                fly_now = k % int(vc["every"]) == 0
                if vc["fly"] == "ls":
                    key = (int(vc["every"]), vc["tasks"])
                    fl = fl_shared.setdefault(key, [])
                    if fly_now and not any(f["k"] == k for f in fl):
                        for tn in vc["tasks"]:
                            fl.append(lab.fly(phi_ls, tn, seed, k))
                else:
                    fl = fl_own[vn]
                    if fly_now:
                        for tn in vc["tasks"]:
                            fl.append(lab.fly(phis[vn][-1], tn, seed, k))
                nfl[vn].append(len(fl))
                w0 = time.perf_counter()
                ph, inf = lab.refit(phi_ls, fl, vc["lam_ls"], vc["lam0"], vc["wJ"])
                wall_fit += time.perf_counter() - w0
                phis[vn].append(ph)
                info[vn].append(inf)
            if os.environ.get("CLID_VERBOSE"):
                print(f"k={k} t={t:.0f} {pr.label} fit={wall_fit:.1f}s wall={time.time()-t_start:.0f}s",
                      {vn: info[vn][-1] for vn in variants}, flush=True)
    n = len(ts)
    names = list(phis)
    allp = [phis[e][j] for e in names for j in range(n)]
    w0 = time.perf_counter()
    reg = R.regret_q1(cell, allp, tasks=suite, recipes=CT.RECIPES)
    w_reg = time.perf_counter() - w0
    rf = refs(cell, suite)
    phis_proj = lab.aff.project(cell.phi_star)
    regret, perr, q = {}, {}, 0
    for e in names:
        regret[e], perr[e] = [], []
        for j in range(n):
            regret[e].append(dict(t=float(ts[j]), k=j, prim=prims[j], lqr=float(reg["lqr"][q]),
                                  lqr_signed=float(reg["lqr_signed"][q]),
                                  rk=[float(reg[f"lqr@{tn}"][q]) for tn in suite]))
            ph = np.asarray(phis[e][j])
            perr[e].append(dict(raw=float(np.sqrt(np.mean(((ph - cell.phi_star) / card.sd0) ** 2))),
                                proj=float(np.sqrt(np.mean(((ph - phis_proj) / card.sd0) ** 2)))))
            q += 1
    # validation-flight diagnostics: measured cost of every flight + its prediction by LS / clid card of that moment
    fdiag = []
    for key, fl in list(fl_shared.items()) + [((vn, "self"), f) for vn, f in fl_own.items()]:
        for f in fl:
            fdiag.append(dict(key=str(key), k=f["k"], task=f["task"], J=f["J"], bad=f["bad"]))
    res = dict(experiment="SOL-CLID", mode="design", seed=seed, kind=kind, suite=list(suite), design=name, ts=ts, prims=prims,
               variants={v: dict(vc, tasks=list(vc["tasks"])) for v, vc in variants.items()},
               flight_s={tn: lab.flight_s(tn) for tn in all_tasks}, overhead_s=OVERHEAD_S, n_flights=nfl,
               regret=regret, perr=perr, phis={e: [np.asarray(p).tolist() for p in phis[e]] for e in names},
               phi_star=np.asarray(cell.phi_star).tolist(), phi_star_proj=phis_proj.tolist(),
               bounds=[lab.aff.lo.tolist(), lab.aff.hi.tolist()], refs=rf, fit_info=info, flights=fdiag,
               wall_fit_s=wall_fit, wall_regret_s=w_reg, wall_s=time.time() - t_start, affine_err=lab.aff.affine_err)
    os.makedirs(out, exist_ok=True)
    tag = c.get("group", "")
    json.dump(CT._jsonable(res), open(os.path.join(out, f"clid_s{seed}{tag}.json"), "w"))
    m = {f"final_{e}": regret[e][-1]["lqr"] for e in names}
    return m | {"n_steps": float(n - 1), "wall_fit_s": wall_fit, "wall_reg_s": w_reg, "wall_s": time.time() - t_start}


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


def cli():
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="cmd", required=True)
    p = s.add_parser("pilot"); p.add_argument("--seed", type=int, default=800); p.add_argument("--max-steps", type=int, default=3)
    p.add_argument("--out", default=os.path.expanduser("~/.cache/solclid/pilot"))
    p.add_argument("--variants", default=None)
    p = s.add_parser("devcells"); p.add_argument("--out", required=True)
    p = s.add_parser("submit"); p.add_argument("--cells", required=True); p.add_argument("--campaign", required=True)
    p.add_argument("--est", type=int, required=True); p.add_argument("--mem-gb", type=float, default=2.5)
    p.add_argument("--purpose", required=True); p.add_argument("--runner", default="hydroid_research.est.sol_clid")
    p.add_argument("--go", action="store_true")
    a = ap.parse_args()
    if a.cmd == "devcells":
        cells = [dict(seed=s_, group=g, variants=v) for g, v in DEV_GROUPS.items() for s_ in range(800, 820)]
        json.dump(cells, open(a.out, "w"), indent=1)
        print(len(cells))
        return
    if a.cmd == "submit":
        return submit(a.cells, a.campaign, a.est, a.mem_gb, a.purpose, a.runner, a.go)
    if a.cmd == "pilot":
        t0 = time.time()
        var = json.loads(a.variants) if a.variants else {"clid": {}}
        print(run(dict(seed=a.seed, variants=var), a.out, max_steps=a.max_steps), time.time() - t0)



# ============================================================================= cells + submit
DEV_GROUPS = {
    "g1": {"A": dict(lam_ls=0.1), "B": dict(lam_ls=1.0), "C": dict(lam_ls=0.01), "E": dict(lam_ls=0.1, wJ=0.0)},
    "g2": {"D": dict(lam_ls=0.1, tasks=["step", "eight"]), "G": dict(lam_ls=0.1, every=2)},
    "g3": {"F": dict(lam_ls=0.1, fly="self")},
}


def submit(cells_path, campaign, est, mem_gb, purpose, runner="hydroid_research.est.sol_clid", go=False):
    """hydroid_research.cluster.submit --dry-run, add needs.mem_gb, then bundle push + submit (stop.validate.submit pattern)."""
    from ..cluster import submit as S
    S.main(["--runner", runner, "--cells", cells_path, "--campaign", campaign, "--est", str(est), "--rented-only",
            "--purpose", purpose, "--dry-run"])
    base = os.path.join(S.ROOT, campaign)
    jp = os.path.join(base, "jobs.json")
    J = json.load(open(jp))
    for j in J["jobs"]:
        j["needs"]["mem_gb"] = 1.0 if j["job_id"].endswith(".canary") else float(mem_gb)
    json.dump(J, open(jp, "w"), indent=1)
    print(f"{len(J['jobs'])} jobs, needs.mem_gb={mem_gb} -> {jp}")
    if not go:
        print("dry run (no --go)")
        return 0
    meta = json.load(open(os.path.join(base, "campaign.json")))
    name = "hydroid_" + campaign.replace("-", "_").replace(".", "_")
    r = S.sh([S.RESEARCH, "bundle", "push", "-p", S.PROJECT, name, meta["push"], meta["push_sha"]], timeout=900)
    if r.returncode:
        raise SystemExit("bundle push failed: " + (r.stderr or r.stdout)[-400:])
    r = S.sh([S.RESEARCH, "submit", "-p", S.PROJECT, jp], timeout=900)
    o = (r.stdout or "") + (r.stderr or "")
    if r.returncode or any(w in o.lower() for w in ("refused", "rejected", "invalid", "error")):
        raise SystemExit(f"submit refused (exit {r.returncode}):\n{o[-2000:]}")
    print(o[-800:])
    json.dump(dict(meta, submitted=time.time()), open(os.path.join(base, "submitted.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    if "--job" in sys.argv:
        main()
    else:
        cli()
