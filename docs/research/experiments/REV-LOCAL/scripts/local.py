"""REV-LOCAL (D0063 R3) local recomputation on F1b ROV cells (pool18x12, est.core, LQR step+eight, n_var 3).

  refs  --seeds ...   : J* of raw M*_rich and of sanitized M*_rich per task (variants 0-2) -> sanitized-reference
                        rescoring of stored per-task regrets; plus regret-evaluation noise floor: per-variant costs of
                        two fixed cards (phi_star mask oracle, prior) on variants 0-11.
  rerun --seed S --arm A : re-run one stored report arm (DEV-best config) with phis kept; per checkpoint: regret
                        (checked against the stored value), held-out prediction loss on a fixed held-out primitive
                        set executed on the truth with an independent rng (one-step acceleration NRMSE and open-loop
                        velocity NRMSE), parameter error.
Writes JSON lines to --out.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.expanduser("~/hydroid"))
EXP = os.path.expanduser("~/hydroid/docs/experiments")
SUITE = ("step", "eight")


def cell_for(seed):
    from hydroid.design import run as R
    c = R.Cell("rov", "pool18x12", seed, source="gen", truth="F1b")
    c.suite = list(SUITE)
    return c


def per_variant_costs(ev, plist, recipe="lqr"):
    """(n_models, n_tasks, n_var) costs, same code path as RegretEval._J without the variant mean."""
    import jax.numpy as jnp
    from hydroid import control as C
    out = np.zeros((len(plist), len(ev.tasks), len(next(iter(ev.vars.values())))))
    for ti, (tname, task) in enumerate(ev.tasks.items()):
        vs = ev.vars[tname]
        f = ev._fn(recipe)
        ref, x0 = jnp.asarray(task["ref"]), jnp.asarray(task["x0"])
        tp = ev.T.params(task)
        for mi, p in enumerate(plist):
            mp = C.prep_model(ev.v, p)
            mp_, g = C.recipe_setup(ev.v, mp, task, tname, recipe, ev.h(recipe, tname))
            items = [(mp_, g, var) for var in vs]
            for i in range(0, len(items), ev.chunk):
                part = items[i:i + ev.chunk]
                pad = ev.chunk - len(part)
                part = part + [part[-1]] * pad
                st = lambda xs: __import__("jax").tree_util.tree_map(lambda *a: jnp.stack([jnp.asarray(x) for x in a]), *xs)
                c, b = f(tp, st([it[0] for it in part]), st([it[1] for it in part]), ref,
                         jnp.asarray(np.stack([it[2]["cur"] for it in part])), x0,
                         jnp.asarray(np.stack([it[2]["noise"] for it in part])))
                c = np.where(np.asarray(b), np.inf, np.asarray(c))[:len(part) - pad]
                out[mi, ti, i:i + len(c)] = c
    return out


def refs(seeds, out, nvar_noise=12, noise_seeds=()):
    from hydroid.design import q1regret as Q, model as M, run as R
    for s in seeds:
        t0 = time.time()
        cell = cell_for(s)
        p_raw = cell.p_rich
        p_san = M.sanitize(cell.card, p_raw)
        ev = Q.RegretEval("rov", cell.truth, p_raw, recipes=("lqr",), n_var=3, truth_obj=cell.T_eval, tasks=SUITE)
        Jraw = per_variant_costs(ev, [p_raw, p_san])          # (2, tasks, 3)
        # check vs RegretEval's own J*
        Js_chk = [float(ev.J_star["lqr"][k]) for k in ev.tasks]
        # what sanitize changes on M*
        diff = {k: float(np.max(np.abs(np.asarray(p_san[k], float) - np.asarray(p_raw[k], float))))
                for k in p_raw if k in p_san}
        kr_raw = np.asarray(p_raw.get("kr", []), float).tolist()
        kr_card = np.asarray(cell.card.v.params["kr"], float).tolist()
        Mdiag = np.diag(np.asarray(p_raw["M"], float)).tolist()
        # noise floor: per-variant cost of two fixed cards on variants 0..nvar_noise-1
        cards = {"phi_star_mask": R.model_params(cell, cell.phi_star), "prior": R.model_params(cell, cell.card.mu0),
                 "mstar_raw": p_raw}
        if s in noise_seeds:
            evn = Q.RegretEval("rov", cell.truth, p_raw, recipes=("lqr",), n_var=nvar_noise, truth_obj=cell.T_eval,
                               tasks=SUITE)
            Cn = per_variant_costs(evn, list(cards.values()))
        else:
            Cn = np.zeros((0,))
        rec = dict(mode="refs", seed=s, tasks=list(ev.tasks), J_mstar_raw=Jraw[0].tolist(), J_mstar_san=Jraw[1].tolist(),
                   J_star_check=Js_chk, sanitize_maxabs_change=diff, kr_mstar=kr_raw, kr_card=kr_card, M_diag=Mdiag,
                   noise_cards=list(cards), noise_costs=Cn.tolist(), wall_s=time.time() - t0)
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"refs s{s}: Jraw {Jraw[0].mean(1)} Jsan {Jraw[1].mean(1)} chk {Js_chk} ({time.time()-t0:.0f}s)", flush=True)


def heldout_set(cell, seed, n=24):
    """Fixed held-out primitives (library, non-bollard) executed on the characterization truth, independent rng."""
    from hydroid.design import primitives as PR
    rng = np.random.default_rng([seed, 9071])
    cand = [i for i, p in enumerate(cell.lib.prims) if not p.bollard]
    idx = sorted(rng.choice(cand, size=min(n, len(cand)), replace=False).tolist())
    H = []
    for i in idx:
        pr = cell.lib.prims[i]
        st = pr.extra.get("start", np.zeros(2))
        ex = cell.T_exec.execute(pr.cmds, pr.psi0, rng, start_sd=PR.START_SD, start=st)
        H.append(dict(i=i, label=pr.label, cmds=np.asarray(pr.cmds, float), ex=ex))
    return H


def pred_loss(cell, params, H):
    """One-step acceleration NRMSE (true state + true actuator -> model nudot vs true nudot) and open-loop velocity
    NRMSE (model simulated from the same x0/current under the same commands), per DOF normalised by the held-out
    signal SD, averaged over DOFs."""
    import jax.numpy as jnp
    from hydroid import planar as P
    from hydroid.design import sim as S
    from hydroid.tasks import SUB
    kind = cell.truth.kind
    jp = S.jparams(params)
    nd_true = np.concatenate([h["ex"]["nudot_true"] for h in H])
    nu_true = np.concatenate([h["ex"]["xs"][:, 3:6] for h in H])
    acc_pred, vel_pred = [], []
    for h in H:
        ex = h["ex"]
        xs, a = ex["xs"], ex["a_true"]
        f = lambda nu, psi, aa: P.body_accel(jp, kind, nu, psi, aa, jnp.asarray(ex["cur"], jnp.float32))
        import jax
        acc_pred.append(np.asarray(jax.vmap(f)(jnp.asarray(xs[:, 3:6], jnp.float32), jnp.asarray(xs[:, 2], jnp.float32),
                                               jnp.asarray(a, jnp.float32))))
        L, n = h["cmds"].shape
        one, _, _ = S.simulator(kind, n, L, SUB, S.delay_sub(cell.truth, SUB))
        xm, _, _, _ = one(jp, jnp.asarray(h["cmds"], jnp.float32), jnp.asarray(ex["x0"], jnp.float32),
                          jnp.asarray(ex["cur"], jnp.float32))
        vel_pred.append(np.asarray(xm)[:, 3:6])
    acc_pred, vel_pred = np.concatenate(acc_pred), np.concatenate(vel_pred)
    sa, sv = nd_true.std(0), nu_true.std(0)
    e_a = np.sqrt(np.mean((acc_pred - nd_true) ** 2, 0)) / sa
    ev_ = np.where(np.isfinite(vel_pred), vel_pred, 1e3)
    e_v = np.sqrt(np.mean((ev_ - nu_true) ** 2, 0)) / sv
    return float(np.mean(e_a)), float(np.mean(e_v)), e_a.tolist(), e_v.tolist()


def rerun(seed, arm_name, out, stored_csv):
    from hydroid.design import run as R, baselines as BL
    from hydroid.design import cluster_runner as CR
    import csv
    t0 = time.time()
    tj = json.load(open(f"{EXP}/Q2-F1B/tuning.json"))["rov"]
    h = tj[arm_name]["best"] if arm_name in tj else None
    cell = cell_for(seed)
    arm = BL.make_arm(arm_name, cell.truth, cell.card, h)
    with CR._estimator_ctx(dict(estimator="core")):
        log, phis, dec = R.run_arm(cell, arm)
    t_run = time.time() - t0
    reg = R.regret_q1(cell, phis, tasks=SUITE, recipes=("lqr",))
    H = heldout_set(cell, seed)
    stored = [(float(r["t"]), float(r["lqr"])) for r in csv.DictReader(open(stored_csv))
              if r["arm"] == arm_name and int(r["seed"]) == seed]
    stored.sort()
    rows = []
    for k, ph in enumerate(phis):
        la, lv, ea, evv = pred_loss(cell, R.model_params(cell, ph), H)
        st = stored[k] if k < len(stored) else (None, None)
        rows.append(dict(k=k, t=float(log[k]["t"]), prim=log[k]["prim"], lqr=float(reg["lqr"][k]),
                         lqr_signed=float(reg["lqr_signed"][k]), lqr_step=float(reg["lqr@step"][k]),
                         lqr_eight=float(reg["lqr@eight"][k]), stored_t=st[0], stored_lqr=st[1],
                         pred_acc_nrmse=la, pred_vel_nrmse=lv, pred_acc_dof=ea, pred_vel_dof=evv,
                         perr=float(log[k]["perr"]), hr_err=float(log[k]["hr_err"])))
    # M* and phi_star prediction loss (floors of the class)
    la_s, lv_s, _, _ = pred_loss(cell, cell.p_rich, H)
    la_m, lv_m, _, _ = pred_loss(cell, R.model_params(cell, cell.phi_star), H)
    rec = dict(mode="rerun", seed=seed, arm=arm_name, h=h, n_heldout=len(H), heldout_labels=[x["label"] for x in H],
               rows=rows, pred_mstar_rich=[la_s, lv_s], pred_phi_star_mask=[la_m, lv_m],
               run_s=t_run, wall_s=time.time() - t0)
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    mx = max(abs(r["lqr"] - r["stored_lqr"]) for r in rows if r["stored_lqr"] is not None)
    print(f"rerun s{seed} {arm_name}: {len(rows)} ckpts, max |regret - stored| {mx:.2e}, {time.time()-t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["refs", "rerun"])
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--arm", default="protocol_ls")
    ap.add_argument("--noise-seeds", type=int, nargs="*")
    ap.add_argument("--stored", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "refs":
        refs(a.seeds, a.out, noise_seeds=set(a.noise_seeds or ()))
    else:
        for s in a.seeds:
            st = a.stored or (f"{EXP}/Q2-F1B/results_regret.csv" if s < 200 else f"{EXP}/Q2-F1B/c2b/results_regret.csv")
            rerun(s, a.arm, a.out, st)


if __name__ == "__main__":
    main()
