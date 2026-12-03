"""MECH-DRIFT (D0066) cell runner: re-run one stored Q2-F1B report arm with phis kept and record per-checkpoint
LQR regret plus held-out prediction loss. Logic = docs/experiments/REV-LOCAL/scripts/local.py `rerun` (verbatim
heldout_set / pred_loss); stored regrets and tuned h come in the cell so the box needs no docs/.

  python -m hydroid_research.design.mechdrift --job J --cells cells.json --out DIR
Cell: {"seed": int, "arm": str, "h": dict|None, "stored": [[t, lqr], ...]}
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

SUITE = ("step", "eight")


def cell_for(seed):
    from . import run as R
    c = R.Cell("rov", "pool18x12", seed, source="gen", truth="F1b")
    c.suite = list(SUITE)
    return c


def heldout_set(cell, seed, n=24):
    from . import primitives as PR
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
    import jax
    import jax.numpy as jnp
    from .. import planar as P
    from . import sim as S
    from ..tasks import SUB
    kind = cell.truth.kind
    jp = S.jparams(params)
    nd_true = np.concatenate([h["ex"]["nudot_true"] for h in H])
    nu_true = np.concatenate([h["ex"]["xs"][:, 3:6] for h in H])
    acc_pred, vel_pred = [], []
    for h in H:
        ex = h["ex"]
        xs, a = ex["xs"], ex["a_true"]
        f = lambda nu, psi, aa: P.body_accel(jp, kind, nu, psi, aa, jnp.asarray(ex["cur"], jnp.float32))
        acc_pred.append(np.asarray(jax.vmap(f)(jnp.asarray(xs[:, 3:6], jnp.float32), jnp.asarray(xs[:, 2], jnp.float32),
                                               jnp.asarray(a, jnp.float32))))
        L, n = h["cmds"].shape
        one, _, _ = S.simulator(kind, n, L, SUB, S.delay_sub(cell.truth, SUB))
        xm, _, _, _ = one(jp, jnp.asarray(h["cmds"], jnp.float32), jnp.asarray(ex["x0"], jnp.float32),
                          jnp.asarray(ex["cur"], jnp.float32))
        vel_pred.append(np.asarray(xm)[:, 3:6])
    acc_pred, vel_pred = np.concatenate(acc_pred), np.concatenate(vel_pred)
    sa, sv = nd_true.std(0), nu_true.std(0)
    acc_pred = np.where(np.isfinite(acc_pred), acc_pred, 1e3)
    e_a = np.sqrt(np.mean((acc_pred - nd_true) ** 2, 0)) / sa
    ev_ = np.where(np.isfinite(vel_pred), vel_pred, 1e3)
    e_v = np.sqrt(np.mean((ev_ - nu_true) ** 2, 0)) / sv
    return float(np.mean(e_a)), float(np.mean(e_v)), e_a.tolist(), e_v.tolist()


def rerun(c):
    from . import run as R, baselines as BL
    from . import cluster_runner as CR
    seed, arm_name, h = int(c["seed"]), c["arm"], c.get("h")
    t0 = time.time()
    cell = cell_for(seed)
    arm = BL.make_arm(arm_name, cell.truth, cell.card, h)
    with CR._estimator_ctx(dict(estimator="core")):
        log, phis, dec = R.run_arm(cell, arm)
    t_run = time.time() - t0
    reg = R.regret_q1(cell, phis, tasks=SUITE, recipes=("lqr",))
    H = heldout_set(cell, seed)
    stored = sorted((float(t), float(v)) for t, v in (c.get("stored") or []))
    rows = []
    for k, ph in enumerate(phis):
        la, lv, ea, evv = pred_loss(cell, R.model_params(cell, ph), H)
        st = stored[k] if k < len(stored) else (None, None)
        rows.append(dict(k=k, t=float(log[k]["t"]), prim=log[k]["prim"], lqr=float(reg["lqr"][k]),
                         lqr_signed=float(reg["lqr_signed"][k]), lqr_step=float(reg["lqr@step"][k]),
                         lqr_eight=float(reg["lqr@eight"][k]), stored_t=st[0], stored_lqr=st[1],
                         pred_acc_nrmse=la, pred_vel_nrmse=lv, pred_acc_dof=ea, pred_vel_dof=evv,
                         perr=float(log[k]["perr"]), hr_err=float(log[k]["hr_err"])))
    la_s, lv_s, _, _ = pred_loss(cell, cell.p_rich, H)
    la_m, lv_m, _, _ = pred_loss(cell, R.model_params(cell, cell.phi_star), H)
    d = [abs(r["lqr"] - r["stored_lqr"]) for r in rows if r["stored_lqr"] is not None]
    rel = [abs(r["lqr"] - r["stored_lqr"]) / max(abs(r["stored_lqr"]), 1e-9) for r in rows if r["stored_lqr"] is not None]
    return dict(mode="rerun", seed=seed, arm=arm_name, h=h, n_heldout=len(H), heldout_labels=[x["label"] for x in H],
                rows=rows, n_stored=len(stored), pred_mstar_rich=[la_s, lv_s], pred_phi_star_mask=[la_m, lv_m],
                max_abs_diff=max(d) if d else None, max_rel_diff=max(rel) if rel else None,
                run_s=t_run, wall_s=time.time() - t0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    raw = json.load(open(a.cells))
    cells = raw.get("jobs") if isinstance(raw, dict) else raw
    c = cells[a.job]
    rec = rerun(c)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rec, open(os.path.join(a.out, f"rerun_s{rec['seed']}_{rec['arm']}.json"), "w"))
    m = dict(n_ckpt=len(rec["rows"]), wall_s=rec["wall_s"])
    if rec["max_abs_diff"] is not None:
        m.update(max_abs_diff=rec["max_abs_diff"], max_rel_diff=rec["max_rel_diff"])
    json.dump(m, open(os.path.join(a.out, "metrics.json"), "w"))
    print(f"rerun s{rec['seed']} {rec['arm']}: {len(rec['rows'])} ckpts, max|d| {rec['max_abs_diff']}, {rec['wall_s']:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
