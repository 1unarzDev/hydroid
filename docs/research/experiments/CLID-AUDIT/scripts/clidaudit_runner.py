"""CLID-AUDIT cluster runner (shipped as hydroid/est/clidaudit_runner.py inside a copy of the SOL-CLID confirm bundle,
so hydroid/est/sol_clid.py is byte-identical to the confirm run, sha256 f02d304a...).

Modes (cell["mode"]):
  rerun   sol_clid.run(cell) unchanged: frozen CLID-H vs LS on one F1b seed (run-to-run variance across boxes).
  nomlag  as rerun, but the CLID PREDICTOR's actuator lag is the nominal card lag (card.v.params["lag"]) instead of
          the per-seed TRUTH lag that sol_clid.Affine copies from cell.truth (leakage ablation). LS is unaffected.
  heldref score stored per-checkpoint ls / clid cards (from SOL-CLID conf-1) on step tasks with references the method
          never flew (same min-jerk construction and frozen step LQR hyperparameters, other target poses), on the F1b
          eval truth, 3 regret variants (seeds 0..2), plus J of M*_rich raw / sanitized (raw / projected references).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

HELD_TARGETS = {"step_b": (-0.2, -0.15, -0.5), "step_c": (0.1, 0.3, 0.75)}   # (x/L, y/W, psi/pi)


def _task_like_step(v, frac, base):
    from hydroid import tasks as T
    from hydroid.tasks import DT_C
    L, W = v.arena
    U = v.speeds["pool"]
    tgt = np.array([frac[0] * L, frac[1] * W, frac[2] * np.pi])
    T_mv = max(6.0, 1.875 * np.hypot(tgt[0], tgt[1]) / U)
    t = np.arange(0, T_mv + 12.0, DT_C)
    pos, vel, acc = T._minjerk(t, 1.0, T_mv)
    ref = np.concatenate([pos[:, None] * tgt, vel[:, None] * tgt, acc[:, None] * tgt], 1)
    out = dict(base)                                   # keeps sp / spsi (stage-cost scales) and every other field
    out.update(ref=ref, cur=T._current(t, 0.15 * U), x0=np.zeros(6), env="in", cur_mag=0.15 * U)
    return out


def heldref(c, out):
    from hydroid.design import run as R, q1regret as Q, model as M
    from hydroid import tasks as T
    from hydroid.est import core_ttr as CT
    seed = int(c["seed"])
    cell = R.Cell("rov", CT.ARENA, seed, source="gen", truth="F1b")
    ev = Q.RegretEval("rov", cell.truth, cell.p_rich, recipes=("lqr",), n_var=3, truth_obj=cell.T_eval, tasks=("step",))
    base_step = ev.tasks["step"]
    p_san = M.sanitize(cell.card, cell.p_rich)
    res = dict(seed=seed, mode="heldref", targets=HELD_TARGETS, tasks={}, sanity={})
    # sanity: the original step through this path reproduces the stored regret of the final cards
    tasks = {"step": base_step} | {k: _task_like_step(cell.truth, f, base_step) for k, f in HELD_TARGETS.items()}
    for tn, task in tasks.items():
        ev.tasks = {"step": task}                      # keep the name "step": same recipe_setup branch + hyperparameters
        ev.vars = {"step": [T.variant(task, s) for s in range(3)]}
        Jstar = float(ev._J([cell.p_rich], "lqr", "step")[0])
        Jsan = float(ev._J([p_san], "lqr", "step")[0])
        per = {}
        for arm in ("ls", "clid"):
            ph = [np.asarray(p, float) for p in c["phis"][arm]]
            J = ev._J([R.model_params(cell, p) for p in ph], "lqr", "step")
            rk = np.where(np.isfinite(J), (J - Jstar) / Jstar, Q.CAP)
            per[arm] = np.clip(rk, -Q.CAP, Q.CAP).tolist()
        res["tasks"][tn] = dict(J_raw=Jstar, J_san=Jsan, T=len(task["ref"]), rk=per)
    res.update(ts=c["ts"], n_flights=c["n_flights"], flight_s=c["flight_s"], overhead_s=c["overhead_s"],
               variants=c["variants"])
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, f"heldref_s{seed}.json"), "w"))
    return {"n_cards": float(len(c["phis"]["ls"]))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from hydroid.design.cluster_runner import _threads
    _threads()
    raw = json.load(open(a.cells))
    c = (raw.get("jobs") if isinstance(raw, dict) else raw)[a.job]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    from hydroid.est import sol_clid as SC
    mode = c.get("mode", "rerun")
    if mode == "rerun":
        m = SC.run(c, a.out)
    elif mode == "nomlag":
        orig = SC.Affine.__init__

        def init(self, cell):
            orig(self, cell)
            nom = np.asarray(cell.card.v.params["lag"], float)
            tru = np.asarray(cell.truth.params["lag"], float)
            assert nom.shape == self.const["lag"].shape, (nom.shape, self.const["lag"].shape)
            assert np.allclose(self.const["lag"], tru)
            self.lag_truth, self.lag_nominal = tru.tolist(), nom.tolist()
            print("nomlag: predictor lag truth", tru, "-> nominal", nom, flush=True)
            self.const["lag"] = nom
        SC.Affine.__init__ = init
        m = SC.run(c, a.out)
    elif mode == "heldref":
        m = heldref(c, a.out)
    else:
        raise SystemExit(mode)
    m = dict(m, audit_wall_s=time.time() - t0)
    json.dump({k: float(v) for k, v in m.items() if np.isfinite(v)}, open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps(m))


if __name__ == "__main__":
    main()
