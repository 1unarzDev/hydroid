"""CLID-TASK: task-matched closed-loop-consistent identification (follow-up of SOL-CLID / CLID-AUDIT, D0095).

Same protocol_ls stream, plain LS, F1b truth, frozen Q1-F1B LQR regret (step + eight) as SOL-CLID. The CLID refit
(sol_clid.FlightLab.refit: Cauchy trajectory mismatch of the measured vs predicted closed loop of the flown controller,
lam_ls = 1, lam0 = 0.01, wJ = 0, L-BFGS-B inside the sanitize box, start = projected LS card) now uses the NOMINAL card
actuator lag in the predictor (card.v.params["lag"], not the per-seed truth lag; CLID-AUDIT).

Validation flights: each scored task flies its OWN short prefix flight (FRAC 0.33 of the task: step 7.4 s, eight 11.0 s)
with that task's LQR (synthesised from the LS card of the checkpoint), charged prefix + 10 s overhead each.
Variants (chosen on DEV 800-819 only):
  pt1  per-task model: the step card is refit on the step flights only, the eight card on the eight flights only; each
       task is controlled with its own card; both tasks flown at every checkpoint
  pta  per-task model, flights alternate (step at odd checkpoints, eight at even ones)
  j1   one joint model refit on both tasks' flights (both flown at every checkpoint), used for both tasks
  ja   joint model, alternating flights
Held-out generalisation: step_b (CLID-AUDIT target (-0.2 L, -0.15 W, -90 deg), same min-jerk construction and frozen
step LQR hyperparameters), scored with the card that controls step.

  cluster runner: main(["--job", J, "--cells", C, "--out", D]);  cells: {seed, variants: [names], max_steps?}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from . import core_ttr as CT
from . import sol_clid as SC

FIX = dict(lam_ls=1.0, lam0=0.01, wJ=0.0)
VARIANTS = {"pt1": dict(per_task=True, sched="both"), "pta": dict(per_task=True, sched="alt"),
            "j1": dict(per_task=False, sched="both"), "ja": dict(per_task=False, sched="alt")}
TASKS = ("step", "eight")
HELD = {"step_b": (-0.2, -0.15, -0.5)}


def nominal_lag(lab):
    """CLID-AUDIT: the predictor uses the nominal card lag (not the per-seed truth lag)."""
    nom = np.asarray(lab.cell.card.v.params["lag"], float)
    assert nom.shape == lab.aff.const["lag"].shape
    lab.aff.lag_truth = lab.aff.const["lag"].tolist()
    lab.aff.const["lag"] = nom
    return nom


def held_task(v, frac, base):
    from .. import tasks as T
    from ..tasks import DT_C
    L, W = v.arena
    U = v.speeds["pool"]
    tgt = np.array([frac[0] * L, frac[1] * W, frac[2] * np.pi])
    T_mv = max(6.0, 1.875 * np.hypot(tgt[0], tgt[1]) / U)
    t = np.arange(0, T_mv + 12.0, DT_C)
    pos, vel, acc = T._minjerk(t, 1.0, T_mv)
    ref = np.concatenate([pos[:, None] * tgt, vel[:, None] * tgt, acc[:, None] * tgt], 1)
    out = dict(base)
    out.update(ref=ref, cur=T._current(t, 0.15 * U), x0=np.zeros(6), env="in", cur_mag=0.15 * U)
    return out


def held_eval(cell, cards):
    """step_b regret (signed, per card) + J_raw / J_san; CLID-AUDIT heldref path (task kept under the name "step")."""
    from ..design import run as R, q1regret as Q, model as M
    from .. import tasks as T
    ev = Q.RegretEval("rov", cell.truth, cell.p_rich, recipes=("lqr",), n_var=3, truth_obj=cell.T_eval, tasks=("step",))
    base = ev.tasks["step"]
    p_san = M.sanitize(cell.card, cell.p_rich)
    out = {}
    for tn, f in HELD.items():
        task = held_task(cell.truth, f, base)
        ev.tasks = {"step": task}
        ev.vars = {"step": [T.variant(task, s) for s in range(3)]}
        Js = float(ev._J([cell.p_rich], "lqr", "step")[0])
        Jsan = float(ev._J([p_san], "lqr", "step")[0])
        J = ev._J([R.model_params(cell, p) for p in cards], "lqr", "step")
        rk = np.clip(np.where(np.isfinite(J), (J - Js) / Js, Q.CAP), -Q.CAP, Q.CAP)
        out[tn] = dict(J_raw=Js, J_san=Jsan, rk=rk.tolist())
    return out


def run(c, out, max_steps=None):
    from ..design import run as R, baselines as BL
    from .design_adapter import patched_design, CorePosterior
    from ..design import primitives as PR, info as I
    t_start = time.time()
    seed = int(c["seed"])
    max_steps = c.get("max_steps", max_steps)
    cell = R.Cell("rov", CT.ARENA, seed, source="gen", truth="F1b")
    cell.suite = list(TASKS)
    card, lib = cell.card, cell.lib
    names = list(c.get("variants", list(VARIANTS)))
    lab = SC.FlightLab(cell, list(TASKS))
    nom = nominal_lag(lab)
    fsec = {tn: lab.flight_s(tn) + SC.OVERHEAD_S for tn in TASKS}
    arm = BL.make_arm("protocol_ls", cell.truth, card, CT.H_FROZEN["protocol_ls"])
    post = CorePosterior(card, "ls")
    lat = R.L_DEC if arm.adaptive else 0.0
    arm_seed = [cell.seed, R.FAM_ID["rov"], R.ARENA_ID[CT.ARENA],
                R.ARM_ID.get(arm.name, __import__("zlib").crc32(arm.name.encode()) % 100000)]
    ctx = dict(card=card, lib=lib, post=post, v_anchor=cell.truth, budget=R.BUDGET, prior_pred=cell.prior_pred[lat],
               latency=lat, arm_seed=arm_seed + [2], w_params=cell.w_params, cell=cell)
    rng = np.random.default_rng(arm_seed + [1])
    ctx["rng"] = rng
    p0 = lab.aff.project(post.mean())
    ls_phis = [post.mean()]
    cards = {v: {tn: [p0] for tn in TASKS} for v in names}      # card controlling task tn at each checkpoint
    water = {v: [0.0] for v in names}                             # cumulative charged validation water (s)
    flights = {"both": [], "alt": []}
    info = {v: [] for v in names}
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
            ls_phis.append(phi_ls)
            fly = {"both": list(TASKS), "alt": [TASKS[(k - 1) % 2]]}
            new = {}
            for sch in {VARIANTS[v]["sched"] for v in names}:
                new[sch] = fly[sch]
                for tn in fly[sch]:
                    flights[sch].append(lab.fly(phi_ls, tn, seed, k))
            for v in names:
                vc = VARIANTS[v]
                fl = flights[vc["sched"]]
                water[v].append(water[v][-1] + sum(fsec[tn] for tn in new[vc["sched"]]))
                w0 = time.perf_counter()
                if vc["per_task"]:
                    rec = {}
                    for tn in TASKS:
                        ph, inf = lab.refit(phi_ls, [f for f in fl if f["task"] == tn], **FIX)
                        cards[v][tn].append(ph)
                        rec[tn] = inf
                else:
                    ph, rec = lab.refit(phi_ls, fl, **FIX)
                    for tn in TASKS:
                        cards[v][tn].append(ph)
                wall_fit += time.perf_counter() - w0
                info[v].append(rec)
            if os.environ.get("CLID_VERBOSE"):
                print(f"k={k} t={t:.0f} {pr.label} fit={wall_fit:.0f}s", flush=True)
    n = len(ts)
    # ---- regret: every distinct card, per task
    allp = list(ls_phis)
    index = {"ls": {tn: list(range(n)) for tn in TASKS}}
    for v in names:
        index[v] = {}
        for tn in TASKS:
            if not VARIANTS[v]["per_task"] and tn == "eight":
                index[v]["eight"] = index[v]["step"]
                continue
            index[v][tn] = list(range(len(allp), len(allp) + n))
            allp += cards[v][tn]
    w0 = time.perf_counter()
    reg = R.regret_q1(cell, allp, tasks=TASKS, recipes=CT.RECIPES)
    w_reg = time.perf_counter() - w0
    rk = {e: {tn: [float(reg[f"lqr@{tn}"][q]) for q in index[e][tn]] for tn in TASKS} for e in index}
    # ---- held-out step_b with the card that controls step
    hp = [allp[q] for q in sorted({q for e in index for q in index[e]["step"]})]
    hq = sorted({q for e in index for q in index[e]["step"]})
    he = held_eval(cell, hp)
    pos = {q: j for j, q in enumerate(hq)}
    held = {hn: {e: [he[hn]["rk"][pos[q]] for q in index[e]["step"]] for e in index} for hn in HELD}
    rf = SC.refs(cell, TASKS)
    pstar_proj = lab.aff.project(cell.phi_star)
    perr = {}
    for e in index:
        perr[e] = {}
        for tn in TASKS:
            ph = np.asarray([allp[q] for q in index[e][tn]])
            perr[e][tn] = dict(raw=float(np.sqrt(np.mean(((ph[-1] - cell.phi_star) / card.sd0) ** 2))),
                               proj=float(np.sqrt(np.mean(((lab.aff.project(ph[-1]) - pstar_proj) / card.sd0) ** 2))))
    res = dict(experiment="CLID-TASK", seed=seed, ts=ts, prims=prims, tasks=list(TASKS), variants={v: VARIANTS[v] for v in names},
               fix=FIX, lag_nominal=nom.tolist(), lag_truth=lab.aff.lag_truth, flight_charge_s=fsec, water=water, rk=rk,
               held=held, held_refs={hn: dict(J_raw=he[hn]["J_raw"], J_san=he[hn]["J_san"]) for hn in HELD}, refs=rf,
               perr_final=perr, phis={"ls": [np.asarray(p).tolist() for p in ls_phis]} |
               {f"{v}@{tn}": [np.asarray(p).tolist() for p in cards[v][tn]] for v in names for tn in TASKS},
               fit_info=info, wall_fit_s=wall_fit, wall_regret_s=w_reg, wall_s=time.time() - t_start)
    os.makedirs(out, exist_ok=True)
    json.dump(CT._jsonable(res), open(os.path.join(out, f"clidtask_s{seed}.json"), "w"))
    m = {f"final_{e}_{tn}": rk[e][tn][-1] for e in rk for tn in TASKS}
    return m | {"n_steps": float(n - 1), "wall_fit_s": wall_fit, "wall_s": time.time() - t_start}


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
    main()
