"""OE-ABL (owner priority 5, 2026-12-02): one-at-a-time ablation of the OE-SS output-error fit on F1b, plus OE on T3.

Pre-registered plan: docs/experiments/OE-ABL/analysis_plan.json (committed alone before any non-DEV run).

Block F1b. Per (arm, seed): the CORE-TTR protocol_ls stream (est.core_ttr.run_design loop: same cell, arm, arm seed,
rng draw order, water-time accounting, ls posterior) on F1b ROV seeds 620-631, 900 s. OE (OE-SS config: Case P
velocity u, v, r outputs, hydroid_research.est.oe_ss.problem_cls) is refitted from scratch on all motion segments so far at
the OE checkpoint grid (last completion <= 300, 450, 600, 750, 900 s); ls at every completion. Arms change ONE
factor of the OE-SS config:
  base      OE-SS config (seg_s 1.0 s, nk 4 knots, prior x1, delay + lag estimated)
  h_short   seg_s 0.1 s (one measurement interval: one-step-ahead prediction error with continuity), nk 1
  h_long    seg_s 3.0 s (multi-step simulation horizon 3 s), nk 12 (knot spacing kept at 0.25 s)
  p_x0.1    prior precision x 0.1 (cov x 10)
  p_x10     prior precision x 10 (cov / 10)
  p_off     no prior (ML); the prior-mean multi-start kept as a user start
  io_fixed  delay and actuator lag fixed at the true values (truth vehicle delay_s, lag), not estimated
Block T3. Per seed 440-459: the T3-LS protocol_ls / 900 s run (hydroid_research.design.t3ls.run_cell loop, unchanged), base
OE-SS config fitted once on all motion segments at the end of the budget, projected with the bollard observations,
regret by the T3-LS recipe (to_params + RegretEval); LS base recomputed (must equal stored T3-LS).

  python -m hydroid_research.est.oe_abl pilot --arm base --seed 0 --max-steps 5        (DEV)
  python -m hydroid_research.est.oe_abl cells --out C
  cluster runner: --job J --cells C --out D
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

from . import core_ttr as CT
from . import oe_ss as SS

F1B_SEEDS = list(range(620, 632))
T3_SEEDS = list(range(440, 460))
GRID = (300.0, 450.0, 600.0, 750.0, 900.0)
B = 900.0
ARMS = {
    "base": dict(),
    "h_short": dict(seg_s=0.1, nk=1),
    "h_long": dict(seg_s=3.0, nk=12),
    "p_x0.1": dict(prior_w=0.1),
    "p_x10": dict(prior_w=10.0),
    "p_off": dict(prior_off=True),
    "io_fixed": dict(fixed_io=True),
}


def _jsonable(x):
    return CT._jsonable(x)


def oe_fit_arm(om, segs, seed, cfg):
    """OE-SS fit with one factor changed. Returns (m_sf, cov_sf, wall, info)."""
    log, iv = SS.segments_log_vel(segs, seed)
    tv, V = log.meta["_vel"]
    struct, prior = om.struct, om.prior
    kw = dict(oe_kw=dict(problem_cls=SS.problem_cls(tv, V)))
    if "seg_s" in cfg:
        kw["seg_s"] = cfg["seg_s"]
        kw["oe_kw"]["nk"] = cfg["nk"]
    if "prior_w" in cfg:
        prior = om.EC.GaussianPrior(om.prior.names, om.prior.mean, cov=om.prior.cov / cfg["prior_w"])
    if cfg.get("prior_off"):
        prior = None
        kw["starts"] = ["nominal", tuple(float(v) for v in om.prior.mean)]   # tuple: "x in starts" must not hit an array
    if cfg.get("fixed_io"):
        struct = dataclasses.replace(struct, lag="fixed", delay="fixed")
    t0 = time.perf_counter()
    res = om.EC.estimate(log, struct, prior=prior, method="oe", qualify=False, mask=CT._mask_fn(iv), **kw)
    w = time.perf_counter() - t0
    info = dict(chosen=res.starts["chosen"], nll=res.starts["nll"], delay_s=res.input.get("delay_s"),
                tau_s=res.input.get("tau_s"), noise_meas=res.disturbance.get("meas"))
    return np.asarray(res.mean), np.asarray(res.covs["fim"]), w, info


def stream_f1b(seed, max_steps=None):
    """The CORE-TTR protocol_ls loop (est.core_ttr.run_design without the OE arm): per completion k the time, the
    motion segments so far, the bollard observations so far and the ls / ee means."""
    from ..design import run as R, baselines as BL
    from .design_adapter import CorePosterior, patched_design
    from ..design import primitives as PR, info as I
    name = "protocol_ls"
    cell = R.Cell("rov", CT.ARENA, int(seed), source="gen", truth="F1b")
    cell.suite = list(CT.SUITE)
    card, lib = cell.card, cell.lib
    arm = BL.make_arm(name, cell.truth, card, CT.H_FROZEN[name])
    posts = {"ls": CorePosterior(card, "ls"), "ee": CorePosterior(card, "core")}
    own = "ls" if getattr(arm, "estimator", "core") == "ls" else "ee"
    lat = R.L_DEC if arm.adaptive else 0.0
    arm_seed = [cell.seed, R.FAM_ID["rov"], R.ARENA_ID[CT.ARENA], R.ARM_ID.get(arm.name, __import__("zlib").crc32(arm.name.encode()) % 100000)]
    ctx = dict(card=card, lib=lib, post=posts[own], v_anchor=cell.truth, budget=R.BUDGET, prior_pred=cell.prior_pred[lat],
               latency=lat, arm_seed=arm_seed + [2], w_params=cell.w_params, cell=cell)
    rng = np.random.default_rng(arm_seed + [1])
    ctx["rng"] = rng
    segs, direct = [], []
    steps = [dict(k=0, t=0.0, prim="", m=0, nd=0, ls=posts["ls"].mean(), ee=posts["ee"].mean())]
    with patched_design():
        arm.prepare(ctx)
        t, k = 0.0, 0
        while True:
            i = arm.choose(ctx, R.BUDGET - t)
            if i is None or (max_steps is not None and k >= max_steps):
                break
            k += 1
            pr = lib.prims[i]
            if pr.bollard:
                idx = I.kr_index(card)
                vals = [cell.truth.params["kr"][card.free_names[j][1]] * (1 + PR.BOLLARD_SD * rng.normal()) for j in idx]
                sds = [PR.BOLLARD_SD * abs(vv) for vv in vals]
                for e in ("ls", "ee"):
                    posts[e].add_direct(idx, vals, sds)
                direct.append((list(idx), list(vals), list(sds)))
                used = I.bollard_cost(card)
            else:
                st = pr.extra.get("start", np.zeros(2))
                ex = cell.T_exec.execute(pr.cmds, pr.psi0, rng, start_sd=PR.START_SD, start=st)
                for e in ("ls", "ee"):
                    R.arm_credit(dict(ctx, post=posts[e]), pr.cmds, ex)
                xs = ex["xs"]
                segs.append(dict(step=k, cmds=np.asarray(pr.cmds, float), xs=xs, x0=np.asarray(ex["x0"], float),
                                 nu=np.asarray(ex["nu"], float)))
                spd = float(np.hypot(xs[-1, 3], xs[-1, 4]))
                used = (PR.setup_time(pr, card.v.speeds) + pr.duration +
                        PR.reset_time(card, xs[-1, :2], xs[-1, 2], spd, lib.a_brake, card.v.speeds))
            t += lat + used
            steps.append(dict(k=k, t=t, prim=pr.label, m=len(segs), nd=len(direct), ls=posts["ls"].mean(),
                              ee=posts["ee"].mean()))
    return cell, segs, direct, steps


def grid_steps(steps):
    ts = np.array([s["t"] for s in steps])
    return [int(np.max(np.flatnonzero(ts <= g + 1e-9))) for g in GRID]


def run_f1b(c, out, max_steps=None):
    arm, seed = c["arm"], int(c["seed"])
    cfg = ARMS[arm]
    tag = f"f1b_{arm}_s{seed}"
    t0 = time.time()
    cell, segs, direct, steps = stream_f1b(seed, max_steps)
    card = cell.card
    om = CT.OEModel(cell)
    ks = grid_steps(steps) if max_steps is None else sorted(set(range(1, len(steps))))
    ck_path = os.path.join(out, f"oe_ckpt_{tag}.json")
    ck = json.load(open(ck_path)) if os.path.exists(ck_path) else {}
    oe_phi, oe_info, fits, last = {}, [], {}, None
    for k in sorted(set(ks)):
        st = steps[k]
        m = st["m"]
        dr = direct[:st["nd"]]
        if m == 0:
            oe_phi[k] = om.prior_only(dr)
            oe_info.append(dict(k=k, kind="prior+bollard"))
            continue
        key = str(m)
        if key not in fits:
            if key in ck:
                fits[key] = (np.array(ck[key]["m"]), np.array(ck[key]["cov"]), ck[key]["wall"], ck[key]["info"])
            else:
                try:
                    fits[key] = oe_fit_arm(om, segs[:m], seed, cfg)
                except Exception as exn:              # noqa: BLE001  (pre-registered: carry the previous estimate)
                    prev = last if last is not None else (om.prior.mean, om.prior.cov)
                    fits[key] = (prev[0], prev[1], float("nan"), dict(error=repr(exn)[:300]))
                f = fits[key]
                ck[key] = dict(m=np.asarray(f[0]).tolist(), cov=np.asarray(f[1]).tolist(), wall=f[2], info=_jsonable(f[3]))
                json.dump(ck, open(ck_path, "w"))
            f = fits[key]
            oe_info.append(dict(k=k, m=m, kind="oe", wall_s=f[2], **_jsonable(f[3])))
            print(f"  {tag} k={k} m={m} oe wall {f[2]:.1f}s {f[3].get('chosen', f[3].get('error'))}", flush=True)
        last = fits[key][:2]
        oe_phi[k] = om.project(fits[key][0], fits[key][1], dr, st["ee"])
    from ..design import run as R
    n = len(steps)
    plist = [steps[j]["ls"] for j in range(n)] + [oe_phi[k] for k in sorted(oe_phi)]
    reg = R.regret_q1(cell, plist, tasks=tuple(CT.SUITE), recipes=CT.RECIPES)
    perr = lambda p: float(np.sqrt(np.mean(((np.asarray(p) - cell.phi_star) / card.sd0) ** 2)))
    ls = [dict(k=j, t=float(steps[j]["t"]), lqr=float(reg["lqr"][j]), perr=perr(steps[j]["ls"])) for j in range(n)]
    oe = [dict(k=k, t=float(steps[k]["t"]), lqr=float(reg["lqr"][n + q]), perr=perr(oe_phi[k]))
          for q, k in enumerate(sorted(oe_phi))]
    res = dict(block="f1b", arm=arm, cfg=cfg, seed=seed, truth="F1b", design="protocol_ls", h=CT.H_FROZEN["protocol_ls"],
               ts=[float(s["t"]) for s in steps], prims=[s["prim"] for s in steps], grid=list(GRID), grid_k=ks,
               ls=ls, oe=oe, oe_info=oe_info, phi_oe={str(k): np.asarray(v).tolist() for k, v in oe_phi.items()},
               wall_s=time.time() - t0)
    json.dump(_jsonable(res), open(os.path.join(out, f"{tag}.json"), "w"))
    return dict(final_oe=oe[-1]["lqr"], final_ls=ls[[r["k"] for r in ls].index(ks[-1])]["lqr"] if max_steps is None else ls[-1]["lqr"],
                perr_oe=oe[-1]["perr"], n_steps=float(n - 1), wall_s=res["wall_s"])


def run_t3(c, out):
    """T3-LS protocol_ls / 900 s run (t3ls.run_cell loop) + OE-SS base fit at the end of the budget."""
    from ..design import t3ls as T3L
    from ..truth import t3_rov as T3
    from ..design import baselines as BL, model as M, p3t3 as P3, primitives as PRM, q1regret as Q, run as R, sim as S
    s = int(c["seed"])
    t0 = time.time()
    PRM.UV_DIRS = False
    R.Cell._libs.clear()
    cell = R.Cell("rov", T3L.ARENA, s, source=T3.SOURCE, truth=T3.TRUTH)
    card = cell.card
    arm = BL.make_arm("protocol_ls", cell.truth, card, dict(P3.PROTOCOL_H))
    ls = M.PlainLSPosterior(card)
    segs, direct, own, k = [], [], {}, [0]
    base_cls = M.PlainLSPosterior

    class Tap(base_cls):
        def __init__(self, c_):
            super().__init__(c_)
            own["post"] = self

        def add_direct(self, i_, vals, sds):
            super().add_direct(i_, vals, sds)
            ls.add_direct(i_, vals, sds)
            k[0] += 1
            direct.append((list(i_), list(vals), list(sds)))
    orig_credit = R.arm_credit

    def credit(ctx, cmds, ex):
        orig_credit(ctx, cmds, ex)
        cm = np.asarray(cmds, float)
        Af, bf, *_ = S.rows(ctx["v_anchor"], card, ex["nu"], ex["nudot"], cm, eiv=False)
        ls.add_rows(Af, bf, M.row_weights(card, len(ex["nu"])), None, M.extra_cols(card, ex["nu"]))
        k[0] += 1
        segs.append(dict(step=k[0], cmds=cm, xs=np.asarray(ex["xs"], float), x0=np.asarray(ex["x0"], float),
                         nu=np.asarray(ex["nu"], float)))
    M.PlainLSPosterior, R.arm_credit = Tap, credit
    try:
        log, _, _ = R.run_arm(cell, arm, B)
    finally:
        M.PlainLSPosterior, R.arm_credit = base_cls, orig_credit
    om = CT.OEModel(cell)
    ck_path = os.path.join(out, f"oe_ckpt_t3_s{s}.json")
    if os.path.exists(ck_path):
        d = json.load(open(ck_path))
        m_sf, cov_sf, w, info = np.array(d["m"]), np.array(d["cov"]), d["wall"], d["info"]
    else:
        try:
            m_sf, cov_sf, w, info = oe_fit_arm(om, segs, s, ARMS["base"])
        except Exception as exn:                       # noqa: BLE001  (no earlier fit: prior)
            m_sf, cov_sf, w, info = om.prior.mean, om.prior.cov, float("nan"), dict(error=repr(exn)[:300])
        json.dump(_jsonable(dict(m=m_sf, cov=cov_sf, wall=w, info=info)), open(ck_path, "w"))
    phi_ls = ls.mean()
    phi_oe = om.project(m_sf, cov_sf, direct, phi_ls)
    ev = Q.RegretEval("rov", cell.truth, cell.p_rich, recipes=("lqr",), n_var=3, truth_obj=cell.T_eval, tasks=T3L.TASKS)
    rg = ev.regret([T3L.to_params(cell, phi_ls), T3L.to_params(cell, phi_oe)], ("lqr",))
    perr = lambda p: float(np.sqrt(np.mean(((np.asarray(p) - cell.phi_star) / card.sd0) ** 2)))
    res = dict(block="t3", seed=s, truth_tier="T3", design="protocol_ls", budget=B, n_steps=len(log) - 1,
               n_motion=len(segs), water_s=float(log[-1]["t"]), final_ls=float(rg["lqr"][0]), final_oe=float(rg["lqr"][1]),
               perr_ls=perr(phi_ls), perr_oe=perr(phi_oe), oe_info=_jsonable(dict(info, wall_s=w)),
               phi_ls=np.asarray(phi_ls).tolist(), phi_oe=np.asarray(phi_oe).tolist(), wall_s=time.time() - t0)
    json.dump(_jsonable(res), open(os.path.join(out, f"t3_s{s}.json"), "w"))
    return dict(final_ls=res["final_ls"], final_oe=res["final_oe"], perr_oe=res["perr_oe"], wall_s=res["wall_s"])


def analyze(res_dir, t3ls_runs):
    """Pre-registered analysis (docs/experiments/OE-ABL/analysis_plan.json)."""
    import glob
    boot = CT._boot
    F, T = {}, {}
    for f in glob.glob(os.path.join(res_dir, "**", "f1b_*_s*.json"), recursive=True):
        d = json.load(open(f)); F.setdefault(d["arm"], {})[d["seed"]] = d
    for f in glob.glob(os.path.join(res_dir, "**", "t3_s*.json"), recursive=True):
        d = json.load(open(f)); T[d["seed"]] = d
    arms = [a for a in ARMS if a in F]
    ref_arm = "base" if "base" in F else arms[0]
    seeds = sorted(F[ref_arm])                       # ls reference seeds (the stream is the same for every arm)
    missing = {a: sorted(set(F1B_SEEDS) - set(F.get(a, {}))) for a in ARMS}
    n = len(seeds)
    # ls identical across arms (same stream)
    ls_gap = 0.0
    for a in arms:
        for s in F[a]:
            if s not in F[ref_arm]:
                continue
            x, ref = [r["lqr"] for r in F[a][s]["ls"]], [r["lqr"] for r in F[ref_arm][s]["ls"]]
            ls_gap = max(ls_gap, float(np.max(np.abs(np.subtract(x, ref)))) if len(x) == len(ref) else np.inf)

    def ls_series(s, grid_only):
        d = F[ref_arm][s]
        ks = set(d["grid_k"])
        return [r for r in d["ls"] if r["t"] <= B + 1e-9 and (not grid_only or r["k"] in ks)]

    def oe_series(a, s):
        return [r for r in F[a][s]["oe"] if r["t"] <= B + 1e-9]
    arr = {}                                          # E -> seed -> (final regret, perr900, {eps: ready})
    for E in ["ls_grid", "ls_all"] + arms:
        ss = seeds if E.startswith("ls") else sorted(F[E])
        arr[E] = {}
        for s in ss:
            rr = ls_series(s, E == "ls_grid") if E.startswith("ls") else oe_series(E, s)
            arr[E][s] = (rr[-1]["lqr"], rr[-1]["perr"], {e: float(any(r["lqr"] <= e for r in rr)) for e in (0.1, 0.2)})

    def vec(E, ss):
        return (np.array([arr[E][s][0] for s in ss]), np.array([arr[E][s][1] for s in ss]),
                {e: np.array([arr[E][s][2][e] for s in ss]) for e in (0.1, 0.2)})
    per = {}
    for E in arr:
        ss = sorted(arr[E]); m = len(ss)
        fr, pe, rd = vec(E, ss)
        per[E] = dict(n=m, seeds=ss, final_regret=dict(mean=float(fr.mean()), median=float(np.median(fr)), ci_mean=boot(lambda ii: fr[ii].mean(), m)),
                      perr900=dict(median=float(np.median(pe)), ci_median=boot(lambda ii: np.median(pe[ii]), m)),
                      **{f"p_ready_eps{e}": dict(p=float(rd[e].mean()), ci=boot(lambda ii: rd[e][ii].mean(), m))
                         for e in (0.1, 0.2)})
        if E in F:
            infos = [o for s in ss for o in F[E][s]["oe_info"] if o.get("kind") == "oe"]
            w = np.array([o["wall_s"] for o in infos if o.get("wall_s") is not None], float)
            w = w[np.isfinite(w)]
            ch = {}
            for o in infos:
                ch[str(o.get("chosen"))] = ch.get(str(o.get("chosen")), 0) + 1
            dl = [o["delay_s"] for o in infos if o.get("delay_s") is not None]
            ta = [np.mean(o["tau_s"]) for o in infos if o.get("tau_s")]
            nm = np.array([o["noise_meas"][:3] for o in infos if o.get("noise_meas")], float)
            per[E]["diag"] = dict(n_fits=len(infos), failures=sum(1 for o in infos if "error" in o),
                                  errors=[o["error"] for o in infos if "error" in o][:5],
                                  wall_median=float(np.median(w)) if len(w) else None,
                                  wall_p90=float(np.percentile(w, 90)) if len(w) else None, chosen=ch,
                                  delay_median=float(np.median(dl)) if dl else None, tau_median=float(np.median(ta)) if ta else None,
                                  noise_meas_median=np.median(nm, 0).tolist() if len(nm) else None)
    pair = {}
    for a in arms:
        for b in (["base"] if a != "base" else []) + ["ls_grid"]:
            if b not in arr:
                continue
            ss = sorted(set(arr[a]) & set(arr[b])); m = len(ss)
            xa, pa, ra_ = vec(a, ss)
            xb, pb, rb_ = vec(b, ss)
            d = dict(n=m, final_regret_diff_mean=float((xa - xb).mean()), final_regret_diff_ci=boot(lambda ii: (xa[ii] - xb[ii]).mean(), m),
                     perr_median_diff=float(np.median(pa) - np.median(pb)),
                     perr_median_diff_ci=boot(lambda ii: np.median(pa[ii]) - np.median(pb[ii]), m),
                     n_seeds_regret_lower=int(np.sum(xa < xb)), n_seeds_perr_lower=int(np.sum(pa < pb)))
            for e in (0.1, 0.2):
                ra, rb = ra_[e], rb_[e]
                d[f"p_ready_diff_eps{e}"] = float((ra - rb).mean())
                d[f"p_ready_diff_eps{e}_ci"] = boot(lambda ii: (ra[ii] - rb[ii]).mean(), m)
            pair[f"{a}-{b}"] = d
    ls_hi = per["ls_grid"]["final_regret"]["ci_mean"][1]
    ls_pm = per["ls_grid"]["perr900"]["median"]
    rule = {}
    for a in arms:
        rule[a] = dict(regret_rescue=bool(per[a]["final_regret"]["mean"] <= ls_hi),
                       perr_rescue=bool(per[a]["perr900"]["median"] < ls_pm),
                       material_effect=(a != "base" and not (pair[f"{a}-base"]["final_regret_diff_ci"][0] <= 0 <= pair[f"{a}-base"]["final_regret_diff_ci"][1])))
    rescued = [a for a in arms if a != "base" and (rule[a]["regret_rescue"] or rule[a]["perr_rescue"])]
    out = dict(seeds=seeds, n=n, missing=missing, ls_max_absdiff_across_arms=ls_gap, per=per, paired=pair,
               rule=dict(ls_final_regret_ci_upper=ls_hi, ls_perr_median=ls_pm, per_arm=rule,
                         answer=rescued or "none", material=[a for a in arms if rule[a]["material_effect"]]))
    # T3 block
    if T:
        ts_ = sorted(T)
        stored = {}
        for s in ts_:
            p = os.path.join(t3ls_runs, f"t3ls_s{s}_protocol_ls900.json")
            if os.path.exists(p):
                stored[s] = json.load(open(p))["final"]["ls/base"]
        ss = [s for s in ts_ if s in stored]
        m = len(ss)
        lo, ls_ = np.array([T[s]["final_oe"] for s in ss]), np.array([stored[s] for s in ss])
        lr = np.array([T[s]["final_ls"] for s in ss])
        po, pl = np.array([T[s]["perr_oe"] for s in ss]), np.array([T[s]["perr_ls"] for s in ss])
        out["t3"] = dict(seeds=ss, n=m, missing=sorted(set(T3_SEEDS) - set(ss)),
                         ls_recompute_max_absdiff=float(np.max(np.abs(lr - ls_))),
                         oe=dict(mean=float(lo.mean()), median=float(np.median(lo)), ci_mean=boot(lambda ii: lo[ii].mean(), m),
                                 p_ready_eps0_1=float(np.mean(lo <= 0.1)), p_ready_eps0_2=float(np.mean(lo <= 0.2)),
                                 perr_median=float(np.median(po))),
                         ls_stored=dict(mean=float(ls_.mean()), median=float(np.median(ls_)), ci_mean=boot(lambda ii: ls_[ii].mean(), m),
                                        p_ready_eps0_1=float(np.mean(ls_ <= 0.1)), p_ready_eps0_2=float(np.mean(ls_ <= 0.2)),
                                        perr_median=float(np.median(pl))),
                         oe_minus_ls=dict(mean=float((lo - ls_).mean()), ci=boot(lambda ii: (lo[ii] - ls_[ii]).mean(), m),
                                          n_oe_better=int(np.sum(lo < ls_))),
                         oe_failures=sum(1 for s in ss if "error" in T[s]["oe_info"]),
                         oe_wall_median=float(np.nanmedian([T[s]["oe_info"].get("wall_s", np.nan) for s in ss])),
                         chosen={c: sum(1 for s in ss if T[s]["oe_info"].get("chosen") == c) for c in ("ee", "prior", "nominal")})
    return out


def make_cells(out):
    cells = [dict(block="f1b", arm=a, seed=s, est=1800 if a.startswith("h_") else 900) for a in ARMS for s in F1B_SEEDS]
    cells += [dict(block="t3", seed=s, est=900) for s in T3_SEEDS]
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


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
    m = run_f1b(c, a.out) if c["block"] == "f1b" else run_t3(c, a.out)
    json.dump({k: float(v) for k, v in m.items() if np.isfinite(v)}, open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps(m))


def cli():
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="cmd", required=True)
    p = s.add_parser("cells"); p.add_argument("--out", required=True)
    p = s.add_parser("pilot"); p.add_argument("--arm", default="base"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=None); p.add_argument("--out", default="/tmp/oeabl_pilot")
    p.add_argument("--t3", action="store_true")
    p = s.add_parser("analyze"); p.add_argument("--results", required=True); p.add_argument("--out", required=True)
    p.add_argument("--t3ls", default=os.path.expanduser("~/hydroid/docs/experiments/T3-LS/runs"))
    a = ap.parse_args()
    if a.cmd == "cells":
        print(make_cells(a.out))
    elif a.cmd == "analyze":
        o = analyze(a.results, a.t3ls)
        json.dump(_jsonable(o), open(a.out, "w"), indent=1)
        print(json.dumps(_jsonable(o["rule"]), indent=1))
    else:
        os.makedirs(a.out, exist_ok=True)
        t0 = time.time()
        r = run_t3(dict(seed=a.seed), a.out) if a.t3 else run_f1b(dict(arm=a.arm, seed=a.seed), a.out, a.max_steps)
        print(r, time.time() - t0)


if __name__ == "__main__":
    if "--job" in sys.argv:
        main()
    else:
        cli()
