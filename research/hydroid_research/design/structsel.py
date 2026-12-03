"""STRUCT-SEL (D0053, D0054): choose the model structure by control-validated cost vs by held-out prediction.

Pre-registered plan: docs/experiments/STRUCT-SEL/analysis_plan_structsel.json (frozen before any run).

  python -m hydroid_research.design.structsel cells   --out /tmp/structsel/cells.json            # seeds 420-439
  python -m hydroid_research.design.structsel submit  --cells C --campaign hydroid-structsel-1 --est 1200 --mem-gb 3 [--go]
  python -m hydroid_research.design.structsel analyze --res RESULTS_DIR --exp docs/experiments/STRUCT-SEL
Cluster runner: python -m hydroid_research.design.structsel --job J --cells C --out DIR.

Per seed (T3 ROV, pool18x12): frozen protocol_ls data (p3t3.protocol_oedata); classes base / aug (+Y_uv, N_ur) /
base_linquad fitted by est.oe on the first 70 %; (a) lowest held-out smoother cost on the last 30 %; (b) lowest
measured cost of a short closed-loop LQR flight on the true vehicle in the pool (stop.validate.Validator, same
realisation for every class); true regret of every class (LQR, step + eight, vs M*_rich on T_eval).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

SEEDS = list(range(420, 440))
ARENA = "pool18x12"
CLASSES = ("base", "aug", "base_linquad")
TASKS = ("step", "eight")
EPS = 0.10
FRAC = 0.33                 # C4B frozen validation prefix
N_REP = 3
HYD = os.path.expanduser("~/hydroid")
EXP = os.path.join(HYD, "docs", "experiments", "STRUCT-SEL")


# ------------------------------------------------------------------------------------------------ card -> params
def card_params(fit, template, card, sanitize=True):
    """OE scale-free coordinates (C = M^-1 [Theta | kf, kr], identical thrusters) -> planning params dict.
    M_dd = kf_template / C[d, kf]; Theta_d = M_dd C[d, basis]; kr = kf_template * mean_d C[d, kr] / C[d, kf]."""
    from .. import planar as P
    from . import model as MD
    names, phi = fit["names"], np.asarray(fit["phi"], float)
    rows = "uvr"
    kf0 = float(np.mean(template["kf"]))
    p = {k: np.array(v, float, copy=True) for k, v in template.items()}
    Th = np.zeros((3, len(P.BASIS)))
    M = np.zeros((3, 3))
    ratio = []
    for d in range(3):
        c = {n.split(":", 1)[1]: x for n, x in zip(names, phi) if n.split(":", 1)[0] == rows[d]}
        ckf = c["kf"]
        M[d, d] = kf0 / ckf
        for b, x in c.items():
            if b in P.IDX:
                Th[d, P.IDX[b]] = M[d, d] * x
        ratio.append(c["kr"] / ckf)
    p["M"], p["Theta"] = M, Th
    p["kf"] = np.full_like(np.asarray(template["kf"], float), kf0)
    p["kr"] = np.full_like(np.asarray(template["kr"], float), kf0 * float(np.mean(ratio)))
    return MD.sanitize(card, p) if sanitize else p


# ------------------------------------------------------------------------------------------------ AUDIT (P3-T3 floors)
def project_shared(params, truth, spec, extra, template, card, sanitize):
    """A force-unit parameter dict -> scale-free shared-gain coordinates of the class (C = M^-1 Theta; kf, kr = the
    per-thruster means over M_dd, as mine.oracle_phi) -> planning params via card_params (the STRUCT-SEL path)."""
    from ..est import oe as OE
    o = OE.from_mine_spec(spec, extra)
    M, Th = params["M"], params["Theta"]
    K = Th.shape[1]
    C = np.hstack([np.linalg.inv(M) @ Th, np.zeros((3, 6))])
    kf, kr = float(np.mean(params["kf"])), float(np.mean(params["kr"]))
    for d in range(3):
        C[d, K + 2 * d], C[d, K + 2 * d + 1] = kf / M[d, d], kr / M[d, d]
    phi = np.concatenate([C[d, o.rows[d]] for d in range(3)])
    return card_params(dict(names=o.flat_names, phi=phi), template, card, sanitize=sanitize)


def run_audit(s, out):
    """AUDIT of the STRUCT-T3 identifier-class floors (orchestrator request; NOT part of the frozen STRUCT-SEL plan).
    Same models as p3t3.run_struct (M*_rich, base oracle_mask, augmented fit_ls n = 20000 bollard), plus each class
    projected to shared thruster gains (_proj) and projected + design.model.sanitize (_san); LQR + MPC, step + eight,
    Q1-F1B frozen hyperparameters, paired variant = seed (bench.q1_cell.eval_seedtruth)."""
    from .. import fit as F, planar as P, tasks as T
    from ..bench import q1_cell as QC
    from ..est import mine as MN
    from ..truth import t3_rov as T3
    from . import genprior as G, p3t3 as P3, run as R
    t0 = time.time()
    cell = R.Cell("rov", P3.ARENA, s, source=T3.SOURCE, truth=T3.TRUTH)
    TE = cell.T_eval
    nu, a, ph, nd = TE.truth_samples(20000, 0, None)
    p_aug, _ = F.fit_ls(P3.aug_view(cell.truth), nu, a, ph, nd, anchor="bollard")
    pv, _ = G.prior_vehicle("rov")
    spec = MN.make_spec(cell.truth, db=0.0, gamma=0.0)
    aug = {d_: [P.IDX[b]] for d_, b in P3.AUG_TERMS}
    models = {"oracle": cell.p_rich, "oracle_mask": cell.p_star, "oracle_mask_aug": p_aug}
    for nm, extra in (("oracle_mask", None), ("oracle_mask_aug", aug)):
        for suf, san in (("_proj", False), ("_san", True)):
            models[nm + suf] = project_shared(models[nm], cell.truth, spec, extra, pv.params, cell.card, san)
    QC.seed_models = lambda fam, ss, dirs=0: (cell.truth, TE, models)
    for tname in P3.SUITE:
        task = T.tasks_for(cell.truth)[tname]
        for recipe in ("lqr", "mpc"):
            cl = dict(truth="T3-rov", kind="eval_seedtruth", family="rov", task=tname, recipe=recipe,
                      hyper=P3.Q1_HYPER[tname][recipe], seeds=[s], dirs=0, models=list(models))
            info = dict(cell=cl, tag=f"eval_audit_s{s}_{tname}_{recipe}")
            QC.eval_seedtruth(cl, out, lambda m: print(m, flush=True), cell.truth, TE, task, tname, recipe, recipe,
                              1 if recipe == "mpc" else 3, info, time.time())
    gains = {k: dict(kf=np.asarray(v["kf"]).tolist(), kr=np.asarray(v["kr"]).tolist(),
                     M=np.diag(v["M"]).tolist()) for k, v in models.items()}
    json.dump(dict(seed=s, gains=gains), open(os.path.join(out, f"audit_s{s}.json"), "w"), indent=1, default=float)
    return dict(wall_s=time.time() - t0)


def analyze_audit(res_dir, out_path):
    import csv
    import glob
    from collections import defaultdict
    from ..bench import q1b_analyze as QA
    J, NF = defaultdict(dict), defaultdict(dict)
    for f in glob.glob(os.path.join(res_dir, "**", "eval_audit_*.csv"), recursive=True):
        for r in csv.DictReader(open(f)):
            J[(r["task"], r["recipe"], r["model"])][int(r["seed"])] = float(r["cost"])
            NF[(r["task"], r["recipe"], r["model"])][int(r["seed"])] = r["nonfinite"] == "True"
    fl = {}
    models = ("oracle_mask", "oracle_mask_proj", "oracle_mask_san", "oracle_mask_aug", "oracle_mask_aug_proj",
              "oracle_mask_aug_san")
    for t in ("step", "eight"):
        for rc in ("lqr", "mpc"):
            ko = (t, rc, "oracle")
            for m in models:
                km = (t, rc, m)
                if km not in J or ko not in J:
                    continue
                ss = sorted(set(J[km]) & set(J[ko]))
                a = np.array([J[km][i] for i in ss])
                b = np.array([J[ko][i] for i in ss])
                fin = np.isfinite(a) & ~np.array([NF[km][i] for i in ss])
                dd = (a[fin] - b[fin]) / b.mean()
                mean, lo, hi = QA.tci(dd) if fin.sum() > 1 else (np.nan, np.nan, np.nan)
                fl[f"{t}/{rc}/{m}"] = dict(n=len(ss), n_nonfinite=int((~fin).sum()), finite_mean=mean,
                                           finite_ci=[lo, hi],
                                           finite_median=float(np.median(dd)) if fin.any() else None,
                                           le_eps3=bool(fin.all() and mean <= QA.EPS / 3),
                                           per_seed={str(i): (float((J[km][i] - J[ko][i]) / b.mean())
                                                              if np.isfinite(J[km][i]) else None) for i in ss})
    res = dict(audit="AUDIT of STRUCT-T3 identifier-class floors (orchestrator request 2026-12-02; not part of the "
                     "frozen STRUCT-SEL plan)",
               variants={"raw": "models exactly as STRUCT-T3 (per-thruster kf/kr from fit_ls/fit_oracle, bollard)",
                         "_proj": "shared-gain projection: C = M^-1 Theta, kf/kr = per-thruster means over M_dd, back to "
                                  "planning params with the GEN prior kf as scale (structsel.card_params, no clamp)",
                         "_san": "_proj + design.model.sanitize (M_dd >= 0.5 M_RB, diagonal damping dissipative, "
                                 "kr >= 0.2 kr_card)"},
               reference="M* = cell.p_rich raw in every row (rich class, unchanged)", eps3=QA.EPS / 3, floors=fl)
    json.dump(res, open(out_path, "w"), indent=1, default=float)
    return res


# ------------------------------------------------------------------------------------------------ one seed
def run_seed(s, out, uv=False, budget=None):
    """``uv`` (REV-WAVES R1c): protocol_ls with combined surge + sway segments added (primitives.UV_DIRS);
    ``budget``: protocol water-time budget (default run.BUDGET = 900 s). Defaults reproduce STRUCT-SEL."""
    from .. import planar as P
    from ..est import adequacy as AD, mine as MN, oe as OE
    from ..stop import validate as VA
    from ..truth import t3_rov as T3
    from . import genprior as G, p3t3 as P3, q1regret as Q, run as R
    t0 = time.time()
    wall = {}
    from . import primitives as PRM
    PRM.UV_DIRS = bool(uv)
    R.Cell._libs.clear()
    cell = R.Cell("rov", ARENA, s, source=T3.SOURCE, truth=T3.TRUTH)
    h = dict(P3.PROTOCOL_H, uv=True) if uv else None
    d, spec, info = P3.protocol_oedata(cell, s, h=h, budget=budget)
    info = dict(info, uv=bool(uv), budget=budget or R.BUDGET)
    wall["data"] = time.time() - t0
    span = d.t[-1] - d.t[0]
    train = d.t < d.t[0] + 0.7 * span
    cal = ~train
    pv, _ = G.prior_vehicle("rov")
    phi0 = MN.oracle_phi(cell.truth, spec, pv.params)
    lq = OE.class_extras("linquad", "thr")
    aug = {d_: [P.IDX[b]] for d_, b in P3.AUG_TERMS}
    specs = {"base": OE.from_mine_spec(spec, None, label="base"),
             "aug": OE.from_mine_spec(spec, aug, label="aug"),
             "base_linquad": OE.from_mine_spec(spec, lq, label="base_linquad")}
    fits, errs = {}, {}
    t1 = time.time()
    fits["base"] = OE.fit_oe(d, specs["base"], phi0, noise=OE.Noise(), mask=train)
    for c in ("aug", "base_linquad"):
        prev = fits["base"]
        try:
            ph0 = OE.project_to_spec(prev["phi"], prev["names"], specs[c])
            fits[c] = OE.fit_oe(d, specs[c], ph0, noise=prev["noise"], mask=train, maxit=80,
                                iota0=prev["theta"][prev["prob"].pm.n:], delay_starts=(), warm=prev)
        except Exception as ex:                                     # noqa: BLE001 (pre-registered: class excluded)
            errs[c] = repr(ex)
    wall["fit"] = time.time() - t1
    t1 = time.time()
    nzA = fits["base"]["noise"]
    sms = {c: OE.smooth_frozen(fits[c], d, mask=cal, noise=nzA) for c in fits}
    held = {c: (float(sms[c]["cost"]) if sms[c] is not None else float("nan")) for c in fits}
    tests = {c: AD.predictive_test(sms["base"], sms[c]) for c in fits if c != "base"}
    wall["heldout"] = time.time() - t1
    params = {c: card_params(fits[c], pv.params, cell.card) for c in fits}
    # ---- pre-declared second analysis (analysis_plan_structsel_greedy.json): CFD-agnostic greedy forward selection
    t1 = time.time()
    try:
        greedy = greedy_select(cell, d, spec, fits["base"], train, cal, nzA, sms["base"], params["base"], pv, s)
    except Exception as ex:                                         # noqa: BLE001 (reported)
        greedy = dict(error=repr(ex))
    wall["greedy"] = time.time() - t1
    # true regret (LQR, step + eight, 3 variants, vs M*_rich on T_eval; C4B recipe) of every class + diagnostics
    t1 = time.time()
    ev = Q.RegretEval("rov", cell.truth, cell.p_rich, recipes=("lqr",), n_var=3, truth_obj=cell.T_eval, tasks=TASKS)
    gkeys = sorted(greedy.get("params", {}))
    names = list(fits) + ["prior", "oracle_mask"] + [f"g:{k}" for k in gkeys]
    plist = [params[c] for c in fits] + [{k: np.array(v, float) for k, v in pv.params.items()}, cell.p_star] + \
        [greedy["params"][k] for k in gkeys]
    rg = ev.regret(plist, ("lqr",))
    regret = {n: float(rg["lqr"][i]) for i, n in enumerate(names)}
    regret_task = {n: {t: float(rg[f"lqr@{t}"][i]) for t in TASKS} for i, n in enumerate(names)}
    wall["regret"] = time.time() - t1
    # validation flights on the pool truth: same realisations for every class (paired) + M* (diagnostic)
    t1 = time.time()
    V = VA.Validator(cell, tasks=TASKS)
    vnames = list(fits) + ["mstar"]
    vp = [params[c] for c in fits] + [cell.p_rich]
    seeds = [VA.val_seeds(s, 0, N_REP) for _ in vp]
    fl = V.fly(vp, seeds)
    val = {}
    for i, n in enumerate(vnames):
        val[n] = {}
        for t in TASKS:
            st, bad = fl[t]
            k = int(math.ceil(FRAC * st.shape[-1]))
            val[n][t] = dict(prefix=st[i, :, :k].mean(-1).tolist(), full=st[i].mean(-1).tolist(),
                             bad=bad[i].tolist())
    sec = {t: int(math.ceil(FRAC * len(V.tasks[t]["ref"]))) * 0.1 for t in TASKS}
    wall["validation"] = time.time() - t1
    if "params" in greedy:
        greedy["regret"] = {k: regret.pop(f"g:{k}") for k in gkeys}
        for k in gkeys:
            regret_task.pop(f"g:{k}")
        greedy.pop("params")
    res = dict(seed=s, classes=list(fits), greedy=greedy, errors=errs, info=info, heldout_cost=held, tests=tests, regret=regret,
               regret_task=regret_task, val=val, val_prefix_s=sec,
               phi={c: dict(zip(fits[c]["names"], np.asarray(fits[c]["phi"], float).tolist())) for c in fits},
               input={c: fits[c]["input"] for c in fits},
               theta_aug={f"{'XYN'[d_]}:{b}": float(params["aug"]["Theta"][d_, P.IDX[b]])
                          for d_, b in P3.AUG_TERMS} if "aug" in params else None,
               wall=wall, wall_s=time.time() - t0)
    json.dump(res, open(os.path.join(out, f"structsel_s{s}" + (f"_uv{int(info['budget'])}" if uv else "") + ".json"), "w"), indent=1, default=float)
    return dict(wall_s=res["wall_s"], **{f"wall_{k}": v for k, v in wall.items()})


# ------------------------------------------------------------------------------------------------ greedy (2nd analysis)
LIB = [(1, "uv"), (1, "vr"), (1, "|v|r"), (1, "|r|v"), (2, "ur"), (2, "vr"), (2, "|v|r"), (2, "|r|v")]
MAX_ADD = 3


def tkey(terms):
    return "base" if not terms else "+".join(sorted(f"{'XYN'[d]}_{b}" for d, b in terms))


def greedy_select(cell, d, spec, fit_base, train, cal, nzA, sm_base, p_base, pv, s):
    """Forward selection over LIB (Y/N second-order cross terms not in the identifier class), up to MAX_ADD terms,
    separately with step criterion a (held-out smoother cost) and b (validated cost: step prefix, rep 0, paired).
    Fits are cached by term set (warm start = the first parent that reached the set)."""
    from .. import planar as P
    from ..est import oe as OE
    from ..stop import validate as VA
    VS = VA.Validator(cell, tasks=("step",))
    vseed = VA.val_seeds(s, 0, 1)

    def vcost(plist):
        st, _ = VS.fly(plist, [vseed] * len(plist))["step"]
        k = int(math.ceil(FRAC * st.shape[-1]))
        return [float(st[i, 0, :k].mean()) for i in range(len(plist))]
    F = {(): fit_base}
    H = {(): float(sm_base["cost"])}
    PR = {(): p_base}
    VC = {(): vcost([p_base])[0]}
    err = {}
    n_flights = 1

    def fit_set(terms, parent):
        nonlocal n_flights
        if terms in F or terms in err:
            return
        extra = {}
        for dd, b in terms:
            extra.setdefault(dd, []).append(P.IDX[b])
        o = OE.from_mine_spec(spec, extra, label=tkey(terms))
        prev = F[parent]
        try:
            ph0 = OE.project_to_spec(prev["phi"], prev["names"], o)
            f = OE.fit_oe(d, o, ph0, noise=fit_base["noise"], mask=train, maxit=80,
                          iota0=prev["theta"][prev["prob"].pm.n:], delay_starts=(), warm=prev)
            sm = OE.smooth_frozen(f, d, mask=cal, noise=nzA)
            F[terms] = f
            H[terms] = float(sm["cost"]) if sm is not None else float("inf")
            PR[terms] = card_params(f, pv.params, cell.card)
        except Exception as ex:                                     # noqa: BLE001
            err[terms] = repr(ex)
    paths = {}
    for crit in ("a", "b"):
        cur, path = (), []
        for _ in range(MAX_ADD):
            cands = [tuple(sorted(cur + (t,))) for t in LIB if t not in cur]
            for c in cands:
                fit_set(c, cur)
            ok = [c for c in cands if c in F]
            if not ok:
                break
            if crit == "a":
                sc = {c: H[c] for c in ok}
            else:
                new = [c for c in ok if c not in VC]
                if new:
                    for c, v in zip(new, vcost([PR[c] for c in new])):
                        VC[c] = v
                    n_flights += len(new)
                sc = {c: VC[c] for c in ok}
            best = min(ok, key=lambda c: sc[c])
            cur_sc = H[cur] if crit == "a" else VC[cur]
            path.append(dict(step=len(path) + 1, scores={tkey(c): sc[c] for c in ok}, best=tkey(best),
                             current=cur_sc, accepted=bool(sc[best] < cur_sc)))
            if sc[best] >= cur_sc:
                break
            cur = best
        paths[crit] = dict(final=tkey(cur), terms=[f"{'XYN'[dd]}_{b}" for dd, b in cur], path=path)
    return dict(paths=paths, heldout={tkey(k): v for k, v in H.items()}, val={tkey(k): v for k, v in VC.items()},
                errors={tkey(k): v for k, v in err.items()}, n_fits=len(F) - 1, n_val_flights=n_flights,
                val_water_s_b=n_flights * (int(math.ceil(FRAC * len(VS.tasks["step"]["ref"]))) * 0.1 + 10.0),
                params={tkey(k): v for k, v in PR.items()})


# ------------------------------------------------------------------------------------------------ selection rules
def choose(r):
    cl = r["classes"]
    a = min(cl, key=lambda c: r["heldout_cost"][c] if np.isfinite(r["heldout_cost"][c]) else np.inf)
    fl = [c for c in cl if c != "base" and r["tests"][c]["flag"]]
    a2 = "base" if not fl else max(fl, key=lambda c: r["tests"][c].get("rel_gain", -np.inf))
    vb = {c: r["val"][c]["step"]["prefix"][0] for c in cl}
    b = min(cl, key=lambda c: vb[c])
    vb2 = {c: float(np.mean([np.mean(r["val"][c][t]["prefix"]) for t in TASKS])) for c in cl}
    b2 = min(cl, key=lambda c: vb2[c])
    orc = min(cl, key=lambda c: r["regret"][c])
    return dict(a_primary=a, a_secondary=a2, b_primary=b, b_secondary=b2, oracle=orc), vb, vb2


def _wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [p, max(0.0, c - h), min(1.0, c + h)]


def _boot(x, fn=np.mean, B=4000, seed=7):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    bs = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return [float(fn(x)), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def analyze(res_dir, exp, seeds=SEEDS):
    import glob
    from scipy import stats as SS
    runs = {}
    for f in glob.glob(os.path.join(res_dir, "**", "structsel_s*.json"), recursive=True):
        r = json.load(open(f))
        if r["seed"] in seeds:
            runs[r["seed"]] = r
    ss = sorted(runs)
    rules = ("a_primary", "a_secondary", "b_primary", "b_secondary", "oracle")
    picks, rows = {k: {} for k in rules}, []
    spear = []
    for s in ss:
        r = runs[s]
        ch, vb, vb2 = choose(r)
        for k in rules:
            picks[k][s] = ch[k]
        cl = r["classes"]
        if len(cl) >= 3:
            spear.append(float(SS.spearmanr([vb[c] for c in cl], [r["regret"][c] for c in cl])[0]))
        rows.append(dict(seed=s, **ch, **{f"regret_{c}": r["regret"][c] for c in cl},
                         **{f"heldout_{c}": r["heldout_cost"][c] for c in cl},
                         **{f"val_{c}": vb[c] for c in cl}, **{f"val2_{c}": vb2[c] for c in cl},
                         regret_prior=r["regret"]["prior"], regret_oracle_mask=r["regret"]["oracle_mask"],
                         val_mstar=r["val"]["mstar"]["step"]["prefix"][0],
                         flag_aug=r["tests"].get("aug", {}).get("flag"),
                         flag_linquad=r["tests"].get("base_linquad", {}).get("flag"),
                         n_classes=len(cl), errors=r["errors"]))
    reg = lambda k: np.array([runs[s]["regret"][picks[k][s]] for s in ss])
    n = len(ss)
    summ = {}
    for k in rules:
        x = reg(k)
        ready = int(np.sum(x <= EPS))
        summ[k] = dict(frac_ready=_wilson(ready, n), mean_regret=_boot(x), median_regret=_boot(x, np.median),
                       oracle_agreement=_wilson(int(sum(picks[k][s] == picks["oracle"][s] for s in ss)), n),
                       excess_over_oracle_mean=_boot(x - reg("oracle")),
                       picks={c: int(sum(picks[k][s] == c for s in ss)) for c in CLASSES})
    for c in CLASSES:
        x = np.array([runs[s]["regret"].get(c, np.nan) for s in ss])
        m = np.isfinite(x)
        summ[f"fixed_{c}"] = dict(n=int(m.sum()), frac_ready=_wilson(int(np.sum(x[m] <= EPS)), int(m.sum())),
                                  mean_regret=_boot(x[m]), median_regret=_boot(x[m], np.median))
    paired = {}
    for p1, p2 in (("b_primary", "a_primary"), ("b_primary", "a_secondary"), ("b_secondary", "a_primary")):
        dd = reg(p1) - reg(p2)
        paired[f"{p1}-{p2}"] = dict(mean=_boot(dd), median=_boot(dd, np.median),
                                    log1p_mean=_boot(np.log1p(reg(p1)) - np.log1p(reg(p2))),
                                    n_first_better=int(np.sum(dd < 0)), n_second_better=int(np.sum(dd > 0)),
                                    n_tie=int(np.sum(dd == 0)))
    pm = paired["b_primary-a_primary"]["mean"]
    c1 = summ["b_primary"]["frac_ready"][0] >= 0.70
    c2 = pm[2] < 0
    verdict = "SUCCEEDS" if (c1 and c2) else ("PARTIAL" if (c1 or c2) else "NOT SUPPORTED")
    water = dict(b_primary_s_per_seed=3 * (runs[ss[0]]["val_prefix_s"]["step"] + 10.0) if ss else None,
                 b_secondary_s_per_seed=3 * N_REP * sum(runs[ss[0]]["val_prefix_s"][t] + 10.0 for t in TASKS)
                 if ss else None,
                 protocol_water_s=[runs[s]["info"]["water_s"] for s in ss],
                 protocol_data_s=[runs[s]["info"]["data_s"] for s in ss])
    greedy = analyze_greedy(runs, ss)
    out = dict(n_seeds=n, seeds=ss, summary=summ, paired=paired, greedy=greedy,
               rule=dict(frac_ready_b=summ["b_primary"]["frac_ready"][0], c1_ready_ge_070=bool(c1),
                         mean_diff_ci=pm, c2_ci_below_0=bool(c2), verdict=verdict),
               water=water, spearman_val_regret_within_seed=dict(values=spear,
                                                                  median=float(np.median(spear)) if spear else None),
               rows=rows)
    json.dump(out, open(os.path.join(exp, "analysis_structsel.json"), "w"), indent=1, default=float)
    return out


def analyze_greedy(runs, ss):
    """analysis_plan_structsel_greedy.json (pre-declared second analysis)."""
    ok = [s for s in ss if "paths" in runs[s].get("greedy", {})]
    n = len(ok)
    out = dict(n_seeds=n, failed=[s for s in ss if s not in ok])
    if not n:
        return out
    R = {c: np.array([runs[s]["greedy"]["regret"][runs[s]["greedy"]["paths"][c]["final"]] for s in ok]) for c in "ab"}
    orc = np.array([min(runs[s]["greedy"]["regret"].values()) for s in ok])
    for c in "ab":
        T = [runs[s]["greedy"]["paths"][c]["terms"] for s in ok]
        out[c] = dict(frac_ready=_wilson(int(np.sum(R[c] <= EPS)), n), mean_regret=_boot(R[c]),
                      median_regret=_boot(R[c], np.median),
                      frac_Y_uv=_wilson(sum("Y_uv" in t for t in T), n), frac_N_ur=_wilson(sum("N_ur" in t for t in T), n),
                      frac_Y_uv_or_N_ur=_wilson(sum(("Y_uv" in t) or ("N_ur" in t) for t in T), n),
                      n_terms_mean=float(np.mean([len(t) for t in T])),
                      selections={str(s): runs[s]["greedy"]["paths"][c]["final"] for s in ok})
    dd = R["b"] - R["a"]
    out["paired_b_minus_a"] = dict(mean=_boot(dd), median=_boot(dd, np.median),
                                   n_b_better=int(np.sum(dd < 0)), n_a_better=int(np.sum(dd > 0)))
    out["oracle_any_fitted"] = dict(frac_ready=_wilson(int(np.sum(orc <= EPS)), n), mean_regret=_boot(orc))
    out["n_fits_mean"] = float(np.mean([runs[s]["greedy"]["n_fits"] for s in ok]))
    out["val_water_s_b_mean"] = float(np.mean([runs[s]["greedy"]["val_water_s_b"] for s in ok]))
    out["b_reads"] = ("finds Y_uv/N_ur-like terms" if out["b"]["frac_Y_uv_or_N_ur"][0] >= 0.70 else
                      "does not reliably find Y_uv/N_ur-like terms")
    return out


# ------------------------------------------------------------------------------------------------ cells / runner
def cells(out, seeds=SEEDS, audit_seeds=tuple(range(400, 420))):
    cs = [dict(kind="structsel", seed=int(s), tag=f"structsel_s{s}") for s in seeds] + \
        [dict(kind="audit", seed=int(s), tag=f"audit_s{s}") for s in audit_seeds]
    json.dump(cs, open(out, "w"), indent=1)
    return len(cs)


def run_job(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    n = os.environ.get("HYDROID_THREADS")
    if n:
        os.environ.setdefault("OMP_NUM_THREADS", n)
    raw = json.load(open(a.cells))
    cs = raw.get("jobs") if isinstance(raw, dict) else raw
    c = cs[a.job]
    os.makedirs(a.out, exist_ok=True)
    m = run_audit(int(c["seed"]), a.out) if c.get("kind") == "audit" else \
        run_seed(int(c["seed"]), a.out, uv=c.get("uv", False), budget=c.get("budget"))
    json.dump(m, open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps(m))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if any(x == "--job" or x.startswith("--job=") for x in argv):
        return run_job(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cells", "submit", "analyze", "one", "audit-one", "audit"])
    ap.add_argument("--out")
    ap.add_argument("--cells")
    ap.add_argument("--campaign")
    ap.add_argument("--est", type=int, default=1200)
    ap.add_argument("--mem-gb", type=float, default=3.0)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--res")
    ap.add_argument("--exp", default=EXP)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args(argv)
    if a.mode == "cells":
        print(cells(a.out))
    elif a.mode == "one":
        os.makedirs(a.out, exist_ok=True)
        print(json.dumps(run_seed(a.seed, a.out)))
    elif a.mode == "audit-one":
        os.makedirs(a.out, exist_ok=True)
        print(json.dumps(run_audit(a.seed, a.out)))
    elif a.mode == "audit":
        o = analyze_audit(a.res, a.out)
        print(json.dumps({k: {kk: v[kk] for kk in ("n_nonfinite", "finite_mean", "finite_ci")}
                          for k, v in o["floors"].items()}, indent=1, default=float))
    elif a.mode == "submit":
        from . import p3t3 as P3
        return P3.submit(a.cells, a.campaign, "hydroid_research.design.structsel", a.est, a.mem_gb, "hydroid STRUCT-SEL: control-validated vs prediction structure selection on T3 ROV + sanitize audit of STRUCT-T3 floors", a.go)
    else:
        o = analyze(a.res, a.exp)
        print(json.dumps(dict(rule=o["rule"], summary={k: {kk: vv for kk, vv in v.items() if kk != "picks"}
                                                       for k, v in o["summary"].items()}), indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
