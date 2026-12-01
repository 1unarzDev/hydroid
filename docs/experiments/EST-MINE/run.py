"""EST-MINE driver (log pathway in simulation; MVE-Q5 / H4 preparation).
  A  H4 grid: vehicles x profiles x richness, defects drawn at the D1/D2-measured rates; naive LS vs qualified
     all-usable LS vs qualified + Fisher-mined; error in the identifiable coordinates vs the oracle-data model;
     hold-out one-step and multi-step prediction on a clean held-out log.
  B  closed-loop bias of detector-missed segments + the excitation (Hausman/IV) test prototype.
  C  completion targets (interface for design-c2).
  D  real data: D2 manual cross-bag prediction (fit bag A, predict bag B and vice versa).
Run: cd ~/hydroid && OMP_NUM_THREADS=4 nice -n 15 ~/.cache/hydroid-venv/bin/python docs/experiments/EST-MINE/run.py [quick]
Waits whenever MemAvailable <= 2,000,000 kB."""
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from hydroid import fit as FIT, planar as P  # noqa: E402
from hydroid.data.schema import VehicleLog  # noqa: E402
from hydroid.data.t200 import T200Map  # noqa: E402
from hydroid.est import logsim as LS, mine as MN, qualify as Q, reparam as R  # noqa: E402

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
CACHE = Path.home() / ".cache/marine-runs/2026-12/hydroid/t4"
MEMLOG = []
SGW = 11          # SG window (samples at 50 Hz) for logsim ground truth


def memgate(tag, poll_s=30):
    waited = 0
    while True:
        kb = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1])
        if kb > 2_000_000:
            MEMLOG.append({"tag": tag, "kB": kb, "waited_s": waited})
            return
        print(f"MemAvailable {kb} kB at {tag}: waiting", flush=True)
        time.sleep(poll_s)
        waited += poll_s


def write_csv(name, rows):
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(HERE / name, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def closed_admission(spec, fq, rep, wq, lc, t):
    """Admit closed-loop-flagged segments only if the excitation (Hausman/IV) test does not detect feedback bias.
    Returns (weights, info)."""
    cl = [s for s in rep.segments if "closed_loop" in s["reasons"] and not (Q.HARD - {"closed_loop"}) & set(s["reasons"])]
    if not cl or "pilot" not in lc:
        return wq, {"n_closed": len(cl), "admitted": False, "p": None}
    wc = np.zeros(len(t))
    for s in cl:
        wc[(t >= s["t0"]) & (t < s["t1"])] = 1.0
    wc *= fq["ok"]
    if wc.sum() < 200:
        return wq, {"n_closed": len(cl), "admitted": False, "p": None}
    pil = lc.interp("pilot", "axes", t, hold=True)
    pv = [MN.hausman_iv(spec, fq, wc, pil, row=d)[2] for d in (0, 2)]
    adm = min(pv) > 0.05
    return (np.maximum(wq, wc) if adm else wq), {"n_closed": len(cl), "admitted": bool(adm), "p": float(min(pv))}


def evaluate(spec, fitres, ps, hold, bench):
    e = MN.phi_error(fitres["phi"], ps, spec)
    volt = np.interp(hold["sub_t"], hold["tc"], hold["volt"])
    os_ = MN.one_step_nrmse(spec, fitres["phi"], hold["sub_x"][:, 3:6], hold["sub_a"], volt, hold["sub_nudot"], bench)
    ms = MN.multi_step_nrmse(spec, fitres["phi"], hold, H=5.0, n_win=20 if QUICK else 40, bench=bench)
    return dict(phi_med=e["median_abs"], phi_rms=e["rms"], os_u=os_[0], os_v=os_[1], os_r=os_[2],
                ms_u=ms[0], ms_v=ms[1], ms_r=ms[2], os_mean=float(np.mean(os_)), ms_mean=float(np.mean(ms)))


# ----------------------------------------------------------------------------- A: H4 grid
def part_a():
    rows, comp = [], {}
    vehicles = ["rov", "cat", "torpedo"]
    profiles = [("transit", "intermediate"), ("station", "intermediate"), ("lawnmower", "intermediate"),
                ("manual", "novice"), ("manual", "intermediate"), ("manual", "expert")]
    rich = ["low", "med", "high"]
    seeds = [0] if QUICK else [0, 1]
    T = 300.0 if QUICK else 400.0
    for vn in vehicles:
        v = P.FAMILIES[vn]()
        spec = MN.make_spec(v, db=LS.DEADBAND[vn])
        po, _ = FIT.fit_oracle(v)
        ps = MN.oracle_phi(v, spec, po)
        _, hold = LS.simulate(v, "manual", "high", seed=999, T=300.0, skill="expert", defects=False, disturbance=0.0)
        tmap = LS.QuadMap(LS.DEADBAND[vn])
        rows.append(dict(vehicle=vn, method="oracle_floor", **evaluate(spec, dict(phi=ps), ps, hold, True)))
        for (prof, sk) in profiles:
            for rc in rich:
                for sd in seeds:
                    memgate(f"A {vn} {prof} {sk} {rc} {sd}")
                    seed = 1000 * vehicles.index(vn) + 100 * profiles.index((prof, sk)) + 10 * rich.index(rc) + sd
                    try:
                        log, tr = LS.simulate(v, prof, rc, seed=seed, T=T, skill=sk)
                    except FloatingPointError as ex:
                        rows.append(dict(vehicle=vn, profile=prof, skill=sk, richness=rc, seed=seed, error=str(ex)))
                        continue
                    rep = Q.qualify(log, tmap)
                    t = np.arange(log.t_span[0] + 2, log.t_span[1] - 2, 0.02)
                    lc = Q.corrected_log(log, rep.summary)
                    fq = MN.log_features(log, spec, t, rep, sg_win=SGW)
                    wq = rep.sample_weights(t) * fq["ok"]
                    wcl = np.zeros(len(t))                       # closed-loop-flagged segments (no other hard reason)
                    for s_ in rep.segments:
                        if "closed_loop" in s_["reasons"] and not (Q.HARD - {"closed_loop"}) & set(s_["reasons"]):
                            wcl[(t >= s_["t0"]) & (t < s_["t1"])] = 1.0
                    wq2 = np.maximum(wq, wcl * fq["ok"])
                    adm = {"admitted": None, "p": None}
                    fn_ = MN.log_features(log, spec, t, naive=True, sg_win=SGW)
                    base = dict(vehicle=vn, profile=prof, skill=sk, richness=rc, seed=seed,
                                usable_frac=rep.summary["usable_frac"], closed_true=float(tr["closed"].mean()),
                                closed_flag_frac=rep.summary["closed_loop_frac"], admitted_closed=adm["admitted"],
                                hausman_p=adm["p"], lag_scan=fq["lag"], offset_true=tr["defects"]["offset"],
                                offset_est=rep.summary["offset_onboard_vs_gt_s"], tether=tr["defects"]["tether"],
                                nan=tr["defects"]["nan"])
                    res = {}
                    res["naive"] = (MN.fit_rows(spec, fn_, fn_["ok"].astype(float)), False, 1.0)
                    for lab, w in (("qualified_open", wq), ("qualified_open+closed", wq2)):
                        if (w > 0).sum() > 10 * spec.p:
                            res[lab] = (MN.fit_rows(spec, fq, w), True, float((w > 0).mean()))
                    base["fallback_closed"] = "qualified_open" not in res
                    pool = "qualified_open" if "qualified_open" in res else "qualified_open+closed"
                    if pool in res:
                        wpool = wq if pool == "qualified_open" else wq2
                        segs_pool = rep.segments if pool == "qualified_open" else [
                            dict(s_, usable=True, weight=1.0) for s_ in rep.segments]
                        mi = MN.mine(spec, fq, wpool, segs_pool, res[pool][0])
                        if (mi["weights"] > 0).sum() > 10 * spec.p:
                            res["qualified_mined"] = (MN.fit_rows(spec, fq, mi["weights"]), True,
                                                      float((mi["weights"] > 0).mean()))
                            base["mined_segments"] = len(mi["selected"])
                            base["mined_of"] = mi["n_candidates"]
                            base["screened"] = len(mi["screened"])
                        if prof == "manual" and rc == "low" and sd == seeds[0] and sk == "intermediate":
                            tg = MN.completion_target(spec, res[pool][0], m=5)
                            comp[vn] = (spec, tg, ps)
                    for lab, (fr, bench, frac) in res.items():
                        ev = evaluate(spec, fr, ps, hold, bench)
                        rows.append(dict(base, method=lab, data_frac=frac, n=fr["n"], **ev))
                    print(vn, prof, sk, rc, sd, {k: round(r["phi_med"], 3) for k, r in
                                                 ((x["method"], x) for x in rows[-len(res):])}, flush=True)
    return rows, comp


# ----------------------------------------------------------------------------- B: closed-loop bias + test
def part_b():
    rows = []
    seeds = range(2) if QUICK else range(5)
    for vn in ("rov", "cat", "torpedo"):
        v = P.FAMILIES[vn]()
        spec = MN.make_spec(v, db=LS.DEADBAND[vn])
        po, _ = FIT.fit_oracle(v)
        ps = MN.oracle_phi(v, spec, po)
        tmap = LS.QuadMap(LS.DEADBAND[vn])
        acc = {k: [] for k in ("open", "open+missed", "open+allclosed")}
        tests = {"open": [], "missed": [], "detected": []}
        for sd in seeds:
            memgate(f"B {vn} {sd}")
            log, tr = LS.simulate(v, "manual", "high", seed=5000 + sd, T=400.0, skill="intermediate",
                                  closed_share=0.6, defects=dict(offset=0.0, bias=0.0, drain=0.02, sag=0.8,
                                                                 nan=False, tether=False, gt_gaps=1))
            rep = Q.qualify(log, tmap)
            t = np.arange(log.t_span[0] + 2, log.t_span[1] - 2, 0.02)
            fq = MN.log_features(log, spec, t, rep, sg_win=SGW)
            lc = Q.corrected_log(log, rep.summary)
            pil = lc.interp("pilot", "axes", t, hold=True)
            w_open, w_miss, w_det = (np.zeros(len(t)) for _ in range(3))
            n_seg = {"open": 0, "missed": 0, "detected": 0}
            for s in rep.segments:
                m = (t >= s["t0"]) & (t < s["t1"])
                mc = (tr["tc"] >= s["t0"]) & (tr["tc"] < s["t1"])
                cls = float(tr["closed"][mc].mean()) if mc.any() else 0.0
                other_hard = (Q.HARD - {"closed_loop"}) & set(s["reasons"])
                if other_hard or s["metrics"].get("gt_coverage", 1) < 0.5:
                    continue
                det = "closed_loop" in s["reasons"]
                if cls < 0.1 and not det:
                    w_open[m] = 1; n_seg["open"] += 1
                elif cls > 0.5 and not det:
                    w_miss[m] = 1; n_seg["missed"] += 1
                elif cls > 0.5 and det:
                    w_det[m] = 1; n_seg["detected"] += 1
            w_open, w_miss, w_det = w_open * fq["ok"], w_miss * fq["ok"], w_det * fq["ok"]
            combos = {"open": w_open, "open+missed": np.maximum(w_open, w_miss),
                      "open+allclosed": np.maximum.reduce([w_open, w_miss, w_det])}
            fits = {k: MN.fit_rows(spec, fq, w) for k, w in combos.items() if (w > 0).sum() > 10 * spec.p}
            for k, f in fits.items():
                acc[k].append(f["phi"])
            for lab, w in (("open", w_open), ("missed", w_miss), ("detected", w_det)):
                if (w > 0).sum() > 300:
                    tests[lab].append(min(MN.hausman_iv(spec, fq, w, pil, row=d)[2] for d in (0, 2)))
            rows.append(dict(vehicle=vn, seed=5000 + sd, kind="segments", **{f"n_{k}": n for k, n in n_seg.items()}))
        sc = MN.normaliser(ps, spec)
        ref = np.mean(acc["open"], 0) if acc["open"] else None
        for k, lst in acc.items():
            if not lst:
                continue
            ph = np.mean(lst, 0)
            e = MN.phi_error(ph, ps, spec)
            bias = float(np.sqrt(np.mean(((ph - ref) / sc) ** 2))) if ref is not None else np.nan
            rows.append(dict(vehicle=vn, kind="fit", data=k, n_logs=len(lst), phi_med=e["median_abs"], phi_rms=e["rms"],
                             bias_vs_open_rms=bias,
                             bias_max_coord=MN.ROWS and spec.flat_names[int(np.argmax(np.abs((ph - ref) / sc)))]
                             if ref is not None else ""))
        for lab, pv in tests.items():
            pv = np.array(pv)
            rows.append(dict(vehicle=vn, kind="hausman", data=lab, n_tests=len(pv),
                             reject_rate_5pct=float((pv < 0.05).mean()) if len(pv) else np.nan,
                             median_p=float(np.median(pv)) if len(pv) else np.nan))
        print("B", vn, [r for r in rows if r.get("vehicle") == vn and r["kind"] != "segments"], flush=True)
    return rows


# ----------------------------------------------------------------------------- D: real D2 cross-bag
def d2_blocks(path, tmap, naive):
    log = VehicleLog.load(path)
    rep = Q.qualify(log, tmap)
    t = np.arange(log.t_span[0] + 2, log.t_span[1] - 2, 0.02)
    if naive:
        (bx, by), _ = R.blocks_from_log(log, tmap, rep, naive=True)
        return log, rep, t, bx, by
    lc = Q.corrected_log(log, rep.summary)
    from hydroid.data.quality import gap_mask
    ok = ~gap_mask(log["gt_vel"].t, t, 0.1)
    ok &= ~(np.convolve((~ok).astype(float), np.ones(27), mode="same") > 0)
    lags = (rep.summary.get("lag_surge_s", 0.0) or 0.0, rep.summary.get("lag_yaw_s", 0.0) or 0.0)
    bx, by = R.surge_yaw_blocks(lc, tmap, t, rep.sample_weights(t) * ok, lags, smooth_f=True)
    return log, rep, t, bx, by


def predict_block(fit, b, w_eval):
    """One-step in the fitted (force) space: f_hat = Phi phi + Xi xi vs the command-derived f (NRMSE)."""
    X = np.column_stack([b.Phi, b.Xi])
    m = w_eval > 0
    e = X[m] @ fit["phi"] - b.f[m]
    return float(np.sqrt(np.mean(e ** 2)) / (np.std(b.f[m]) + 1e-12))


def multistep_block(fit, b, t, w_eval, H=5.0, n_win=60, seed=0):
    """Simulate v' = (f - phi_1 v - phi_2 v|v| - b)/phi_0 over H-s windows fully inside evaluable data."""
    rng = np.random.default_rng(seed)
    phi = fit["phi"]
    if phi[0] <= 0:
        return np.nan                                    # non-physical (negative/zero mass): unstable model
    dt = t[1] - t[0]
    nH = int(H / dt)
    vel = b.Phi[:, 1]
    sd = np.std(vel[w_eval > 0]) + 1e-12
    good = np.convolve((w_eval > 0).astype(float), np.ones(nH), mode="valid") >= nH
    starts = np.flatnonzero(good)
    if len(starts) == 0:
        return np.nan
    errs = []
    for i0 in rng.choice(starts, min(n_win, len(starts)), replace=False):
        x = vel[i0]
        sim = [x]
        for i in range(i0, i0 + nH - 1):
            acc = (b.f[i] - phi[1] * x - phi[2] * x * abs(x) - (phi[3] if len(phi) > 3 else 0)) / phi[0]
            x = x + dt * acc
            sim.append(x)
        errs.append(np.sqrt(np.mean((np.array(sim) - vel[i0:i0 + nH]) ** 2)) / sd)
    return float(np.median(errs))


def part_d():
    tmap = T200Map.from_xlsx(CACHE / "d2_marinarium/raw/repo/rosbags/T200/T200-Public-Performance-Data-10-20V-September-2019.xlsx")
    bags = {"A_1030": CACHE / "d2_marinarium/converted/rosbag2_2025_10_30-16_31_20.npz",
            "B_1106m": CACHE / "d2_marinarium/converted/rosbag2_2025_11_06-manual.npz"}
    data = {}
    for k, pth in bags.items():
        memgate(f"D load {k}")
        data[k] = {"q": d2_blocks(pth, tmap, False), "n": d2_blocks(pth, tmap, True)}
    rows = []
    for tr_k, te_k in (("A_1030", "B_1106m"), ("B_1106m", "A_1030")):
        memgate(f"D {tr_k}->{te_k}")
        logA, repA, tA, qx, qy = data[tr_k]["q"]
        _, _, _, nx, ny = data[tr_k]["n"]
        _, repB, tB, qxB, qyB = data[te_k]["q"]
        _, _, _, nxB, nyB = data[te_k]["n"]
        w_eval = qxB.w > 0                                     # same evaluation samples for every method
        fits = {"naive": (R.fit_scale_free(nx), R.fit_scale_free(ny), nxB, nyB),
                "qualified_all": (R.fit_scale_free(qx), R.fit_scale_free(qy), qxB, qyB)}
        # mining on bag A: Fisher score per qualified segment, joint surge+yaw information in phi coordinates
        segs = [s for s in repA.segments if s["usable"]]
        F_list, idx = [], []
        for s in segs:
            m = (tA >= s["t0"]) & (tA < s["t1"]) & (qx.w > 0)
            if m.sum() < 50:
                continue
            Xx = np.column_stack([qx.Phi[m], qx.Xi[m]])
            Xy = np.column_stack([qy.Phi[m], qy.Xi[m]])
            F = np.zeros((8, 8))
            F[:4, :4] = Xx.T @ Xx
            F[4:, 4:] = Xy.T @ Xy
            F_list.append(F)
            idx.append(m)
        fa = fits["qualified_all"]
        sc = np.abs(np.concatenate([fa[0]["phi"], fa[1]["phi"]])) + 1e-6
        Fz = [np.diag(sc) @ F @ np.diag(sc) / np.repeat([np.var(qx.f[qx.w > 0]), np.var(qy.f[qy.w > 0])], 4)[None, :]
              for F in F_list]
        Jf = lambda F: float(np.trace(np.linalg.pinv(F + 1e-9 * np.eye(8))))
        J_all = Jf(sum(Fz))
        sel, Fs = [], np.zeros((8, 8))
        rem = list(range(len(Fz)))
        while rem:
            g = [Jf(Fs) - Jf(Fs + Fz[i]) for i in rem]
            b_ = rem[int(np.argmax(g))]
            sel.append(b_); Fs = Fs + Fz[b_]; rem.remove(b_)
            if Jf(Fs) <= 1.25 * J_all:
                break
        wm = np.zeros(len(tA))
        for i in sel:
            wm[idx[i]] = qx.w[idx[i]]
        mx = R.Block("surge", qx.Phi, qx.f, qx.names, qx.Xi, qx.xi_names, wm)
        my = R.Block("yaw", qy.Phi, qy.f, qy.names, qy.Xi, qy.xi_names, wm)
        fits["qualified_mined"] = (R.fit_scale_free(mx), R.fit_scale_free(my), qxB, qyB)
        for lab, (fx, fy, bxB, byB) in fits.items():
            rows.append(dict(train=tr_k, test=te_k, method=lab, n_train=fx["n"],
                             mined_segments=len(sel) if lab == "qualified_mined" else "", of_segments=len(F_list),
                             os_surge=predict_block(fx, bxB, w_eval), os_yaw=predict_block(fy, byB, w_eval),
                             ms_surge=multistep_block(fx, bxB, tB, w_eval), ms_yaw=multistep_block(fy, byB, tB, w_eval),
                             **{f"phi_{n}": v for n, v in zip(fx["names"], fx["phi"])},
                             **{f"phi_{n}": v for n, v in zip(fy["names"], fy["phi"])}))
        print("D", tr_k, te_k, [(r["method"], round(r["os_surge"], 3), round(r["ms_surge"], 3), round(r["os_yaw"], 3),
                                 round(r["ms_yaw"], 3)) for r in rows[-3:]], flush=True)
    return rows


def main():
    t0 = time.time()
    memgate("start")
    rows_a, comp = part_a()
    write_csv("h4_grid.csv", rows_a)
    rows_b = part_b()
    write_csv("closed_loop_bias.csv", rows_b)
    ctarg = {}
    for vn, (spec, tg, ps) in comp.items():
        (HERE / f"completion_{vn}.json").write_text(tg.to_json())
        # sanity: rank two candidate manoeuvres by completion gain
        v = P.FAMILIES[vn]()
        cands = {}
        for nm, prof, sk in (("sprint_surge", "transit", "intermediate"), ("manual_spins", "manual", "novice"),
                             ("station", "station", "intermediate")):
            _, trc = LS.simulate(v, prof, "high", seed=777, T=60.0, skill=sk, defects=False)
            volt = np.interp(trc["sub_t"], trc["tc"], trc["volt"])
            F = MN.candidate_information(spec, trc["sub_x"][:, 3:6], trc["sub_a"], volt, tg.sigma)
            cands[nm] = MN.completion_gain(tg, F)
        ctarg[vn] = {"top_dir_var": tg.dir_var.tolist(),
                     "top_dir_loadings": [[f"{tg.directions[j, i]:+.2f}*{tg.names[j]}" for j in
                                           np.argsort(-np.abs(tg.directions[:, i]))[:3]] for i in range(len(tg.dir_var))],
                     "candidate_gain_60s": cands}
    rows_d = part_d()
    write_csv("d2_crossbag.csv", rows_d)
    json.dump({"quick": QUICK, "sg_window": SGW, "seconds": time.time() - t0, "completion": ctarg,
               "defect_model": LS.DEFECT_MODEL, "memlog": MEMLOG}, open(HERE / "diagnostics.json", "w"), indent=1,
              default=str)
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
