"""EST-OE driver: output-error / disturbance-state estimation without DVL, model-form UQ, structure adequacy,
closed-loop detection with known controller structure, D2 cross-bag.

  p1 <veh>          item 1: EE (gt velocity, EST-MINE pipeline) vs EE (pose-derived velocity, SG window tuned) vs OE
                    (pose/heading/gyro only) [+ OE with the input model frozen at the EE lag scan] on the EST-MINE grid
                    subset (manual novice/intermediate/expert + transit, richness med, seeds sd 0,1,2; sd 0,1 = the
                    EST-MINE logs), EST-MINE hold-out metrics.
  p23 <veh> <tier>  items 2+3: tier in (Theta in the identifier mask, no actuator lag), mis (logsim off-mask coupling,
                    no actuator lag), out (coupling + out-of-library u^2 sway force / yaw moment + true actuator lag);
                    coloured disturbance 3 % in all tiers. Structure classes mask / lin / linquad fitted on the first
                    70 % of a 400-s manual log; calibration on the last 30 % (frozen-parameter smoother); coverage on an
                    independent 300-s log (truth velocities, true initial state). Adequacy tests on the same fits.
  p4                item 4: heading-PID closed-loop detector on EST-MINE part-B logs (seeds 5000-5004) + bias impact,
                    + real D2 manual / stabilized bags.
  p5                item 5: D2 cross-bag OE (+ UQ) vs EST-MINE d2_crossbag.csv.
  merge             summary csvs, diagnostics.json, provenance.json.
Run: cd ~/hydroid && OMP_NUM_THREADS=4 JAX_PLATFORMS=cpu nice -n 15 ~/.cache/hydroid-venv/bin/python \
     docs/experiments/EST-OE/run.py <part> [...]. Waits while MemAvailable <= 2,000,000 kB."""
import copy
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from hydroid import fit as FIT, planar as P  # noqa: E402
from hydroid.est import adequacy as AD, cldetect as CL, logsim as LS, mine as MN, oe as OE, qualify as Q  # noqa
from hydroid.est import uq as UQ  # noqa: E402

PARTS = HERE / "parts"
PARTS.mkdir(exist_ok=True)
VEH = ["rov", "cat", "torpedo"]
MEMLOG = []
SGW = 11
NOISE_LOGSIM = OE.Noise()                     # pose 2 mm, heading 3 mrad, gyro 5 mrad/s (injected; see derive_nodvl)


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


def write_csv(path, rows):
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def jdump(path, obj):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def estmine():
    s = importlib.util.spec_from_file_location("estmine_run", ROOT / "docs/experiments/EST-MINE/run.py")
    m = importlib.util.module_from_spec(s)
    argv = sys.argv
    sys.argv = [argv[0]]
    s.loader.exec_module(m)
    sys.argv = argv
    return m


def evaluate(spec, phi, ps, hold):
    e = MN.phi_error(phi, ps, spec)
    volt = np.interp(hold["sub_t"], hold["tc"], hold["volt"])
    os_ = MN.one_step_nrmse(spec, phi, hold["sub_x"][:, 3:6], hold["sub_a"], volt, hold["sub_nudot"], True)
    ms = MN.multi_step_nrmse(spec, phi, hold, H=5.0, n_win=40, bench=True)
    return dict(phi_med=e["median_abs"], phi_rms=e["rms"], os_u=os_[0], os_v=os_[1], os_r=os_[2],
                ms_u=ms[0], ms_v=ms[1], ms_r=ms[2], os_mean=float(np.mean(os_)), ms_mean=float(np.mean(ms)))


def ee_pos_fit(log, spec, tmap, t, seed, win):
    lnd = OE.derive_nodvl_log(log, win=win, seed=seed)
    rep = Q.qualify(lnd, tmap)
    f = MN.log_features(lnd, spec, t, rep, sg_win=SGW)
    return lnd, rep, f


# ============================================================================= item 1
def part1(vn):
    profiles = [("transit", "intermediate"), ("station", "intermediate"), ("lawnmower", "intermediate"),
                ("manual", "novice"), ("manual", "intermediate"), ("manual", "expert")]      # EST-MINE index order
    use = [("manual", "novice"), ("manual", "intermediate"), ("manual", "expert"), ("transit", "intermediate")]
    rich = ["low", "med", "high"]
    v = P.FAMILIES[vn]()
    spec = MN.make_spec(v, db=LS.DEADBAND[vn])
    po, _ = FIT.fit_oracle(v)
    ps = MN.oracle_phi(v, spec, po)
    _, hold = LS.simulate(v, "manual", "high", seed=999, T=300.0, skill="expert", defects=False, disturbance=0.0)
    tmap = LS.QuadMap(LS.DEADBAND[vn])
    o = OE.from_mine_spec(spec)
    rows = [dict(vehicle=vn, method="oracle_floor", **evaluate(spec, ps, ps, hold))]
    for prof, sk in use:
        for sd in (0, 1, 2):
            memgate(f"p1 {vn} {prof} {sk} {sd}")
            seed = 1000 * VEH.index(vn) + 100 * profiles.index((prof, sk)) + 10 * rich.index("med") + sd
            base = dict(vehicle=vn, profile=prof, skill=sk, richness="med", seed=seed, sd=sd)
            try:
                log, tr = LS.simulate(v, prof, "med", seed=seed, T=400.0, skill=sk)
            except FloatingPointError as ex:
                rows.append(dict(base, error=str(ex)))
                continue
            t = np.arange(log.t_span[0] + 2, log.t_span[1] - 2, 0.02)
            # EE with gt velocity (EST-MINE qualified pipeline; the pool falls back to open+closed as in EST-MINE)
            t0 = time.time()
            rep = Q.qualify(log, tmap)
            fq = MN.log_features(log, spec, t, rep, sg_win=SGW)
            wq = rep.sample_weights(t) * fq["ok"]
            wcl = np.zeros(len(t))
            for s_ in rep.segments:
                if "closed_loop" in s_["reasons"] and not (Q.HARD - {"closed_loop"}) & set(s_["reasons"]):
                    wcl[(t >= s_["t0"]) & (t < s_["t1"])] = 1.0
            pool_closed = not ((wq > 0).sum() > 10 * spec.p)
            w = np.maximum(wq, wcl * fq["ok"]) if pool_closed else wq
            fe = MN.fit_rows(spec, fq, w)
            rows.append(dict(base, method="ee_gtvel", pool="open+closed" if pool_closed else "open",
                             wall_s=time.time() - t0, data_frac=float((w > 0).mean()), **evaluate(spec, fe["phi"], ps, hold)))
            # EE with pose-derived velocity, three SG windows (selection on dev logs in merge)
            keep = {}
            for win in (11, 25, 51):
                t0 = time.time()
                lnd, repn, fn = ee_pos_fit(log, spec, tmap, t, seed, win)
                wn = repn.sample_weights(t) * fn["ok"]
                wcln = np.zeros(len(t))
                for s_ in repn.segments:
                    if "closed_loop" in s_["reasons"] and not (Q.HARD - {"closed_loop"}) & set(s_["reasons"]):
                        wcln[(t >= s_["t0"]) & (t < s_["t1"])] = 1.0
                pc = not ((wn > 0).sum() > 10 * spec.p)
                wn2 = np.maximum(wn, wcln * fn["ok"]) if pc else wn
                fp = MN.fit_rows(spec, fn, wn2)
                rows.append(dict(base, method=f"ee_pos_w{win}", pool="open+closed" if pc else "open",
                                 wall_s=time.time() - t0, lag=fn["lag"], **evaluate(spec, fp["phi"], ps, hold)))
                keep[win] = (lnd, repn, fn, fp, pc)
            # OE on the w25 no-DVL log (qualification, init and lag from it); same pool rule
            lnd, repn, fn, fp, pc = keep[25]
            tg = np.arange(lnd.t_span[0] + 2, lnd.t_span[1] - 2, 0.025)
            wgt = repn.sample_weights(tg)
            if pc:
                for s_ in repn.segments:
                    if "closed_loop" in s_["reasons"] and not (Q.HARD - {"closed_loop"}) & set(s_["reasons"]):
                        wgt[(tg >= s_["t0"]) & (tg < s_["t1"])] = 1.0
            d = OE.oe_data_logsim(lnd, spec, repn, fn["lag"], weights=wgt)
            nz = OE.Noise(sw=np.maximum(np.array(fp["sigma"]) * 0.5, 1e-3))
            for lab, kw in (("oe", {}), ("oe_fixed_input", dict(est_input=False))):
                t0 = time.time()
                try:
                    res = OE.fit_oe(d, o, fp["phi"], noise=nz, **kw)
                except Exception as ex:                                       # noqa: BLE001
                    rows.append(dict(base, method=lab, error=repr(ex)))
                    continue
                ev = evaluate(spec, res["phi"], ps, hold)
                sd_ = np.sqrt(np.maximum(np.diag(res["cov"]), 1e-300))
                z = (res["phi"] - ps) / sd_
                rows.append(dict(base, method=lab, pool="open+closed" if pc else "open", wall_s=time.time() - t0,
                                 iters=res["iters"], n_seg=res["prob"].S, delay=res["input"].get("delay_s"),
                                 tau=(res["input"].get("tau_s") or [None])[0], true_delay=v.delay_s,
                                 true_lag=float(np.mean(v.params["lag"])), offset_true=tr["defects"]["offset"],
                                 z_absmed_vs_oracle=float(np.median(np.abs(z))), **ev))
            print("p1", vn, prof, sk, sd, [(r["method"], round(r.get("phi_med", np.nan), 3), round(r.get("ms_mean", np.nan), 3))
                                          for r in rows[-6:]], flush=True)
            write_csv(PARTS / f"p1_{vn}.csv", rows)
    write_csv(PARTS / f"p1_{vn}.csv", rows)


# ============================================================================= items 2 + 3
def tier_params(v, tier):
    p = copy.deepcopy(v.params)
    th = p["Theta"].copy()
    if tier == "in":
        th[~v.mask] = 0.0
    if tier in ("in", "mis"):
        p["lag"] = np.full_like(np.asarray(p["lag"], float), 1e-4)
    if tier == "out":                                                    # out-of-library u^2 terms (5 % authority)
        U = v.speeds["pool"]
        if v.kind == "thr":
            Ymax = float(np.abs(p["B"][1]) @ p["kf"])
            Nmax = float(np.abs(p["B"][2]) @ p["kf"])
        else:
            Ymax = abs(p["Gd"][1]) * U * U * 0.35
            Nmax = abs(p["Gd"][2]) * U * U * 0.35
        th[1, P.IDX["uu"]] += 0.05 * Ymax / U ** 2
        th[2, P.IDX["uu"]] += 0.05 * Nmax / U ** 2
    p["Theta"] = th
    return p


def truth_X(tr, t):
    return np.column_stack([np.interp(t, tr["sub_t"], tr["sub_x"][:, j]) for j in range(6)])


def part23(vn, tier, seeds=(0, 1, 2, 3, 4)):
    v = P.FAMILIES[vn]()
    spec = MN.make_spec(v, db=LS.DEADBAND[vn])
    tmap = LS.QuadMap(LS.DEADBAND[vn])
    tp = tier_params(v, tier)
    phi_true = MN.oracle_phi(v, spec, tp)
    classes = ["mask", "lin", "linquad"]
    H = {"1s": 1.0, "2.5s": 2.5, "5s": 5.0}
    rows, adq = [], []
    for sd in seeds:
        memgate(f"p23 {vn} {tier} {sd}")
        seed = 20000 + 100 * VEH.index(vn) + sd
        t_run = time.time()
        log, tr = LS.simulate(v, "manual", "med", seed=seed, T=400.0, skill="intermediate", defects=False,
                              truth_params=tp, disturbance=0.03)
        logT, trT = LS.simulate(v, "manual", "med", seed=seed + 50, T=300.0, skill="intermediate", defects=False,
                                truth_params=tp, disturbance=0.03)
        t = np.arange(log.t_span[0] + 2, log.t_span[1] - 2, 0.02)
        lnd, rep, fn = ee_pos_fit(log, spec, tmap, t, seed, 25)
        fp = MN.fit_rows(spec, fn, rep.sample_weights(t) * fn["ok"])
        d = OE.oe_data_logsim(lnd, spec, rep, fn["lag"])
        span = d.t[-1] - d.t[0]
        train = d.t < d.t[0] + 0.7 * span
        cal = ~train
        nz = OE.Noise(sw=np.maximum(np.array(fp["sigma"]) * 0.5, 1e-3))
        fits = {}
        for c in classes:
            oc = OE.from_mine_spec(spec, OE.class_extras(c, spec.kind), label=c)
            if c == "mask":
                fits[c] = OE.fit_oe(d, oc, fp["phi"], noise=nz, mask=train)
            else:
                ph0 = OE.project_to_spec(fits["mask"]["phi"], fits["mask"]["names"], oc)
                fits[c] = OE.fit_oe(d, oc, ph0, noise=fits["mask"]["noise"], mask=train,
                                    iota0=fits["mask"]["theta"][fits["mask"]["prob"].pm.n:], delay_starts=())
        # calibration split: frozen-parameter smoothers with the mask fit's noise model (common)
        nzA = fits["mask"]["noise"]
        sms = {c: OE.smooth_frozen(fits[c], d, mask=cal, noise=nzA) for c in classes}
        costs = [sms[c]["cost"] if sms[c] is not None else np.inf for c in classes]
        wts = UQ.pseudo_bma(costs)
        # adequacy tests (item 3)
        ds = AD.disturbance_score(fits["mask"])
        pt_lq = AD.predictive_test(sms["mask"], sms["linquad"])
        pt_l = AD.predictive_test(sms["mask"], sms["lin"])
        adq.append(dict(vehicle=vn, tier=tier, seed=seed, dist_p=ds["p"], dist_flag=ds["flag"],
                        dist_p_rows=str(np.round(ds["p_rows"], 4).tolist()),
                        pred_p_linquad=pt_lq["p"], pred_flag_linquad=pt_lq["flag"], pred_relgain_linquad=pt_lq.get("rel_gain"),
                        pred_p_lin=pt_l["p"], pred_flag_lin=pt_l["flag"],
                        any_flag=bool(ds["flag"] or pt_lq["flag"] or pt_l["flag"]),
                        w_mask=wts[0], w_lin=wts[1], w_linquad=wts[2]))
        # windows
        dT = OE.oe_data_logsim(OE.derive_nodvl_log(logT, seed=seed + 50), spec, rep, fits["mask"]["input"]["delay_s"],
                               weights=np.ones(len(np.arange(logT.t_span[0] + 2, logT.t_span[1] - 2, 0.025))))
        L = int(round(5.0 / d.dt))
        hidx = [int(round(h / d.dt)) for h in H.values()]
        stT = UQ.window_starts(dT, L, int(round(2.0 / d.dt)))
        XT = truth_X(trT, dT.t)
        X0T, YT = XT[stT], np.stack([XT[s:s + L + 1, 3:6] for s in stT])
        stC, X0C, YC = UQ.smoother_windows(sms["mask"], d, L, int(round(2.0 / d.dt)))
        scale = YT.reshape(-1, 3).std(0) + 1e-9
        rng = np.random.default_rng(seed)
        drawsT, drawsC, drawsT0 = {}, {}, None
        for c in classes:
            drawsT[c] = UQ.predictive_draws(fits[c], dT, stT, L, X0T, 200, rng, True, True)
            drawsC[c] = UQ.predictive_draws(fits[c], d, stC, L, X0C, 200, rng, True, True)
        drawsT0 = UQ.predictive_draws(fits["mask"], dT, stT, L, X0T, 200, rng, True, False)
        mixT = UQ.mixture([drawsT[c] for c in classes], wts, 300, rng)
        mixC = UQ.mixture([drawsC[c] for c in classes], wts, 300, rng)
        meth = {}
        meth["param_only"] = UQ.band(drawsT0)
        meth["param_process"] = UQ.band(drawsT["mask"])
        qA = UQ.conformal_q(*UQ.band(drawsC["mask"]), YC, hidx)
        meth["param_process+conformal"] = UQ.apply_conformal(*meth["param_process"], qA)
        meth["ensemble"] = UQ.band(mixT)
        qE = UQ.conformal_q(*UQ.band(mixC), YC, hidx)
        meth["ensemble+conformal"] = UQ.apply_conformal(*meth["ensemble"], qE)
        # point prediction error of each class (median draw) on the test windows
        for c in classes:
            med = np.median(drawsT[c], 0)
            meth_err = np.sqrt(np.mean((med[:, 1:] - YT[:, 1:]) ** 2, axis=(0, 1))) / scale
            rows.append(dict(vehicle=vn, tier=tier, seed=seed, kind="point", cls=c,
                             nrmse_u=meth_err[0], nrmse_v=meth_err[1], nrmse_r=meth_err[2],
                             phi_err_vs_truth_mask=MN.phi_error(OE.project_to_spec(fits[c]["phi"], fits[c]["names"],
                                                                                    OE.from_mine_spec(spec)), phi_true, spec)["median_abs"]
                             if c == "mask" else np.nan, weight=wts[classes.index(c)], wall_s=fits[c]["wall_s"]))
        for m, (lo, hi) in meth.items():
            cv = UQ.coverage(lo, hi, YT, hidx)
            wd = UQ.width(lo, hi, hidx, scale)
            r = dict(vehicle=vn, tier=tier, seed=seed, kind="coverage", method=m, n_test=len(stT), n_cal=len(stC))
            for (hn, _), h in zip(H.items(), hidx):
                r[f"cov_{hn}"] = cv[h]
                r[f"width_{hn}"] = wd[h]
            r["cov_mean"] = float(np.mean(list(cv.values())))
            rows.append(r)
        # parametric coverage of phi (well-specified tier only: truth phi known in the class)
        zf = (fits["mask"]["phi"] - phi_true) / np.sqrt(np.maximum(np.diag(fits["mask"]["cov"]), 1e-300))
        rows.append(dict(vehicle=vn, tier=tier, seed=seed, kind="phi_z", cov95_phi=float(np.mean(np.abs(zf) < 1.96)),
                         z_absmed=float(np.median(np.abs(zf))), n_coord=len(zf)))
        print("p23", vn, tier, sd, "w", np.round(wts, 3), "adq", adq[-1]["dist_p"], adq[-1]["pred_p_linquad"],
              {m: round(r_["cov_mean"], 3) for m, r_ in ((x["method"], x) for x in rows if x.get("kind") == "coverage"
                                                         and x["seed"] == seed)}, round(time.time() - t_run, 1), flush=True)
        write_csv(PARTS / f"p23_{vn}_{tier}.csv", rows)
        write_csv(PARTS / f"p23adq_{vn}_{tier}.csv", adq)


# ============================================================================= item 4
class D2Spec:
    kind = "thr"

    def __init__(self, log, tmap):
        from hydroid.data.t200 import allocation_matrix
        self.Bm = allocation_matrix(log.meta["thrusters"])
        self.tmap = tmap


def part4():
    EM = estmine()
    rows, segrows = [], []
    for vn in VEH:
        v = P.FAMILIES[vn]()
        spec = MN.make_spec(v, db=LS.DEADBAND[vn])
        tmap = LS.QuadMap(LS.DEADBAND[vn])
        po, _ = FIT.fit_oracle(v)
        ps = MN.oracle_phi(v, spec, po)
        acc = {k: [] for k in ("open", "open+missed_qualify", "open+missed_pid", "open+allclosed")}
        cnt = {"open_flag": 0, "open_n": 0, "cl_flag": 0, "cl_n": 0, "cl_qual": 0, "open_qual": 0, "cl_toofew": 0}
        for sd in range(5):
            memgate(f"p4 {vn} {sd}")
            log, tr = LS.simulate(v, "manual", "high", seed=5000 + sd, T=400.0, skill="intermediate", closed_share=0.6,
                                  defects=dict(offset=0.0, bias=0.0, drain=0.02, sag=0.8, nan=False, tether=False, gt_gaps=1))
            lnd = OE.derive_nodvl_log(log, seed=5000 + sd)           # detector uses pose-derived speed only
            rep = Q.qualify(log, tmap)
            lc = Q.corrected_log(log, rep.summary)
            lcn = Q.corrected_log(lnd, rep.summary)
            t = np.arange(log.t_span[0] + 2, log.t_span[1] - 2, 0.02)
            fq = MN.log_features(log, spec, t, rep, sg_win=SGW)
            fe = MN.fit_rows(spec, fq, rep.sample_weights(t) * fq["ok"] + 0.0)
            rho = 1.0
            if spec.kind == "thr":
                nm = spec.flat_names
                rho = float(fe["phi"][nm.index("r:kr")] / fe["phi"][nm.index("r:kf")])
            velf = lambda tt, L_=lcn: L_.interp("gt_vel", "lin_body", tt)[:, 0]
            res = CL.detect(lc, spec, rep.segments, rho=rho, vel_fn=velf)
            w_open, w_mq, w_mp, w_all = (np.zeros(len(t)) for _ in range(4))
            for s, o in zip(rep.segments, res):
                m = (t >= s["t0"]) & (t < s["t1"])
                mc = (tr["tc"] >= s["t0"]) & (tr["tc"] < s["t1"])
                cls = float(tr["closed"][mc].mean()) if mc.any() else 0.0
                other_hard = (Q.HARD - {"closed_loop"}) & set(s["reasons"])
                if other_hard or s["metrics"].get("gt_coverage", 1) < 0.5:
                    continue
                qd = "closed_loop" in s["reasons"]
                lab = "open" if cls < 0.1 else ("closed" if cls > 0.5 else "mixed")
                segrows.append(dict(vehicle=vn, seed=5000 + sd, t0=s["t0"], closed_share=cls, label=lab, qualify_flag=qd,
                                    pid_flag=o["flag"], p=o.get("p"), r2_partial=o.get("r2_partial"),
                                    r2_partial_generic=o.get("r2_partial_generic"), bic_pid=o.get("bic_pid"),
                                    bic_generic=o.get("bic_generic"), bic_open=o.get("bic_open"), reason=o.get("reason", ""),
                                    n=o.get("n")))
                if lab == "open":
                    cnt["open_n"] += 1; cnt["open_flag"] += o["flag"]; cnt["open_qual"] += qd
                    w_open[m] = 1
                elif lab == "closed":
                    cnt["cl_n"] += 1; cnt["cl_flag"] += o["flag"]; cnt["cl_qual"] += qd
                    cnt["cl_toofew"] += o.get("reason") == "too_few_unsaturated"
                    w_all[m] = 1
                    if not qd:
                        w_mq[m] = 1
                    if not (qd or o["flag"]):
                        w_mp[m] = 1
            ok = fq["ok"]
            for k, w in (("open", w_open), ("open+missed_qualify", np.maximum(w_open, w_mq)),
                         ("open+missed_pid", np.maximum(w_open, w_mp)), ("open+allclosed", np.maximum(w_open, w_all))):
                w = w * ok
                if (w > 0).sum() > 10 * spec.p:
                    acc[k].append(MN.fit_rows(spec, fq, w)["phi"])
        sc = MN.normaliser(ps, spec)
        ref = np.mean(acc["open"], 0)
        r = dict(vehicle=vn, kind="detection", assisted_n=cnt["cl_n"], pid_detect=cnt["cl_flag"] / max(cnt["cl_n"], 1),
                 qualify_detect=cnt["cl_qual"] / max(cnt["cl_n"], 1), open_n=cnt["open_n"],
                 pid_false_alarm=cnt["open_flag"] / max(cnt["open_n"], 1),
                 qualify_false_alarm=cnt["open_qual"] / max(cnt["open_n"], 1),
                 assisted_too_saturated=cnt["cl_toofew"] / max(cnt["cl_n"], 1))
        for k, lst in acc.items():
            if lst:
                ph = np.mean(lst, 0)
                r[f"bias_{k}"] = float(np.sqrt(np.mean(((ph - ref) / sc) ** 2)))
                r[f"phi_med_{k}"] = MN.phi_error(ph, ps, spec)["median_abs"]
        rows.append(r)
        print("p4", r, flush=True)
    # real data: D2 manual (expected open at command level) and stabilized (PX4 attitude loop) bags
    from hydroid.data.schema import VehicleLog
    from hydroid.data.t200 import T200Map, body_wrench
    tmap = T200Map.from_xlsx(EM.CACHE / "d2_marinarium/raw/repo/rosbags/T200/T200-Public-Performance-Data-10-20V-September-2019.xlsx")
    for nm, fn in (("B_1106m", "rosbag2_2025_11_06-manual.npz"), ("B_1106s", "rosbag2_2025_11_06-stabilized.npz"),
                   ("A_1030", "rosbag2_2025_10_30-16_31_20.npz")):
        memgate(f"p4 d2 {nm}")
        log = VehicleLog.load(EM.CACHE / "d2_marinarium/converted" / fn)
        rep = Q.qualify(log, tmap)
        lc = Q.corrected_log(log, rep.summary)
        tc = lc["cmd"].t
        y = body_wrench(lc, tmap, tc)[:, 5]
        pwm = lc["cmd"]["u"]
        pwm = pwm if lc.meta["cmd_kind"] == "pwm_us" else 1500 + 400 * np.nan_to_num(pwm)
        unsat = np.all((pwm > 1110) & (pwm < 1890), axis=1) & np.isfinite(y)
        names = lc.meta.get("pilot_axes", [])
        Pp = lc.interp("pilot", "axes", tc, hold=True)
        psi = lc.interp("attitude", "rpy", tc, angle=True)[:, 2]
        r = lc.interp("imu", "gyro", tc)[:, 2]
        fl, n, modes = [], 0, []
        for s in rep.segments:
            m = (tc >= s["t0"]) & (tc < s["t1"]) & unsat
            if m.sum() < 100:
                continue
            o = CL.segment_test(tc[m], y[m], Pp[m], psi[m], r[m], names.index("yaw"))
            fl.append(o["flag"])
            modes.append("closed_loop" in s["reasons"])
            segrows.append(dict(vehicle="D2", seed=nm, t0=s["t0"], label="real", qualify_flag="closed_loop" in s["reasons"],
                                pid_flag=o["flag"], p=o.get("p"), r2_partial=o.get("r2_partial"),
                                r2_partial_generic=o.get("r2_partial_generic"), bic_pid=o.get("bic_pid"),
                                bic_generic=o.get("bic_generic"), bic_open=o.get("bic_open"), reason=o.get("reason", ""), n=o.get("n")))
        rows.append(dict(vehicle="D2", kind="real", bag=nm, n_segments=len(fl), pid_flag_rate=float(np.mean(fl)) if fl else np.nan,
                         qualify_flag_rate=float(np.mean(modes)) if modes else np.nan))
        print("p4 d2", rows[-1], flush=True)
    write_csv(PARTS / "p4.csv", rows)
    write_csv(PARTS / "p4_segments.csv", segrows)


# ============================================================================= item 5
def d2_to_mine(phi, o):
    out = {}
    off = o.offsets()
    for d, blk in ((0, "X"), (2, "N")):
        c = dict(zip(o.names[d], phi[off[d]:off[d + 1]]))
        g = c[f"f_{blk}"]
        out[d] = np.array([1 / g, -c["uvr"[d]] / g, -c[["u|u|", "v|v|", "r|r|"][d]] / g, -c["1"] / g])
    return out


def part5():
    EM = estmine()
    from hydroid.data.t200 import T200Map
    from hydroid.est import reparam as R
    tmap = T200Map.from_xlsx(EM.CACHE / "d2_marinarium/raw/repo/rosbags/T200/T200-Public-Performance-Data-10-20V-September-2019.xlsx")
    bags = {"A_1030": EM.CACHE / "d2_marinarium/converted/rosbag2_2025_10_30-16_31_20.npz",
            "B_1106m": EM.CACHE / "d2_marinarium/converted/rosbag2_2025_11_06-manual.npz"}
    data, oed = {}, {}
    nom = OE.Noise(meas=np.array([0.001, 0.001, 0.002, 0.005]))
    for k, pth in bags.items():
        memgate(f"p5 load {k}")
        data[k] = EM.d2_blocks(pth, tmap, False)
        log, rep, t, qx, qy = data[k]
        oed[k] = OE.oe_data_wrench(log, rep, tmap, rep.summary.get("lag_surge_s", 0.0) or 0.0)
    rows, uqrows = [], []
    classes = ["mask", "lin", "linquad"]
    H = {"1s": 1.0, "2.5s": 2.5, "5s": 5.0}
    for tr_k, te_k in (("A_1030", "B_1106m"), ("B_1106m", "A_1030")):
        memgate(f"p5 {tr_k}->{te_k}")
        log, rep, t, qx, qy = data[tr_k]
        _, repB, tB, qxB, qyB = data[te_k]
        w_eval = qxB.w > 0
        fx, fy = R.fit_scale_free(qx), R.fit_scale_free(qy)            # init only (EE on qualified blocks)

        def row(f):
            M, D1, D2, b = f["phi"]
            return [-D1 / M, -D2 / M, 1 / M, -b / M]
        phi0 = np.array(row(fx) + [-1.0, -5.0, 0.02, 0.0] + row(fy))
        d = oed[tr_k]
        o = OE.wrench_spec()
        res = OE.fit_oe(d, o, phi0, noise=nom)
        m = d2_to_mine(res["phi"], o)
        fxo, fyo = {"phi": m[0]}, {"phi": m[2]}
        # coupled planar multi-step on the test bag (initial state + target from mocap velocity; evaluation only)
        dT = oed[te_k]
        L = int(round(5.0 / dT.dt))
        stT = UQ.window_starts(dT, L, int(round(2.5 / dT.dt)))
        logB = data[te_k][0]
        gv = logB["gt_vel"]
        vel = np.column_stack([np.interp(dT.t, gv.t, gv["lin_body"][:, 0]), np.interp(dT.t, gv.t, gv["lin_body"][:, 1]),
                               np.interp(dT.t, gv.t, gv["ang_body"][:, 2])])
        X0T = np.column_stack([np.nan_to_num(dT.pos[stT]), np.nan_to_num(dT.psi[stT]), vel[stT]])
        YT = np.stack([vel[s:s + L + 1] for s in stT])
        scale = YT.reshape(-1, 3).std(0) + 1e-9
        med = np.median(UQ.predictive_draws(res, dT, stT, L, X0T, 50, np.random.default_rng(0), True, False), 0)
        nr = np.sqrt(np.nanmean((med[:, 1:] - YT[:, 1:]) ** 2, axis=(0, 1))) / scale
        rows.append(dict(train=tr_k, test=te_k, method="oe_planar", n_seg=res["prob"].S, wall_s=res["wall_s"],
                         os_surge=EM.predict_block(fxo, qxB, w_eval), os_yaw=EM.predict_block(fyo, qyB, w_eval),
                         ms_surge=EM.multistep_block(fxo, qxB, tB, w_eval), ms_yaw=EM.multistep_block(fyo, qyB, tB, w_eval),
                         ms5_coupled_u=nr[0], ms5_coupled_v=nr[1], ms5_coupled_r=nr[2],
                         delay=res["input"].get("delay_s"), tau=res["input"].get("tau_s", [None])[0],
                         **{f"phi_{n}": val for n, val in zip(["M_u/k", "D_u/k", "D_uu/k", "b_X/k"], m[0])},
                         **{f"phi_{n}": val for n, val in zip(["M_r/k", "D_r/k", "D_rr/k", "b_N/k"], m[2])},
                         **{f"oe_{n}": val for n, val in zip(o.flat_names, res["phi"])}))
        print("p5", rows[-1], flush=True)
        # UQ: classes on the first 70 % of the training bag, calibration on the last 30 %, coverage on the test bag
        span = d.t[-1] - d.t[0]
        train = d.t < d.t[0] + 0.7 * span
        cal = ~train
        fits = {}
        for c in classes:
            oc = OE.wrench_spec(OE.class_extras(c), label=c)
            ph0 = OE.project_to_spec(res["phi"], res["names"], oc)
            fits[c] = OE.fit_oe(d, oc, ph0, noise=res["noise"], mask=train, iota0=res["theta"][res["prob"].pm.n:],
                                delay_starts=())
        sms = {c: OE.smooth_frozen(fits[c], d, mask=cal, noise=fits["mask"]["noise"]) for c in classes}
        wts = UQ.pseudo_bma([sms[c]["cost"] if sms[c] is not None else np.inf for c in classes])
        ds = AD.disturbance_score(fits["mask"])
        ptl = AD.predictive_test(sms["mask"], sms["linquad"])
        stC, X0C, YC = UQ.smoother_windows(sms["mask"], d, L, int(round(2.5 / d.dt)))
        hidx = [int(round(h / d.dt)) for h in H.values()]
        rng = np.random.default_rng(5)
        dT_ = {c: UQ.predictive_draws(fits[c], dT, stT, L, X0T, 200, rng, True, True) for c in classes}
        dC_ = {c: UQ.predictive_draws(fits[c], d, stC, L, X0C, 200, rng, True, True) for c in classes}
        d0 = UQ.predictive_draws(fits["mask"], dT, stT, L, X0T, 200, rng, True, False)
        mixT = UQ.mixture([dT_[c] for c in classes], wts, 300, rng)
        mixC = UQ.mixture([dC_[c] for c in classes], wts, 300, rng)
        meth = {"param_only": UQ.band(d0), "param_process": UQ.band(dT_["mask"]), "ensemble": UQ.band(mixT)}
        meth["param_process+conformal"] = UQ.apply_conformal(*meth["param_process"],
                                                             UQ.conformal_q(*UQ.band(dC_["mask"]), YC, hidx))
        meth["ensemble+conformal"] = UQ.apply_conformal(*meth["ensemble"], UQ.conformal_q(*UQ.band(mixC), YC, hidx))
        okT = np.isfinite(YT).all(axis=(1, 2))
        for mname, (lo, hi) in meth.items():
            cv = UQ.coverage(lo[okT], hi[okT], YT[okT], hidx)
            wd = UQ.width(lo[okT], hi[okT], hidx, scale)
            r = dict(train=tr_k, test=te_k, method=mname, n_test=int(okT.sum()), n_cal=len(stC),
                     w_mask=wts[0], w_lin=wts[1], w_linquad=wts[2], adequacy_dist_p=ds["p"],
                     adequacy_pred_p=ptl["p"], adequacy_pred_relgain=ptl.get("rel_gain"))
            for (hn, _), h in zip(H.items(), hidx):
                r[f"cov_{hn}"] = cv[h]
                r[f"width_{hn}"] = wd[h]
            r["cov_mean"] = float(np.mean(list(cv.values())))
            uqrows.append(r)
        print("p5 uq", [(r["method"], round(r["cov_mean"], 3)) for r in uqrows[-5:]], "w", np.round(wts, 3), flush=True)
        write_csv(PARTS / "p5.csv", rows)
        write_csv(PARTS / "p5_uq.csv", uqrows)


# ============================================================================= main
if __name__ == "__main__":
    memgate("start")
    part = sys.argv[1]
    t0 = time.time()
    if part == "p1":
        part1(sys.argv[2])
    elif part == "p23":
        part23(sys.argv[2], sys.argv[3], tuple(int(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else (0, 1, 2, 3, 4))
    elif part == "p4":
        part4()
    elif part == "p5":
        part5()
    jdump(PARTS / f"memlog_{'_'.join(sys.argv[1:])}.json", dict(memlog=MEMLOG, seconds=time.time() - t0))
    print("done", part, round(time.time() - t0, 1), flush=True)
