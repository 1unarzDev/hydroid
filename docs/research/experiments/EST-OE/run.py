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


# ============================================================================= items 1-3 (cells in hydroid.est.oe_runner)
from hydroid.est import oe_runner as RUN  # noqa: E402

P1_USE = [("manual", "novice"), ("manual", "intermediate"), ("manual", "expert"), ("transit", "intermediate")]


def cells(seeds_p1=(0, 1, 2, 3, 4), seeds_p23=tuple(range(10))):
    """Packed jobs (5-15 min each): p1 = one vehicle x profile x all seeds; p23 = one vehicle x tier x 5 seeds."""
    out = [dict(part="multi", cells=[dict(part="p1", vehicle=vn, profile=pf, skill=sk, sd=sd) for sd in seeds_p1])
           for vn in VEH for pf, sk in P1_USE]
    for vn in VEH:
        for tr in ("in", "mis", "out"):
            for chunk in (seeds_p23[:5], seeds_p23[5:]):
                out.append(dict(part="multi", cells=[dict(part="p23", vehicle=vn, tier=tr, sd=sd) for sd in chunk]))
    return out


def part1(vn, seeds=(0, 1, 2)):
    rows = RUN.oracle_rows(vn)
    for pf, sk in P1_USE:
        for sd in seeds:
            memgate(f"p1 {vn} {pf} {sk} {sd}")
            rows += RUN.cell_p1(vn, pf, sk, sd)
            print("p1", vn, pf, sk, sd, [(r["method"], round(r.get("phi_med", np.nan), 3)) for r in rows[-6:]], flush=True)
            write_csv(PARTS / f"p1_{vn}.csv", rows)


def part23(vn, tier, seeds=(0, 1, 2, 3, 4)):
    rows, adq = [], []
    for sd in seeds:
        memgate(f"p23 {vn} {tier} {sd}")
        r, a = RUN.cell_p23(vn, tier, sd)
        rows += r
        adq += a
        print("p23", vn, tier, sd, a[-1], [(x["method"], round(x["cov_mean"], 3)) for x in r if x.get("kind") == "coverage"],
              flush=True)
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


def part5(dataset="d2"):
    EM = estmine()
    from hydroid.data.t200 import T200Map
    from hydroid.est import reparam as R
    tmap = T200Map.from_xlsx(EM.CACHE / "d2_marinarium/raw/repo/rosbags/T200/T200-Public-Performance-Data-10-20V-September-2019.xlsx")
    if dataset == "d2":
        bags = {"A_1030": EM.CACHE / "d2_marinarium/converted/rosbag2_2025_10_30-16_31_20.npz",
                "B_1106m": EM.CACHE / "d2_marinarium/converted/rosbag2_2025_11_06-manual.npz"}
        pairs = (("A_1030", "B_1106m"), ("B_1106m", "A_1030"))
        tag = "p5"
    else:                                              # D1 (DFKI Genoa) unlimited-cable runs (limited: tethered)
        base = EM.CACHE / "d1_dfki_genoa/converted"
        bags = {k: base / f"unlimited_cable__{k}.npz" for k in ("circle", "serpentine", "random")}
        pairs = (("circle", "serpentine"), ("serpentine", "circle"), ("circle", "random"), ("serpentine", "random"))
        tag = "p5d1"
    data, oed, ndb = {}, {}, {}
    nom = OE.Noise(meas=np.array([0.001, 0.001, 0.002, 0.005]))
    from hydroid.data.quality import gap_mask
    for k, pth in bags.items():
        memgate(f"{tag} load {k}")
        data[k] = EM.d2_blocks(pth, tmap, False)
        log, rep, t, qx, qy = data[k]
        oed[k] = OE.oe_data_wrench(log, rep, tmap, rep.summary.get("lag_surge_s", 0.0) or 0.0)
        # same-sensor equation-error comparator: blocks on pose-derived velocity (no velocity stream)
        lnd = OE.derive_nodvl_log(log, pos_sd=0.0, yaw_sd=0.0, win=25)
        lcn = Q.corrected_log(lnd, rep.summary)
        okn = ~gap_mask(lnd["gt_vel"].t, t, 0.1)
        okn &= ~(np.convolve((~okn).astype(float), np.ones(27), mode="same") > 0)
        lags = (rep.summary.get("lag_surge_s", 0.0) or 0.0, rep.summary.get("lag_yaw_s", 0.0) or 0.0)
        ndb[k] = R.surge_yaw_blocks(lcn, tmap, t, rep.sample_weights(t) * okn, lags, smooth_f=True)
    rows, uqrows = [], []
    classes = ["mask", "lin", "linquad"]
    H = {"1s": 1.0, "2.5s": 2.5, "5s": 5.0}
    for tr_k, te_k in pairs:
        memgate(f"{tag} {tr_k}->{te_k}")
        log, rep, t, qx, qy = data[tr_k]
        _, repB, tB, qxB, qyB = data[te_k]
        w_eval = qxB.w > 0
        fx, fy = R.fit_scale_free(ndb[tr_k][0]), R.fit_scale_free(ndb[tr_k][1])   # EE on pose-derived velocity
        fxg, fyg = R.fit_scale_free(qx), R.fit_scale_free(qy)          # oracle reference (mocap velocity, DVL-like)
        for lab, (ax, ay) in (("ee_pos", (fx, fy)), ("ee_gtvel_oracle_ref", (fxg, fyg))):
            rows.append(dict(train=tr_k, test=te_k, method=lab, os_surge=EM.predict_block(ax, qxB, w_eval),
                             os_yaw=EM.predict_block(ay, qyB, w_eval), ms_surge=EM.multistep_block(ax, qxB, tB, w_eval),
                             ms_yaw=EM.multistep_block(ay, qyB, tB, w_eval),
                             **{f"phi_{n}": val for n, val in zip(["M_u/k", "D_u/k", "D_uu/k", "b_X/k"], ax["phi"])},
                             **{f"phi_{n}": val for n, val in zip(["M_r/k", "D_r/k", "D_rr/k", "b_N/k"], ay["phi"])}))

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
                               Q._yaw_rate_gt(logB, dT.t)])                # evaluation target only (mocap)
        X0T = np.column_stack([np.nan_to_num(dT.pos[stT]), np.nan_to_num(dT.psi[stT]), vel[stT]])
        YT = np.stack([vel[s:s + L + 1] for s in stT])
        scale = YT.reshape(-1, 3).std(0) + 1e-9
        med = UQ.predictive_draws(res, dT, stT, L, X0T, 1, np.random.default_rng(0), False, False)[0]
        nr = np.sqrt(np.nanmean((med[:, 1:] - YT[:, 1:]) ** 2, axis=(0, 1))) / scale
        rows.append(dict(train=tr_k, test=te_k, method="oe_planar", n_seg=res["prob"].S, wall_s=res["wall_s"],
                         os_surge=EM.predict_block(fxo, qxB, w_eval), os_yaw=EM.predict_block(fyo, qyB, w_eval),
                         ms_surge=EM.multistep_block(fxo, qxB, tB, w_eval), ms_yaw=EM.multistep_block(fyo, qyB, tB, w_eval),
                         ms5_coupled_u=nr[0], ms5_coupled_v=nr[1], ms5_coupled_r=nr[2],
                         delay=res["input"].get("delay_s"), tau=res["input"].get("tau_s", [None])[0],
                         **{f"phi_{n}": val for n, val in zip(["M_u/k", "D_u/k", "D_uu/k", "b_X/k"], m[0])},
                         **{f"phi_{n}": val for n, val in zip(["M_r/k", "D_r/k", "D_rr/k", "b_N/k"], m[2])},
                         **{f"oe_{n}": val for n, val in zip(o.flat_names, res["phi"])}))
        print(tag, {k: rows[-1][k] for k in ("train", "method", "os_surge", "os_yaw", "ms_surge", "ms_yaw")}, flush=True)
        # UQ: classes on the first 70 % of the training bag, calibration on the last 30 %, coverage on the test bag
        span = d.t[-1] - d.t[0]
        train = d.t < d.t[0] + 0.7 * span
        cal = ~train
        fits = {}
        for i, c in enumerate(classes):
            oc = OE.wrench_spec(OE.class_extras(c), label=c)
            prev = res if i == 0 else fits[classes[i - 1]]
            ph0 = OE.project_to_spec(prev["phi"], prev["names"], oc)
            fits[c] = OE.fit_oe(d, oc, ph0, noise=res["noise"], mask=train, iota0=prev["theta"][prev["prob"].pm.n:],
                                delay_starts=(), warm=None if i == 0 else prev, maxit=80 if i else 40)
        sms = {c: OE.smooth_frozen(fits[c], d, mask=cal, noise=fits["mask"]["noise"]) for c in classes}
        wts = UQ.pseudo_bma([sms[c]["cost"] if sms[c] is not None else np.inf for c in classes])
        ds = AD.disturbance_score(fits["mask"])
        ptl = AD.predictive_test(sms["mask"], sms["linquad"])
        stC, X0C, YC = UQ.smoother_windows(sms["mask"], d, L, int(round(2.5 / d.dt)))
        hidx = [int(round(h / d.dt)) for h in H.values()]
        rng = np.random.default_rng(5)
        dT_ = {c: UQ.predictive_draws(fits[c], dT, stT, L, X0T, 200, rng, True, True, keep=hidx) for c in classes}
        dC_ = {c: UQ.predictive_draws(fits[c], d, stC, L, X0C, 200, rng, True, True, keep=hidx) for c in classes}
        d0 = UQ.predictive_draws(fits["mask"], dT, stT, L, X0T, 200, rng, True, False, keep=hidx)
        YTk, YCk, hk = YT[:, hidx], YC[:, hidx], list(range(len(hidx)))
        mixT = UQ.mixture([dT_[c] for c in classes], wts, 300, rng)
        mixC = UQ.mixture([dC_[c] for c in classes], wts, 300, rng)
        meth = {"param_only": UQ.band(d0), "param_process": UQ.band(dT_["mask"]), "ensemble": UQ.band(mixT)}
        meth["param_process+conformal"] = UQ.apply_conformal(*meth["param_process"],
                                                             UQ.conformal_q(*UQ.band(dC_["mask"]), YCk, hk))
        meth["ensemble+conformal"] = UQ.apply_conformal(*meth["ensemble"], UQ.conformal_q(*UQ.band(mixC), YCk, hk))
        okT = np.isfinite(YTk).all(axis=(1, 2))
        for mname, (lo, hi) in meth.items():
            cv = UQ.coverage(lo[okT], hi[okT], YTk[okT], hk)
            wd = UQ.width(lo[okT], hi[okT], hk, scale)
            r = dict(train=tr_k, test=te_k, method=mname, n_test=int(okT.sum()), n_cal=len(stC),
                     w_mask=wts[0], w_lin=wts[1], w_linquad=wts[2], adequacy_dist_p=ds["p"],
                     adequacy_pred_p=ptl["p"], adequacy_pred_relgain=ptl.get("rel_gain"))
            for (hn, _), h in zip(H.items(), hk):
                r[f"cov_{hn}"] = cv[h]
                r[f"width_{hn}"] = wd[h]
            r["cov_mean"] = float(np.mean(list(cv.values())))
            uqrows.append(r)
        print("p5 uq", [(r["method"], round(r["cov_mean"], 3)) for r in uqrows[-5:]], "w", np.round(wts, 3), flush=True)
        write_csv(PARTS / f"{tag}.csv", rows)
        write_csv(PARTS / f"{tag}_uq.csv", uqrows)



# ============================================================================= merge
CLUSTER = Path.home() / ".cache/marine-runs/2026-12/hydroid/cluster"


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v) if v not in ("", "True", "False") else (v == "True" if v in ("True", "False") else np.nan)
            except ValueError:
                pass
    return rows


def gather(kind, campaigns):
    """kind: p1 rows | p23 rows | p23 adq. Cluster artifacts first, then local parts (deduplicated by key)."""
    rows = []
    for c in campaigns:
        for f in sorted((CLUSTER / c / "results").glob(f"*/artifacts/{kind[0]}_*_{kind[1]}.csv")):
            rows += read_csv(f)
    loc = {"p1rows": "p1_*.csv", "p23rows": "p23_*_*.csv", "p23adq": "p23adq_*.csv", "ptrows": "pt_*.csv"}[kind[0] + kind[1]]
    for f in sorted(PARTS.glob(loc)):
        if kind == ("p23", "rows") and f.name.startswith("p23adq"):
            continue
        rows += read_csv(f)
    seen, out = set(), []
    for r in rows:
        key = tuple(str(r.get(k)) for k in ("vehicle", "profile", "skill", "seed", "tier", "method", "kind", "cls"))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def med(xs):
    xs = [x for x in xs if isinstance(x, float) and np.isfinite(x)]
    return float(np.median(xs)) if xs else np.nan


def mean(xs):
    xs = [float(x) for x in xs if isinstance(x, (float, bool, int)) and np.isfinite(float(x))]
    return float(np.mean(xs)) if xs else np.nan


def merge(camp_p1, camp_p23):
    campaigns = camp_p1 + camp_p23
    diag = {}
    # ---- item 1
    p1 = [r for r in gather(("p1", "rows"), camp_p1) if r.get("method") != "oracle_floor"]
    orc = read_csv(PARTS / "oracle_floor.csv") if (PARTS / "oracle_floor.csv").exists() else []
    tuned = {}
    for vn in VEH:
        dev = [r for r in p1 if r["vehicle"] == vn and r.get("sd") == 0.0 and r.get("skill") == "intermediate"
               and r.get("profile") == "manual"]
        sc = {w: med([r["ms_mean"] for r in dev if r["method"] == f"ee_pos_w{w}"]) for w in (11, 25, 51)}
        tuned[vn] = min(sc, key=lambda w: sc[w] if np.isfinite(sc[w]) else 1e9)
    for r in p1:
        if r["method"] == f"ee_pos_w{tuned[r['vehicle']]}":
            r2 = dict(r, method="ee_pos_tuned")
            p1.append(r2)
    write_csv(HERE / "oe_vs_ee_logs.csv", p1)
    summ = []
    for vn in VEH:
        for grp, sel in (("manual", lambda r: r.get("profile") == "manual"), ("transit", lambda r: r.get("profile") == "transit"),
                         ("all", lambda r: True)):
            for m in ("ee_pos_tuned", "oe", "oe_fixed_input", "ee_gtvel"):
                rs = [r for r in p1 if r["vehicle"] == vn and r["method"] == m and sel(r) and "error" not in r or
                      (r["vehicle"] == vn and r["method"] == m and sel(r) and not isinstance(r.get("error"), str))]
                rs = [r for r in rs if isinstance(r.get("phi_med"), float) and np.isfinite(r["phi_med"])]
                if not rs:
                    continue
                summ.append(dict(vehicle=vn, profiles=grp, method=m, role={"ee_pos_tuned": "same-sensor baseline (pose+IMU)",
                                 "oe": "proposed (pose+IMU)", "oe_fixed_input": "ablation (pose+IMU)",
                                 "ee_gtvel": "oracle reference: DVL-like ground-truth velocity"}[m], n_logs=len(rs), phi_med=med([r["phi_med"] for r in rs]),
                                 os_mean=med([r["os_mean"] for r in rs]), ms_mean=med([r["ms_mean"] for r in rs]),
                                 ms_u=med([r["ms_u"] for r in rs]), ms_v=med([r["ms_v"] for r in rs]), ms_r=med([r["ms_r"] for r in rs]),
                                 wall_s=med([r.get("wall_s", np.nan) for r in rs]),
                                 sg_window=tuned[vn] if m == "ee_pos_tuned" else ""))
    for r in orc:
        summ.append(dict(vehicle=r["vehicle"], profiles="hold-out", method="oracle_floor", phi_med=0.0, os_mean=r["os_mean"],
                         ms_mean=r["ms_mean"]))
    # paired win rates OE vs EE(gt vel)
    wins = {}
    for vn in VEH:
        key = lambda r: (r["profile"], r["skill"], r["seed"])
        a = {key(r): r for r in p1 if r["vehicle"] == vn and r["method"] == "oe" and np.isfinite(r.get("phi_med", np.nan))}
        b = {key(r): r for r in p1 if r["vehicle"] == vn and r["method"] == "ee_pos_tuned"}
        ks = [k for k in a if k in b]
        wins[vn] = dict(n=len(ks), phi=mean([a[k]["phi_med"] < b[k]["phi_med"] for k in ks]),
                        ms=mean([a[k]["ms_mean"] < b[k]["ms_mean"] for k in ks]),
                        os=mean([a[k]["os_mean"] < b[k]["os_mean"] for k in ks]))
    write_csv(HERE / "oe_vs_ee_summary.csv", summ)
    diag["item1"] = dict(ee_pos_window=tuned, oe_win_rate_vs_ee_pos_same_sensors=wins,
                         delay_err_med=med([abs(r["delay"] - r["true_delay"]) for r in p1 if r["method"] == "oe"
                                            and isinstance(r.get("delay"), float)]))
    # ---- items 2 + 3
    p23 = gather(("p23", "rows"), camp_p23)
    adq = gather(("p23", "adq"), camp_p23)
    write_csv(HERE / "uq_coverage_runs.csv", p23)
    write_csv(HERE / "adequacy_runs.csv", adq)
    cov = []
    meths = ["param_only", "param_process", "param_process+conformal", "ensemble", "ensemble+conformal"]
    for vn in VEH + ["all"]:
        for tier in ("in", "mis", "out"):
            for m in meths:
                rs = [r for r in p23 if r.get("kind") == "coverage" and r["tier"] == tier and r["method"] == m
                      and (vn == "all" or r["vehicle"] == vn)]
                if not rs:
                    continue
                row = dict(vehicle=vn, tier=tier, method=m, n_runs=len(rs))
                for h in ("1s", "2.5s", "5s"):
                    row[f"cov_{h}"] = mean([r[f"cov_{h}"] for r in rs])
                    row[f"width_{h}"] = med([r[f"width_{h}"] for r in rs])
                row["cov_mean"] = mean([r["cov_mean"] for r in rs])
                row["cov_mean_min_run"] = float(np.nanmin([r["cov_mean"] for r in rs]))
                cov.append(row)
            rz = [r for r in p23 if r.get("kind") == "phi_z" and r["tier"] == tier and (vn == "all" or r["vehicle"] == vn)]
            if rz:
                cov.append(dict(vehicle=vn, tier=tier, method="phi_FIM_coverage_vs_truth", n_runs=len(rz),
                                cov_mean=mean([r["cov95_phi"] for r in rz])))
    # K9 as defined (DIAG-0): FIM Wald-interval coverage of the pseudo-true phi (long-log OE fit, same design)
    pts = {(r["vehicle"], r["tier"]): r for r in gather(("pt", "rows"), camp_p23) if r.get("kind") == "pseudo_true"}
    k9rows = []
    for r in p23:
        if r.get("kind") != "phi_est" or (r["vehicle"], r["tier"]) not in pts:
            continue
        pt = pts[(r["vehicle"], r["tier"])]
        ph, sd = np.array(json.loads(r["phi"])), np.array(json.loads(r["sd"]))
        pp, psd = np.array(json.loads(pt["phi"])), np.array(json.loads(pt["sd"]))
        z = (ph - pp) / np.maximum(sd, 1e-300)
        k9rows.append(dict(vehicle=r["vehicle"], tier=r["tier"], seed=r["seed"], cov95=float(np.mean(np.abs(z) < 1.96)),
                           z_absmed=float(np.median(np.abs(z))), ref_sd_ratio_med=float(np.median(psd / np.maximum(sd, 1e-300)))))
    write_csv(HERE / "k9_param_coverage_runs.csv", k9rows)
    for vn in VEH + ["all"]:
        for tier in ("in", "mis", "out"):
            rs = [r for r in k9rows if r["tier"] == tier and (vn == "all" or r["vehicle"] == vn)]
            if rs:
                cov.append(dict(vehicle=vn, tier=tier, method="K9_FIM_CI_coverage_vs_pseudo_true", n_runs=len(rs),
                                cov_mean=mean([r["cov95"] for r in rs]), z_absmed=med([r["z_absmed"] for r in rs]),
                                ref_sd_ratio=med([r["ref_sd_ratio_med"] for r in rs])))
    write_csv(HERE / "uq_coverage.csv", cov)
    g = {(r["vehicle"], r["tier"], r["method"]): r for r in cov}
    diag["item2"] = {t: {m: g.get(("all", t, m), {}).get("cov_mean") for m in meths} for t in ("in", "mis", "out")}
    diag["item2"]["K9_style"] = dict(
        threshold="parametric coverage < 0.85 under misspecification (K9, unchanged); nominal 0.95",
        param_process_in=g.get(("all", "in", "param_process"), {}).get("cov_mean"),
        param_process_mis=g.get(("all", "mis", "param_process"), {}).get("cov_mean"),
        param_process_out=g.get(("all", "out", "param_process"), {}).get("cov_mean"),
        param_only_mis=g.get(("all", "mis", "param_only"), {}).get("cov_mean"),
        combined_mis=g.get(("all", "mis", "ensemble+conformal"), {}).get("cov_mean"),
        combined_out=g.get(("all", "out", "ensemble+conformal"), {}).get("cov_mean"))
    for t in ("in", "mis", "out"):
        diag["item2"]["K9_style"][f"K9_param_CI_cov_{t}"] = g.get(("all", t, "K9_FIM_CI_coverage_vs_pseudo_true"), {}).get("cov_mean")
    diag["item2"]["band_definitions"] = dict(
        param_only="parameter uncertainty only (FIM draws of phi), deterministic simulation: no process disturbance, "
                   "no sensor noise; compared with the true velocity, which contains the coloured disturbance -> it "
                   "cannot cover by construction (reported as a definition check, not a finding)",
        param_process="the model's own predictive: FIM parameter draws + the fitted AR(1) disturbance knots + continuity "
                      "jitter (no sensor noise; the target is the true velocity)",
        ensemble="pseudo-BMA mixture over structure classes of param_process draws",
        conformal="+ split-conformal (scale-normalised CQR) correction per horizon and DOF from calibration windows "
                  "(frozen-parameter smoother states on the last 30 % of the training log)")
    ad = []
    for vn in VEH + ["all"]:
        for tier in ("in", "mis", "out"):
            rs = [r for r in adq if r["tier"] == tier and (vn == "all" or r["vehicle"] == vn)]
            if not rs:
                continue
            ad.append(dict(vehicle=vn, tier=tier, n=len(rs), role="false_alarm" if tier == "in" else "power",
                           dist_flag_rate=mean([r["dist_flag"] for r in rs]), pred_linquad_flag_rate=mean([r["pred_flag_linquad"] for r in rs]),
                           pred_lin_flag_rate=mean([r["pred_flag_lin"] for r in rs]), any_flag_rate=mean([r["any_flag"] for r in rs]),
                           w_mask=mean([r["w_mask"] for r in rs]), w_lin=mean([r["w_lin"] for r in rs]),
                           w_linquad=mean([r["w_linquad"] for r in rs])))
    write_csv(HERE / "adequacy.csv", ad)
    diag["item3"] = {f"{r['vehicle']}_{r['tier']}": {k: r[k] for k in ("n", "dist_flag_rate", "pred_linquad_flag_rate",
                                                                         "any_flag_rate")} for r in ad if r["vehicle"] == "all"}
    # ---- items 4 + 5 (local parts)
    for src, dst in (("p4.csv", "cl_detect.csv"), ("p4_segments.csv", "cl_detect_segments.csv"), ("p5.csv", "d2_crossbag_oe.csv"),
                     ("p5_uq.csv", "d2_uq.csv"), ("p5d1.csv", "d1_crossrun_oe.csv"), ("p5d1_uq.csv", "d1_uq.csv")):
        if (PARTS / src).exists():
            (HERE / dst).write_text((PARTS / src).read_text())
            diag[dst] = read_csv(PARTS / src) if dst != "cl_detect_segments.csv" else len(read_csv(PARTS / src))
    mem = {}
    for f in PARTS.glob("memlog_*.json"):
        mem[f.stem] = json.load(open(f))
    diag["memlog"] = mem
    diag["campaigns"] = campaigns
    jdump(HERE / "diagnostics.json", diag)
    print(json.dumps({k: diag[k] for k in ("item1", "item2", "item3")}, indent=1, default=str))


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
    elif part == "p5d1":
        part5("d1")
    elif part == "merge":
        merge(sys.argv[2].split(","), sys.argv[3].split(","))
    elif part == "cells":
        jdump(PARTS / "cells.json", cells())
    elif part == "oracle":
        write_csv(PARTS / "oracle_floor.csv", sum((RUN.oracle_rows(vn) for vn in VEH), []))
    jdump(PARTS / f"memlog_{'_'.join(sys.argv[1:])}.json", dict(memlog=MEMLOG, seconds=time.time() - t0))
    print("done", part, round(time.time() - t0, 1), flush=True)
