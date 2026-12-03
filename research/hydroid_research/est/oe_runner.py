"""EST-OE cell runner (items 1-3): local driver docs/experiments/EST-OE/run.py and the research cluster
(hydroid_research.cluster.submit --runner hydroid_research.est.oe_runner). Cells: {"part": "p1", "vehicle", "profile", "skill", "sd"}
or {"part": "p23", "vehicle", "tier", "sd"}. Writes rows as csv + json into --out."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import time

import numpy as np

from hydroid_research import fit as FIT, planar as P
from hydroid_research.est import adequacy as AD, logsim as LS, mine as MN, oe as OE, qualify as Q, uq as UQ

VEH = ["rov", "cat", "torpedo"]
SGW = 11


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


def oracle_rows(vn):
    v = P.FAMILIES[vn]()
    spec = MN.make_spec(v, db=LS.DEADBAND[vn])
    po, _ = FIT.fit_oracle(v)
    ps = MN.oracle_phi(v, spec, po)
    _, hold = LS.simulate(v, "manual", "high", seed=999, T=300.0, skill="expert", defects=False, disturbance=0.0)
    return [dict(vehicle=vn, method="oracle_floor", **evaluate(spec, ps, ps, hold))]


def cell_p1(vn, prof, sk, sd):
    """One item-1 cell: returns result rows."""
    profiles = [("transit", "intermediate"), ("station", "intermediate"), ("lawnmower", "intermediate"),
                ("manual", "novice"), ("manual", "intermediate"), ("manual", "expert")]      # EST-MINE index order
    rich = ["low", "med", "high"]
    v = P.FAMILIES[vn]()
    spec = MN.make_spec(v, db=LS.DEADBAND[vn])
    po, _ = FIT.fit_oracle(v)
    ps = MN.oracle_phi(v, spec, po)
    _, hold = LS.simulate(v, "manual", "high", seed=999, T=300.0, skill="expert", defects=False, disturbance=0.0)
    tmap = LS.QuadMap(LS.DEADBAND[vn])
    o = OE.from_mine_spec(spec)
    rows = []
    seed = 1000 * VEH.index(vn) + 100 * profiles.index((prof, sk)) + 10 * rich.index("med") + sd
    base = dict(vehicle=vn, profile=prof, skill=sk, richness="med", seed=seed, sd=sd)
    try:
        log, tr = LS.simulate(v, prof, "med", seed=seed, T=400.0, skill=sk)
    except FloatingPointError as ex:
        return [dict(base, error=str(ex))]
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
    return rows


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


def logsim_truth(vn, tier, seed):
    """Default truth factory (F1 logsim tiers). A truth factory returns dict(vehicle = the identifier-side planar
    Vehicle (mask, actuator geometry, deadband key), simulate = f(profile, richness, seed, T, skill, defects,
    disturbance) -> (VehicleLog, truth with sub_t / sub_x / tc / volt), phi_true = identifier-coordinate truth or
    None (out-of-class), label). F1b (hydroid/truth/) plugs in via the cell key "truth_factory": "module:function"."""
    v = P.FAMILIES[vn]()
    tp = tier_params(v, tier)
    spec = MN.make_spec(v, db=LS.DEADBAND[vn])

    def sim(profile, richness, seed, T, skill, defects, disturbance):
        return LS.simulate(v, profile, richness, seed=seed, T=T, skill=skill, defects=defects, truth_params=tp,
                           disturbance=disturbance)
    return dict(vehicle=v, simulate=sim, phi_true=MN.oracle_phi(v, spec, tp) if tier == "in" else None,
                label=f"F1-logsim-{tier}")


def _factory(name):
    if not name:
        return logsim_truth
    import importlib
    mod, fn = name.split(":")
    return getattr(importlib.import_module(mod), fn)


def cell_p23(vn, tier, sd, truth_factory=None):
    """One item-2/3 cell: returns (coverage/point rows, adequacy rows)."""
    seed = 20000 + 100 * VEH.index(vn) + sd
    TF = _factory(truth_factory)(vn, tier, seed)
    v = TF["vehicle"]
    spec = MN.make_spec(v, db=LS.DEADBAND.get(vn, 0.07))
    tmap = LS.QuadMap(LS.DEADBAND.get(vn, 0.07))
    phi_true = TF.get("phi_true")
    if phi_true is None:
        phi_true = MN.oracle_phi(v, spec, tier_params(v, tier)) if not truth_factory else np.full(spec.p, np.nan)
    classes = ["mask", "lin", "linquad"]
    H = {"1s": 1.0, "2.5s": 2.5, "5s": 5.0}
    rows, adq = [], []
    t_run = time.time()
    log, tr = TF["simulate"]("manual", "med", seed, 400.0, "intermediate", False, 0.03)
    logT, trT = TF["simulate"]("manual", "med", seed + 50, 300.0, "intermediate", False, 0.03)
    t = np.arange(log.t_span[0] + 2, log.t_span[1] - 2, 0.02)
    lnd, rep, fn = ee_pos_fit(log, spec, tmap, t, seed, 25)
    fp = MN.fit_rows(spec, fn, rep.sample_weights(t) * fn["ok"])
    # all data with pose coverage (defect-free logs; assisted-heading segments kept: the OE disturbance-state model is a
    # prediction-error method, and on torpedo the qualification flags most of the calibration split)
    d = OE.oe_data_logsim(lnd, spec, rep, fn["lag"],
                          weights=np.ones(len(np.arange(lnd.t_span[0] + 2.0, lnd.t_span[1] - 2.0, 0.025))))
    span = d.t[-1] - d.t[0]
    train = d.t < d.t[0] + 0.7 * span
    cal = ~train
    nz = OE.Noise(sw=np.maximum(np.array(fp["sigma"]) * 0.5, 1e-3))
    fits = {}
    for c in classes:
        oc = OE.from_mine_spec(spec, OE.class_extras(c, spec.kind), label=c)
        if c == "mask":
            fits[c] = OE.fit_oe(d, oc, fp["phi"], noise=nz, mask=train)
        else:                                    # nested classes: warm start from the previous (smaller) class
            prev = fits[classes[classes.index(c) - 1]]
            ph0 = OE.project_to_spec(prev["phi"], prev["names"], oc)
            fits[c] = OE.fit_oe(d, oc, ph0, noise=fits["mask"]["noise"], mask=train, maxit=80,
                                iota0=prev["theta"][prev["prob"].pm.n:], delay_starts=(), warm=prev)
    # calibration split: frozen-parameter smoothers with the mask fit's noise model (common)
    nzA = fits["mask"]["noise"]
    sms = {c: OE.smooth_frozen(fits[c], d, mask=cal, noise=nzA) for c in classes}
    costs = [sms[c]["cost"] if sms[c] is not None else np.inf for c in classes]
    wts = UQ.pseudo_bma(costs)
    # adequacy tests (item 3)
    ds = AD.disturbance_score(fits["mask"])
    ds0 = AD.disturbance_score(fits["mask"], predictive=False)
    pt_lq = AD.predictive_test(sms["mask"], sms["linquad"])
    pt_l = AD.predictive_test(sms["mask"], sms["lin"])
    adq.append(dict(vehicle=vn, tier=tier, seed=seed, dist_p=ds["p"], dist_flag=ds["flag"],
                    dist_p_rows=str(np.round(ds["p_rows"], 4).tolist()), dist_contemp_p=ds0["p"],
                    dist_contemp_flag=ds0["flag"],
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
    rows.append(dict(vehicle=vn, tier=tier, seed=seed, kind="phi_est", truth=TF.get("label", ""),
                     names=json.dumps(fits["mask"]["names"]), phi=json.dumps(fits["mask"]["phi"].tolist()),
                     sd=json.dumps(np.sqrt(np.maximum(np.diag(fits["mask"]["cov"]), 0)).tolist())))
    rows.append(dict(vehicle=vn, tier=tier, seed=seed, kind="phi_z", cov95_phi=float(np.mean(np.abs(zf) < 1.96)),
                     z_absmed=float(np.median(np.abs(zf))), n_coord=len(zf)))
    return rows, adq


def cell_pseudo_true(vn, tier, truth_factory=None, T=2400.0):
    """Large-sample pseudo-true of the identifier class under the OE criterion for the item-2 design: the same
    profile (manual, med, intermediate), coloured disturbance and sensors, one long log (T s), OE mask fit on all of
    it (its own FIM sd is reported so the residual sampling error of the reference is visible)."""
    seed = 29000 + 100 * VEH.index(vn)
    TF = _factory(truth_factory)(vn, tier, seed)
    v = TF["vehicle"]
    spec = MN.make_spec(v, db=LS.DEADBAND.get(vn, 0.07))
    tmap = LS.QuadMap(LS.DEADBAND.get(vn, 0.07))
    log, tr = TF["simulate"]("manual", "med", seed, T, "intermediate", False, 0.03)
    t = np.arange(log.t_span[0] + 2, log.t_span[1] - 2, 0.02)
    lnd, rep, fn = ee_pos_fit(log, spec, tmap, t, seed, 25)
    fp = MN.fit_rows(spec, fn, rep.sample_weights(t) * fn["ok"])
    # all data with pose coverage (defect-free logs; assisted-heading segments kept: the OE disturbance-state model is a
    # prediction-error method, and on torpedo the qualification flags most of the calibration split)
    d = OE.oe_data_logsim(lnd, spec, rep, fn["lag"],
                          weights=np.ones(len(np.arange(lnd.t_span[0] + 2.0, lnd.t_span[1] - 2.0, 0.025))))
    res = OE.fit_oe(d, OE.from_mine_spec(spec), fp["phi"], noise=OE.Noise(sw=np.maximum(np.array(fp["sigma"]) * 0.5, 1e-3)))
    return [dict(vehicle=vn, tier=tier, seed=seed, kind="pseudo_true", T=T, truth=TF.get("label", ""),
                 names=json.dumps(res["names"]), phi=json.dumps(res["phi"].tolist()),
                 sd=json.dumps(np.sqrt(np.maximum(np.diag(res["cov"]), 0)).tolist()), wall_s=res["wall_s"])]


def write_csv(path, rows):
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def run_cell(cell):
    if cell["part"] == "multi":                         # packed job: several cells, rows concatenated
        out = {}
        for c in cell["cells"]:
            for k, v in run_cell(c).items():
                out.setdefault(k, []).extend(v)
        return out
    if cell["part"] == "p1":
        return {"rows": cell_p1(cell["vehicle"], cell["profile"], cell["skill"], int(cell["sd"]))}
    if cell["part"] == "pt":
        return {"rows": cell_pseudo_true(cell["vehicle"], cell["tier"], cell.get("truth_factory"))}
    rows, adq = cell_p23(cell["vehicle"], cell["tier"], int(cell["sd"]), cell.get("truth_factory"))
    return {"rows": rows, "adq": adq}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    raw = json.load(open(a.cells))
    cells = raw.get("jobs") if isinstance(raw, dict) else raw
    cell = cells[a.job]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    out = run_cell(cell)
    part = cell["cells"][0]["part"] if cell["part"] == "multi" else cell["part"]
    tag = f"{part}_{a.job:04d}"
    for k, rows in out.items():
        write_csv(os.path.join(a.out, f"{tag}_{k}.csv"), rows)
    json.dump(dict(cell=cell, seconds=time.time() - t0), open(os.path.join(a.out, f"{tag}_cell.json"), "w"))
    met = {"seconds": time.time() - t0, "n_rows": float(len(out["rows"]))}
    json.dump(met, open(os.path.join(a.out, "metrics.json"), "w"))


if __name__ == "__main__":
    main()
