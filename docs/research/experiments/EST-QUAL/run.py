"""EST-QUAL driver: (1) detection / false-positive rates of hydroid.est.qualify on synthetic logs with known
injected defects; qualified vs naive scale-free fit; anchor recovery. (2) Apply to D1/D2 (converted T4 logs) and
the scale-aware reparameterisation (identifiability report, ratios, anchors).
Run: cd ~/hydroid && OMP_NUM_THREADS=4 nice -n 15 python3 -I docs/experiments/EST-QUAL/run.py [n_logs]
Waits (polls every 30 s) whenever MemAvailable <= 2,000,000 kB (shared machine)."""
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import numpy as np  # noqa: E402

from hydroid.data.schema import VehicleLog  # noqa: E402
from hydroid.data.t200 import T200Map  # noqa: E402
from hydroid.est import qualify as Q  # noqa: E402
from hydroid.est import reparam as R  # noqa: E402
from test_est import (BenchMap, DETECT, LOG_DEFECTS, SEG_DEFECTS, TRUTH, make_log,  # noqa: E402
                      segment_truth)

CACHE = Path.home() / ".cache/marine-runs/2026-12/hydroid/t4"
XLSX = CACHE / "d2_marinarium/raw/repo/rosbags/T200/T200-Public-Performance-Data-10-20V-September-2019.xlsx"
MEMLOG = []


def memgate(tag, poll_s=30, max_wait_s=4 * 3600):
    """Proceed only while MemAvailable > 2,000,000 kB; otherwise wait and retry (shared machine)."""
    waited = 0
    while True:
        kb = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1])
        if kb > 2_000_000:
            MEMLOG.append({"tag": tag, "MemAvailable_kB": kb, "waited_s": waited})
            return
        if waited >= max_wait_s:
            json.dump({"aborted_at": tag, "memlog": MEMLOG}, open(HERE / "memgate_abort.json", "w"), indent=1)
            sys.exit(3)
        print(f"MemAvailable {kb} kB <= 2,000,000 at {tag}: waiting", flush=True)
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


def fit_pair(log, tmap, rep):
    out = {}
    for mode in ("qualified", "naive"):
        (bx, by), _ = R.blocks_from_log(log, tmap, rep, naive=(mode == "naive"))
        out[mode] = (R.fit_scale_free(bx), R.fit_scale_free(by), bx, by)
    return out


# ----------------------------------------------------------------------------- synthetic
def synthetic(n_logs, seed0=1000):
    bm = BenchMap()
    rng = np.random.default_rng(7)
    seg_counts = {d: {"tp": 0, "pos": 0} for d in list(SEG_DEFECTS) + ["closed_loop_weak"]}
    seg_fp = {d: 0 for d in SEG_DEFECTS}
    n_clean_seg, clean_usable = 0, 0
    logdet = {d: {"tp": 0, "pos": 0, "fp": 0, "neg": 0, "err": []} for d in LOG_DEFECTS}
    fit_err = {m: {p: [] for p in TRUTH if p != "k"} for m in ("qualified", "naive")}
    anchor_k = []
    per_log = []
    for i in range(n_logs):
        if i % 5 == 0:
            memgate(f"synthetic {i}")
        defects = tuple(d for d in SEG_DEFECTS + LOG_DEFECTS if rng.random() < 0.5) if i >= n_logs // 4 else ()
        log, tr = make_log(seed0 + i, defects)
        rep = Q.qualify(log, bm)
        fl = rep.summary["flags"]
        # log-level
        for d, flag, key in (("offset", "TIME_OFFSET", "offset_onboard_vs_gt_s"), ("bias", "GYRO_BIAS", "gyro_bias"),
                             ("sag", "V_DEP_COMPENSATED", None)):
            hit = flag in fl
            if d in defects:
                logdet[d]["pos"] += 1
                logdet[d]["tp"] += hit
                if key:
                    logdet[d]["err"].append(abs((rep.summary[key] or 0.0) - tr[d]))
            else:
                logdet[d]["neg"] += 1
                logdet[d]["fp"] += hit
        # segment-level
        labs = segment_truth(rep, tr)
        for s, lab in zip(rep.segments, labs):
            rs = set(s["reasons"])
            if lab in seg_counts:
                seg_counts[lab]["pos"] += 1
                key = "closed_loop" if lab == "closed_loop_weak" else lab
                seg_counts[lab]["tp"] += bool(DETECT[key] & rs)
            elif lab == "clean":
                n_clean_seg += 1
                clean_usable += s["usable"]
                for d in SEG_DEFECTS:
                    seg_fp[d] += bool(DETECT[d] & rs)
        # fits
        fp = fit_pair(log, bm, rep)
        for m in ("qualified", "naive"):
            fx, fy = fp[m][0], fp[m][1]
            est = dict(zip(["M_u", "D_u", "D_uu"], fx["phi"][:3])) | dict(zip(["M_r", "D_r", "D_rr"], fy["phi"][:3]))
            for p, v in est.items():
                fit_err[m][p].append(v / tr["phi"][f"{p}/k"] - 1)
        a = R.apply_anchor(fp["qualified"][0], {"type": "param", "name": "M_u", "value": (TRUTH["M_u"], 0.05 * TRUTH["M_u"])})
        anchor_k.append(a["k"][0] / TRUTH["k"] - 1)
        per_log.append({"seed": seed0 + i, "defects": "+".join(defects) or "clean", "usable_frac": rep.summary["usable_frac"],
                        "flags": "+".join(fl), "offset_true": tr["offset"], "offset_est": rep.summary["offset_onboard_vs_gt_s"],
                        "bias_true": tr["bias"], "bias_est": rep.summary["gyro_bias"],
                        "lag_surge": rep.summary.get("lag_surge_s"), "lag_yaw": rep.summary.get("lag_yaw_s"),
                        "Mu_err_q": fit_err["qualified"]["M_u"][-1], "Mu_err_naive": fit_err["naive"]["M_u"][-1],
                        "k_anchor_err": anchor_k[-1]})
    det_rows = []
    for d, c in seg_counts.items():
        key = "closed_loop" if d == "closed_loop_weak" else d
        det_rows.append({"defect": d, "level": "segment", "reasons": "|".join(sorted(DETECT[key])), "n_pos": c["pos"],
                         "tpr": c["tp"] / max(c["pos"], 1), "n_neg": n_clean_seg,
                         "fpr": (seg_fp[d] / max(n_clean_seg, 1)) if d in seg_fp else np.nan})
    for d, c in logdet.items():
        det_rows.append({"defect": d, "level": "log", "n_pos": c["pos"], "tpr": c["tp"] / max(c["pos"], 1),
                         "n_neg": c["neg"], "fpr": c["fp"] / max(c["neg"], 1),
                         "est_abs_err_median": float(np.median(c["err"])) if c["err"] else np.nan,
                         "est_abs_err_p90": float(np.percentile(c["err"], 90)) if c["err"] else np.nan})
    det_rows.append({"defect": "clean_segments_usable", "level": "segment", "n_pos": n_clean_seg,
                     "tpr": clean_usable / max(n_clean_seg, 1)})
    fit_rows = []
    for m, d in fit_err.items():
        for p, e in d.items():
            e = np.abs(e)
            fit_rows.append({"method": m, "param": f"{p}/k", "median_abs_rel_err": float(np.median(e)),
                             "p90_abs_rel_err": float(np.percentile(e, 90)), "n_logs": len(e)})
    ak = np.abs(anchor_k)
    fit_rows.append({"method": "qualified+weighed-mass anchor (5% sd)", "param": "k",
                     "median_abs_rel_err": float(np.median(ak)), "p90_abs_rel_err": float(np.percentile(ak, 90)),
                     "n_logs": len(ak)})
    return det_rows, fit_rows, per_log


# ----------------------------------------------------------------------------- real data
ANCHORS = {   # weighed-mass + added-mass-prior anchors (mean, sd) for M_u = m + X_u'
    "D2_marinarium": {"type": "param", "name": "M_u", "value": (13.5 + 6.36, np.hypot(1.0, 0.5 * 6.36)),
                      "note": "m 13.5+-1 (VB Heavy, weighed), X_u' 6.36+-50 % (Eidsvik prior)"},
    "D1_dfki_genoa": {"type": "param", "name": "M_u", "value": (12.0 + 5.5, np.hypot(1.0, 0.5 * 5.5)),
                      "note": "m 12+-1 (std BlueROV2 11.5 + gripper; not weighed), X_u' 5.5+-50 % (Wu)"},
}


def real(tmap):
    files = sorted((CACHE / "d1_dfki_genoa/converted").glob("*.npz")) + sorted((CACHE / "d2_marinarium/converted").glob("*.npz"))
    qrows, groups, diag = [], {}, {}
    for fpath in files:
        memgate(f"real {fpath.name}")
        log = VehicleLog.load(fpath)
        rep = Q.qualify(log, tmap)
        S = rep.summary
        rc = S["reason_counts"]
        n = S["n_segments"]
        qrows.append({"dataset": log.meta["dataset"], "run": log.meta["run"], "n_seg": n, "usable_frac": S["usable_frac"],
                      "weighted_usable_s": S["weighted_usable_s"], "offset_onboard_vs_gt_s": S["offset_onboard_vs_gt_s"],
                      "offset_corr": S.get("offset_corr"), "lag_surge_s": S.get("lag_surge_s"), "lag_yaw_s": S.get("lag_yaw_s"),
                      "gyro_bias": S["gyro_bias"], "closed_loop_frac": S["closed_loop_frac"],
                      "inconsistent_frac": rc.get("inconsistent", 0) / n, "tether_force_frac": rc.get("tether_force", 0) / n,
                      "deadband_frac": rc.get("deadband", 0) / n, "gt_missing_frac": rc.get("gt_missing", 0) / n,
                      "nan_seg_frac": rc.get("nan_as_stop", 0) / n, "untestable_frac": rc.get("untestable", 0) / n,
                      "sag_V_per_100N": S.get("voltage_sag_V_per_100N"), "flags": "+".join(S["flags"])})
        if "limited cable/" in log.meta["run"] and "unlimited" not in log.meta["run"]:
            g = "D1_limited"
        elif log.meta["dataset"].startswith("D1"):
            g = "D1_unlimited"
        elif "stabilized" in log.meta["run"]:
            g = "D2_stabilized"
        else:
            g = "D2_manual"
        (bx, by), _ = R.blocks_from_log(log, tmap, rep)
        groups.setdefault(g, []).append((bx, by, log.meta["dataset"]))
        print(log.meta["run"], "usable", round(S["usable_frac"], 2), "off", S["offset_onboard_vs_gt_s"],
              "lag", S.get("lag_surge_s"), S.get("lag_yaw_s"), "flags", S["flags"], flush=True)
    rrows = []
    for g, lst in groups.items():
        memgate(f"reparam {g}")
        cat = lambda bl: R.Block(bl[0].name, np.vstack([b.Phi for b in bl]), np.concatenate([b.f for b in bl]),
                                 bl[0].names, np.vstack([b.Xi for b in bl]), bl[0].xi_names,
                                 np.concatenate([b.w for b in bl]))
        bx, by = cat([x[0] for x in lst]), cat([x[1] for x in lst])
        if (bx.w > 0).sum() < 500:
            diag[g] = {"skipped": f"only {(bx.w > 0).sum()} usable samples"}
            continue
        fx, fy = R.fit_scale_free(bx), R.fit_scale_free(by)
        m = bx.w > 0
        sub = lambda b: R.Block(b.name, b.Phi[m], b.f[m], b.names, b.Xi[m], b.xi_names, b.w[m])
        J, nm = R.sensitivity_jacobian([sub(bx), sub(by)], [fx, fy], shared_gain=True)
        idr = R.identifiability(J, nm)
        Jsep, nms = R.sensitivity_jacobian([sub(bx), sub(by)], [fx, fy], shared_gain=False)
        ids = R.identifiability(Jsep, nms)
        anc = R.anchored_identifiability(J, nm, {"surge:M_u"})
        ds = lst[0][2]
        A = ANCHORS[ds]
        a_mass = R.apply_anchor(fx, A)
        a_bench = R.apply_anchor(fx, {"type": "gain", "value": (1.0, 0.1)})
        a_mass_y = R.apply_anchor(fy, {"type": "gain", "value": a_mass["k"]})   # shared-gain transfer to yaw
        diag[g] = {"n_usable": int(m.sum()), "shared_gain": idr, "separate_gains": ids, "anchored_Mu": anc,
                   "schur_bias_loss": {"surge": R.schur_info_loss(sub(bx)), "yaw": R.schur_info_loss(sub(by))},
                   "anchor_note": A["note"]}
        for f in (fx, fy):
            for j, n in enumerate(f["names"]):
                rrows.append({"group": g, "quantity": n, "value": f["phi"][j], "sd": float(np.sqrt(f["cov"][j, j])),
                              "kind": "scale-free phi", "r2": f["r2"], "n": f["n"]})
            for j, n in enumerate(f["ratio_names"]):
                rrows.append({"group": g, "quantity": n, "value": f["ratios"][j], "sd": float(np.sqrt(f["ratio_cov"][j, j])),
                              "kind": "ratio (controller-relevant)", "r2": f["r2"], "n": f["n"]})
        for lab, a in (("anchor weighed mass", a_mass), ("anchor bench k=1+-0.1", a_bench)):
            for n, (mu, sd) in a.items():
                rrows.append({"group": g, "quantity": n, "value": mu, "sd": sd, "kind": lab})
        for n, (mu, sd) in a_mass_y.items():
            if n != "k":
                rrows.append({"group": g, "quantity": n, "value": mu, "sd": sd, "kind": "anchor weighed mass (via shared k)"})
    return qrows, rrows, diag


def main():
    n_logs = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    t0 = time.time()
    memgate("start")
    det, fitr, per_log = synthetic(n_logs)
    write_csv("synthetic_detection.csv", det)
    write_csv("synthetic_fit.csv", fitr)
    write_csv("synthetic_per_log.csv", per_log)
    t_syn = time.time() - t0
    tmap = T200Map.from_xlsx(XLSX)
    qrows, rrows, diag = real(tmap)
    write_csv("real_qualification.csv", qrows)
    write_csv("real_reparam.csv", rrows)
    cfg = Q.QualConfig().__dict__
    json.dump({"config": cfg, "n_synthetic_logs": n_logs, "synthetic_seconds": t_syn,
               "total_seconds": time.time() - t0, "reparam": diag, "memlog": MEMLOG},
              open(HERE / "diagnostics.json", "w"), indent=1, default=float)
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
