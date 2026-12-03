"""C1-SPARSE analysis: 1-DOF certificates (no lag / lag), 3-DOF sparse probes, H1b comparison.
Writes results_cert1d.csv, results_lag1d.csv, results_3dof_sparse.csv, results_h1b.csv, h1b_comparison.csv,
diagnostics.json."""
import json, os
import numpy as np
import pandas as pd

R = os.path.expanduser("~/hydroid/docs/experiments/C1-SPARSE")
diag = {}

# ---------------- 1-DOF certificates
rs = [json.loads(l) for l in open(f"{R}/raw/cert1d.jsonl")]
nol = pd.DataFrame([r for r in rs if r["lag"] is None])
lag = pd.DataFrame([r for r in rs if r["lag"] is not None])
nol.to_csv(f"{R}/results_cert1d.csv", index=False)
d1 = {}
for nm in ("kappa", "gamma"):
    c, n, b = nol[f"relsd_lb_cert_{nm}"], nol[f"relsd_lb_numeric_{nm}"], nol[f"relsd_best_stored_{nm}"]
    d1[nm] = dict(n_cells=int(c.notna().sum()), cert_over_numeric_median=float((c / n).median()),
                  cert_over_numeric_min=float((c / n).min()), n_cert_above_achieved=int((c > b).sum()),
                  min_cert_margin_vs_stored=float(nol[f"cert_margin_min_{nm}"].min()),
                  max_residual_slack=float(nol[f"slack_{nm}"].max()),
                  tightness_cert_over_best_median=float((c / b).median()))
d1["n_trajectories_checked"] = int(nol["n_checked"].sum())
diag["cert_1dof_nolag"] = d1
if len(lag):
    lag.to_csv(f"{R}/results_lag1d.csv", index=False)
    dl = {}
    for nm in ("beta", "kappa", "gamma"):
        dl[nm] = dict(violations=int(lag[f"violations_{nm}"].sum()), min_cert_margin=float(lag[f"cert_margin_min_{nm}"].min()),
                      tightness_median=float((lag[f"relsd_lb_cert_{nm}"] / lag[f"relsd_best_{nm}"]).median()))
    dl["beta_floor_nolag_1_over_sqrtT"] = float(1 / np.sqrt(25.0))
    dl["beta_cert_by_cell"] = lag[["Pi1", "lag", "relsd_lb_cert_beta", "relsd_best_beta"]].to_dict("records")
    dl["n_random_adm"] = int(lag.n_rand_adm.sum()); dl["n_opt_adm"] = int(lag.n_opt_adm.sum())
    diag["cert_1dof_lag"] = dl

# ---------------- 3-DOF sparse probes
pr = []
for f in ("probe3_cat1.log", "probe3_cat6.log"):
    p = f"{R}/raw/{f}"
    if os.path.exists(p):
        pr += [json.loads(l) for l in open(p) if l.startswith("{")]
q3 = {tuple(json.loads(l)["cell"])[:2]: json.loads(l) for l in open(os.path.expanduser("~/hydroid/docs/experiments/MVE-Q3/raw/traj_3dof.jsonl"))}
dense2 = {tuple(json.loads(l)["cell"])[:2]: json.loads(l) for l in open(os.path.expanduser("~/hydroid/docs/experiments/MVE-Q3/raw/sdp_3dof.jsonl"))}
rows = []
for d in pr:
    key = ("cat", d["Lx"])
    t = q3.get(key, {})
    best = min(t.get("rand_relsd_min", {}).get(d["param"], np.inf), t.get("opt_relsd_min", {}).get(d["param"], np.inf))
    rows.append(dict(vehicle="cat", Lx=d["Lx"], param=d["param"], sparse3_cert=d["relsd_lb_cert"],
                     sparse3_numeric=d["relsd_lb_numeric"], dense2_numeric=dense2.get(key, {}).get("relsd_lb", {}).get(d["param"]),
                     best_achieved_MVEQ3=best, tightness=d["relsd_lb_cert"] / best, secs=d["secs"], rss_mb=d["rss_mb"]))
pd.DataFrame(rows).to_csv(f"{R}/results_3dof_sparse.csv", index=False)
diag["sparse3_probe"] = rows


# ---------------- H1b
def auc(score, label):
    s, y = np.asarray(score), np.asarray(label).astype(bool)
    if y.all() or (~y).all():
        return np.nan
    pos, neg = s[y], s[~y]
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def spearman(a, b):
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


if os.path.exists(f"{R}/raw/h1b_sdp.jsonl") and os.path.exists(f"{R}/raw/h1b_traj.jsonl"):
    S = {tuple(d["cell"]): d for d in map(json.loads, open(f"{R}/raw/h1b_sdp.jsonl")) if d["param"] == "Yvv/m22"}
    Tr = {tuple(d["cell"]): d for d in map(json.loads, open(f"{R}/raw/h1b_traj.jsonl"))}
    rows = []
    m11, d2u, d2v = 34.0, 18.0, 42.5
    for c in sorted(set(S) & set(Tr)):
        yt, m22, Lx = c
        best = min(Tr[c]["rand_relsd_min[Yvv/m22]"], Tr[c]["opt_relsd_min[Yvv/m22]"])
        rows.append(dict(yt=yt, m22=m22, Lx=Lx, lb_cert=S[c]["relsd_lb_cert"], best=best,
                         Pi1u=Lx / (m11 / d2u), Pi1v=0.625 * Lx / (m22 / d2v),
                         n_rand_adm=Tr[c]["n_rand_adm"], n_opt_adm=Tr[c]["n_opt_adm"]))
    H = pd.DataFrame(rows)
    H["tight"] = H.lb_cert / H.best
    H.to_csv(f"{R}/results_h1b.csv", index=False)
    n = len(H)
    y = np.log(H.best.values)
    X = np.c_[np.ones(n), np.log(H.Pi1u), np.log(H.Pi1v)]

    def loo(Xm):
        pred = np.empty(n)
        for i in range(n):
            m = np.ones(n, bool); m[i] = False
            cf, *_ = np.linalg.lstsq(Xm[m], y[m], rcond=None)
            pred[i] = Xm[i] @ cf
        return np.exp(pred)
    lb = np.log(H.lb_cert.values)
    cal = np.exp(np.array([lb[i] + np.median(np.delete(y - lb, i)) for i in range(n)]))
    preds = {"SDP_bound_cert": H.lb_cert.values, "SDP_calibrated_loo": cal, "Pi_regression_loo": loo(X)}
    comp = []
    best = H.best.values
    s_grid = np.exp(np.linspace(np.log(0.1 / best.max()), np.log(0.1 / best.min()), 41))
    for name, p in preds.items():
        lab, sc, pv, per = [], [], [], []
        for s in s_grid:
            yy = best * s <= 0.1
            lab.append(yy); sc.append(-np.log(p * s)); pv.append(p * s <= 0.1)
            a = auc(-np.log(p * s), yy)
            if not np.isnan(a):
                per.append(a)
        lab, sc, pv = map(np.concatenate, (lab, sc, pv))
        comp.append(dict(predictor=name, n_cells=n, spearman_vs_achieved=spearman(p, best),
                         auc_geometry_mean=float(np.mean(per)) if per else np.nan,
                         false_infeasible_rate=float((~pv & lab).sum() / max(1, lab.sum())),
                         false_feasible_rate=float((pv & ~lab).sum() / max(1, (~lab).sum())),
                         median_abs_log_err=float(np.median(np.abs(np.log(p) - y))) if "bound_cert" not in name else np.nan))
    pd.DataFrame(comp).to_csv(f"{R}/h1b_comparison.csv", index=False)
    diag["h1b"] = dict(cells=n, violations=int((H.lb_cert > H.best).sum()), tightness_median=float(H.tight.median()),
                       comparison=comp)

json.dump(diag, open(f"{R}/diagnostics.json", "w"), indent=1, default=float)
print(json.dumps(diag, indent=1, default=float)[:6000])

# ---------------- cluster (dense order 3 3-DOF, order 4 1-DOF)
import glob
CR = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster/hydroid-c1-dense3-1/results")
cl = [json.load(open(f)) for f in glob.glob(f"{CR}/*/artifacts/result_*.json")]
rows = []
for d in cl:
    c = d["cell"]
    rows.append(dict(tag=d["tag"], kind=c["kind"], veh=c.get("veh"), yt=c.get("yt"), m22=c.get("m22"), Lx=c.get("Lx"),
                     Pi1=c.get("Pi1"), lag=c.get("lag"), order=c.get("order", 3), dense=c.get("dense"), param=d["param"],
                     relsd_lb_cert=d["relsd_lb_cert"], relsd_lb_numeric=d["relsd_lb_numeric"],
                     numeric_status=d.get("numeric_status"), residual_slack=d["residual_slack"], total_s=d["total_s"],
                     rss_mb=d["rss_mb"]))
CLdf = pd.DataFrame(rows)
CLdf.to_csv(f"{R}/results_cluster.csv", index=False)
diag["cluster"] = rows
if len(CLdf) and os.path.exists(f"{R}/results_h1b.csv"):
    H = pd.read_csv(f"{R}/results_h1b.csv")
    dd = CLdf[(CLdf.veh == "catdiff")]
    if len(dd):
        H = H.merge(dd[["yt", "m22", "Lx", "relsd_lb_cert"]].rename(columns={"relsd_lb_cert": "lb_dense"}), on=["yt", "m22", "Lx"], how="left")
        H.to_csv(f"{R}/results_h1b.csv", index=False)
        Hd = H.dropna(subset=["lb_dense"])
        if len(Hd) >= 4:
            best = Hd.best.values
            comp = [dict(predictor="SDP_dense3_cert", n_cells=len(Hd), spearman_vs_achieved=spearman(Hd.lb_dense, best),
                         violations=int((Hd.lb_dense > best).sum()), tightness_median=float((Hd.lb_dense / best).median()))]
            yv = np.log(best); n = len(Hd)
            X = np.c_[np.ones(n), np.log(Hd.Pi1u), np.log(Hd.Pi1v)]
            pr_ = np.empty(n)
            for i in range(n):
                m = np.ones(n, bool); m[i] = False
                cf, *_ = np.linalg.lstsq(X[m], yv[m], rcond=None); pr_[i] = X[i] @ cf
            comp.append(dict(predictor="Pi_regression_loo_same_cells", n_cells=n, spearman_vs_achieved=spearman(np.exp(pr_), best)))
            comp.append(dict(predictor="SDP_sparse3_cert_same_cells", n_cells=n, spearman_vs_achieved=spearman(Hd.lb_cert, best)))
            diag["h1b_dense"] = comp
            print(json.dumps(comp, indent=1))
json.dump(diag, open(f"{R}/diagnostics.json", "w"), indent=1, default=float)
