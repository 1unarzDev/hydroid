"""MVE-Q3 analysis: dominance, tightness, Pi-rule comparison. Reads raw/, writes results_1dof.csv,
results_3dof.csv, pi_comparison.csv, diagnostics.json (verdict/provenance are written by hand from these)."""
import csv, json, os, sys
import numpy as np
import pandas as pd

R = os.path.expanduser("~/hydroid/docs/experiments/MVE-Q3")
sys.path.insert(0, os.path.expanduser("~/hydroid"))
from hydroid.theory.common import DIRS_1D  # noqa: E402

TOL_REL = 1e-4      # solver-accuracy allowance (relative) used for the "with tolerance" violation count
NAMES = ("beta", "kappa", "gamma")

sdp = pd.concat([pd.read_csv(f"{R}/raw/{f}") for f in ("sdp_1dof.csv", "sdp_1dof_b.csv") if os.path.exists(f"{R}/raw/{f}")])
sdp = sdp[sdp.order == 3].drop_duplicates(["Pi1", "kappa", "Pi4"], keep="last")
tr = pd.read_csv(f"{R}/raw/traj_1dof.csv")
df = tr.merge(sdp, on=["Pi1", "kappa", "Pi4"], how="inner")

rows, viol = [], []
for _, r in df.iterrows():
    out = dict(Pi1=r.Pi1, kappa=r.kappa, Pi4=r.Pi4, n_rand_adm=r.n_rand_adm, n_opt_adm=r.n_opt_adm)
    best_ld = max(r.rand_logdet_max, r.opt_logdet_max)
    out["logdet_ub"] = r.logdet_ub
    out["logdet_best"] = best_ld
    out["logdet_margin"] = r.logdet_ub - best_ld
    out["gap_D_perdim"] = float(np.exp((r.logdet_ub - best_ld) / 3))
    for src in ("rand", "opt"):
        m = r.logdet_ub - r[f"{src}_logdet_max"]
        if m < 0:
            viol.append(dict(cell=(r.Pi1, r.kappa, r.Pi4), src=src, crit="logdet", margin=m,
                             within_tol=abs(m) <= TOL_REL * max(1, abs(r.logdet_ub))))
    for n in NAMES:
        lb = r[f"relsd_lb_{n}"]
        best = min(r[f"rand_relsd_{n}_min"], r[f"opt_relsd_{n}_min"])
        out[f"relsd_lb_{n}"] = lb
        out[f"relsd_best_{n}"] = best
        out[f"tight_{n}"] = lb / best       # <= 1 required; 1 = tight
        out[f"status_{n}"] = r[f"var_status_{n}"]
        for src in ("rand", "opt"):
            a = r[f"{src}_relsd_{n}_min"]
            if a < lb:
                viol.append(dict(cell=(r.Pi1, r.kappa, r.Pi4), src=src, crit=f"relsd_{n}", margin=(a - lb) / lb,
                                 within_tol=(lb - a) / lb <= TOL_REL))
    for i in range(len(DIRS_1D)):
        ub = r.get(f"support_{i}")
        if ub is None or pd.isna(ub):
            continue
        for src in ("rand", "opt"):
            a = r[f"{src}_support_{i}"]
            if a > ub:
                viol.append(dict(cell=(r.Pi1, r.kappa, r.Pi4), src=src, crit=f"support_{i}", margin=(ub - a) / ub,
                                 within_tol=(a - ub) / ub <= TOL_REL))
        out[f"support_tight_{i}"] = max(r[f"rand_support_{i}"], r[f"opt_support_{i}"]) / ub
    out["logdet_status"] = r.logdet_status
    out["opt_beats_rand_logdet"] = r.opt_logdet_max - r.rand_logdet_max
    rows.append(out)
res = pd.DataFrame(rows).sort_values(["Pi4", "kappa", "Pi1"])
res.to_csv(f"{R}/results_1dof.csv", index=False)

# ------------------------------------------------------------------ Pi-rule comparison (1-DOF)
band = res[(res.Pi1 >= 0.3) & (res.Pi1 <= 3.0)].copy()


def auc(score, label):
    s, y = np.asarray(score), np.asarray(label).astype(bool)
    if y.all() or (~y).all():
        return np.nan
    pos, neg = s[y], s[~y]
    gt = (pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()
    return float(gt)


def spearman(a, b):
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def pi_rule_A(d, n):
    """Parameter-free one-line rule from theory.md §2 (Pi1 sets the reachable drag/thrust ratio; Pi4 the time):
    reachable speed^2 over half the track with quadratic drag u_r^2 = 1 - exp(-Pi1) (nondim), regressor scale
    u_r^2 for gamma (u|u|), u_r for kappa (u); relSD ~ 1 / (theta * sqrt(Pi4) * regressor scale), q = 1."""
    ur2 = 1 - np.exp(-d.Pi1.values)
    if n == "gamma":
        return 1.0 / (np.sqrt(d.Pi4.values) * ur2)
    return 1.0 / (d.kappa.values * np.sqrt(d.Pi4.values) * np.sqrt(ur2))


def pi_rule_B_cv(d, n):
    """Log-linear regression of log achieved relSD on (log Pi1, log kappa, log Pi4), leave-one-cell-out."""
    X = np.c_[np.ones(len(d)), np.log(d.Pi1), np.log(d.kappa), np.log(d.Pi4)]
    y = np.log(d[f"relsd_best_{n}"].values)
    pred = np.empty(len(d))
    for i in range(len(d)):
        m = np.ones(len(d), bool)
        m[i] = False
        c, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        pred[i] = X[i] @ c
    return np.exp(pred)


def sdp_cal_cv(d, n):
    """Bound times a constant fitted leave-one-out (calibrated predictor; AUC-invariant, changes thresholds)."""
    lb = np.log(d[f"relsd_lb_{n}"].values)
    y = np.log(d[f"relsd_best_{n}"].values)
    pred = np.empty(len(d))
    for i in range(len(d)):
        m = np.ones(len(d), bool)
        m[i] = False
        pred[i] = lb[i] + np.median(y[m] - lb[m])
    return np.exp(pred)


comp_rows = []
for n in ("gamma", "kappa"):
    d = band
    best = d[f"relsd_best_{n}"].values
    preds = {"SDP_bound": d[f"relsd_lb_{n}"].values, "SDP_calibrated_cv": sdp_cal_cv(d, n),
             "Pi_rule_A_oneline": pi_rule_A(d, n), "Pi_rule_B_loglin_cv": pi_rule_B_cv(d, n),
             "Pi1_only": 1.0 / d.Pi1.values}
    for rstar in (0.05, 0.1, 0.2):
        # noise sweep: s = 1/Pi3_eff, so achieved relSD = best * s; 41 levels spanning every cell's flip point
        s_grid = np.exp(np.linspace(np.log(rstar / best.max()), np.log(rstar / best.min()), 41))
        for name, p in preds.items():
            lab, sc, pv = [], [], []
            per_s_auc = []
            for s in s_grid:
                y = best * s <= rstar
                score = -np.log(p * s) if name != "Pi1_only" else np.log(d.Pi1.values) - 1e-9 * np.log(s)
                lab.append(y); sc.append(score); pv.append(p * s <= rstar)
                a = auc(score, y)
                if not np.isnan(a):
                    per_s_auc.append(a)
            lab, sc, pv = np.concatenate(lab), np.concatenate(sc), np.concatenate(pv)
            if name == "Pi1_only":
                # one-line threshold rule on Pi1 alone: oracle-tuned threshold per noise level (generous)
                acc = np.nan
                fi = ff = np.nan
            else:
                tp = (pv & lab).sum(); tn = (~pv & ~lab).sum()
                acc = 0.5 * (tp / max(1, lab.sum()) + tn / max(1, (~lab).sum()))
                fi = float((~pv & lab).sum() / max(1, lab.sum()))      # feasible called infeasible
                ff = float((pv & ~lab).sum() / max(1, (~lab).sum()))   # infeasible called feasible
            comp_rows.append(dict(param=n, rstar=rstar, predictor=name, n_cells=len(d), n_labels=len(lab),
                                  frac_feasible=float(lab.mean()), auc_pooled=auc(sc, lab),
                                  auc_geometry_mean=float(np.mean(per_s_auc)) if per_s_auc else np.nan,
                                  n_noise_levels_mixed=len(per_s_auc), balanced_acc=acc,
                                  false_infeasible_rate=fi, false_feasible_rate=ff,
                                  spearman_vs_achieved=spearman(p, best) if name != "Pi1_only" else spearman(-d.Pi1.values, best)))
comp = pd.DataFrame(comp_rows)
comp.to_csv(f"{R}/pi_comparison.csv", index=False)

# ------------------------------------------------------------------ 3-DOF
res3 = []
viol3 = []
if os.path.exists(f"{R}/raw/sdp_3dof.jsonl") and os.path.exists(f"{R}/raw/traj_3dof.jsonl"):
    S = {tuple(json.loads(l)["cell"]): json.loads(l) for l in open(f"{R}/raw/sdp_3dof.jsonl")}
    for l in open(f"{R}/raw/traj_3dof.jsonl"):
        t = json.loads(l)
        c = tuple(t["cell"])
        if c not in S:
            continue
        s = S[c]
        best_ld = max(t["rand_logdet_max"], t["opt_logdet_max"])
        row = dict(vehicle=c[0], Lx=c[1], Ly=c[2], T=c[3], n_rand_adm=t["n_rand_adm"], n_opt_adm=t["n_opt_adm"],
                   logdet_ub=s["logdet_ub"], logdet_status=s["logdet_status"], logdet_best=best_ld,
                   gap_D_perdim=float(np.exp((s["logdet_ub"] - best_ld) / 12)))
        for src in ("rand", "opt"):
            if t[f"{src}_logdet_max"] > s["logdet_ub"]:
                viol3.append(dict(cell=c, src=src, crit="logdet", margin=s["logdet_ub"] - t[f"{src}_logdet_max"]))
        for k, lb in s["relsd_lb"].items():
            best = min(t["rand_relsd_min"][k], t["opt_relsd_min"][k])
            row[f"relsd_lb[{k}]"] = lb
            row[f"relsd_best[{k}]"] = best
            row[f"tight[{k}]"] = lb / best
            for src in ("rand", "opt"):
                if t[f"{src}_relsd_min"][k] < lb:
                    viol3.append(dict(cell=c, src=src, crit=k, margin=(t[f"{src}_relsd_min"][k] - lb) / lb))
        res3.append(row)
    pd.DataFrame(res3).to_csv(f"{R}/results_3dof.csv", index=False)

diag = dict(
    n_cells_1dof=int(len(res)), n_cells_band=int(len(band)),
    n_random_admissible_1dof=int(res.n_rand_adm.sum()), n_optimised_admissible_1dof=int(res.n_opt_adm.sum()),
    violations_1dof_strict=[{k: (list(v) if isinstance(v, tuple) else (bool(v) if isinstance(v, (bool, np.bool_)) else v)) for k, v in x.items()} for x in viol],
    n_violations_1dof_strict=len(viol), n_violations_1dof_beyond_tol=int(sum(not x["within_tol"] for x in viol)),
    violations_3dof=[{k: (list(v) if isinstance(v, tuple) else v) for k, v in x.items()} for x in viol3],
    n_cells_3dof=len(res3),
    tightness_1dof=dict(
        median_gap_D_perdim=float(res.gap_D_perdim.median()),
        median_gap_D_perdim_band=float(band.gap_D_perdim.median()),
        frac_cells_gap_D_le_2=float((res.gap_D_perdim <= 2).mean()),
        **{f"median_tight_{n}": float(res[f"tight_{n}"].median()) for n in NAMES},
        **{f"median_tight_{n}_band": float(band[f"tight_{n}"].median()) for n in NAMES},
        **{f"min_tight_{n}": float(res[f"tight_{n}"].min()) for n in NAMES}),
    solver_status_counts=res[[f"status_{n}" for n in NAMES] + ["logdet_status"]].apply(lambda c: c.value_counts().to_dict()).to_dict(),
    opt_minus_rand_logdet_median=float(res.opt_beats_rand_logdet.median()),
)
json.dump(diag, open(f"{R}/diagnostics.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in diag.items() if not k.startswith("violations")}, indent=1, default=float))
print(comp.to_string())
