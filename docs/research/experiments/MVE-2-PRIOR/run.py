"""MVE-2-PRIOR (H7/H8 seeds, exploratory, DEV300 only). Learned vs physics vs hybrid prior over the scale-free
identifiable targets; information deficit of an 18x12 pool session; OOD/fallback signal.

Run: cd ~/hydroid && OMP_NUM_THREADS=4 JAX_PLATFORMS=cpu PYTHONPATH=. nice -n 15 \
     ~/.cache/hydroid-venv/bin/python docs/experiments/MVE-2-PRIOR/run.py [--quick]
Outputs (this folder): predictions.csv, results_by_target.csv, results_summary.csv, h7.csv, h8.json, diagnostics.json,
provenance.json, cache.npz.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import pathlib
import subprocess
import sys
import time
import warnings

import numpy as np

warnings.simplefilter("ignore", RuntimeWarning)
from hydroid.learn import data as DA, deficit as DF, features as FE, metrics as ME, models as MO, targets as TG  # noqa

OUT = pathlib.Path(__file__).resolve().parent
FAMS = DA.DEV_FAMILIES
LEARNED = ["L_ens", "H_ens", "L_gp", "H_gp"]
CALS = ("raw", "cal", "fcal")      # raw model sd | inner random-CV variance recalibration | inner leave-family-out one
ARMS = ["P", "Pcal"] + [f"{m}_{c}" for m in LEARNED for c in CALS]
EPS_GRID = (0.0, 0.1, 0.3)
H7_ARMS = ["Pcal", "L_ens_cal", "H_ens_cal", "L_gp_cal", "H_gp_cal"]


def build(items):
    X, Xp, Y, MU, SD, PT, SDD = [], [], [], [], [], [], {e: [] for e in EPS_GRID}
    pis = []
    for it in items:
        x, fnames = FE.descriptor(it["design"], it["prior_vehicle"])
        mu, sd, pt = TG.prior_predictive(it, it["design"], n=2000)
        z, pnames = FE.prior_features(mu, TG.NAMES)
        X.append(x)
        Xp.append(z)
        Y.append(TG.truth_targets(it))
        MU.append(mu)
        SD.append(sd)
        PT.append(pt)
        for e in EPS_GRID:
            s, pi = DF.session_sd(it, eps=e)
            SDD[e].append(s)
            if e == DF.EPS_MODEL:
                pis.append(pi)
    return dict(X=np.array(X), Xp=np.array(Xp), Y=np.array(Y), MU=np.array(MU), SD=np.array(SD), PT=np.array(PT),
                SDD={e: np.array(v) for e, v in SDD.items()}, fnames=fnames, pnames=pnames, pis=pis)


def folds(fam, seed=0):
    rng = np.random.default_rng(seed)
    cv = np.zeros(len(fam), int)
    for f in FAMS:
        idx = np.where(fam == f)[0]
        rng.shuffle(idx)
        cv[idx] = np.arange(len(idx)) % 5
    lofo = np.array([FAMS.index(f) for f in fam])
    return {"cv5": cv, "lofo": lofo}


def _factory(name, quick):
    if name.endswith("ens"):
        return lambda: MO.DeepEnsemble(members=5, steps=800 if quick else 2000)
    return lambda: MO.ARDGP(restarts=1 if quick else 2)


def _cal_factor(fac, X, Y, groups):
    """Per-target sd inflation factor sqrt(mean z^2) from inner out-of-fold predictions (clipped to [0.5, 20])."""
    Z = np.full(Y.shape, np.nan)
    for g in np.unique(groups):
        te, tr = groups == g, groups != g
        mu, var, _ = fac().fit(X[tr], Y[tr]).predict(X[te])
        Z[te] = (Y[te] - mu) / np.sqrt(var)
    c = np.sqrt(np.nanmean(Z ** 2, 0))
    return np.clip(np.where(np.isfinite(c), c, 1.0), 0.5, 20.0)


def run_fold(D, tr, te, quick, fam):
    X, Xp, Y, MU, SD = D["X"], D["Xp"], D["Y"], D["MU"], D["SD"]
    out = {}
    cfac = {}
    out["P"] = (MU[te], SD[te], np.zeros_like(MU[te]))
    r = Y[tr] - MU[tr]
    shift = np.nanmean(r, 0)
    sdc = np.sqrt(np.nanmean((r - shift) ** 2, 0))
    out["Pcal"] = (MU[te] + shift, np.broadcast_to(sdc, MU[te].shape).copy(), np.zeros_like(MU[te]))
    XH = np.hstack([X, Xp])
    rng = np.random.default_rng(len(tr) * 7 + int(te[0]))
    g_rand = np.zeros(len(tr), int)
    for f in np.unique(fam[tr]):
        idx = np.where(fam[tr] == f)[0]
        rng.shuffle(idx)
        g_rand[idx] = np.arange(len(idx)) % 4
    g_fam = np.array([FAMS.index(f) for f in fam[tr]])
    for name in LEARNED:
        fac = _factory(name, quick)
        hyb = name.startswith("H")
        Xa = XH if hyb else X
        Ya = (Y - MU) if hyb else Y
        mu, var, epi = fac().fit(Xa[tr], Ya[tr]).predict(Xa[te])
        if hyb:
            mu = MU[te] + mu
        c_id = _cal_factor(fac, Xa[tr], Ya[tr], g_rand)
        c_fam = _cal_factor(fac, Xa[tr], Ya[tr], g_fam)
        cfac[name] = dict(cal=c_id.tolist(), fcal=c_fam.tolist())
        out[f"{name}_raw"] = (mu, np.sqrt(var), epi)
        out[f"{name}_cal"] = (mu, np.sqrt(var) * c_id, epi)
        out[f"{name}_fcal"] = (mu, np.sqrt(var) * c_fam, epi)
    # OOD: kNN distance in standardised descriptor space (train scaler), normalised by train LOO 5-NN median
    sc = MO._Scaler().fit(X[tr])
    A, B = sc(X[tr]), sc(X[te])
    dtr = np.sqrt(MO._sqd(A, A))
    np.fill_diagonal(dtr, np.inf)
    ref = np.median(np.sort(dtr, 1)[:, :5].mean(1))
    dte = np.sqrt(MO._sqd(B, A))
    knn = np.sort(dte, 1)[:, :5].mean(1) / ref
    yvar = np.nanvar(Y[tr], 0)
    rvar = np.nanvar(Y[tr] - MU[tr], 0)
    return out, knn, yvar, rvar, cfac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    items = DA.load()
    fam = np.array([it["meta"]["family"] for it in items])
    seeds = np.array([int(it["meta"]["seed"]) for it in items])
    cards = [it["meta"]["card"] for it in items]
    D = build(items)
    print(f"built {len(items)} vehicles, {D['X'].shape[1]} descriptor features, {time.time() - t0:.0f}s", flush=True)
    N, T = D["Y"].shape
    F = folds(fam)
    arms = ARMS
    calf = {}
    pred = {s: {arm: [np.full((N, T), np.nan) for _ in range(3)] for arm in arms} for s in F}
    knn = {s: np.full(N, np.nan) for s in F}
    dis = {s: {arm: np.full(N, np.nan) for arm in arms} for s in F}
    for s, f in F.items():
        for k in np.unique(f):
            te, tr = np.where(f == k)[0], np.where(f != k)[0]
            if s == "lofo":
                assert not set(fam[tr]) & set(fam[te]), "leave-family-out leak"
            ck = OUT / f".fold_{s}_{k}{'_q' if a.quick else ''}.pkl"
            if ck.exists():
                out, kn, yvar, rvar, cf = pickle.loads(ck.read_bytes())
            else:
                out, kn, yvar, rvar, cf = run_fold(D, tr, te, a.quick, fam)
                ck.write_bytes(pickle.dumps((out, kn, yvar, rvar, cf)))
            calf[f"{s}|{k}"] = cf
            knn[s][te] = kn
            for arm, (mu, sd, epi) in out.items():
                pred[s][arm][0][te], pred[s][arm][1][te], pred[s][arm][2][te] = mu, sd, epi
                if arm in ("P", "Pcal"):
                    continue
                norm = rvar if arm.startswith("H") else yvar
                dis[s][arm][te] = np.nanmean(np.where(np.isfinite(D["Y"][te]), epi / norm, np.nan), 1)
            print(f"{s} fold {k} done {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(OUT / "cache.npz", **{f"{s}_{arm}_{j}": pred[s][arm][j] for s in F for arm in arms
                                             for j in range(3)},
                        Y=D["Y"], MU=D["MU"], SD=D["SD"], X=D["X"], **{f"SDD_{e}": D["SDD"][e] for e in EPS_GRID},
                        **{f"knn_{s}": knn[s] for s in F}, **{f"dis_{s}_{arm}": dis[s][arm] for s in F for arm in arms})
    (OUT / "cal_factors.json").write_text(json.dumps(calf, indent=1))
    analyse(D, F, pred, knn, dis, fam, seeds, cards, arms, t0, a.quick)


def scores(y, mu, sd):
    return ME.nll(y, mu, sd), ME.crps(y, mu, sd), ME.cover90(y, mu, sd), np.abs(y - mu)


def analyse(D, F, pred, knn, dis, fam, seeds, cards, arms, t0, quick):
    Y, N, T = D["Y"], *D["Y"].shape
    vid = np.repeat(np.arange(N)[:, None], T, 1)
    tix = np.repeat(np.arange(T)[None, :], N, 0)
    ok = np.isfinite(Y)
    # ---------------- predictions.csv (long)
    S = {}
    with open(OUT / "predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "arm", "vehicle", "family", "seed", "target", "y", "mu", "sd", "nll", "crps", "cover90",
                    "abserr"])
        for s in F:
            for arm in arms:
                mu, sd, _ = pred[s][arm]
                nl, cr, cv, ae = scores(Y, mu, sd)
                S[(s, arm)] = dict(nll=nl, crps=cr, cov=cv, ae=ae)
                for i, t in zip(*np.where(ok)):
                    w.writerow([s, arm, i, fam[i], seeds[i], TG.NAMES[t], f"{Y[i, t]:.5f}", f"{mu[i, t]:.5f}",
                                f"{sd[i, t]:.5f}", f"{nl[i, t]:.4f}", f"{cr[i, t]:.5f}", int(cv[i, t]), f"{ae[i, t]:.5f}"])
    # ---------------- per target / group results with vehicle-cluster bootstrap CIs
    groups = {f"t:{n}": (tix == j) for j, n in enumerate(TG.NAMES)}
    for m in TG.MODES:
        groups[f"mode:{m}"] = np.isin(tix, [j for j, n in enumerate(TG.NAMES) if TG.mode_of(n) == m])
    for k in TG.KINDS:
        groups[f"kind:{k}"] = np.isin(tix, [j for j, n in enumerate(TG.NAMES) if TG.kind_of(n) == k])
    groups["all"] = np.ones_like(tix, bool)
    rows = []
    for s in F:
        for g, gm in groups.items():
            for famsel in ("all",) + FAMS:
                fm = np.ones(N, bool) if famsel == "all" else fam == famsel
                m = ok & gm & fm[:, None]
                if m.sum() == 0:
                    continue
                for arm in arms:
                    sc = S[(s, arm)]
                    r = dict(split=s, group=g, family=famsel, arm=arm, n=int(m.sum()))
                    for key in ("nll", "crps", "cov", "ae"):
                        e, lo, hi = ME.boot_mean(sc[key][m], vid[m], n=1000)
                        r[key], r[key + "_lo"], r[key + "_hi"] = e, lo, hi
                    if arm != "P":
                        for key in ("nll", "crps"):
                            dlt = sc[key][m] - S[(s, "P")][key][m]
                            e, lo, hi = ME.boot_mean(dlt, vid[m], n=1000)
                            r[f"d{key}_vsP"], r[f"d{key}_vsP_lo"], r[f"d{key}_vsP_hi"] = e, lo, hi
                    rows.append(r)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("split", "group", "family", "arm", "n"), k))
    with open(OUT / "results_by_target.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"results written {time.time() - t0:.0f}s", flush=True)
    # ---------------- H7: deficit vs gain
    h7rows = []
    h7 = {}
    for e in EPS_GRID:
        sdd = D["SDD"][e]
        defi = DF.deficit(sdd, D["SD"])
        for s in F:
            for arm in H7_ARMS:
                mu, sd, _ = pred[s][arm]
                g_prior = S[(s, "P")]["nll"] - S[(s, arm)]["nll"]                     # prior-level gain (log score)
                g_ae = S[(s, "P")]["ae"] - S[(s, arm)]["ae"]
                eP = DF.posterior_sq_err(Y, D["MU"], D["SD"], sdd)
                eL = DF.posterior_sq_err(Y, mu, sd, sdd)
                g_post = 0.5 * np.log(np.maximum(eP, 1e-12) / np.maximum(eL, 1e-12))     # log RMSE ratio after budget
                m = ok & np.isfinite(defi)
                res = {}
                for gname, g in (("prior_nll", g_prior), ("prior_abserr", g_ae), ("post_logrmse", g_post)):
                    # vehicle x target level
                    r_vt = ME.boot_spearman(defi[m], g[m], vid[m], n=500)
                    # per-mode level (12 targets; means over vehicles), bootstrap over vehicles
                    md = np.array([np.nanmean(np.where(m[:, j], defi[:, j], np.nan)) for j in range(T)])
                    mg = np.array([np.nanmean(np.where(m[:, j], g[:, j], np.nan)) for j in range(T)])
                    rng = np.random.default_rng(1)
                    bs = []
                    for b in range(500):
                        pick = rng.integers(N, size=N)
                        mm = m[pick]
                        dd = np.array([np.nanmean(np.where(mm[:, j], defi[pick, j], np.nan)) for j in range(T)])
                        gg = np.array([np.nanmean(np.where(mm[:, j], g[pick, j], np.nan)) for j in range(T)])
                        okj = np.isfinite(dd) & np.isfinite(gg)
                        from scipy.stats import spearmanr
                        bs.append(spearmanr(dd[okj], gg[okj]).statistic)
                    from scipy.stats import spearmanr
                    okj = np.isfinite(md) & np.isfinite(mg)
                    r_mode = (float(spearmanr(md[okj], mg[okj]).statistic), float(np.nanpercentile(bs, 2.5)),
                              float(np.nanpercentile(bs, 97.5)))
                    res[gname] = dict(vt=r_vt, mode=r_mode, mode_deficit=md.tolist(), mode_gain=mg.tolist())
                    h7rows.append(dict(eps=e, split=s, arm=arm, gain=gname, rho_vt=r_vt[0], rho_vt_lo=r_vt[1],
                                       rho_vt_hi=r_vt[2], rho_mode=r_mode[0], rho_mode_lo=r_mode[1],
                                       rho_mode_hi=r_mode[2]))
                h7[f"{e}|{s}|{arm}"] = res
    with open(OUT / "h7.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(h7rows[0]))
        w.writeheader()
        for r in h7rows:
            w.writerow(r)
    # per-mode table (eps 0.1, H_ens and L_ens)
    modetab = []
    defi = DF.deficit(D["SDD"][DF.EPS_MODEL], D["SD"])
    for j, n in enumerate(TG.NAMES):
        r = dict(target=n, deficit=float(np.nanmean(np.where(ok[:, j], defi[:, j], np.nan))),
                 sd_data_med=float(np.nanmedian(np.where(ok[:, j], D["SDD"][DF.EPS_MODEL][:, j], np.nan))),
                 sd_prior_med=float(np.nanmedian(np.where(ok[:, j], D["SD"][:, j], np.nan))))
        for s in F:
            for arm in arms:
                r[f"{s}_{arm}_nll"] = float(np.nanmean(np.where(ok[:, j], S[(s, arm)]["nll"][:, j], np.nan)))
                r[f"{s}_{arm}_ae"] = float(np.nanmean(np.where(ok[:, j], S[(s, arm)]["ae"][:, j], np.nan)))
        modetab.append(r)
    with open(OUT / "results_per_mode.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(modetab[0]))
        w.writeheader()
        for r in modetab:
            w.writerow(r)
    # ---------------- H8: OOD flags held-out family; predicts learned < physics; fallback
    h8 = {}
    for arm in [x for x in arms if x.endswith(("_cal", "_fcal"))]:
        for sname, score in (("knn", knn), ("disagree", dis)):
            sc_cv = score["cv5"] if sname == "knn" else score["cv5"][arm]
            sc_lo = score["lofo"] if sname == "knn" else score["lofo"][arm]
            lab = np.r_[np.zeros(N, bool), np.ones(N, bool)]
            cl = np.r_[np.arange(N), np.arange(N)]
            au_flag = ME.boot_auroc(np.r_[sc_cv, sc_lo], lab, cl, n=500)
            per_fam = {f: ME.auroc(np.r_[sc_cv[fam == f], sc_lo[fam == f]],
                                   np.r_[np.zeros((fam == f).sum(), bool), np.ones((fam == f).sum(), bool)]) for f in FAMS}
            worse = {}
            for s, sc in (("lofo", sc_lo), ("cv5", sc_cv)):
                dv = np.nanmean(np.where(ok, S[(s, arm)]["nll"] - S[(s, "P")]["nll"], np.nan), 1)
                worse[s] = dict(frac_worse=float(np.mean(dv > 0)), auroc=ME.boot_auroc(sc, dv > 0, np.arange(N), n=500),
                                spearman=ME.boot_spearman(sc, dv, np.arange(N), n=500))
            thr = float(np.nanpercentile(sc_cv, 95))
            fb = {}
            for s, sc in (("lofo", sc_lo), ("cv5", sc_cv)):
                use_p = sc > thr
                nl = np.where(use_p[:, None], S[(s, "P")]["nll"], S[(s, arm)]["nll"])
                ae = np.where(use_p[:, None], S[(s, "P")]["ae"], S[(s, arm)]["ae"])
                fb[s] = dict(fallback_rate=float(use_p.mean()),
                             fallback_rate_by_family={f: float(use_p[fam == f].mean()) for f in FAMS},
                             nll_fallback=ME.boot_mean(nl[ok], vid[ok], n=500),
                             nll_learned=ME.boot_mean(S[(s, arm)]["nll"][ok], vid[ok], n=500),
                             nll_P=ME.boot_mean(S[(s, "P")]["nll"][ok], vid[ok], n=500),
                             ae_fallback=float(np.nanmean(ae[ok])), ae_learned=float(np.nanmean(S[(s, arm)]["ae"][ok])),
                             ae_P=float(np.nanmean(S[(s, "P")]["ae"][ok])),
                             nll_by_family={f: dict(fallback=float(np.nanmean(nl[fam == f][ok[fam == f]])),
                                                    learned=float(np.nanmean(S[(s, arm)]["nll"][fam == f][ok[fam == f]])),
                                                    P=float(np.nanmean(S[(s, "P")]["nll"][fam == f][ok[fam == f]])))
                                            for f in FAMS})
            h8[f"{arm}|{sname}"] = dict(auroc_flag_heldout=au_flag, auroc_flag_by_family=per_fam,
                                        predicts_worse_than_P=worse, threshold_cv95=thr, fallback=fb)
    (OUT / "h8.json").write_text(json.dumps(h8, indent=1, default=float))
    # ---------------- summary
    summ = [r for r in rows if r["group"] in ("all", "mode:u", "mode:v", "mode:r", "kind:am", "kind:dl", "kind:dq",
                                               "kind:k") and r["family"] == "all"]
    with open(OUT / "results_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in summ:
            w.writerow(r)
    # ---------------- diagnostics / provenance
    Xall = D["X"]
    forbidden = [s for s in seeds if any(lo <= s <= hi for lo, hi in DA.FORBIDDEN)]
    # truth-feature leak check: no descriptor column equals (or is perfectly rank-correlated with) a truth target
    from scipy.stats import spearmanr
    leak = []
    for j, fn in enumerate(D["fnames"]):
        for t, tn in enumerate(TG.NAMES):
            m = np.isfinite(Y[:, t])
            if np.std(Xall[m, j]) > 0:
                rr = abs(spearmanr(Xall[m, j], Y[m, t]).statistic)
                if rr > 0.995:
                    leak.append((fn, tn, rr))
    diag = dict(
        no_test_unseen_seeds=dict(ok=len(forbidden) == 0, n_forbidden=len(forbidden), seed_min=int(seeds.min()),
                                  seed_max=int(seeds.max()), guard="hydroid.learn.data.check_seed on every item"),
        no_truth_features=dict(ok=len(leak) == 0, descriptor_fields=D["fnames"], hybrid_extra_fields=D["pnames"],
                               health_read=False, near_identical_feature_target_pairs=leak,
                               note="features from Design (prims, thrusters w/o health, fins, hull, sensors) + "
                                    "PRIOR-chain predictions; tests/test_learn.py checks health/truth invariance"),
        leave_family_out=dict(ok=True, folds={f: int((fam == f).sum()) for f in FAMS},
                              note="assert in main(): train families disjoint from the held-out family; "
                                   "scalers/hyperparameters fit on train only"),
        cv5_stratified=dict(fold_sizes=[int((F["cv5"] == k).sum()) for k in range(5)]),
        n_vehicles=int(N), n_targets_finite=int(ok.sum()), quick=quick,
        card_hash_check="every design regenerated from (family, seed) matched the DEV300 card hash",
        runtime_s=time.time() - t0)
    (OUT / "diagnostics.json").write_text(json.dumps(diag, indent=1, default=float))
    sha = subprocess.run(["git", "-C", os.path.expanduser("~/hydroid"), "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", os.path.expanduser("~/hydroid"), "status", "--porcelain"],
                                capture_output=True, text=True).stdout.strip())
    prov = dict(experiment="MVE-2-PRIOR", git_sha=sha, dirty=dirty, seeds=dict(dev_min=int(seeds.min()),
                max=int(seeds.max()), n=int(N), families={f: [int(seeds[fam == f].min()), int(seeds[fam == f].max())]
                                                          for f in FAMS}, cv_fold_seed=0, model_seeds="ensemble PRNGKey(k), GP restarts rng(0)"),
                cost_usd=0.0, compute="local CPU, nice 15, OMP_NUM_THREADS=4, JAX cpu",
                truth_tier="T1-gen: HydroGen truth chain L0/L1 + truth perturbation layer (planar export); prior = "
                           "independent PRIOR chain (L0); NOT an independent physical truth",
                vehicle_set_hash=hashlib.sha1("".join(sorted(cards)).encode()).hexdigest()[:16],
                dev_dir=DA.DEV_DIR, command=" ".join(sys.argv), runtime_s=time.time() - t0,
                deficit_proxy=dict(pool=DF.POOL, budget_s_per_mode=DF.BUDGET_S, eps_grid=EPS_GRID,
                                   tau_corr=DF.TAU_CORR, bollard_sd=DF.BOLLARD_SD))
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=1, default=float))
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
