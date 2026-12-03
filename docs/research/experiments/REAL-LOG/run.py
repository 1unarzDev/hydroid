"""REAL-LOG (plan_next package E): do the plateau and choose-by-control results show up on the BlueROV2 logs D1/D2?

Pre-registered in analysis_plan.json (committed alone before any held-out evaluation). Usage:
  OMP_NUM_THREADS=4 JAX_PLATFORMS=cpu nice -n 15 python3 -I docs/experiments/REAL-LOG/run.py dev     # train-only check
  OMP_NUM_THREADS=4 JAX_PLATFORMS=cpu nice -n 15 python3 -I docs/experiments/REAL-LOG/run.py main [B]
Numpy LS fits; control proxy uses hydroid.design.q1regret.RegretEval (frozen LQR recipe, tasks step + eight).
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from hydroid import planar as P  # noqa: E402
from hydroid.data.quality import gap_mask, sg_filter  # noqa: E402
from hydroid.data.schema import VehicleLog  # noqa: E402
from hydroid.data.t200 import T200Map, body_wrench  # noqa: E402
from hydroid.design import model as DM  # noqa: E402
from hydroid.est import qualify as Q  # noqa: E402

OUT = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache/marine-runs/2026-12/hydroid/t4"
XLSX = CACHE / "d2_marinarium/raw/repo/rosbags/T200/T200-Public-Performance-Data-10-20V-September-2019.xlsx"
UNITS = {
    "D2_A1030": [CACHE / "d2_marinarium/converted/rosbag2_2025_10_30-16_31_20.npz"],
    "D2_B1106m": [CACHE / "d2_marinarium/converted/rosbag2_2025_11_06-manual.npz"],
    "D1_unlimited": [CACHE / f"d1_dfki_genoa/converted/unlimited_cable__{k}.npz" for k in ("circle", "serpentine", "random")],
}
DT, SG = 0.02, 25
TRAIN_FRAC = 0.70
PREFIXES = (0.25, 0.50, 0.75, 1.00)
I = P.IDX
BASE = {0: ["u", "u|u|", "vr"], 1: ["v", "v|v|", "ur"], 2: ["r", "r|r|", "uv"]}      # sim rov identifier mask
AUG = {0: [], 1: ["uv"], 2: ["ur"]}                                                    # STRUCT-SEL aug (Y_uv, N_ur)
LINQUAD = {0: ["v", "r", "rr"], 1: ["u", "r", "|v|r", "|r|v"], 2: ["u", "v", "|v|r", "|r|v"]}  # est.oe linquad
CLASSES = {c: {d: sorted({I[b] for b in BASE[d] + ex[d]}) for d in range(3)}
           for c, ex in (("base", {0: [], 1: [], 2: []}), ("aug", AUG), ("base_linquad", LINQUAD))}
H_S, STRIDE_S = 5.0, 2.5
NRMSE_CAP = 10.0


def memgate():
    m = [ln for ln in open("/proc/meminfo") if ln.startswith("MemAvailable")][0]
    kb = int(m.split()[1])
    if kb < 2_000_000:
        raise SystemExit(f"MemAvailable {kb} kB < 2 GB: stop")


# ----------------------------------------------------------------------------------------------------- data
def build_log(path, tmap):
    log = VehicleLog.load(path)
    rep = Q.qualify(log, tmap)
    lc = Q.corrected_log(log, rep.summary)
    t0, t1 = log.t_span
    t = np.arange(t0 + 2.0, t1 - 2.0, DT)
    ok = ~gap_mask(log["gt_vel"].t, t, 0.1)
    if "gt_heading_markers" in log:
        ok &= ~gap_mask(log["gt_heading_markers"].t, t, 0.1)
    h = SG // 2 + 1
    ok &= ~(np.convolve((~ok).astype(float), np.ones(2 * h + 1), mode="same") > 0)
    uv = log.interp("gt_vel", "lin_body", t)
    if "gt_heading_markers" in log:            # D1: mocap angular velocity is noise (T4-DATA item 8) -> heading
        r = np.gradient(log.interp("gt_heading_markers", "yaw", t, angle=True), t)
    else:
        r = Q._yaw_rate_gt(log, t)
    raw = np.column_stack([uv[:, 0], uv[:, 1], r])
    raw = np.nan_to_num(raw)
    nu = np.column_stack([sg_filter(raw[:, k], SG, 2, 0, DT) for k in range(3)])
    nud = np.column_stack([sg_filter(raw[:, k], SG, 2, 1, DT) for k in range(3)])
    ls = rep.summary.get("lag_surge_s", 0.0) or 0.0
    ly = rep.summary.get("lag_yaw_s", 0.0) or 0.0
    Ws = body_wrench(lc, tmap, t - ls)
    Wy = body_wrench(lc, tmap, t - ly)
    f = np.column_stack([Ws[:, 0], Ws[:, 1], Wy[:, 5]])
    f = np.column_stack([sg_filter(np.nan_to_num(f[:, k]), SG, 2, 0, DT) for k in range(3)])
    w = rep.sample_weights(t) * ok
    w[~np.isfinite(f).all(1) | ~np.isfinite(nu).all(1)] = 0.0
    pos = (t - t[0]) / (t[-1] - t[0])
    train = pos < TRAIN_FRAC
    tr_pos = np.where(train, pos / TRAIN_FRAC, np.nan)      # position inside the training portion, 0..1
    return dict(t=t, nu=nu, nud=nud, f=f, w=w, train=train, tr_pos=tr_pos, lags=(ls, ly),
                name=Path(path).stem, vehicle=log.meta.get("vehicle"))


def build_unit(paths, tmap):
    parts = [build_log(p, tmap) for p in paths]
    return parts


# ----------------------------------------------------------------------------------------------------- fit
def regressors(nu, f, d, rows):
    ph = P.phi_np(nu)
    return np.column_stack([ph[:, rows], f[:, d], np.ones(len(nu))])


def fit_ls(parts, cls, wmul=None, ridge=1e-8):
    """Plain weighted LS per row in acceleration form: nud_d = sum_k c_k phi_k + g f_d + b (scale-free, as the
    sim's PlainLS with per-axis constant weights; tiny ridge). Physical model M_dd = 1/g, Theta = c/g, bias = b/g."""
    rows = CLASSES[cls]
    out = {"M": np.zeros(3), "Theta": np.zeros((3, P.K)), "bias": np.zeros(3), "ok": True, "n": 0, "prior_rows": []}
    fsd = np.zeros(3)
    for j, pt in enumerate(parts):
        m = pt["w_fit"] > 0
        if m.any():
            fsd = np.maximum(fsd, pt["f"][m].std(0))
    for d in range(3):
        if fsd[d] < 0.01 * fsd.max():           # input never excites this row (D2 bag 10_30 has no sway command)
            out["prior_rows"].append(d)
            continue
        As, ys, ws = [], [], []
        for j, pt in enumerate(parts):
            w = pt["w_fit"] if wmul is None else pt["w_fit"] * wmul[j]
            m = w > 0
            As.append(regressors(pt["nu"][m], pt["f"][m], d, rows[d]))
            ys.append(pt["nud"][m, d]); ws.append(w[m])
        A, y, w = np.vstack(As), np.concatenate(ys), np.concatenate(ws)
        out["n"] = len(y)
        if len(y) < 50:
            out["ok"] = False
            return out
        sw = np.sqrt(w)
        Aw = A * sw[:, None]
        sc = np.sqrt((Aw ** 2).mean(0)) + 1e-12
        G = (Aw / sc).T @ (Aw / sc) + ridge * len(y) * np.eye(A.shape[1])
        c = np.linalg.solve(G, (Aw / sc).T @ (y * sw)) / sc
        g = c[len(rows[d])]
        if not np.isfinite(g) or g <= 0:
            out["ok"] = False
            g = np.nan
        out["M"][d] = 1.0 / g
        out["Theta"][d, rows[d]] = c[:len(rows[d])] / g
        out["bias"][d] = c[-1] / g
    if out["prior_rows"] and out["ok"]:
        # unexcited row = prior-mean (GEN rov card) row, rescaled by the fitted/prior surge mass ratio (thrust scale)
        v0 = DM.make_card("rov").v
        ref = [d for d in range(3) if d not in out["prior_rows"]][0]
        s = out["M"][ref] / v0.params["M"][ref, ref]
        for d in out["prior_rows"]:
            out["M"][d] = s * v0.params["M"][d, d]
            out["Theta"][d, rows[d]] = s * v0.params["Theta"][d, rows[d]]
            out["bias"][d] = 0.0
    return out


def to_params(card, fit):
    """Planning params: template actuators/lag from the GEN rov card, fitted M and Theta, then design.model.sanitize
    (the sim pipeline's prior-informed clamps). Returns (params, n_clamped)."""
    p = copy.deepcopy(card.v.params)
    p["M"] = np.diag(fit["M"])
    p["Theta"] = fit["Theta"].copy()
    s = DM.sanitize(card, p)
    nclamp = int(np.sum(~np.isclose(np.diag(s["M"]), np.diag(p["M"])))) + int(np.sum(~np.isclose(s["Theta"], p["Theta"])))
    return s, nclamp


# ----------------------------------------------------------------------------------------------------- prediction
def windows(pt, mask):
    L = int(round(H_S / DT))
    good = (pt["w"] > 0) & mask
    cs = np.convolve(good.astype(float), np.ones(L + 1), mode="valid") >= L + 1
    st, last = [], -10 ** 9
    for i in np.flatnonzero(cs):
        if i - last >= int(round(STRIDE_S / DT)):
            st.append(i); last = i
    return np.array(st, int), L


def multistep_nrmse(parts, params, bias, mask_key, scale):
    """5-s open-loop simulation of the fitted 3-DOF model (incl. fitted bias) from the measured initial velocity,
    driven by the logged wrench; per-DOF RMS error / scale, mean over u, v, r. Returns (mean, per-dof, n_windows)."""
    Minv = 1.0 / np.diag(params["M"])
    th = params["Theta"]
    errs, nw = [], 0
    for pt in parts:
        st, L = windows(pt, pt[mask_key])
        if len(st) == 0:
            continue
        nw += len(st)
        x = pt["nu"][st].copy()
        e = np.zeros((len(st), 3))
        for k in range(L):
            fk = pt["f"][st + k]
            acc = (P.phi_np(x) @ th.T + fk + bias) * Minv
            x = x + DT * acc
            x = np.clip(np.nan_to_num(x, nan=1e3), -1e3, 1e3)
            e += (x - pt["nu"][st + k + 1]) ** 2
        errs.append(e / L)
    if nw == 0:
        return np.nan, [np.nan] * 3, 0
    e = np.vstack(errs)
    per = np.minimum(np.sqrt(e.mean(0)) / scale, NRMSE_CAP)
    return float(per.mean()), per.tolist(), nw


def onestep_nrmse(parts, fit, cls, mask_key):
    """Held-out equation-error residual of the acceleration regression (secondary prediction criterion)."""
    rows = CLASSES[cls]
    out = []
    for d in range(3):
        g = 1.0 / fit["M"][d]
        c = np.concatenate([fit["Theta"][d, rows[d]] * g, [g, fit["bias"][d] * g]])
        r, y = [], []
        for pt in parts:
            m = (pt["w"] > 0) & pt[mask_key]
            r.append(regressors(pt["nu"][m], pt["f"][m], d, rows[d]) @ c - pt["nud"][m, d]); y.append(pt["nud"][m, d])
        r, y = np.concatenate(r), np.concatenate(y)
        out.append(float(np.sqrt(np.mean(r ** 2)) / (np.std(y) + 1e-12)))
    return float(np.mean(out)), out


# ----------------------------------------------------------------------------------------------------- control proxy
class Ctrl:
    """Pseudo-regret: frozen MVE-Q1 relative LQR regret (tasks step + eight, 3 paired variants, F1b recipe
    hyperparameters as STRUCT-SEL) with the truth replaced by a data-fitted reference plant."""
    _shared = {}

    def __init__(self, card, ref_params):
        from hydroid.design import q1regret as QR
        v = copy.deepcopy(card.v)
        v.params = ref_params
        hyper = QR.load_hyper(QR.hyper_path("F1b"))
        self.ev = QR.RegretEval("rov", v, ref_params, recipes=("lqr",), n_var=3, hyper=hyper, tasks=("step", "eight"))
        self.ev._f = Ctrl._shared                          # same episode structure for every reference -> one jit

    def __call__(self, plist):
        r = self.ev.regret(plist, ("lqr",))
        return np.asarray(r["lqr"], float), np.asarray(r["lqr_signed"], float)


# ----------------------------------------------------------------------------------------------------- driver
def set_split(parts, phase):
    """phase 'dev': fit on the first 70 % of the training portion, score on its last 30 % (never the held-out).
    phase 'main': fit on training prefixes, score on the held-out last 30 % of each log."""
    for pt in parts:
        if phase == "dev":
            pt["fit_region"] = pt["train"] & (pt["tr_pos"] < 0.7)
            pt["eval"] = pt["train"] & (pt["tr_pos"] >= 0.7)
            pt["fpos"] = np.where(pt["fit_region"], pt["tr_pos"] / 0.7, np.nan)
        else:
            pt["fit_region"] = pt["train"]
            pt["eval"] = ~pt["train"]
            pt["fpos"] = pt["tr_pos"]
        pt["all"] = np.ones(len(pt["t"]), bool)


def prefix_weights(parts, frac):
    for pt in parts:
        pt["w_fit"] = pt["w"] * (pt["fit_region"] & (np.nan_to_num(pt["fpos"], nan=2.0) < frac + 1e-12))


def region_weights(parts, key):
    for pt in parts:
        pt["w_fit"] = pt["w"] * pt[key]


def block_mult(parts, rng, block_s=5.0):
    """Moving-block bootstrap as multiplicity weights: 5-s blocks of the fit region resampled with replacement."""
    out = []
    for pt in parts:
        blk = np.floor((pt["t"] - pt["t"][0]) / block_s).astype(int)
        ids = np.unique(blk[pt["w_fit"] > 0])
        cnt = np.zeros(blk.max() + 1)
        if len(ids):
            np.add.at(cnt, rng.choice(ids, len(ids), replace=True), 1.0)
        out.append(cnt[blk])
    return out


def evaluate_unit(name, parts, card, refs, B, rng, log):
    scale = np.concatenate([pt["nu"][(pt["w"] > 0) & pt["eval"]] for pt in parts]).std(0) + 1e-9
    rows = []
    for b in range(B + 1):
        memgate()
        recs, plist = [], []
        for fr in PREFIXES:
            prefix_weights(parts, fr)
            mul = None if b == 0 else block_mult(parts, rng)
            for cls in CLASSES:
                fit = fit_ls(parts, cls, mul)
                rec = dict(unit=name, boot=b, prefix=fr, cls=cls, ok=fit["ok"], n_fit=fit["n"], prior_rows=fit["prior_rows"])
                if fit["ok"]:
                    p, ncl = to_params(card, fit)
                    ms, per, nw = multistep_nrmse(parts, p, fit["bias"], "eval", scale)
                    os_, _ = onestep_nrmse(parts, fit, cls, "eval")
                    rec.update(ms5=ms, ms5_u=per[0], ms5_v=per[1], ms5_r=per[2], n_win=nw, os1=os_, n_clamp=ncl,
                               M=np.diag(p["M"]).tolist(), Theta={f"{'XYN'[d]}_{P.BASIS[k]}": float(p["Theta"][d, k])
                                                                    for d in range(3) for k in CLASSES[cls][d]})
                    plist.append(p)
                    rec["_pi"] = len(plist) - 1
                recs.append(rec)
        for rn, ref in refs.items():
            if not plist:
                break
            cl, sg = ref(plist)
            for rec in recs:
                if "_pi" in rec:
                    rec[f"pr_{rn}"] = float(cl[rec["_pi"]]); rec[f"prs_{rn}"] = float(sg[rec["_pi"]])
        for rec in recs:
            rec.pop("_pi", None)
            hk = [k for k in rec if k.startswith("pr_ho_")]
            if hk:
                rec["pr_ens"] = float(np.mean([rec[k] for k in hk]))
                own = f"pr_ho_{rec['cls']}"
                rec["pr_ens_loo"] = float(np.mean([rec[k] for k in hk if k != own]))
        rows += recs
        if b % 5 == 0:
            log(f"{name} boot {b}/{B} done")
    return rows


def main(phase, B):
    t0 = time.time()
    logf = open(OUT / f"run_{phase}.log", "a")

    def log(s):
        print(s, flush=True)
        logf.write(f"{time.strftime('%H:%M:%S')} {s}\n"); logf.flush()
    memgate()
    tmap = T200Map.from_xlsx(XLSX)
    card = DM.make_card("rov")
    rng = np.random.default_rng(7)
    all_rows, refinfo = [], {}
    for name, paths in UNITS.items():
        parts = build_unit(paths, tmap)
        set_split(parts, phase)
        # reference plants: each class fitted on the evaluation portion only (primary ensemble), and base_linquad on
        # ALL data of the unit (fit region + evaluation portion; secondary, overlaps the training prefixes)
        refs = {}
        for cls in CLASSES:
            region_weights(parts, "eval")
            f = fit_ls(parts, cls)
            if f["ok"]:
                refs[f"ho_{cls}"] = to_params(card, f)[0]
        key_all = "all" if phase == "main" else "train"
        region_weights(parts, key_all)
        f = fit_ls(parts, "base_linquad")
        if f["ok"]:
            refs["all_linquad"] = to_params(card, f)[0]
        refinfo[name] = {k: dict(M=np.diag(v["M"]).tolist(), Theta=v["Theta"].tolist()) for k, v in refs.items()}
        refinfo[name]["logs"] = [dict(name=pt["name"], vehicle=pt["vehicle"], lags=pt["lags"],
                                      fit_s=float(np.sum((pt["w"] > 0) & pt["fit_region"]) * DT),
                                      eval_s=float(np.sum((pt["w"] > 0) & pt["eval"]) * DT)) for pt in parts]
        log(f"{name}: refs {list(refs)}; {refinfo[name]['logs']}")
        ctrl = {k: Ctrl(card, p) for k, p in refs.items()}
        all_rows += evaluate_unit(name, parts, card, ctrl, B, rng, log)
        json.dump(dict(rows=all_rows, refs=refinfo), open(OUT / f"raw_{phase}.json", "w"),
                  default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    log(f"done {phase} B={B} wall {time.time() - t0:.0f} s")


if __name__ == "__main__":
    ph = sys.argv[1] if len(sys.argv) > 1 else "dev"
    main(ph, int(sys.argv[2]) if len(sys.argv) > 2 else (2 if ph == "dev" else 50))
