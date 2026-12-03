"""OE-SS (D0068): CORE-TTR's OE arm refitted on the SAME sensors as ls / ee (design Case P velocity).

CORE-TTR gave OE pose + heading + gyro, while ls / ee got the design's Case P measurements (velocity + IMU
acceleration, hydroid_research.design.sim.execute). Here OE's outputs are the Case P velocity channels (u, v, r) -- the very
noisy draws ex["nu"] that ls / ee were credited with -- with measurement sd sig_v = SegmentOptions.sig_v (core.py)
= design.model.SIG_V. Everything else is CORE-TTR unchanged (est.core_ttr.run_design: same cells, executed designs,
rng draw order, OE structure / prior / multi-start / projection / regret). The acceleration channel is not an OE
output (OE integrates the model; nu_dot would need a new output map) -- OE therefore gets a SUBSET of ls / ee's data.

Velocity-only outputs leave x, y, psi of each chain unobservable (the planar body dynamics do not depend on them) and
the gyro-bias column empty: one unit pseudo-observation pins x, y, psi of every first-in-chain segment at 0 and the
bias at 0 (exactly satisfiable; no effect on phi).

  python -m hydroid_research.est.oe_ss pilot --seed 0 --max-steps 4           (DEV)
  python -m hydroid_research.est.oe_ss cells --out /tmp/oess/cells.json
  cluster runner: main(["--job", J, "--cells", C, "--out", D])
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

from . import core_ttr as CT

SIG_V = np.array([0.01, 0.01, 0.005])            # == est.core.SegmentOptions.sig_v == design.model.SIG_V (Case P)
VEL_ST = np.array([3, 4, 5, 5])                  # OE output channels: u, v, r, (4th unused: masked)


def segments_log_vel(segs, rng_seed):
    """VehicleLog with the Case P velocity of the executed segments (gt_vel = measured u, v, r; imu gyro = measured r;
    gt_pose = zeros: NOT an OE output, only satisfies the log schema), same clock / gaps / mask as CT.segments_log."""
    from ..data.schema import Stream, VehicleLog
    from ..tasks import DT_C
    dt = DT_C * (1 - 1e-9)
    n = segs[0]["cmds"].shape[1]
    tc, uc, tv, V, iv = [np.arange(0.0, CT.GAP_S - 1e-9, dt)], [None], [], [], []
    uc[0] = np.zeros((len(tc[0]), n))
    t = CT.GAP_S
    for s in segs:
        cm, nu = s["cmds"], np.asarray(s["nu"], float)
        L = len(cm)
        tc += [t + np.arange(L) * dt, np.array([t + L * dt])]
        uc += [cm, np.zeros((1, n))]
        tv.append(t + np.arange(1, L + 1) * dt)
        V.append(nu)
        iv.append((t, t + L * dt))
        t = t + L * dt + CT.GAP_S
    tr = iv[-1][1] + dt + np.arange(0.0, CT.GAP_S, dt)
    tc.append(tr); uc.append(np.zeros((len(tr), n)))
    tc, uc = np.concatenate(tc), np.vstack(uc)
    o = np.argsort(tc, kind="stable"); tc, uc = tc[o], uc[o]
    tv, V = np.concatenate(tv), np.vstack(V)
    z, Z = np.zeros(len(tv)), np.zeros((len(tv), 3))
    tp = np.concatenate([tc[:1], tv, tc[-1:]])          # pose placeholder spans the log
    streams = dict(cmd=Stream(tc, {"u": uc}),
                   gt_pose=Stream(tp, {"pos": np.zeros((len(tp), 3)), "yaw": np.zeros(len(tp))}),
                   gt_vel=Stream(tv, {"lin_body": np.column_stack([V[:, :2], z]),
                                      "ang_body": np.column_stack([z, z, V[:, 2]])}),
                   imu=Stream(tv, {"gyro": np.column_stack([z, z, V[:, 2]]), "acc": Z}))
    meta = dict(dataset="OE-SS design segments (Case P velocity)", run="", vehicle="rov", n_thrusters=n,
                cmd_kind="normalized", frames={"world": "arena"}, licence="sim", source="hydroid_research.est.oe_ss",
                velocity_source="design Case P velocity measurements (same draws as ls / ee)", _vel=(tv, V))
    return VehicleLog(meta, streams), iv


def problem_cls(tv, V):
    from . import oe as OE

    class VelProblem(OE.Problem):
        ST = VEL_ST

        def __init__(self, data, *a, **kw):
            super().__init__(data, *a, **kw)
            t = data.t
            k = np.clip(np.searchsorted(tv, t), 1, len(tv) - 1)
            near = np.minimum(np.abs(t - tv[k - 1]), np.abs(t - tv[k])) <= 0.06
            vg = np.column_stack([np.interp(t, tv, V[:, j]) for j in range(3)])
            vg[~near] = np.nan
            self.vg = vg
            Y = vg[self.idx[:, self.J]]                                       # (S, nJ, 3)
            Y = np.concatenate([Y, np.full(Y.shape[:2] + (1,), np.nan)], -1)
            self.M = np.isfinite(Y)
            self.Y = np.nan_to_num(Y)
            self.nz.meas = np.concatenate([SIG_V, [1.0]])
            self.pin = np.flatnonzero(self.sg.first)

        def init_x(self, phi0):
            x = super().init_x(phi0)
            X0 = x[self.Pt:self.oD].reshape(self.S, 6)
            X0[:, :3] = 0.0
            X0[:, 3:6] = np.nan_to_num(self.vg[self.sg.i0])
            return x

        def _resid_from(self, tr, b, X0, D):
            base = super()._resid_from(tr, b, X0, D)
            return np.concatenate([base, X0[self.pin, :3].ravel(), [b / 1e-3]])

        def jac(self, x, h=1e-6):
            r, J = super().jac(x, h)
            npin = 3 * len(self.pin)
            r0 = len(r) - npin - 1
            rows = np.concatenate([r0 + np.arange(npin), [r0 + npin]])
            cols = np.concatenate([(self.Pt + 6 * self.pin[:, None] + np.arange(3)[None]).ravel(), [self.Pt - 1]])
            vals = np.concatenate([np.ones(npin), [1e3]])
            return r, (J + sp.csr_matrix((vals, (rows, cols)), shape=J.shape)).tocsr()
    return VelProblem


def oe_fit_vel(om, log, iv, prior=None):
    tv, V = log.meta["_vel"]
    t0 = time.perf_counter()
    res = om.EC.estimate(log, om.struct, prior=prior or om.prior, method="oe", qualify=False, mask=CT._mask_fn(iv),
                         oe_kw=dict(problem_cls=problem_cls(tv, V)))
    return res, time.perf_counter() - t0


def run_design(c, out, max_steps=None):
    """CORE-TTR's run_design with the OE arm on Case P velocity (ls / ee recomputed: must equal the stored runs)."""
    CT.segments_log, CT.oe_fit = segments_log_vel, oe_fit_vel
    m = CT.run_design(c, out, max_steps)
    lo = c.get("chunk", [0, 10 ** 6])[0]
    tag = f"{c['design']}_s{c['seed']}" + ("" if "chunk" not in c else f"_c{lo}")
    p = os.path.join(out, f"design_{tag}.json")
    d = json.load(open(p))
    d["sensors"] = dict(oe="Case P velocity u, v, r (same draws as ls / ee)", sig_v=SIG_V.tolist())
    d["experiment"] = "OE-SS"
    json.dump(d, open(p, "w"))
    return m


def _runs(results_dir):
    """protocol_ls runs keyed by seed, OE chunks merged (est.core_ttr.analyze logic)."""
    import glob
    parts, runs, bad = {}, {}, []
    for f in glob.glob(os.path.join(results_dir, "**", "design_protocol_ls_*.json"), recursive=True):
        d = json.load(open(f))
        parts.setdefault(d["seed"], []).append(d)
    for s, ps in parts.items():
        prim = [p for p in ps if p.get("primary", True)]
        if not prim:
            bad.append([s, "no primary chunk"]); continue
        d = prim[0]
        oe = {r["k"]: (r, pe) for p in ps for r, pe in zip(p["regret"]["oe"], p["perr"]["oe"])}
        n = d.get("n_steps_total", len(d["regret"]["ls"]) - 1)
        if sorted(oe) != list(range(n + 1)):
            bad.append([s, f"oe steps {len(oe)}/{n + 1}"]); continue
        d["regret"]["oe"] = [oe[k][0] for k in range(n + 1)]
        d["perr"]["oe"] = [oe[k][1] for k in range(n + 1)]
        d["wall_update_s"]["oe"] = [w for p in ps for w in p["wall_update_s"]["oe"]]
        d["oe_info"] = [o for p in ps for o in p["oe_info"] if o.get("kind") == "oe"]
        runs[s] = d
    return runs, bad


def analyze(oess_dir, corettr_dir):
    """Pre-registered analysis (docs/experiments/OE-SS/analysis_plan.json)."""
    B, boot = CT.B, CT._boot
    new, bad_new = _runs(oess_dir)
    old, bad_old = _runs(corettr_dir)
    ss = sorted(set(new) & set(old))
    inv = []
    for s in ss:                                  # invariant: ls / ee reproduce the stored CORE-TTR runs
        for e in ("ls", "ee"):
            a = [r["lqr"] for r in new[s]["regret"][e]]
            b = [r["lqr"] for r in old[s]["regret"][e]]
            pa, pb = new[s]["perr"][e], old[s]["perr"][e]
            ok = len(a) == len(b) and np.allclose(a, b, atol=1e-6, rtol=0) and np.allclose(pa, pb, atol=1e-6, rtol=0)
            if not ok:
                inv.append([s, e, len(a), len(b), float(np.max(np.abs(np.subtract(a[:len(b)], b[:len(a)]))))])
    R = {"ls": {s: old[s]["regret"]["ls"] for s in ss}, "ee": {s: old[s]["regret"]["ee"] for s in ss},
         "oe_pose": {s: old[s]["regret"]["oe"] for s in ss}, "oess": {s: new[s]["regret"]["oe"] for s in ss}}
    P = {"ls": {s: old[s]["perr"]["ls"] for s in ss}, "ee": {s: old[s]["perr"]["ee"] for s in ss},
         "oe_pose": {s: old[s]["perr"]["oe"] for s in ss}, "oess": {s: new[s]["perr"]["oe"] for s in ss}}
    rm = lambda x: np.maximum(np.minimum(np.asarray(x, float), B), 1.0)
    last = lambda rr: [i for i, r in enumerate(rr) if r["t"] <= B + 1e-9][-1]
    n = len(ss)
    per, arr = {}, {}
    for E in R:
        fr = np.array([R[E][s][last(R[E][s])]["lqr"] for s in ss])
        pe = np.array([P[E][s][last(R[E][s])] for s in ss])
        arr[E] = dict(fr=fr, pe=pe)
        d = dict(n=n, final_regret=dict(mean=float(fr.mean()), median=float(np.median(fr)),
                                        ci_mean=boot(lambda ii: fr[ii].mean(), n)),
                 perr900=dict(median=float(np.median(pe)), mean=float(pe.mean()), ci_median=boot(lambda ii: np.median(pe[ii]), n)))
        for e in CT.EPS:
            T = np.array([CT._ttr(R[E][s], e) for s in ss])
            arr[E][e] = T
            rdy = np.isfinite(T).astype(float)
            d[f"eps{e}"] = dict(p_ready=float(rdy.mean()), p_ready_ci=boot(lambda ii: rdy[ii].mean(), n),
                                rmst=float(rm(T).mean()), rmst_ci=boot(lambda ii: rm(T)[ii].mean(), n))
        per[E] = d
    for E in ("oess", "oe_pose"):
        w = np.concatenate([np.asarray((new if E == "oess" else old)[s]["wall_update_s"]["oe"], float) for s in ss])
        w = w[np.isfinite(w)]
        per[E]["wall_update_s"] = dict(median=float(np.median(w)), p90=float(np.percentile(w, 90)), n=int(len(w)))
        per[E]["oe_failures"] = int(sum(1 for s in ss for o in (new if E == "oess" else old)[s]["oe_info"] if "error" in o))
    pair = {}
    for a, b in (("oess", "ls"), ("oess", "ee"), ("oess", "oe_pose")):
        xa, xb = arr[a]["fr"], arr[b]["fr"]
        pa, pb = arr[a]["pe"], arr[b]["pe"]
        Ta, Tb = rm(arr[a][0.1]), rm(arr[b][0.1])
        pair[f"{a}-{b}"] = dict(
            final_regret_diff_mean=float((xa - xb).mean()), final_regret_diff_ci=boot(lambda ii: (xa[ii] - xb[ii]).mean(), n),
            final_regret_ratio_b_over_a=float(xb.mean() / xa.mean()), final_regret_ratio_ci=boot(lambda ii: xb[ii].mean() / xa[ii].mean(), n),
            perr900_median_diff=float(np.median(pa) - np.median(pb)),
            perr900_median_diff_ci=boot(lambda ii: np.median(pa[ii]) - np.median(pb[ii]), n),
            perr900_paired_diff_median=float(np.median(pa - pb)), frac_seeds_perr_lower=float(np.mean(pa < pb)),
            rmst_ratio_b_over_a_eps0_1=float(Tb.mean() / Ta.mean()), rmst_ratio_ci=boot(lambda ii: Tb[ii].mean() / Ta[ii].mean(), n))
    pm = {E: per[E]["perr900"]["median"] for E in ("ls", "ee", "oess")}
    lowest = pm["oess"] <= min(pm["ls"], pm["ee"])
    d_ls = pair["oess-ls"]
    worse_ci = d_ls["final_regret_diff_ci"][0] > 0
    if lowest and d_ls["final_regret_diff_mean"] > 0 and worse_ci:
        verdict = "SUPPORTED"
    elif d_ls["final_regret_diff_mean"] <= 0 or not lowest:
        verdict = "RETRACTED"
    else:
        verdict = "INCONCLUSIVE"
    return dict(seeds=ss, n=n, incomplete_oess=bad_new, incomplete_corettr=bad_old, invariant_failures=inv, per=per,
                paired=pair, decision=dict(perr900_median=pm, oess_perr_lowest=bool(lowest),
                                           final_regret_diff_oess_minus_ls=d_ls["final_regret_diff_mean"],
                                           ci=d_ls["final_regret_diff_ci"], ci_above_0=bool(worse_ci), verdict=verdict))


def make_cells(out, seeds):
    cells = [dict(mode="design", design="protocol_ls", seed=s, h=CT.H_FROZEN["protocol_ls"], chunk=list(ch),
                  est=int(400 + 65 * sum(range(max(ch[0], 1), min(ch[1], 18) + 1))))
             for s in seeds for ch in CT.CHUNKS["protocol_ls"]]
    json.dump(cells, open(out, "w"), indent=1)
    return len(cells)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from ..design.cluster_runner import _threads
    _threads()
    raw = json.load(open(a.cells))
    c = (raw.get("jobs") if isinstance(raw, dict) else raw)[a.job]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    m = run_design(c, a.out)
    m["wall_s"] = time.time() - t0
    json.dump({k: float(v) for k, v in m.items() if np.isfinite(v)}, open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps(m))


def cli():
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="cmd", required=True)
    p = s.add_parser("cells"); p.add_argument("--out", required=True)
    p = s.add_parser("pilot"); p.add_argument("--seed", type=int, default=0); p.add_argument("--max-steps", type=int, default=4)
    p.add_argument("--out", default="/tmp/oess_pilot")
    p = s.add_parser("analyze"); p.add_argument("--results", required=True); p.add_argument("--corettr", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "cells":
        print(make_cells(a.out, CT.SEEDS))
    elif a.cmd == "analyze":
        o = analyze(a.results, a.corettr)
        json.dump(CT._jsonable(o), open(a.out, "w"), indent=1)
        print(json.dumps(o["decision"], indent=1), o["invariant_failures"][:5])
    else:
        os.makedirs(a.out, exist_ok=True)
        t0 = time.time()
        print(run_design(dict(design="protocol_ls", seed=a.seed), a.out, max_steps=a.max_steps), time.time() - t0)


if __name__ == "__main__":
    if "--job" in sys.argv:
        main()
    else:
        cli()
