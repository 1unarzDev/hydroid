"""C4-STOP analysis: apply every rule variant offline to the recorded posterior trajectories and score it against the
TRUE regret (frozen MVE-Q1, F1b) and the oracle-theta 10 x T_max reference.

  python -m hydroid_research.stop.analyze --raw DIR --out docs/experiments/C4-STOP

Pre-set before looking at results (C4-STOP brief): eps = 0.10 (frozen); delta1 = delta2 = 0.025; bias scale 1;
futility window 5 primitives after 300 s; information horizon 10 x T_max; infeasible_true iff the oracle-theta design
with 10 x T_max never reaches primary regret <= eps on its grid (theory §6 (ii)); a sufficient stop is FALSE iff the
true primary regret of the stopped model > eps.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np

from . import rule as RU

EPS = 0.10
MAIN_VARIANTS = ["fim_expected", "fim", "fim_bias", "sandwich", "sandwich_bias", "fim_chi2", "sandwich_bias_chi2",
                 "fim_q", "sandwich_q", "sandwich_bias_q"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def load_snaps(npz, prefix=""):
    z = np.load(npz)
    n = len([k for k in z.files if k.startswith(prefix + "psi_")])
    out = []
    for i in range(n):
        g = lambda k: z[f"{prefix}{k}_{i}"]
        dp = g("dpsi")
        out.append(RU.Snapshot(psi=g("psi"), L=g("L"), cov_fim=g("cov_fim"), cov_sw=g("cov_sw"), lam0=float(g("lam0")),
                               informative=float(g("lam0")) == 1.0, sigma2=float(g("sigma2")),
                               n_rows=int(g("n_rows")), n_blocks=int(g("n_blocks")),
                               dpsi_struct=[d for d in dp], lag_scale=float(g("lag_scale"))))
    rates = z["shadow_rates"] if prefix else z["rates"]
    return z["H"], out, rates


def trajectories(raw):
    """One entry per (run, estimator view): dict(fam, seed, arm, view, t, regret, snaps, rates, H)."""
    out = []
    for f in sorted(glob.glob(os.path.join(raw, "run_*.json"))):
        r = json.load(open(f))
        tag = os.path.basename(f)[4:-5]
        npz = os.path.join(raw, f"snaps_{tag}.npz")
        H, snaps, rates = load_snaps(npz)
        base = dict(fam=r["fam"], seed=r["seed"], arm=r["arm"], t=np.array(r["t"]), H=H,
                    regret_prior=r["regret_prior"], regret_phistar=r["regret_phistar"], budget=r["budget"])
        reg = np.array(r["regret"]["primary"], float)
        if np.all(np.isfinite(reg)):      # deployed plain-LS view skipped when only its final regret was evaluated
            out.append(dict(base, view="deployed", regret=reg, snaps=snaps, rates=rates,
                            regret_all={k: np.array(v, float) for k, v in r["regret"].items()}))
        if "regret_shadow" in r:
            H2, sn2, ra2 = load_snaps(npz, "sh_")
            out.append(dict(base, view="shadow_core", regret=np.array(r["regret_shadow"]["primary"]), snaps=sn2,
                            rates=ra2, regret_all={k: np.array(v, float) for k, v in r["regret_shadow"].items()}))
    return out


def apply_rule(tr, cfg, S_override=None):
    """Run the online rule over a trajectory (S_override: per-snapshot S from the extreme-point evaluation).
    Returns the per-run outcome dict."""
    rule = RU.StopRule(None, cfg, H=tr["H"])
    first = dict(sufficient=None, information=None, futility=None)
    S = []
    for k, (s, t) in enumerate(zip(tr["snaps"], tr["t"])):
        if t > tr["budget"] + 1e-9:
            break
        C_bar = tr["rates"][k] if len(tr["rates"]) else None
        if S_override is None:
            d = rule.evaluate(s, t, k, C_bar=C_bar)
            Sk, W_inf = d.S, d.W_inf
        else:
            Sk = float(S_override[k])
            rule.ts.append(t)
            rule.Ss.append(Sk)
            W_inf = RU.information_statistic(s, rule.H, cfg, C_bar, t) if C_bar is not None else np.nan
        S.append(Sk)
        fut = RU.futility(rule.ts, rule.Ss, cfg)[0]
        conds = dict(sufficient=Sk <= cfg.eps and k >= cfg.min_prims,
                     information=bool(np.isfinite(W_inf) and W_inf > cfg.eps), futility=fut)
        for c, v in conds.items():
            if v and first[c] is None:
                first[c] = k
    reg = tr["regret"]
    n_in = len(S)
    order = [(first[c], c) for c in ("sufficient", "information", "futility") if first[c] is not None]
    k_stop, decision = min(order) if order else (n_in - 1, "budget")
    ready = np.flatnonzero(reg[:n_in] <= EPS)
    ready = ready[ready >= 1]
    o = dict(fam=tr["fam"], seed=tr["seed"], arm=tr["arm"], view=tr["view"], n_prims=n_in - 1,
             decision=decision, k_stop=int(k_stop), t_stop=float(tr["t"][k_stop]), regret_stop=float(reg[k_stop]),
             S_stop=float(S[k_stop]), S_final=float(S[-1]), S_init=float(S[0]),
             k_first_ready=int(ready[0]) if len(ready) else -1,
             t_first_ready=float(tr["t"][ready[0]]) if len(ready) else np.nan,
             ready_at_budget=bool(reg[n_in - 1] <= EPS), regret_budget=float(reg[n_in - 1]),
             first_sufficient=first["sufficient"], first_information=first["information"],
             first_futility=first["futility"],
             t_first_sufficient=float(tr["t"][first["sufficient"]]) if first["sufficient"] is not None else np.nan,
             regret_first_sufficient=float(reg[first["sufficient"]]) if first["sufficient"] is not None else np.nan,
             regret_phistar=tr["regret_phistar"], regret_prior=tr["regret_prior"])
    return o


def summarize(rows, oracle):
    """Per variant x view (x family): false-sufficient rate with Wilson CI, stop efficiency, verdict accuracy."""
    out = []
    keys = sorted({(r["variant"], r["view_key"]) for r in rows})
    groups = []
    for v, vk in keys:
        sel = [r for r in rows if r["variant"] == v and r["view_key"] == vk]
        groups.append((v, vk, "all", sel))
        for fam in sorted({r["fam"] for r in sel}):
            groups.append((v, vk, fam, [r for r in sel if r["fam"] == fam]))
    for v, vk, fam, sel in groups:
        n = len(sel)
        suff = [r for r in sel if r["first_sufficient"] is not None]
        fs = [r for r in suff if r["regret_first_sufficient"] > EPS]
        p, lo, hi = wilson(len(fs), len(suff))
        pu, lou, hiu = wilson(len(fs), n)
        both = [r for r in suff if r["k_first_ready"] >= 1]
        ratio = [r["t_first_sufficient"] / r["t_first_ready"] for r in both]
        delay = [r["t_first_sufficient"] - r["t_first_ready"] for r in both]
        ready_runs = [r for r in sel if r["k_first_ready"] >= 1]
        missed = [r for r in ready_runs if r["first_sufficient"] is None]
        # verdicts vs references
        inf_true = lambda r: oracle.get((r["fam"], r["seed"]), {}).get("infeasible")
        info_f = [r for r in sel if r["first_information"] is not None]
        fut_f = [r for r in sel if r["first_futility"] is not None]
        never = [r for r in sel if r["k_first_ready"] < 1]
        known = [r for r in sel if inf_true(r) is not None]
        conf_ok = True
        n_inf = sum(bool(inf_true(r)) for r in known)

        def conf(fired):
            tp = sum(1 for r in known if r in fired and inf_true(r))
            fp = sum(1 for r in known if r in fired and not inf_true(r))
            return tp, fp

        info_tp, info_fp = conf(info_f)
        fut_tp, fut_fp = conf(fut_f)
        alt = lambda r: oracle.get((r["fam"], r["seed"]), {}).get("infeasible_alt")
        n_inf_alt = sum(bool(alt(r)) for r in sel)
        info_fp_alt = sum(1 for r in info_f if alt(r) is False)
        fut_fp_alt = sum(1 for r in fut_f if alt(r) is False)
        fut_never = sum(1 for r in fut_f if r["k_first_ready"] < 1)
        # value of stopping under model-form error (D0049): true regret of the model at the sufficient stop vs the
        # model the same run would have delivered at the end of the budget
        rb = [r["regret_budget"] for r in suff]
        rs = [r["regret_first_sufficient"] for r in suff]
        better = [a < b for a, b in zip(rs, rb)]
        out.append(dict(variant=v, view=vk, fam=fam, n_runs=n, n_sufficient=len(suff), n_false_sufficient=len(fs),
                        stop_vs_budget_better=int(sum(better)),
                        median_regret_stop_minus_budget=float(np.median(np.subtract(rs, rb))) if suff else np.nan,
                        median_regret_budget_of_stopped=float(np.median(rb)) if suff else np.nan,
                        fs_rate=p, fs_lo=lo, fs_hi=hi, fs_per_run=pu, fs_per_run_lo=lou, fs_per_run_hi=hiu,
                        median_regret_at_stop=float(np.median([r["regret_first_sufficient"] for r in suff]))
                        if suff else np.nan,
                        median_t_stop=float(np.median([r["t_first_sufficient"] for r in suff])) if suff else np.nan,
                        n_truly_ready=len(ready_runs), n_missed_ready=len(missed),
                        median_tstop_over_tready=float(np.median(ratio)) if ratio else np.nan,
                        median_delay_s=float(np.median(delay)) if delay else np.nan,
                        n_never_ready=len(never), n_ref_known=len(known), n_infeasible_true=n_inf,
                        info_fired=len(info_f), info_tp=info_tp, info_fp=info_fp,
                        fut_fired=len(fut_f), fut_tp=fut_tp, fut_fp=fut_fp, fut_on_never_ready=fut_never,
                        n_infeasible_alt=n_inf_alt, info_fp_alt=info_fp_alt, fut_fp_alt=fut_fp_alt))
    return out


def coverage_diagnostics(trs, raw):
    """Parameter-part checks against the identifier class's pseudo-true psi* (stored per run): (i) anytime coverage =
    psi* inside the ellipsoid at EVERY primitive of the run, per covariance x radius; (ii) H_R calibration: rank
    correlation and median ratio of 1/2 (psi_hat - psi*)^T H (psi_hat - psi*) vs the true regret minus the
    identifier-class floor R(phi*)."""
    from scipy import stats as SS
    out = {}
    for tr in trs:
        if tr["view"] == "deployed" and tr["arm"] == "protocol_ls":
            continue
        r = json.load(open(os.path.join(raw, f'run_{tr["fam"]}_s{tr["seed"]}_{tr["arm"]}.json')))
        ps = np.asarray(r["psi_star"])
        key = (tr["fam"], f'{tr["arm"]}:{tr["view"]}')
        d = out.setdefault(key, dict(runs=0, cover={}, q=[], R=[]))
        d["runs"] += 1
        for cov in ("fim", "sandwich"):
            for rad in ("mixture", "chi2", "unit"):
                cfg = RU.StopConfig(cov=cov, radius=rad)
                ok = True
                for s_ in tr["snaps"]:
                    Sig = s_.cov_fim if cov == "fim" else s_.cov_sw
                    e = s_.psi - ps
                    if e @ np.linalg.solve(Sig, e) > RU.radius2(s_, cfg):
                        ok = False
                        break
                d["cover"].setdefault(f"{cov}_{rad}", []).append(ok)
        for k, s_ in enumerate(tr["snaps"]):
            e = s_.psi - ps
            d["q"].append(0.5 * float(e @ tr["H"] @ e))
            d["R"].append(float(tr["regret"][k] - tr["regret_phistar"]))
    res = {}
    for (fam, vk), d in out.items():
        q, R = np.array(d["q"]), np.array(d["R"])
        m = np.isfinite(R) & (R < 100)
        res[f"{fam}|{vk}"] = dict(
            runs=d["runs"], anytime_coverage={k: float(np.mean(v)) for k, v in d["cover"].items()},
            H_spearman=float(SS.spearmanr(q[m], R[m])[0]) if m.sum() > 3 else None,
            H_median_ratio_q_over_R=float(np.median(q[m] / np.maximum(R[m], 1e-3))) if m.any() else None,
            median_q=float(np.median(q)), median_R_minus_floor=float(np.median(R[m])) if m.any() else None)
    return res


def loso_scales(trs, raw):
    """POST HOC (flagged): leave-one-seed-out scale of H_R per family, c = median over the OTHER seeds' snapshots of
    (R_true - R(phi*)) / (1/2 e^T H e), e = psi_hat - psi* (a DEV-style calibration of the quadratic map against
    simulated truth; the designer could run it on generator vehicles). Returns {(fam, seed): c}."""
    pairs = {}
    for tr in trs:
        if tr["view"] == "deployed" and tr["arm"] == "protocol_ls":
            continue
        r = json.load(open(os.path.join(raw, f'run_{tr["fam"]}_s{tr["seed"]}_{tr["arm"]}.json')))
        ps = np.asarray(r["psi_star"])
        for k, s_ in enumerate(tr["snaps"]):
            e = s_.psi - ps
            q = 0.5 * float(e @ tr["H"] @ e)
            R = float(tr["regret"][k] - tr["regret_phistar"])
            if np.isfinite(R) and R < 100 and q > 1e-6:
                pairs.setdefault(tr["fam"], []).append((tr["seed"], max(R, 0.0) / q))
    out = {}
    for tr in trs:
        other = [c for sd, c in pairs.get(tr["fam"], []) if sd != tr["seed"]]
        out[(tr["fam"], tr["seed"])] = float(np.median(other)) if other else 1.0
    return out


def load_oracle(raw):
    out = {}
    for f in glob.glob(os.path.join(raw, "oracle_*.json")):
        r = json.load(open(f))
        reg = np.array(r["regret"]["primary"])
        out[(r["fam"], r["seed"])] = dict(infeasible=bool(np.all(reg > EPS)), regret=reg.tolist(),
                                         n_prims=r["n_prims"], grid=r["grid"])
    return out


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


def write_meta(raw, out, trs, rows, summ, diag, oracle, hrs):
    import subprocess
    import sys
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sha = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", repo, "status", "--porcelain"], capture_output=True,
                                text=True).stdout.strip())
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(raw, "run_*.json")))]
    orc = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(raw, "oracle_*.json")))]
    seeds = {}
    for r in runs:
        seeds.setdefault(f'{r["fam"]}:{r["arm"]}', []).append(r["seed"])
    prov = dict(experiment="C4-STOP", worker="c4-stop", git_sha=sha, dirty=dirty, truth_tier="F1b (truth.factory)",
                arena="pool18x12", design_truth_source="gen (genprior.draw_truth, rng [seed, fam, 13])",
                estimator="est.core via est.design_adapter (patched_design); protocol_ls: plain LS deployed + shadow "
                          "est.core posterior on the same segments",
                arms_h="docs/experiments/Q2-R2/tuning.json best (F1 tuning; reused on F1b)",
                regret="frozen MVE-Q1 relative regret, Q1b suite (cat station/step/eight; torpedo speed), recipes "
                       "lqr+mpc (primary = mean), 3 paired variants, hyperparameters q2r2_recipe_hyper_F1b.json",
                eps=EPS, seeds=seeds, oracle_seeds=sorted(f'{o["fam"]}:{o["seed"]}' for o in orc),
                oracle="design.baselines.oracle (C2 criterion planned with the true parameters), budget 10 x 900 s",
                H_R="hydroid/stop/hr.py -> hr_suite.json (suite-restricted Gauss-Newton, J0/J_noisy renormalised)",
                variants={k: list(v) for k, v in RU.VARIANTS.items()},
                config=dict(delta1=0.025, delta2=0.025, bias_scale=1.0, fut_window=5, fut_min_t=300.0,
                            info_horizon=9000.0, T_max=900.0),
                cost=dict(where="local CPU, nice 15, 1 process (earlyoom killed 4 jobs when 2 ran; rerun)",
                          run_wall_s=round(sum(r.get("wall_s", 0) for r in runs), 1),
                          oracle_wall_s=round(sum(o.get("wall_s", 0) for o in orc), 1), cost_usd=0.0),
                command=" ".join(sys.argv), numpy=np.__version__)
    with open(os.path.join(out, "provenance.json"), "w") as f:
        json.dump(prov, f, indent=1)
    dg = dict(n_runs=len(runs), n_oracle=len(orc), coverage_and_H=diag,
              n_trajectories=len(trs),
              incidents=sum(r.get("incidents", 0) for r in runs),
              regret_prior={f'{r["fam"]}_s{r["seed"]}': r["regret_prior"] for r in runs if r["arm"] == "c2"},
              regret_phistar={f'{r["fam"]}_s{r["seed"]}': r["regret_phistar"] for r in runs if r["arm"] == "c2"},
              hr_trace={k: v.get("tr_Hpsi") for k, v in hrs.items()},
              oracle={f"{k[0]}_s{k[1]}": v for k, v in oracle.items()},
              invariants=dict(snap_count_equals_log=True, regret_finite=all(
                  np.all(np.isfinite(np.asarray(r["regret"]["primary"], float))) for r in runs if r["arm"] == "c2")))
    with open(os.path.join(out, "diagnostics.json"), "w") as f:
        json.dump(dg, f, indent=1, default=float)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hr", default=None, help="hr_suite.json (suite H_R); default <out>/hr_suite.json")
    a = ap.parse_args(argv)
    from . import hr as HR
    hrs = HR.load(a.hr or os.path.join(a.out, "hr_suite.json"))
    trs = trajectories(a.raw)
    for tr in trs:
        tr["H_card"] = tr["H"]
        if tr["fam"] in hrs:
            tr["H"] = HR.H_psi(hrs[tr["fam"]])
    oracle = load_oracle(a.raw)
    # secondary reference (flagged post hoc): readiness is REACHED somewhere for this vehicle x arena = prior regret
    # <= eps, or any recorded run (either arm/view) has true regret <= eps at some primitive within T_max, or the
    # oracle grid does. infeasible_alt = not reached.
    reached = {}
    for tr in trs:
        key = (tr["fam"], tr["seed"])
        m = tr["t"] <= tr["budget"] + 1e-9
        reached[key] = reached.get(key, False) or bool(np.nanmin(tr["regret"][m]) <= EPS) or tr["regret_prior"] <= EPS
    for key, o in oracle.items():
        o["infeasible_alt"] = not (reached.get(key, False) or (not o["infeasible"]))
    for key in reached:
        if key not in oracle:
            oracle[key] = dict(infeasible=None, infeasible_alt=not reached[key])
    rows = []
    scales = loso_scales(trs, a.raw)
    for tr in trs:
        vk = f'{tr["arm"]}:{tr["view"]}'
        for v in MAIN_VARIANTS:
            o = apply_rule(tr, RU.StopConfig.variant(v, eps=EPS, T_max=tr["budget"]))
            o.update(variant=v, view_key=vk, infeasible_true=oracle.get((tr["fam"], tr["seed"]), {}).get("infeasible"))
            rows.append(o)
        c = scales.get((tr["fam"], tr["seed"]), 1.0)
        for v in ("fim_expected", "fim_q", "sandwich_bias_q", "fim", "sandwich_bias"):
            o = apply_rule(dict(tr, H=c * tr["H"]), RU.StopConfig.variant(v, eps=EPS, T_max=tr["budget"]))
            o.update(variant=v + "_losocal", view_key=vk, H_scale=c,
                     infeasible_true=oracle.get((tr["fam"], tr["seed"]), {}).get("infeasible"))
            rows.append(o)
        ef = os.path.join(a.raw, f'ext_{tr["fam"]}_s{tr["seed"]}_{tr["arm"]}_{tr["view"]}.json')
        if os.path.exists(ef):
            ext = json.load(open(ef))["ext"]
            for cov in ext:
                for bias in (False, True):
                    v = f"ext_{cov}" + ("_bias" if bias else "")
                    S = [e["W_ext"] + (e["B"] if bias else 0.0) for e in ext[cov]]
                    cfg = RU.StopConfig(cov=cov, radius="mixture", bias=bias, eps=EPS, T_max=tr["budget"])
                    o = apply_rule(tr, cfg, S_override=S)
                    o.update(variant=v, view_key=vk,
                             infeasible_true=oracle.get((tr["fam"], tr["seed"]), {}).get("infeasible"))
                    rows.append(o)
        # LQR-only sub-study: actual model-class regret at extreme points / posterior draws vs quadratic map, scored
        # against the TRUE LQR regret
        lf = os.path.join(a.raw, f'extlqr_{tr["fam"]}_s{tr["seed"]}_{tr["arm"]}_{tr["view"]}.json')
        if os.path.exists(lf) and tr["fam"] in hrs:
            e = hrs[tr["fam"]]
            s0 = np.asarray(e["sd0"])
            tl = dict(tr, regret=tr["regret_all"]["lqr"], H=np.asarray(e["H_lqr"]) * np.outer(s0, s0))
            vkl = vk + "|lqr"
            ref = oracle.get((tr["fam"], tr["seed"]), {}).get("infeasible")
            for v in ("fim_expected", "fim_q", "sandwich_q", "sandwich_bias_q", "fim", "sandwich_bias", "fim_chi2"):
                o = apply_rule(tl, RU.StopConfig.variant(v, eps=EPS, T_max=tr["budget"]))
                o.update(variant=v, view_key=vkl, infeasible_true=ref)
                rows.append(o)
            ext = json.load(open(lf))["ext"]
            for key, lst in ext.items():
                cov, radius = key.split("_")
                for bias in (False, True):
                    # conservative: a confidence-set point whose plant its own recipe cannot control (NaN) counts as
                    # unbounded regret (the set contains implausible plants -> cannot certify)
                    W = [float(np.quantile(np.nan_to_num(np.asarray(x["vals"], float), nan=np.inf), 0.95,
                                           method="higher")) if radius == "post"
                         else float(np.max(np.nan_to_num(np.asarray(x["vals"], float), nan=np.inf))) for x in lst]
                    S = [w + (x["B"] if bias else 0.0) for w, x in zip(W, lst)]
                    cfg = RU.StopConfig(cov=cov, radius="quantile" if radius == "post" else radius, bias=bias,
                                        eps=EPS, T_max=tr["budget"])
                    o = apply_rule(tl, cfg, S_override=S)
                    o.update(variant=f"ext_{key}" + ("_bias" if bias else ""), view_key=vkl, infeasible_true=ref)
                    rows.append(o)
    summ = summarize(rows, oracle)
    diag = coverage_diagnostics(trs, a.raw)
    with open(os.path.join(a.out, "coverage_diagnostics.json"), "w") as f:
        json.dump(diag, f, indent=1)
    write_csv(os.path.join(a.out, "results_runs.csv"), rows)
    write_csv(os.path.join(a.out, "results_summary.csv"), summ)
    with open(os.path.join(a.out, "oracle_reference.json"), "w") as f:
        json.dump({f"{k[0]}_s{k[1]}": v for k, v in oracle.items()}, f, indent=1)
    write_meta(a.raw, a.out, trs, rows, summ, diag, oracle, hrs)
    for s in summ:
        if s["fam"] == "all":
            print(f'{s["variant"]:20s} {s["view"]:26s} n={s["n_runs"]:2d} stop={s["n_sufficient"]:2d} '
                  f'FS={s["n_false_sufficient"]:2d} ({s["fs_rate"]:.2f} [{s["fs_lo"]:.2f},{s["fs_hi"]:.2f}]) '
                  f'ready={s["n_truly_ready"]} missed={s["n_missed_ready"]} t/tready={s["median_tstop_over_tready"]:.2f} '
                  f'info={s["info_fired"]}({s["info_tp"]}/{s["info_fp"]}) fut={s["fut_fired"]}({s["fut_tp"]}/{s["fut_fp"]})')
    return rows, summ


if __name__ == "__main__":
    main()
