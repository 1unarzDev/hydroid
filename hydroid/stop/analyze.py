"""C4-STOP analysis: apply every rule variant offline to the recorded posterior trajectories and score it against the
TRUE regret (frozen MVE-Q1, F1b) and the oracle-theta 10 x T_max reference.

  python -m hydroid.stop.analyze --raw DIR --out docs/experiments/C4-STOP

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
MAIN_VARIANTS = ["fim_expected", "fim", "fim_bias", "sandwich", "sandwich_bias", "fim_chi2", "sandwich_bias_chi2"]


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
        out.append(dict(base, view="deployed", regret=np.array(r["regret"]["primary"]), snaps=snaps, rates=rates))
        if "regret_shadow" in r:
            H2, sn2, ra2 = load_snaps(npz, "sh_")
            out.append(dict(base, view="shadow_core", regret=np.array(r["regret_shadow"]["primary"]), snaps=sn2,
                            rates=ra2))
    return out


def apply_rule(tr, cfg):
    """Run the online rule over a trajectory. Returns per-run outcome dict."""
    rule = RU.StopRule(None, cfg, H=tr["H"])
    first = dict(sufficient=None, information=None, futility=None)
    S = []
    for k, (s, t) in enumerate(zip(tr["snaps"], tr["t"])):
        if t > tr["budget"] + 1e-9:
            break
        d = rule.evaluate(s, t, k, C_bar=tr["rates"][k] if len(tr["rates"]) else None)
        S.append(d.S)
        conds = dict(sufficient=d.S <= cfg.eps and k >= cfg.min_prims,
                     information=np.isfinite(d.W_inf) and d.W_inf > cfg.eps,
                     futility=d.decision == "futility" or (RU.futility(rule.ts, rule.Ss, cfg)[0]))
        for c, v in conds.items():
            if v and first[c] is None:
                first[c] = k
    st = rule.stopped
    reg = tr["regret"]
    n_in = len(S)
    ready = np.flatnonzero(reg[:n_in] <= EPS)
    ready = ready[ready >= 1]
    o = dict(fam=tr["fam"], seed=tr["seed"], arm=tr["arm"], view=tr["view"], n_prims=n_in - 1,
             decision=st.decision if st else "budget", k_stop=st.k if st else n_in - 1,
             t_stop=st.t if st else float(tr["t"][n_in - 1]),
             regret_stop=float(reg[st.k if st else n_in - 1]),
             S_stop=st.S if st else float(S[-1]), S_final=float(S[-1]),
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
        n_inf = sum(bool(inf_true(r)) for r in known)

        def conf(fired):
            tp = sum(1 for r in known if r in fired and inf_true(r))
            fp = sum(1 for r in known if r in fired and not inf_true(r))
            return tp, fp

        info_tp, info_fp = conf(info_f)
        fut_tp, fut_fp = conf(fut_f)
        fut_never = sum(1 for r in fut_f if r["k_first_ready"] < 1)
        out.append(dict(variant=v, view=vk, fam=fam, n_runs=n, n_sufficient=len(suff), n_false_sufficient=len(fs),
                        fs_rate=p, fs_lo=lo, fs_hi=hi, fs_per_run=pu, fs_per_run_lo=lou, fs_per_run_hi=hiu,
                        median_regret_at_stop=float(np.median([r["regret_first_sufficient"] for r in suff]))
                        if suff else np.nan,
                        median_t_stop=float(np.median([r["t_first_sufficient"] for r in suff])) if suff else np.nan,
                        n_truly_ready=len(ready_runs), n_missed_ready=len(missed),
                        median_tstop_over_tready=float(np.median(ratio)) if ratio else np.nan,
                        median_delay_s=float(np.median(delay)) if delay else np.nan,
                        n_never_ready=len(never), n_ref_known=len(known), n_infeasible_true=n_inf,
                        info_fired=len(info_f), info_tp=info_tp, info_fp=info_fp,
                        fut_fired=len(fut_f), fut_tp=fut_tp, fut_fp=fut_fp, fut_on_never_ready=fut_never))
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
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    trs = trajectories(a.raw)
    oracle = load_oracle(a.raw)
    rows = []
    for tr in trs:
        vk = f'{tr["arm"]}:{tr["view"]}'
        for v in MAIN_VARIANTS:
            o = apply_rule(tr, RU.StopConfig.variant(v, eps=EPS, T_max=tr["budget"]))
            o.update(variant=v, view_key=vk, infeasible_true=oracle.get((tr["fam"], tr["seed"]), {}).get("infeasible"))
            rows.append(o)
    summ = summarize(rows, oracle)
    write_csv(os.path.join(a.out, "results_runs.csv"), rows)
    write_csv(os.path.join(a.out, "results_summary.csv"), summ)
    with open(os.path.join(a.out, "oracle_reference.json"), "w") as f:
        json.dump({f"{k[0]}_s{k[1]}": v for k, v in oracle.items()}, f, indent=1)
    for s in summ:
        if s["fam"] == "all":
            print(f'{s["variant"]:20s} {s["view"]:26s} n={s["n_runs"]:2d} stop={s["n_sufficient"]:2d} '
                  f'FS={s["n_false_sufficient"]:2d} ({s["fs_rate"]:.2f} [{s["fs_lo"]:.2f},{s["fs_hi"]:.2f}]) '
                  f'ready={s["n_truly_ready"]} missed={s["n_missed_ready"]} t/tready={s["median_tstop_over_tready"]:.2f} '
                  f'info={s["info_fired"]}({s["info_tp"]}/{s["info_fp"]}) fut={s["fut_fired"]}({s["fut_tp"]}/{s["fut_fp"]})')
    return rows, summ


if __name__ == "__main__":
    main()
