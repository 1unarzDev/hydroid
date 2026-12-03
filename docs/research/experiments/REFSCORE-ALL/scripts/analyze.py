"""REFSCORE-ALL analysis (pre-registered: ../analysis_plan.json). Reads raw/stored_runs.json, raw/core_stored.json,
raw/coreeval*.jsonl, raw/refs*.jsonl (+ REV-LOCAL refs.jsonl for 0-19 / 200-219), raw/true*.jsonl.
Writes ../results.json and ../diagnostics.json."""
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.dirname(D)
CAP = 1e3
EPS = (0.05, 0.1, 0.2)
NB = 10000
REFS = ("raw", "san", "true")
TASKS = {"F1b": ("step", "eight"), "T3": ("step",)}
SETS = {"F1b_0-19": ("F1b", (900,)), "F1b_200-219": ("F1b", (900,)), "R1a_500-519": ("F1b", (900, 1800, 3600)),
        "CORE-TTR_600-619": ("F1b", (900,)), "T3_400-419": ("T3", (900,)), "T3_440-459": ("T3", (900, 1800, 3600))}
CEIL_MAX_B = {"R1a_500-519": 1800, "T3_440-459": 1800}


def jl(pattern):
    out = []
    for f in sorted(glob.glob(pattern)):
        out += [json.loads(l) for l in open(f) if l.strip()]
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def load_refs():
    """seed -> dict(raw=[J per task], san=[...], true=[...] or None, mpc=[...], prior_regret, checks)."""
    R = {}
    for r in jl(f"{EXP}/REV-LOCAL/raw/refs.jsonl"):
        R[r["seed"]] = dict(raw=np.mean(r["J_mstar_raw"], 1), san=np.mean(r["J_mstar_san"], 1), chk=r["J_star_check"],
                            src="REV-LOCAL", prior_regret=None, kr=(r["kr_mstar"], r["kr_card"]))
    for r in jl(f"{D}/raw/refs*.jsonl"):
        if r["seed"] in R and R[r["seed"]]["src"] == "REV-LOCAL":
            continue
        R[r["seed"]] = dict(raw=np.mean(r["J_mstar_raw"], 1), san=np.mean(r["J_mstar_san"], 1), chk=r["J_star_check"],
                            src="REFSCORE-ALL", prior_regret=r["prior_regret_lqr"], J_prior=np.mean(r["J_prior"], 1),
                            kr=(r["kr_mstar"], r["kr_card"]))
    tr = defaultdict(dict)
    for r in jl(f"{D}/raw/true*.jsonl"):
        tr[r["seed"]][r["task"]] = r
    for s, d in R.items():
        tasks = ("step",) if 400 <= s < 460 else ("step", "eight")
        if all(t in tr.get(s, {}) for t in tasks):
            jt = [np.mean(tr[s][t]["J_mpc_true"]) for t in tasks]
            jm = [np.mean(tr[s][t].get("J_mpc_mstar", [np.nan])) for t in tasks]
            d["true"] = np.array(jt) if np.all(np.isfinite(jt)) else None
            d["true_nonfinite"] = not np.all(np.isfinite(jt))
            d["mpc"] = np.array(jm)
        else:
            d["true"] = None
            d["true_nonfinite"] = None
    return R


def rescore(rk, ref, d):
    """per-task signed stored regret (vs raw) -> per-task signed regret vs reference."""
    rk = np.asarray(rk, float)
    if ref == "raw":
        return rk
    J = d[ref]
    return np.where(np.abs(rk) >= CAP - 1e-6, rk, np.clip((1 + rk) * d["raw"] / J - 1, -CAP, CAP))


def curves(runs, refs, ref, clipped=True):
    """runs: arm -> seed -> [[t, lqr, rk]] -> arm -> seed -> [(t, regret)]."""
    out = defaultdict(dict)
    for a, ss in runs.items():
        for s, rows in ss.items():
            s = int(s)
            d = refs.get(s)
            if ref != "raw" and (d is None or d.get(ref) is None):
                continue
            cur = []
            for t, _, rk in rows:
                r = rescore(rk, ref, d)
                cur.append((t, float(np.mean(np.maximum(r, 0)) if clipped else np.mean(r))))
            out[a][s] = cur
    return out


def upto(c, B):
    return [x for x in c if x[0] <= B + 1e-9]


def ttr(c, e, B):
    for t, r in upto(c, B):
        if r <= e:
            return max(t, 1.0)
    return float(B)


def final(c, B):
    return upto(c, B)[-1][1]


def drift(c, e, B):
    """(crossed, drifted with hysteresis)."""
    cc = upto(c, B)
    i0 = next((i for i, x in enumerate(cc) if x[1] <= e), None)
    if i0 is None:
        return False, False
    run = 0
    for _, r in cc[i0 + 1:]:
        run = run + 1 if r > 1.5 * e else 0
        if run >= 2:
            return True, True
    return True, False


def boot_idx(n, rng):
    return rng.integers(0, n, (NB, n))


def classify_ratio(T1, T2, B, rng):
    T1, T2 = np.asarray(T1), np.asarray(T2)
    idx = boot_idx(len(T1), rng)
    bs = T1[idx].mean(1) / T2[idx].mean(1)
    ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    c1, c2 = float(np.mean(T1 >= B)), float(np.mean(T2 >= B))
    ratio = float(T1.mean() / T2.mean())
    if c1 >= 0.9 and c2 >= 0.9:
        cls = "not identifiable"
    elif ci[0] > 1:
        cls = ">1"
    elif ci[1] < 1:
        cls = "<1"
    else:
        cls = "=1"
    return dict(ratio=ratio, ci=ci, cls=cls, cens_num=c1, cens_den=c2, ready_num=1 - c1, ready_den=1 - c2, n=len(T1))


def ratio_cell(C, num, den, e, B, rng):
    seeds = sorted(set(C.get(num, {})) & set(C.get(den, {})))
    if len(seeds) < 5:
        return None
    return classify_ratio([ttr(C[num][s], e, B) for s in seeds], [ttr(C[den][s], e, B) for s in seeds], B, rng)


def drift_cell(C, arm, e, B, seeds=None):
    ss = sorted(C.get(arm, {})) if seeds is None else seeds
    res = [drift(C[arm][s], e, B) for s in ss if s in C.get(arm, {})]
    nc, nd = sum(x[0] for x in res), sum(x[1] for x in res)
    end = sum(final(C[arm][s], B) <= e for s in ss if s in C.get(arm, {}))
    w = wilson(nd, nc)
    cls = "not identifiable" if nc < 5 else ("lost" if w[0] > 0.5 else ("kept" if w[1] < 0.5 else "mixed"))
    return dict(n=len(res), crossed=int(nc), drifted=int(nd), frac=(nd / nc if nc else None), wilson=w, cls=cls,
                ready_at_end=int(end))


def plateau_cell(C, arm, rng, Bs=(900, 1800, 3600)):
    seeds = sorted(C.get(arm, {}))
    if not seeds:
        return None
    F = {B: np.array([final(C[arm][s], B) for s in seeds]) for B in Bs}
    idx = boot_idx(len(seeds), rng)
    out = dict(n=len(seeds), mean_final={str(B): float(F[B].mean()) for B in Bs})
    for a, b in ((900, 3600), (1800, 3600), (900, 1800)):
        d = (F[b] - F[a])
        rel = d.mean() / F[a].mean()
        bs = (F[b][idx].mean(1) - F[a][idx].mean(1)) / F[a][idx].mean(1)
        out[f"rel_{a}_{b}"] = dict(rel=float(rel), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                   abs=float(d.mean()), n_better=int(np.sum(d < 0)))
    out["cls"] = "plateau" if out["rel_900_3600"]["ci"][0] > -0.10 else "improves"
    out["ready_at_end"] = {str(B): {str(e): int(np.sum(F[B] <= e)) for e in EPS} for B in Bs}
    return out


def main():
    refs = load_refs()
    S = json.load(open(f"{D}/raw/stored_runs.json"))
    S = {k: {a: {int(s): v for s, v in ss.items()} for a, ss in d.items()} for k, d in S.items()}
    # CORE-TTR per-task (re-evaluated)
    ce = jl(f"{D}/raw/coreeval*.jsonl")
    core = defaultdict(dict)
    for r in ce:
        by = defaultdict(list)
        for x in r["rows"]:
            by[x["est"]].append([x["t"], x["lqr"], [x["step"], x["eight"]], x["k"], x["lqr_signed"]])
        for e, rows in by.items():
            core[e][r["seed"]] = sorted(rows, key=lambda x: x[0])
    S["CORE-TTR_600-619"] = {e: {s: [x[:3] for x in v] for s, v in d.items()} for e, d in core.items()}
    diag = dict(checks={}, missing={})
    # ---- invariants
    mx = {}
    for name, d in S.items():
        m = 0.0
        for a, ss in d.items():
            for s, rows in ss.items():
                for t, l, rk in rows:
                    rk = np.asarray(rk)
                    if np.any(np.abs(rk) >= CAP - 1e-6):
                        continue
                    m = max(m, abs(float(np.mean(np.maximum(rk, 0))) - l))
        mx[name] = m
    diag["checks"]["raw_rescore_max_abs_vs_stored"] = mx
    jchk = {s: float(np.max(np.abs(d["raw"] / np.asarray(d["chk"]) - 1))) for s, d in refs.items()}
    diag["checks"]["J_raw_vs_Jstar_max_rel"] = max(jchk.values()) if jchk else None
    pri = {}
    for name, d in S.items():
        for a, ss in d.items():
            for s, rows in ss.items():
                if s in refs and refs[s].get("prior_regret") is not None and rows[0][0] == 0.0:
                    st = rows[0][1]
                    pri[(name, a, s)] = abs(st - refs[s]["prior_regret"]) / max(1e-3, 0.01 * abs(st))
    bad = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in pri.items() if v > 1}
    diag["checks"]["prior_regret_t0_n_checked"] = len(pri)
    diag["checks"]["prior_regret_t0_failures"] = bad
    cs = json.load(open(f"{D}/raw/core_stored.json")) if os.path.exists(f"{D}/raw/core_stored.json") else {}
    nchk, nok, mxd = 0, 0, 0.0
    for s, est in cs.items():
        for e, rows in est.items():
            new = {x[3]: x[1] for x in core.get(e, {}).get(int(s), [])}
            for k, t, l, ls in rows:
                if k in new:
                    nchk += 1
                    dd = abs(new[k] - l)
                    mxd = max(mxd, dd)
                    nok += dd <= max(1e-3, 0.01 * abs(l))
    diag["checks"]["coreeval"] = dict(n=nchk, n_ok=nok, frac_ok=(nok / nchk if nchk else None), max_abs=mxd)
    # ---- references available per set
    for name, d in S.items():
        seeds = sorted({s for ss in d.values() for s in ss})
        diag["missing"][name] = dict(n=len(seeds), no_san=[s for s in seeds if s not in refs],
                                     no_true=[s for s in seeds if s in refs and refs[s].get("true") is None],
                                     true_nonfinite=[s for s in seeds if s in refs and refs[s].get("true_nonfinite")])
    # ---- reference shift / floors
    shift = {}
    for name, (tier, _) in SETS.items():
        seeds = sorted({s for ss in S.get(name, {}).values() for s in ss} & set(refs))
        if not seeds:
            continue
        sh = dict(n=len(seeds))
        sh["san_vs_raw_rel_median"] = np.median([refs[s]["san"] / refs[s]["raw"] - 1 for s in seeds], 0).tolist()
        kr = [int(np.sum(np.array(refs[s]["kr"][0]) < 0.2 * np.array(refs[s]["kr"][1]))) for s in seeds]
        sh["kr_clamp_binds_seeds"] = int(sum(k > 0 for k in kr))
        ts = [s for s in seeds if refs[s].get("true") is not None]
        if ts:
            lq = np.array([refs[s]["raw"] / refs[s]["true"] - 1 for s in ts])
            mp = np.array([refs[s]["mpc"] / refs[s]["true"] - 1 for s in ts])
            rg = np.array([refs[s]["raw"] / refs[s]["mpc"] - 1 for s in ts])
            q = lambda x: dict(median=np.median(x, 0).tolist(), q25=np.percentile(x, 25, 0).tolist(),
                               q75=np.percentile(x, 75, 0).tolist(), min=np.min(x, 0).tolist())
            sh["n_true"] = len(ts)
            sh["lqr_mstar_vs_true (recipe+model floor)"] = q(lq)
            sh["mpc_mstar_vs_true (model-form floor, recipe-matched)"] = q(mp)
            sh["lqr_vs_mpc_mstar (recipe gap)"] = q(rg)
        shift[name] = sh
    # ---- conclusions
    res = dict(reference_shift=shift, C1={}, C2={}, C3={}, C4={}, C5={}, signed_secondary={})
    rng = np.random.default_rng(20261202)
    for ref in REFS:
        C = {name: curves(S[name], refs, ref) for name in S}
        for name, (tier, Bs) in SETS.items():
            if name not in C:
                continue
            c = C[name]
            for B in Bs:
                for e in EPS:
                    key = f"{name}|B{B}|eps{e}"
                    if "ceiling_ttr" in c and B <= CEIL_MAX_B.get(name, 900):
                        res["C1"].setdefault(key, {})[ref] = ratio_cell(c, "protocol_ls", "ceiling_ttr", e, B, rng)
                    for lab, num, den in (("C2", "protocol_ls", "c2_bias"), ("C2_unbiased", "protocol_ls", "c2"),
                                          ("C2b", "protocol_ls", "c2b")):
                        if name == "F1b_0-19" and lab == "C2b":
                            continue
                        if name != "F1b_0-19" and lab == "C2_unbiased":
                            continue
                        if lab == "C2" and name != "F1b_0-19":
                            num, den = "protocol_ls", "c2"
                        if num in c and den in c:
                            res["C4"].setdefault(f"{lab}|{key}", {})[ref] = ratio_cell(c, num, den, e, B, rng)
                    for arm in ("ceiling_ttr", "protocol_ls", "c2b", "ls", "ee", "oe"):
                        if arm in c and B <= (CEIL_MAX_B.get(name, 900) if arm == "ceiling_ttr" else max(Bs)):
                            res["C3"].setdefault(f"{name}|{arm}|B{B}|eps{e}", {})[ref] = drift_cell(c, arm, e, B)
            if name in ("R1a_500-519", "T3_440-459") and "protocol_ls" in c:
                res["C2"].setdefault(name, {})[ref] = plateau_cell(c, "protocol_ls", rng)
            if name == "CORE-TTR_600-619":
                for e in (0.1, 0.2):
                    for lab, n_, d_ in (("ls/oe", "ls", "oe"), ("ls/ee", "ls", "ee")):
                        res["C5"].setdefault(f"{lab}|eps{e}", {})[ref] = ratio_cell(c, n_, d_, e, 900, rng)
                seeds = sorted(set(c.get("ls", {})) & set(c.get("ee", {})))
                if seeds:
                    Fl = np.array([final(c["ls"][s], 900) for s in seeds])
                    Fe = np.array([final(c["ee"][s], 900) for s in seeds])
                    res["C5"].setdefault("final ls/ee", {})[ref] = classify_ratio(Fl, Fe, 1e18, rng)
                    res["C5"]["final ls/ee"][ref]["mean_final"] = dict(
                        ls=float(Fl.mean()), ee=float(Fe.mean()),
                        oe=float(np.mean([final(c["oe"][s], 900) for s in seeds if s in c.get("oe", {})])))
        # pooled F1b 0-19 + 200-219 drift (REV-LOCAL section 1)
        pooled = {}
        for arm in ("ceiling_ttr", "protocol_ls"):
            pc = {}
            for name in ("F1b_0-19", "F1b_200-219"):
                pc.update(C[name].get(arm, {}))
            pooled[arm] = pc
        for arm in pooled:
            for e in EPS:
                res["C3"].setdefault(f"F1b_pooled_0-19+200-219|{arm}|B900|eps{e}", {})[ref] = drift_cell(pooled, arm, e, 900)
        # final-regret summaries per set/arm/B
        for name, (tier, Bs) in SETS.items():
            if name not in C:
                continue
            for a, ss in C[name].items():
                for B in Bs:
                    if a == "ceiling_ttr" and B > CEIL_MAX_B.get(name, 900):
                        continue
                    if not ss:
                        continue
                    f = [final(v, B) for v in ss.values()]
                    res.setdefault("final_regret", {}).setdefault(f"{name}|{a}|B{B}", {})[ref] = dict(
                        mean=float(np.mean(f)), median=float(np.median(f)), n=len(f))
    # signed secondary for (a): P1 and C2 ratios at B900 (F1b sets)
    for ref in ("raw", "san"):
        for name in ("F1b_0-19", "F1b_200-219", "R1a_500-519"):
            c = curves(S[name], refs, ref, clipped=False)
            for e in EPS:
                res["signed_secondary"].setdefault(f"P1|{name}|B900|eps{e}", {})[ref] = ratio_cell(c, "protocol_ls", "ceiling_ttr", e, 900, rng)
    # change flags
    def flag(cell, key_cls="cls", ratio=True):
        out = {}
        base = cell.get("raw")
        for ref in ("san", "true"):
            x = cell.get(ref)
            if base is None or x is None:
                out[ref] = None
                continue
            ch = x[key_cls] != base[key_cls]
            mat = None
            if ratio and "ratio" in x and base.get("ratio") and x.get("ratio"):
                mat = bool(abs(math.log(x["ratio"] / base["ratio"])) > math.log(1.25))
            out[ref] = dict(changes=bool(ch), material_shift=mat, raw_cls=base[key_cls], ref_cls=x[key_cls])
        return out
    res["flags"] = {}
    for C_ in ("C1", "C2", "C3", "C4", "C5"):
        for k, cell in res[C_].items():
            if any(v is None for v in cell.values()):
                continue
            res["flags"][f"{C_}|{k}"] = flag(cell, ratio=(C_ != "C3" and C_ != "C2"))
    json.dump(res, open(f"{D}/results.json", "w"), indent=1, default=float)
    diag["ok"] = bool(all(v <= 1e-4 for v in mx.values()) and (diag["checks"]["J_raw_vs_Jstar_max_rel"] or 0) <= 1e-4
                      and not bad and (diag["checks"]["coreeval"]["frac_ok"] or 0) >= 0.99)
    json.dump(diag, open(f"{D}/diagnostics.json", "w"), indent=1, default=float)
    print(json.dumps(diag["checks"], default=float)[:1500])
    print(json.dumps(diag["missing"], default=float)[:1500])


if __name__ == "__main__":
    main()
