"""REAL-LOG analysis per analysis_plan.json: raw_main.json -> results.json, diagnostics.json, verdict_proposal.json."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
PRE = (0.25, 0.5, 0.75, 1.0)
CLS = ("base", "aug", "base_linquad")
TIE = 0.005


def ci(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [None, None]


def rule(g_pt, g_ci, m50=None, m100=None, floor=False):
    if floor and m50 is not None and m50 < TIE and m100 < TIE:
        return "PLATEAU (floor)"
    if g_ci[0] is not None and g_ci[0] > 0.10:
        return "IMPROVING"
    if g_pt < 0.10 and g_ci[1] is not None and g_ci[1] < 0.25:
        return "PLATEAU"
    return "INCONCLUSIVE"


def pick(scores, tie=None):
    ok = {c: s for c, s in scores.items() if s is not None and np.isfinite(s)}
    if not ok:
        return None
    mn = min(ok.values())
    if tie is None:
        return min(ok, key=ok.get)
    return [c for c in CLS if c in ok and ok[c] <= mn + tie][0]


def main(phase="main"):
    raw = json.load(open(OUT / f"raw_{phase}.json"))
    rows = raw["rows"]
    units = list(dict.fromkeys(r["unit"] for r in rows))
    B = max(r["boot"] for r in rows)
    idx = {(r["unit"], r["boot"], r["prefix"], r["cls"]): r for r in rows}
    g = lambda u, b, p, c, k: (idx.get((u, b, p, c)) or {}).get(k, np.nan) if (idx.get((u, b, p, c)) or {}).get("ok") else np.nan
    res = {"phase": phase, "B": B, "units": {}, "plateau": {}, "selection": {}}
    metrics = {"pred_ms5": "ms5", "pred_os1": "os1", "ctrl_pr_ens": "pr_ens", "ctrl_pr_all": "pr_all_linquad",
               "ctrl_pr_ens_loo": "pr_ens_loo"}
    for u in units:
        cur = {}
        for c in CLS:
            for mn, k in metrics.items():
                tab = {}
                for p in PRE:
                    bs = [g(u, b, p, c, k) for b in range(1, B + 1)]
                    tab[str(p)] = dict(point=g(u, 0, p, c, k), ci=ci(bs))
                cur[f"{c}/{mn}"] = tab
        res["units"][u] = cur
        # plateau
        pl = {}
        for c in CLS:
            for mn, k in metrics.items():
                m = {p: g(u, 0, p, c, k) for p in PRE}
                gp = (m[0.5] - m[1.0]) / m[0.5] if m[0.5] else np.nan
                g25 = (m[0.25] - m[1.0]) / m[0.25] if m[0.25] else np.nan
                gb = [(g(u, b, 0.5, c, k) - g(u, b, 1.0, c, k)) / g(u, b, 0.5, c, k) for b in range(1, B + 1)
                      if g(u, b, 0.5, c, k)]
                gb25 = [(g(u, b, 0.25, c, k) - g(u, b, 1.0, c, k)) / g(u, b, 0.25, c, k) for b in range(1, B + 1)
                        if g(u, b, 0.25, c, k)]
                pl[f"{c}/{mn}"] = dict(m25=m[0.25], m50=m[0.5], m75=m[0.75], m100=m[1.0], G50_100=gp, G50_100_ci=ci(gb),
                                       G25_100=g25, G25_100_ci=ci(gb25),
                                       call=rule(gp, ci(gb), m[0.5], m[1.0], floor=mn.startswith("ctrl")))
        res["plateau"][u] = pl
        # selection
        sel = {}
        crit = {"a_primary_ms5": ("ms5", None), "a_secondary_os1": ("os1", None), "b_primary_pr_ens": ("pr_ens", TIE),
                "b_secondary_pr_all": ("pr_all_linquad", TIE), "b_sens_pr_ens_loo": ("pr_ens_loo", TIE)}
        for cn, (k, tie) in crit.items():
            pt = pick({c: g(u, 0, 1.0, c, k) for c in CLS}, tie)
            bs = Counter(pick({c: g(u, b, 1.0, c, k) for c in CLS}, tie) for b in range(1, B + 1))
            sel[cn] = dict(point=pt, boot_freq={str(kk): v / B for kk, v in bs.items()},
                           scores={c: g(u, 0, 1.0, c, k) for c in CLS})
        dis = [pick({c: g(u, b, 1.0, c, "ms5") for c in CLS}) != pick({c: g(u, b, 1.0, c, "pr_ens") for c in CLS}, TIE)
               for b in range(1, B + 1)]
        sel["disagree_point"] = sel["a_primary_ms5"]["point"] != sel["b_primary_pr_ens"]["point"]
        sel["disagree_boot_frac"] = float(np.mean(dis))
        # paired class differences (ms5 and pr_ens) vs base at 100 %
        for c in ("aug", "base_linquad"):
            for k in ("ms5", "pr_ens"):
                d0 = g(u, 0, 1.0, c, k) - g(u, 0, 1.0, "base", k)
                db = [g(u, b, 1.0, c, k) - g(u, b, 1.0, "base", k) for b in range(1, B + 1)]
                sel[f"diff_{c}_minus_base_{k}"] = dict(point=d0, ci=ci(db))
        res["selection"][u] = sel
    res["refs"] = raw["refs"]
    json.dump(res, open(OUT / "results.json", "w"), indent=1, default=float)
    # diagnostics
    inval = Counter((r["unit"], r["cls"]) for r in rows if not r["ok"])
    clamps = Counter((r["unit"], r["cls"], r.get("n_clamp", -1)) for r in rows if r["ok"] and r["boot"] == 0)
    prior_rows = sorted({(r["unit"], tuple(r.get("prior_rows", []))) for r in rows})
    nwin = {u: idx[(u, 0, 1.0, "base")].get("n_win") for u in units}
    refs_ok = {u: [k for k in raw["refs"][u] if k != "logs"] for u in units}
    diag = dict(ok=all(len(v) == 4 for v in refs_ok.values()) and not inval and all(nwin[u] for u in units),
                invalid_fits={f"{a}/{b}": n for (a, b), n in inval.items()}, n_rows=len(rows), B=B,
                refs_present=refs_ok, heldout_windows_5s=nwin,
                clamps_point={f"{a}/{b}": n for (a, b, n) in clamps}, prior_rows=[[a, list(b)] for a, b in prior_rows],
                logs={u: raw["refs"][u]["logs"] for u in units},
                checks=dict(plan_committed_before_heldout="6a7003f (analysis_plan.json alone)",
                            run_sha256_matches_plan=None))
    json.dump(diag, open(OUT / "diagnostics.json", "w"), indent=1, default=float)
    return res, diag


if __name__ == "__main__":
    r, d = main(sys.argv[1] if len(sys.argv) > 1 else "main")
    for u in r["plateau"]:
        for k in ("base/pred_ms5", "base/ctrl_pr_ens", "base/ctrl_pr_all", "base/pred_os1"):
            p = r["plateau"][u][k]
            print(u, k, {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in p.items() if not kk.endswith("ci")},
                  [round(x, 3) for x in p["G50_100_ci"]])
        s = r["selection"][u]
        print(u, {k: (v["point"], v["boot_freq"]) for k, v in s.items() if isinstance(v, dict) and "boot_freq" in v},
              "disagree", s["disagree_point"], s["disagree_boot_frac"])
    print("diag ok", d["ok"], d["invalid_fits"], d["heldout_windows_5s"])
