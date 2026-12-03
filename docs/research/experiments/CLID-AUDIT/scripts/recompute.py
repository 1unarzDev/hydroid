"""CLID-AUDIT independent recompute of SOL-CLID headline statistics from raw per-checkpoint outputs (clid_s*.json).
Written from scratch (does not import sol_clid_analyze). Usage:
  python3 -I recompute.py OUT.json NAME=DIR[:lo-hi] [NAME=DIR ...]
Metrics per arm (ls on stream clock, clid on charged clock = stream t + n_flights*(flight_s+overhead_s)):
  first-crossing readiness at eps (checkpoint with clock <= 900 and regret <= eps), sustained readiness (final <= eps),
  final regret (last checkpoint with clock <= 900), RMST = mean min(TTR, 900); paired seed bootstrap (10000, seed 2026).
Regret variants: raw (stored lqr = mean_task max(rk,0)), per-task raw (step only / eight only), projected reference."""
import glob, json, os, sys
import numpy as np

BUD, CAPR, NBOOT = 900.0, 1e3, 10000


def load(d, lo=None, hi=None):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "**", "clid_s*.json"), recursive=True)):
        x = json.load(open(f))
        s = int(x["seed"])
        if lo is not None and not (lo <= s <= hi):
            continue
        if s in out:
            raise SystemExit(f"duplicate seed {s} in {d}")
        out[s] = x
    return out


def task_regret(x, r, ref, tasks):
    suite = x["suite"]
    Jr, Js = np.asarray(x["refs"]["J_raw"], float), np.asarray(x["refs"]["J_san"], float)
    v = []
    for tn in tasks:
        i = suite.index(tn)
        rk = float(r["rk"][i])
        if ref == "proj" and abs(rk) < CAPR - 1e-6:
            rk = min(max((1 + rk) * Jr[i] / Js[i] - 1, -CAPR), CAPR)
        v.append(max(rk, 0.0))
    return float(np.mean(v))


def curve(x, arm, ref, tasks):
    per = 0.0
    if arm != "ls":
        per = float(np.mean([x["flight_s"][t] for t in x["variants"][arm]["tasks"]])) + float(x["overhead_s"])
    nf = x["n_flights"].get(arm) if arm != "ls" else None
    pts = []
    for j, r in enumerate(x["regret"][arm]):
        t = float(r["t"]) + (per * nf[j] if nf is not None else 0.0)
        reg = float(r["lqr"]) if (ref == "raw" and tasks is None) else task_regret(x, r, ref, tasks or x["suite"])
        pts.append((t, reg))
    return pts


def stats(pts, eps):
    inb = [p for p in pts if p[0] <= BUD + 1e-9]
    fin = inb[-1][1]
    ttr = next((t for t, r in inb if r <= eps), np.inf)
    return fin, ttr


def boot_ci(f, n, rng):
    v = np.array([f(rng.integers(0, n, n)) for _ in range(NBOOT)])
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def compare(runs, ref="raw", tasks=None, arm="clid"):
    ss = sorted(runs)
    n = len(ss)
    rng = np.random.default_rng(2026)
    res = dict(n=n, seeds=ss, ref=ref, tasks=tasks or "suite")
    fa, fb = [], []
    T = {e: ([], []) for e in (0.1, 0.2)}
    for s in ss:
        ca, cb = curve(runs[s], arm, ref, tasks), curve(runs[s], "ls", ref, tasks)
        a1, _ = stats(ca, 0.1); b1, _ = stats(cb, 0.1)
        fa.append(a1); fb.append(b1)
        for e in T:
            T[e][0].append(stats(ca, e)[1]); T[e][1].append(stats(cb, e)[1])
    fa, fb = np.array(fa), np.array(fb)
    d = fa - fb
    res["final_regret"] = dict(clid=float(fa.mean()), ls=float(fb.mean()), diff=float(d.mean()),
                               diff_ci=boot_ci(lambda i: d[i].mean(), n, rng), n_better=int((d < 0).sum()),
                               n_worse=int((d > 0).sum()), clid_ci=boot_ci(lambda i: fa[i].mean(), n, rng),
                               ls_ci=boot_ci(lambda i: fb[i].mean(), n, rng))
    for e, (ta, tb) in T.items():
        ta, tb = np.array(ta), np.array(tb)
        ra, rb = np.isfinite(ta).astype(float), np.isfinite(tb).astype(float)
        ma, mb = np.minimum(ta, BUD), np.minimum(tb, BUD)
        sa, sb = (fa <= e).astype(float), (fb <= e).astype(float)
        res[f"eps{e}"] = dict(
            p_ready_clid=float(ra.mean()), p_ready_ls=float(rb.mean()), n_ready_clid=int(ra.sum()), n_ready_ls=int(rb.sum()),
            p_ready_diff=float(ra.mean() - rb.mean()), p_ready_diff_ci=boot_ci(lambda i: ra[i].mean() - rb[i].mean(), n, rng),
            p_final_ready_clid=float(sa.mean()), p_final_ready_ls=float(sb.mean()),
            rmst_clid=float(ma.mean()), rmst_ls=float(mb.mean()), rmst_ratio_ls_over_clid=float(mb.mean() / ma.mean()),
            rmst_ratio_ci=boot_ci(lambda i: mb[i].mean() / ma[i].mean(), n, rng))
    res["per_seed"] = {int(s): dict(final_clid=float(a), final_ls=float(b)) for s, a, b in zip(ss, fa, fb)}
    return res


def main():
    out = sys.argv[1]
    R = {}
    for spec in sys.argv[2:]:
        name, rest = spec.split("=", 1)
        lo = hi = None
        if ":" in rest:
            rest, rg = rest.rsplit(":", 1)
            lo, hi = map(int, rg.split("-"))
        runs = load(rest, lo, hi)
        suite = next(iter(runs.values()))["suite"]
        R[name] = dict(dir=rest, n=len(runs))
        for ref in ("raw", "proj"):
            R[name][f"{ref}|suite"] = compare(runs, ref, None)
            if len(suite) > 1:
                for tn in suite:
                    R[name][f"{ref}|{tn}"] = compare(runs, ref, [tn])
        for k, v in R[name].items():
            if isinstance(v, dict) and "final_regret" in v:
                f = v["final_regret"]
                print(name, k, "n", v["n"], "fr clid %.3f ls %.3f diff %.3f %s better %d" % (f["clid"], f["ls"], f["diff"],
                      [round(c, 3) for c in f["diff_ci"]], f["n_better"]),
                      "ready0.1 %d/%d vs %d" % (v["eps0.1"]["n_ready_clid"], v["n"], v["eps0.1"]["n_ready_ls"]),
                      "ready0.2 %d vs %d" % (v["eps0.2"]["n_ready_clid"], v["eps0.2"]["n_ready_ls"]),
                      "final<=0.1 %.2f vs %.2f" % (v["eps0.1"]["p_final_ready_clid"], v["eps0.1"]["p_final_ready_ls"]),
                      "rmst0.1 %.0f/%.0f ratio %.2f %s" % (v["eps0.1"]["rmst_clid"], v["eps0.1"]["rmst_ls"],
                      v["eps0.1"]["rmst_ratio_ls_over_clid"], [round(c, 2) for c in v["eps0.1"]["rmst_ratio_ci"]]),
                      "rmst0.2 ratio %.2f %s" % (v["eps0.2"]["rmst_ratio_ls_over_clid"], [round(c, 2) for c in v["eps0.2"]["rmst_ratio_ci"]]))
    json.dump(R, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
