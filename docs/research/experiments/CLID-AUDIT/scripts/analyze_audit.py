"""CLID-AUDIT analysis of campaign hydroid-clidaudit-2 + stored SOL-CLID conf-1 / t3-1 runs.
  python3 -I analyze_audit.py OUTDIR   (writes OUTDIR/results.json, OUTDIR/diagnostics.json)"""
import glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recompute as RC

C = os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid/cluster")
CONF, T3, AUD = C + "/hydroid-solclid-conf-1/results", C + "/hydroid-solclid-t3-1/results", C + "/hydroid-clidaudit-2/results"


def load_group(tag):
    out = {}
    for f in glob.glob(f"{AUD}/*/artifacts/clid_s*{tag}.json"):
        x = json.load(open(f))
        out[int(x["seed"])] = x
    return out


def short(r):
    f = r["final_regret"]
    return dict(n=r["n"], final_clid=f["clid"], final_ls=f["ls"], diff=f["diff"], diff_ci=f["diff_ci"], n_better=f["n_better"],
                ready01=[r["eps0.1"]["n_ready_clid"], r["eps0.1"]["n_ready_ls"]],
                ready02=[r["eps0.2"]["n_ready_clid"], r["eps0.2"]["n_ready_ls"]],
                final_le_01=[r["eps0.1"]["p_final_ready_clid"], r["eps0.1"]["p_final_ready_ls"]],
                rmst01=[r["eps0.1"]["rmst_clid"], r["eps0.1"]["rmst_ls"], r["eps0.1"]["rmst_ratio_ls_over_clid"], r["eps0.1"]["rmst_ratio_ci"]],
                rmst02=[r["eps0.2"]["rmst_clid"], r["eps0.2"]["rmst_ls"], r["eps0.2"]["rmst_ratio_ls_over_clid"], r["eps0.2"]["rmst_ratio_ci"]])


def heldref_runs():
    """Convert heldref outputs into recompute-compatible run dicts, one per scored task."""
    by = {}
    for f in glob.glob(f"{AUD}/*/artifacts/heldref_s*.json"):
        h = json.load(open(f))
        s = int(h["seed"])
        for tn, d in h["tasks"].items():
            regret = {a: [dict(t=t, rk=[rk], lqr=max(rk, 0.0)) for t, rk in zip(h["ts"], d["rk"][a])] for a in ("ls", "clid")}
            by.setdefault(tn, {})[s] = dict(seed=s, suite=[tn], refs=dict(J_raw=[d["J_raw"]], J_san=[d["J_san"]]), regret=regret,
                                            n_flights=h["n_flights"], flight_s=h["flight_s"], overhead_s=h["overhead_s"],
                                            variants=h["variants"])
    return by


def main(od):
    res, diag = {}, {}
    conf = RC.load(CONF)
    t3 = RC.load(T3)
    res["recompute"] = {k: short(RC.compare(r, ref, tk)) for k, (r, ref, tk) in {
        "f1b_raw_suite": (conf, "raw", None), "f1b_proj_suite": (conf, "proj", None),
        "f1b_raw_step": (conf, "raw", ["step"]), "f1b_raw_eight": (conf, "raw", ["eight"]),
        "f1b_proj_step": (conf, "proj", ["step"]), "f1b_proj_eight": (conf, "proj", ["eight"]),
        "t3_raw_suite": (t3, "raw", None), "t3_proj_suite": (t3, "proj", None)}.items()}
    # eight signed regret (unclipped) at the final checkpoint
    es = {"clid": [], "ls": []}
    for s, x in conf.items():
        for a in es:
            pts = RC.curve(x, a, "raw", ["eight"])
            j = max(i for i, p in enumerate(pts) if p[0] <= RC.BUD + 1e-9)
            es[a].append(x["regret"][a][j]["rk"][x["suite"].index("eight")])
    res["f1b_eight_signed_final_mean"] = {a: float(np.mean(v)) for a, v in es.items()}
    # variance: rerun vs stored, seeds 860-869
    rr = load_group("rerun")
    stored10 = {s: conf[s] for s in rr}
    if rr:
        per = {}
        for s in sorted(rr):
            a, b = rr[s], conf[s]
            fa = {arm: RC.stats(RC.curve(a, arm, "raw", None), 0.1) for arm in ("ls", "clid")}
            fb = {arm: RC.stats(RC.curve(b, arm, "raw", None), 0.1) for arm in ("ls", "clid")}
            per[s] = dict(rerun_final=dict(clid=fa["clid"][0], ls=fa["ls"][0]), stored_final=dict(clid=fb["clid"][0], ls=fb["ls"][0]),
                          rerun_ttr01=dict(clid=fa["clid"][1], ls=fa["ls"][1]), stored_ttr01=dict(clid=fb["clid"][1], ls=fb["ls"][1]),
                          max_abs_dregret_clid_all_ckpt=float(np.max(np.abs(np.array([r["lqr"] for r in a["regret"]["clid"]]) -
                                                                         np.array([r["lqr"] for r in b["regret"]["clid"]])))) if len(a["regret"]["clid"]) == len(b["regret"]["clid"]) else None,
                          max_abs_dphi_clid_final=float(np.max(np.abs(np.array(a["phis"]["clid"][-1]) - np.array(b["phis"]["clid"][-1])))),
                          worker=json.load(open(glob.glob(f"{AUD}/*/provenance.json")[0])).get("worker") if False else None)
        res["variance"] = dict(seeds=sorted(rr), per_seed=per, rerun=short(RC.compare(rr, "raw", None)),
                               stored_same_seeds=short(RC.compare(stored10, "raw", None)),
                               rerun_proj=short(RC.compare(rr, "proj", None)), stored_proj=short(RC.compare(stored10, "proj", None)),
                               abs_diff_final_clid=dict(median=float(np.median([abs(p["rerun_final"]["clid"] - p["stored_final"]["clid"]) for p in per.values()])),
                                                        max=float(np.max([abs(p["rerun_final"]["clid"] - p["stored_final"]["clid"]) for p in per.values()]))),
                               abs_diff_final_ls_max=float(np.max([abs(p["rerun_final"]["ls"] - p["stored_final"]["ls"]) for p in per.values()])))
    nl = load_group("nomlag")
    if nl:
        res["nomlag"] = dict(seeds=sorted(nl), raw=short(RC.compare(nl, "raw", None)), proj=short(RC.compare(nl, "proj", None)),
                             raw_step=short(RC.compare(nl, "raw", ["step"])),
                             stored_same_seeds_raw=short(RC.compare({s: conf[s] for s in nl}, "raw", None)))
    hr = heldref_runs()
    if hr:
        res["heldref"] = {}
        for tn, runs in hr.items():
            res["heldref"][tn] = dict(raw=short(RC.compare(runs, "raw", [tn])), proj=short(RC.compare(runs, "proj", [tn])),
                                      J_raw_median=float(np.median([r["refs"]["J_raw"][0] for r in runs.values()])))
        # sanity: re-scored original step equals stored per-task regret
        d = []
        for s, r in hr.get("step", {}).items():
            for a in ("ls", "clid"):
                new = np.array([q["rk"][0] for q in r["regret"][a]])
                old = np.array([q["rk"][0] for q in conf[s]["regret"][a]])
                d.append(float(np.max(np.abs(new - old))))
        diag["heldref_step_sanity_max_abs_drk"] = float(max(d)) if d else None
        diag["heldref_step_sanity_median_abs_drk"] = float(np.median(d)) if d else None
        diag["heldref_seeds"] = sorted(hr.get("step", {}))
    json.dump(res, open(os.path.join(od, "results.json"), "w"), indent=1)
    json.dump(diag, open(os.path.join(od, "diagnostics_partial.json"), "w"), indent=1)
    for k, v in res.items():
        print(k, json.dumps(v)[:1500])
        print()


if __name__ == "__main__":
    main(sys.argv[1])
