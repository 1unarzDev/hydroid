"""GEN-V1 runner: held-out family generation (filters only, no downstream analysis), DEV300 planar smoke check through
control.make_episode (read-only use), diagnostics + provenance.

    python -m hydroid_research.gen.v1run --out docs/experiments/GEN-V1
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import resource
import subprocess
import time
from collections import Counter

import numpy as np

from hydroid_research.gen import coeffs, export, grammar
from hydroid_research.gen.geom import design_to_json

CACHE = pathlib.Path(os.path.expanduser("~/.cache/marine-runs/2026-12/hydroid"))


def unseen(n_seeds=40):
    out = CACHE / "unseen_v1"
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for fi, fam in enumerate(grammar.UNSEEN):
        lo = export.UNSEEN_SEED_RANGE[0] + fi * 100_000
        fails, ok = Counter(), 0
        with gzip.open(out / f"{fam}.jsonl.gz", "wt") as f:
            for s in range(lo, lo + n_seeds):
                d = grammar.generate(fam, s)
                card = coeffs.vehicle_card(d)
                for k, v in card["filters"].items():
                    if not v:
                        fails[k] += 1
                passed = all(card["filters"].values())
                ok += passed
                # design + filter verdict only (no coefficient or downstream analysis is done on held-out families)
                f.write(json.dumps(dict(hash=d.card_hash(), seed=s, passed=passed, filters=card["filters"],
                                        design=design_to_json(d))) + "\n")
        res[fam] = dict(seeds=[lo, lo + n_seeds - 1], passed=ok, attempts=n_seeds, pass_rate=ok / n_seeds,
                        fail_counts=dict(fails))
    return res


def smoke(n=10):
    import jax.numpy as jnp
    from hydroid_research import control as C
    from hydroid_research import tasks as T
    items = export.load_dev(CACHE / "dev300")
    by = {}
    for it in items:
        by.setdefault(it["meta"]["family"], []).append(it)
    pick = by["rov"][:3] + by["torpedo"][:3] + by["mono"][:2] + by["multi"][:2]
    picked = {it["meta"]["card"] for it in pick}
    fail_thr = [it for it in items if it["flags"]["failed_or_derated"] and it["meta"]["card"] not in picked
                and it["vehicle"].kind == "thr"][:1]
    pick = pick[:9] + fail_thr
    out = []
    for it in pick[:n]:
        v, vp = it["vehicle"], it["prior_vehicle"]
        tn = "step" if v.kind == "thr" else "heading"
        tk = T.tasks_for(v)[tn]
        tp = C.prep_model(v, v.params)
        ep = C.make_episode(v, "ctpid", traj=True)
        g = C.base_gains(v, tk)
        row = dict(card=it["meta"]["card"], family=it["meta"]["family"], cls=v.name, kind=v.kind, task=tn,
                   failed_or_derated=it["flags"]["failed_or_derated"])
        for lab, mp in (("oracle", tp), ("prior_model", C.prep_model(vp, vp.params))):
            cost, bad, xs, cmds = ep(tp, mp, g, jnp.asarray(tk["ref"]), jnp.asarray(tk["cur"]), jnp.asarray(tk["x0"]))
            xs = np.asarray(xs)
            ref = np.asarray(tk["ref"])
            fin = bool(np.all(np.isfinite(xs)))
            vmax = float(np.abs(xs[:, 3:5]).max()) if fin else float("nan")
            rmax = float(np.abs(xs[:, 5]).max()) if fin else float("nan")
            err = float(np.hypot(*(xs[-1, :2] - ref[-1, :2]))) if v.kind == "thr" else float(abs(xs[-1, 2] - ref[-1, 0]))
            row[lab] = dict(cost=float(cost), nonfinite=bool(bad), finite=fin, vmax=vmax, rmax=rmax, final_err=err,
                            blowup=bool(bad or not fin or vmax > 3 * v.speeds["deploy"] + 1 or rmax > 5.0))
        out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/hydroid/docs/experiments/GEN-V1"))
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    u = unseen()
    sm = smoke()
    man = json.loads((CACHE / "dev300" / "manifest.json").read_text())
    with open(out / "smoke.csv", "w") as f:
        f.write("card,family,cls,kind,task,failed_or_derated,model,cost,nonfinite,vmax,rmax,final_err,blowup\n")
        for r in sm:
            for lab in ("oracle", "prior_model"):
                z = r[lab]
                f.write(f"{r['card']},{r['family']},{r['cls']},{r['kind']},{r['task']},{r['failed_or_derated']},{lab},"
                        f"{z['cost']:.5g},{z['nonfinite']},{z['vmax']:.4g},{z['rmax']:.4g},{z['final_err']:.4g},"
                        f"{z['blowup']}\n")
    blow = sum(r[l]["blowup"] for r in sm for l in ("oracle", "prior_model"))
    diag = dict(ok=bool(blow == 0), smoke=dict(n_vehicles=len(sm), episodes=2 * len(sm), blowups=int(blow),
                                              recipe="ctpid", tasks="step (thr) / heading (fin)"),
                dev300=dict(n=man["n"], families={k: dict(kept=v["kept"], attempts=v["attempts"], rejected=v["rejected"])
                                                  for k, v in man["families"].items()},
                            reserved=man["reserved"]),
                unseen=u, peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, secs=time.time() - t0)
    (out / "diagnostics.json").write_text(json.dumps(diag, indent=1, default=float))
    g = lambda *x: subprocess.check_output(["git", "-C", os.path.expanduser("~/hydroid"), *x]).decode().strip()
    prov = dict(experiment="GEN-V1", git_sha=g("rev-parse", "HEAD"), dirty=bool(g("status", "--porcelain")),
                dirty_note="hydroid/gen/{export,v1run}.py new; gen/* + tests/test_gen.py modified (uncommitted)",
                truth_tier="L0/L1 + truth perturbation (DEV300); stress layer available, not applied in DEV300",
                dev300=str(CACHE / "dev300"), dev_seeds={k: [v["seed_lo"], v["seed_hi"]] for k, v in man["families"].items()},
                reserved_test_seeds=list(export.TEST_SEED_RANGE), unseen_seeds={k: v["seeds"] for k, v in u.items()},
                vehicle_set_hash=__import__("hashlib").sha256("".join(man["hashes"]).encode()).hexdigest()[:16],
                cost=dict(usd=0, local_cpu_seconds=round(man["secs"] + diag["secs"], 1)),
                mem_check="MemAvailable > 2,000,000 kB before each run")
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(json.dumps(dict(ok=diag["ok"], smoke=diag["smoke"], unseen={k: (v["passed"], v["attempts"], v["fail_counts"])
                                                                      for k, v in u.items()}), indent=1))


if __name__ == "__main__":
    main()
