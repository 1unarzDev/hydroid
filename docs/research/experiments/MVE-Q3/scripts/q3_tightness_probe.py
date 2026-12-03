"""Where does the 1-DOF gap come from? One cell per kappa at Pi4=25, Pi1=1: bound at order 2 vs 3, and an
intensive optimiser (finer control grid K=120, 10 restarts) vs the grid optimiser (K=60, 5 restarts)."""
import json, os, sys, time, warnings
import numpy as np
sys.path.insert(0, os.path.expanduser("~/hydroid"))
warnings.filterwarnings("ignore")
from hydroid.theory.surge1d import Surge1DBound, optimise, make_optimizer, random_admissible, crit

R = os.path.expanduser("~/hydroid/docs/experiments/MVE-Q3")
out = []
fns = make_optimizer(120, sub=3)
for kappa in (0.2,):
    for Pi1 in (0.45, 1.0, 2.2):
        T = 25.0
        rec = dict(Pi1=Pi1, kappa=kappa, Pi4=T)
        for order in (2, 3):
            b = Surge1DBound(Pi1, kappa, T, order=order)
            rec[f"o{order}_relsd_lb_gamma"] = b.var_lb(2)[0] ** 0.5
            rec[f"o{order}_logdet_ub"] = b.logdet()[0]
        rng = np.random.default_rng([7, int(Pi1 * 100)])
        a, p0, F, ok = random_admissible(rng, 2500, Pi1, kappa, T, K=360, sub=1)
        ld, rel = crit(F[ok], np.array([1, kappa, 1.0]))
        top = np.argsort(rel[:, 2])[:3]
        inits = [np.concatenate([a[ok][j].reshape(120, 3).mean(1), [p0[ok][j]]]) for j in top]
        t0 = time.time()
        bg = optimise(Pi1, kappa, T, 2, rng, K=120, sub=3, restarts=10, inits=inits, maxiter=600, fns=fns)
        bd = optimise(Pi1, kappa, T, "logdet", rng, K=120, sub=3, restarts=10, maxiter=600, fns=fns)
        rec["intensive_relsd_gamma"] = float(bg["rel"][2]) if bg else None
        rec["intensive_logdet"] = float(bd["logdet"]) if bd else None
        rec["secs"] = time.time() - t0
        print(rec, flush=True)
        out.append(rec)
        if bg:
            np.savez(f"{R}/raw/probe_best_gamma_Pi1_{Pi1}.npz", a=bg["a"], p0=bg["p0"], F=bg["F"])
json.dump(out, open(f"{R}/raw/tightness_probe.json", "w"), indent=1)
