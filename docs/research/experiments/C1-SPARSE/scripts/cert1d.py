"""C1-SPARSE task 3 (+2): certified 1-DOF bounds on the MVE-Q3 grid, checked against the MVE-Q3 stored extreme and
optimised trajectories; lag variant on a subset with its own random + optimised trajectories.
Writes raw/cert1d.jsonl (resumable)."""
import glob, json, os, sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.expanduser("~/hydroid"))
from hydroid.theory.surge1d import (certified_var_lb, random_admissible_lag, make_optimizer_lag, optimise_lag, crit)
from hydroid.theory.common import PI1_GRID, KAPPA_GRID, PI4_GRID

R = os.path.expanduser("~/hydroid/docs/experiments/C1-SPARSE/raw")
Q3 = os.path.expanduser("~/hydroid/docs/experiments/MVE-Q3/raw/traj_1dof")
out = f"{R}/cert1d.jsonl"
done = set()
if os.path.exists(out):
    done = {(d["Pi1"], d["kappa"], d["Pi4"], d["lag"]) for d in map(json.loads, open(out))}
q3 = {}
for f in glob.glob(f"{Q3}/cell*.npz"):
    z = np.load(f)
    q3[(float(z["Pi1"]), float(z["kappa"]), float(z["T"]))] = np.concatenate([z["rand_F"], z["opt_F"]]) if len(z["opt_F"]) else z["rand_F"]
mode = sys.argv[1] if len(sys.argv) > 1 else "nolag"

if mode == "nolag":
    cells = [(P, k, T) for T in PI4_GRID for k in KAPPA_GRID for P in PI1_GRID]
    cells.sort(key=lambda c: (not (0.3 <= c[0] <= 3.0), c[2], c[1], c[0]))
    for (Pi1, kappa, T) in cells:
        if (Pi1, kappa, T, None) in done:
            continue
        rec = dict(Pi1=Pi1, kappa=kappa, Pi4=T, lag=None)
        t0 = time.time()
        Fs = q3.get((Pi1, kappa, T))
        for i, nm in ((1, "kappa"), (2, "gamma")):
            try:
                r = certified_var_lb(Pi1, kappa, T, i, order=3, solver="CLARABEL")
            except Exception as ex:  # noqa: BLE001
                rec[f"{nm}_error"] = repr(ex)[:200]
                continue
            rec[f"relsd_lb_cert_{nm}"] = r["relsd_lb_cert"]
            rec[f"relsd_lb_numeric_{nm}"] = r["relsd_lb_numeric"]
            rec[f"beta_{nm}"] = r["beta"]
            rec[f"slack_{nm}"] = r["residual_slack"]
            rec[f"lin_status_{nm}"] = r["lin_status"]
            if Fs is not None:
                w = np.array(r["w"])
                vals = np.einsum("i,nij,j->n", w, Fs, w) / T          # w^T (F/T) w for every stored trajectory
                rec[f"cert_margin_min_{nm}"] = float((r["beta"] - vals).min() / r["beta"])
                _, rel = crit(Fs, np.array([1.0, kappa, 1.0]))
                rec[f"relsd_best_stored_{nm}"] = float(rel[:, i].min())
                rec[f"n_checked"] = int(len(Fs))
        rec["secs"] = time.time() - t0
        open(out, "a").write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

if mode == "lag":
    fns = make_optimizer_lag(60, sub=4)
    for ta in (0.1, 0.3):
        for Pi1 in (0.45, 1.0, 2.2):
            kappa, T = 0.2, 25.0
            if (Pi1, kappa, T, ta) in done:
                continue
            t0 = time.time()
            rng = np.random.default_rng([20261203, int(Pi1 * 100), int(ta * 10)])
            Fs, As, P0s = [], [], []
            for _ in range(4):
                c, p0, F, ok = random_admissible_lag(rng, 2500, Pi1, kappa, T, ta)
                Fs.append(F[ok]); As.append(c[ok]); P0s.append(p0[ok])
            Fr, Ar, P0r = np.concatenate(Fs), np.concatenate(As), np.concatenate(P0s)
            th = np.array([1.0, kappa, 1.0])
            ldr, relr = crit(Fr, th)
            designs = []
            nrej = 0
            for which in ("logdet", 0, 1, 2):
                key = -ldr if which == "logdet" else relr[:, which]
                inits = [np.concatenate([Ar[j].reshape(60, -1).mean(1), [P0r[j]]]) for j in np.argsort(key)[:2]]
                d, nr = optimise_lag(Pi1, kappa, T, ta, which, rng, restarts=4, inits=inits, fns=fns)
                designs += d; nrej += nr
            Fo = np.array([d["F"] for d in designs])
            Fall = np.concatenate([Fr, Fo])
            _, rel_all = crit(Fall, th)
            rec = dict(Pi1=Pi1, kappa=kappa, Pi4=T, lag=ta, n_rand_adm=int(len(Fr)), n_opt_adm=int(len(Fo)), n_opt_rej=nrej)
            for i, nm in ((0, "beta"), (1, "kappa"), (2, "gamma")):
                r = certified_var_lb(Pi1, kappa, T, i, order=3, lag=ta, solver="SCS", eps=1e-8, max_iters=50000)
                w = np.array(r["w"])
                vals = np.einsum("i,nij,j->n", w, Fall, w) / T
                rec.update({f"relsd_lb_cert_{nm}": r["relsd_lb_cert"], f"relsd_lb_numeric_{nm}": r["relsd_lb_numeric"],
                            f"beta_{nm}": r["beta"], f"slack_{nm}": r["residual_slack"],
                            f"cert_margin_min_{nm}": float((r["beta"] - vals).min() / r["beta"]),
                            f"relsd_best_{nm}": float(rel_all[:, i].min()),
                            f"relsd_best_opt_{nm}": float(crit(Fo, th)[1][:, i].min()) if len(Fo) else None,
                            f"violations_{nm}": int((rel_all[:, i] < r["relsd_lb_cert"]).sum())})
            rec["secs"] = time.time() - t0
            open(out, "a").write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
