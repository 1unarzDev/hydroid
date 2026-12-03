"""C1-SPARSE task 4 (H1b): underactuated differential-thrust catamaran (no sway force; sway only through the
-m11 u r coupling and yaw). Cells: yaw lever y_t x sway mass m22 x arena length Lx (aspect 0.625), T = 30 s.
mode sdp  <shard>/<n>: certified sparse order-3 lower bounds on relSD of Yv/m22 and Yvv/m22  -> raw/h1b_sdp.jsonl
mode traj           : random (1e4) + optimised (c-opt Yv, Yvv; D-opt) trajectories            -> raw/h1b_traj.jsonl
"""
import json, os, sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.expanduser("~/hydroid"))
from hydroid.theory.planar3 import (vehicle, energy_bound, random_admissible3, optimise3, make_optimizer3, _alloc)

R = os.path.expanduser("~/hydroid/docs/experiments/C1-SPARSE/raw")
YT = [0.15, 0.45]
M22 = [45.8, 80.0]
LX = [1.5, 3.0, 6.0]
T = 30.0
CELLS = [(yt, m22, Lx) for yt in YT for m22 in M22 for Lx in LX]
PARAMS = [(1, 2, "Yvv/m22")]     # (block, index in the sway block without gain column); Yv dropped for time


def catdiff(yt, m22):
    base = vehicle("cat")
    M = base["M"].copy(); M[1] = m22
    B = _alloc([(-0.343, yt, 1.0, 0.0), (-0.343, -yt, 1.0, 0.0)])
    return dict(M=M, d1=base["d1"].copy(), d2=base["d2"].copy(), B=B, lo=-np.full(2, 40.42), hi=np.full(2, 51.75),
                source="cat (planar.py) mass/damping; 2 stern thrusters at y=+-yt (assumed)")


def theta_sway(veh, V):
    M, d1, d2 = veh["M"], veh["d1"], veh["d2"]
    U, Vv, Rr = V
    return np.array([-d1[1] / M[1], -d2[1] * Vv / M[1], -M[0] * U * Rr / (M[1] * Vv)])


mode = sys.argv[1]
if mode == "sdp":
    from hydroid.theory.planar3_sparse import build
    from hydroid.theory.certify import certify_var
    shard, nsh = map(int, sys.argv[2].split("/"))
    out = f"{R}/h1b_sdp.jsonl"
    done = set()
    if os.path.exists(out):
        done = {(tuple(d["cell"]), d["param"]) for d in map(json.loads, open(out))}
    for ci, cell in enumerate(CELLS):
        if ci % nsh != shard:
            continue
        yt, m22, Lx = cell
        veh = catdiff(yt, m22)
        Es = energy_bound(veh)
        for blk, i, nm in PARAMS:
            if (tuple(cell), nm) in done:
                continue
            t0 = time.time()
            D = build(veh, Lx, 0.625 * Lx, T, Estar=Es)
            assert D["pnames"][blk][i - 1] == nm, D["pnames"][blk]
            r = certify_var(D["P"], D["psis"][blk], D["mu"], D["mi"], D["thetas"][blk], D["T"], i - 1,
                            solver="SCS", eps=1e-7, max_iters=20000)
            rec = dict(cell=list(cell), param=nm, relsd_lb_cert=r["relsd_lb_cert"], relsd_lb_numeric=r["relsd_lb_numeric"],
                       numeric_status=r["numeric_status"], lin_status=r["lin_status"], residual_slack=r["residual_slack"],
                       beta=r["beta"], n_moments=r["n_moments"], Estar=Es, V=D["V"].tolist(), secs=time.time() - t0)
            open(out, "a").write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)

if mode == "traj":
    from hydroid.theory.planar3 import crit3
    out = f"{R}/h1b_traj.jsonl"
    done = set()
    if os.path.exists(out):
        done = {tuple(d["cell"]) for d in map(json.loads, open(out))}
    keep = {1: [1, 2, 3]}
    for ci, cell in enumerate(CELLS):
        if tuple(cell) in done:
            continue
        yt, m22, Lx = cell
        veh = catdiff(yt, m22)
        V = np.sqrt(2 * energy_bound(veh) / veh["M"])
        th = theta_sway(veh, V)
        rng = np.random.default_rng([20261204, ci])
        t0 = time.time()
        Fs, As, Xs = [], [], []
        for _ in range(5):
            a, X0, F, ok = random_admissible3(rng, veh, Lx, 0.625 * Lx, T, V, 2000, K=150, sub=2)
            Fs.append(F[ok]); As.append(a[ok]); Xs.append(X0[ok])
        Fr = np.concatenate(Fs)
        Fsw = Fr[:, 1][:, 1:, 1:]
        sign, _ = np.linalg.slogdet(Fsw)
        rel_r = np.full((len(Fsw), 3), np.inf)
        ok = sign > 0
        rel_r[ok] = np.sqrt(np.clip(np.diagonal(np.linalg.inv(Fsw[ok]), axis1=1, axis2=2), 0, None)) / np.abs(th)
        K = 30
        fb = make_optimizer3(veh, Lx, 0.625 * Lx, T, V, K, sub=6, keep=keep)
        best = {}
        Fopt = []
        nrej = 0
        for which in [(1, 1), (1, 2), "logdet"]:
            b = optimise3(veh, Lx, 0.625 * Lx, T, V, which, rng, K=K, sub=6, restarts=4, maxiter=500, fb=fb, keep=keep)
            if b is None:
                nrej += 4
                continue
            nrej += b["nfail"]
            Fopt.append(b["F"][1][1:, 1:])
        Fo = np.array(Fopt) if Fopt else np.zeros((0, 3, 3))
        rel_o = (np.sqrt(np.clip(np.diagonal(np.linalg.inv(Fo), axis1=1, axis2=2), 0, None)) / np.abs(th)) if len(Fo) else np.full((1, 3), np.inf)
        rec = dict(cell=list(cell), n_rand_adm=int(len(Fr)), n_opt_adm=int(len(Fo)), n_opt_rej=nrej,
                   V=V.tolist(), secs=time.time() - t0)
        for j, nm in ((0, "Yv/m22"), (1, "Yvv/m22"), (2, "-m11/m22")):
            rec[f"rand_relsd_min[{nm}]"] = float(rel_r[:, j].min())
            rec[f"opt_relsd_min[{nm}]"] = float(rel_o[:, j].min())
        open(out, "a").write(json.dumps(rec) + "\n")
        np.savez_compressed(f"{R}/h1b_traj_cell{ci}.npz", rand_F_sway=Fsw[np.argsort(rel_r[:, 1])[:20]], opt_F_sway=Fo)
        print(json.dumps(rec), flush=True)
