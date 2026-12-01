"""MVE-Q3, 3-DOF: order-2 occupation-measure bounds (mode sdp) and random/optimised trajectories (mode traj)."""
import csv, json, os, sys, time, warnings
import numpy as np
sys.path.insert(0, os.path.expanduser("~/hydroid"))
warnings.filterwarnings("ignore")
from hydroid.theory.planar3 import (vehicle, energy_bound, Planar3Bound, random_admissible3, optimise3,
                                    make_optimizer3, crit3, PNAMES)

mode = sys.argv[1]
root = os.path.expanduser("~/hydroid/docs/experiments/MVE-Q3/raw")
CELLS = [("cat", 1.0, 0.625, 30.0), ("cat", 6.0, 3.75, 30.0), ("rov", 18.0, 12.0, 30.0)]
SEED = 20261202
PARAMS = [(b, i) for b in range(3) for i in range(4)]
# c-optimal SDP bounds are solved only for these (SCS at ~3-5 min per solve on the shared box); dominance and
# tightness for the rest use the D-criterion
SDP_PARAMS = [(0, 1), (0, 2), (1, 2), (2, 2)]


def theta_of(veh, V):
    M, d1, d2 = veh["M"], veh["d1"], veh["d2"]
    kf = veh["hi"].max()
    U, Vv, R = V
    return [np.array([kf / (M[0] * U), -d1[0] / M[0], -d2[0] * U / M[0], M[1] * Vv * R / (M[0] * U)]),
            np.array([kf / (M[1] * Vv), -d1[1] / M[1], -d2[1] * Vv / M[1], -M[0] * U * R / (M[1] * Vv)]),
            np.array([kf / (M[2] * R), -d1[2] / M[2], -d2[2] * R / M[2], -(M[1] - M[0]) * U * Vv / (M[2] * R)])]


if mode == "sdp":
    out = f"{root}/sdp_3dof.jsonl"
    done = set()
    if os.path.exists(out):
        done = {tuple(json.loads(l)["cell"]) for l in open(out)}
    for cell in CELLS:
        if tuple(cell) in done:
            continue
        name, Lx, Ly, T = cell
        veh = vehicle(name)
        t0 = time.time()
        b = Planar3Bound(veh, Lx, Ly, T, order=2)
        ld, st = b.logdet()
        rec = dict(cell=list(cell), source=veh["source"], Estar=b.Estar, V=b.V.tolist(), nmom=b.nmom,
                   logdet_ub=ld, logdet_status=st, relsd_lb={}, status={})
        print(cell, "logdet", ld, st, round(time.time() - t0, 1), flush=True)
        for (blk, i) in SDP_PARAMS:
            v, rel, st = b.var_lb(blk, i)
            rec["relsd_lb"][PNAMES[blk][i]] = rel
            rec["status"][PNAMES[blk][i]] = st
            print(cell, PNAMES[blk][i], rel, st, flush=True)
        rec["secs"] = time.time() - t0
        open(out, "a").write(json.dumps(rec) + "\n")

if mode == "traj":
    out = f"{root}/traj_3dof.jsonl"
    done = set()
    if os.path.exists(out):
        done = {tuple(json.loads(l)["cell"]) for l in open(out)}
    NR = int(os.environ.get("Q3_NRAND3", "10000"))
    for ci, cell in enumerate(CELLS):
        if tuple(cell) in done:
            continue
        name, Lx, Ly, T = cell
        veh = vehicle(name)
        V = np.sqrt(2 * energy_bound(veh) / veh["M"])
        th = theta_of(veh, V)
        rng = np.random.default_rng([SEED, ci])
        t0 = time.time()
        Fs, As, Xs = [], [], []
        for _ in range(NR // 2000):
            a, X0, F, ok = random_admissible3(rng, veh, Lx, Ly, T, V, 2000, K=150, sub=2)
            Fs.append(F[ok]); As.append(a[ok]); Xs.append(X0[ok])
        Fr, Ar, Xr = np.concatenate(Fs), np.concatenate(As), np.concatenate(Xs)
        ldr, relr = crit3(Fr, th)
        print(cell, "random adm", len(Fr), "logdet max", ldr.max(), round(time.time() - t0, 1), flush=True)
        K = 30
        fb = make_optimizer3(veh, Lx, Ly, T, V, K, sub=6)
        designs = []
        nrej = 0
        for which in ["logdet", (0, 2), (1, 2), (2, 2)]:
            b = optimise3(veh, Lx, Ly, T, V, which, rng, K=K, sub=6, restarts=3, maxiter=400, fb=fb)
            if b is None:
                nrej += 3
                continue
            nrej += b["nfail"]
            designs.append(dict(which=str(which), F=b["F"], T=b["T"], X0=b["X0"]))
            print(cell, which, "opt val", b["val"], round(time.time() - t0, 1), flush=True)
        Fo = np.array([d["F"] for d in designs]) if designs else np.zeros((0, 3, 4, 4))
        ldo, relo = crit3(Fo, th) if len(Fo) else (np.array([-np.inf]), np.full((1, 3, 4), np.inf))
        rec = dict(cell=list(cell), seed=[SEED, ci], n_rand=NR, n_rand_adm=int(len(Fr)), n_opt_adm=len(Fo),
                   n_opt_rej=nrej, rand_logdet_max=float(ldr.max()), opt_logdet_max=float(ldo.max()),
                   rand_relsd_min={PNAMES[b][i]: float(relr[:, b, i].min()) for b, i in PARAMS},
                   opt_relsd_min={PNAMES[b][i]: float(relo[:, b, i].min()) for b, i in PARAMS},
                   secs=time.time() - t0)
        open(out, "a").write(json.dumps(rec) + "\n")
        ext = sorted(set([int(np.argmax(ldr))] + [int(np.argmin(relr[:, b, i])) for b, i in PARAMS]))
        np.savez_compressed(f"{root}/traj3_cell{ci}.npz", rand_T=Ar[ext], rand_X0=Xr[ext], rand_F=Fr[ext],
                            opt_T=np.array([d["T"] for d in designs]), opt_X0=np.array([d["X0"] for d in designs]),
                            opt_F=Fo, opt_which=np.array([d["which"] for d in designs]))
