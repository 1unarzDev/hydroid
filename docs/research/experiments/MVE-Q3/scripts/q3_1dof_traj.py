"""MVE-Q3, 1-DOF: random admissible (1e4 per cell) and directly optimised trajectories on the grid.
Writes raw/traj_1dof.csv (per-cell extremes) and raw/traj_1dof/<cell>.npz (extreme trajectories, for audit)."""
import csv, os, sys, time, warnings
import numpy as np
sys.path.insert(0, os.path.expanduser("~/hydroid"))
warnings.filterwarnings("ignore")
from hydroid.theory.surge1d import random_admissible, optimise, make_optimizer, crit, simulate
from hydroid.theory.common import DIRS_1D, PI1_GRID, KAPPA_GRID, PI4_GRID

SEED = int(os.environ.get("Q3_SEED", "20261201"))
NRAND = int(os.environ.get("Q3_NRAND", "10000"))
K_OPT, K_RAND = 60, 360
root = os.path.expanduser("~/hydroid/docs/experiments/MVE-Q3/raw")
os.makedirs(f"{root}/traj_1dof", exist_ok=True)
out = f"{root}/traj_1dof.csv"
done = set()
if os.path.exists(out):
    for r in csv.DictReader(open(out)):
        done.add((float(r["Pi1"]), float(r["kappa"]), float(r["Pi4"])))
fields = ["Pi1", "kappa", "Pi4", "seed", "n_rand", "n_rand_adm", "n_opt_adm", "n_opt_rej",
          "rand_logdet_max", "rand_relsd_beta_min", "rand_relsd_kappa_min", "rand_relsd_gamma_min",
          "opt_logdet_max", "opt_relsd_beta_min", "opt_relsd_kappa_min", "opt_relsd_gamma_min"] + \
    [f"rand_support_{i}" for i in range(len(DIRS_1D))] + [f"opt_support_{i}" for i in range(len(DIRS_1D))] + ["secs"]
new = not os.path.exists(out)
fh = open(out, "a", newline="")
w = csv.DictWriter(fh, fieldnames=fields)
if new:
    w.writeheader()
fns = make_optimizer(K_OPT, sub=4)
cell_id = 0
for T in PI4_GRID:
    for kappa in KAPPA_GRID:
        for Pi1 in PI1_GRID:
            cell_id += 1
            if (Pi1, kappa, T) in done:
                continue
            t0 = time.time()
            rng = np.random.default_rng([SEED, cell_id])
            theta = np.array([1.0, kappa, 1.0])
            Fs, As, P0s = [], [], []
            nadm = 0
            for chunk in range(NRAND // 2500):
                a, p0, F, ok = random_admissible(rng, 2500, Pi1, kappa, T, K=K_RAND, sub=1)
                Fs.append(F[ok]); As.append(a[ok]); P0s.append(p0[ok]); nadm += int(ok.sum())
            Fr = np.concatenate(Fs); Ar = np.concatenate(As); P0r = np.concatenate(P0s)
            ldr, relr = crit(Fr, theta)
            supr = np.einsum("ki,nij,kj->nk", DIRS_1D, Fr, DIRS_1D)
            # optimised designs: per criterion, 2 inits from the best random trajectories (block-averaged to
            # K_OPT segments) + 3 random restarts
            def down(a):
                return a.reshape(K_OPT, -1).mean(1)
            opt_designs, nrej = [], 0
            for which in ("logdet", 1, 2):
                key = -ldr if which == "logdet" else relr[:, which]
                top = np.argsort(key)[:2]
                inits = [np.concatenate([down(Ar[j]), [P0r[j]]]) for j in top]
                b = optimise(Pi1, kappa, T, which, rng, K=K_OPT, sub=4, restarts=5, inits=inits, fns=fns)
                if b is not None:
                    opt_designs += [dict(d, which=str(which)) for d in b["designs"]]
                    nrej += b["nrej"]
                else:
                    nrej += 5
            Fo = np.array([d["F"] for d in opt_designs]) if opt_designs else np.zeros((0, 3, 3))
            ldo, relo = crit(Fo, theta) if len(Fo) else (np.array([-np.inf]), np.full((1, 3), np.inf))
            supo = np.einsum("ki,nij,kj->nk", DIRS_1D, Fo, DIRS_1D) if len(Fo) else np.full((1, len(DIRS_1D)), -np.inf)
            row = dict(Pi1=Pi1, kappa=kappa, Pi4=T, seed=f"{SEED}/{cell_id}", n_rand=NRAND, n_rand_adm=nadm,
                       n_opt_adm=len(Fo), n_opt_rej=nrej, rand_logdet_max=ldr.max(), opt_logdet_max=ldo.max(),
                       secs=round(time.time() - t0, 1))
            for i, n in enumerate(("beta", "kappa", "gamma")):
                row[f"rand_relsd_{n}_min"] = relr[:, i].min()
                row[f"opt_relsd_{n}_min"] = relo[:, i].min()
            for i in range(len(DIRS_1D)):
                row[f"rand_support_{i}"] = supr[:, i].max()
                row[f"opt_support_{i}"] = supo[:, i].max()
            w.writerow(row); fh.flush()
            # audit file: extreme random trajectories per criterion + all optimised designs
            ext = sorted(set([int(np.argmax(ldr))] + [int(np.argmin(relr[:, i])) for i in range(3)]
                             + [int(np.argmax(supr[:, i])) for i in range(len(DIRS_1D))]))
            np.savez_compressed(f"{root}/traj_1dof/cell{cell_id:03d}.npz", Pi1=Pi1, kappa=kappa, T=T,
                                rand_a=Ar[ext], rand_p0=P0r[ext], rand_F=Fr[ext],
                                opt_a=np.array([d["a"] for d in opt_designs]), opt_p0=np.array([d["p0"] for d in opt_designs]),
                                opt_F=Fo, opt_which=np.array([d["which"] for d in opt_designs]))
            print(cell_id, T, kappa, Pi1, nadm, len(Fo), round(ldr.max(), 3), round(ldo.max(), 3),
                  round(relo[:, 2].min(), 4), row["secs"], flush=True)
