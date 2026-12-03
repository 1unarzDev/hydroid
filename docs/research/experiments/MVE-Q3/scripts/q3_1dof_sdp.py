"""MVE-Q3, 1-DOF: occupation-measure bounds on the (Pi1, kappa, Pi4) grid. Writes raw/sdp_1dof.csv (append,
resumable)."""
import csv, os, sys, time, warnings
import numpy as np
sys.path.insert(0, os.path.expanduser("~/hydroid"))
warnings.filterwarnings("ignore")
from hydroid.theory.surge1d import Surge1DBound, THETA_NAMES
from hydroid.theory.common import DIRS_1D, PI1_GRID, KAPPA_GRID, PI4_GRID

out = os.path.expanduser(os.environ.get("Q3_OUT", "~/hydroid/docs/experiments/MVE-Q3/raw/sdp_1dof.csv"))
done = set()
if os.path.exists(out):
    for r in csv.DictReader(open(out)):
        done.add((float(r["Pi1"]), float(r["kappa"]), float(r["Pi4"]), int(r["order"])))
fields = ["Pi1", "kappa", "Pi4", "order", "logdet_ub", "logdet_status"] + \
    [f"{k}_{n}" for n in THETA_NAMES for k in ("var_lb", "relsd_lb", "var_status")] + \
    [f"support_{i}" for i in range(len(DIRS_1D))] + ["secs"]
new = not os.path.exists(out)
fh = open(out, "a", newline="")
w = csv.DictWriter(fh, fieldnames=fields)
if new:
    w.writeheader()
orders = [int(x) for x in os.environ.get("Q3_ORDERS", "3").split(",")]
PI4S = [float(x) for x in os.environ.get("Q3_PI4", ",".join(map(str, PI4_GRID))).split(",")]
DIRIDX = [int(x) for x in os.environ.get("Q3_DIRS", "1,2").split(",")]   # support directions solved; rest blank
# beta (index 0) skipped by default: its bound 1/sqrt(T) is analytic (F_bb = int a^2 <= T) and was reproduced by the
# SDP to 1e-5 on the first cells
PARAMS = [int(x) for x in os.environ.get("Q3_PARAMS", "1,2").split(",")]
SHARD = [int(x) for x in os.environ.get("Q3_SHARD", "0/1").split("/")]
cells = [(o, T, k, P) for o in orders for T in PI4S for k in KAPPA_GRID for P in PI1_GRID]
cells.sort(key=lambda c: (c[0] != 3, not (0.3 <= c[3] <= 3.0), c[1], c[2], c[3]))   # order 3, band first
cells = [c for j, c in enumerate(cells) if j % SHARD[1] == SHARD[0]]
for order, T, kappa, Pi1 in cells:
    if True:
        if True:
            if True:
                if (Pi1, kappa, T, order) in done:
                    continue
                t0 = time.time()
                b = Surge1DBound(Pi1, kappa, T, order=order)
                r = b.all(dirs=DIRS_1D[DIRIDX], params=PARAMS)
                row = dict(Pi1=Pi1, kappa=kappa, Pi4=T, order=order, logdet_ub=r["logdet_ub"],
                           logdet_status=r["logdet_status"])
                for n in THETA_NAMES:
                    for k in ("var_lb", "relsd_lb", "var_status"):
                        row[f"{k}_{n}"] = r[f"{k}_{n}"]
                for i, v in zip(DIRIDX, r["support"]):
                    row[f"support_{i}"] = v
                row["secs"] = round(time.time() - t0, 2)
                w.writerow(row)
                fh.flush()
                print(order, T, kappa, Pi1, round(r["logdet_ub"], 3), round(r["relsd_lb_gamma"], 4), row["secs"], flush=True)
