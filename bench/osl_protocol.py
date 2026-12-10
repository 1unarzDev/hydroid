"""OSL BlueROV2 trajectory dataset: strathe's published scoring, reimplemented from its README only (strathe is
proprietary, "all rights reserved": no code was read or copied; github.com/AbdoulayeSeydi/strathe README §"Single-
Vehicle Calibration Results" and changelog entries #50, #56, #65).

What the README states, and how it is implemented here:
  split    held out by collection date: 16-02-2024 and 19-02-2024 = 14 runs; train on 12-01 and 14-02-2024 (25 runs).
  replay   "Whole runs are replayed with the real orientation fed in": the model integrates body velocities open loop
           over the whole run from the logged commands, starting from the logged velocity at the first sample; the
           logged orientation is available to the model at every step (here: models that need it get it).
  skill    per axis u, v, w, p, q, r: 1 - err / err(no motion), err(no motion) = error of predicting 0 on that axis.
           The README does not define err: here err = RMSE pooled over all held-out samples (also reported: mean of
           per-run skills).
  drift    "drifts 0.84 m in 10 s": free-running 10 s windows (non-overlapping, from each held-out run start). The
           model starts from the logged pose and velocity at the window start, integrates its body velocity with
           the real orientation into position; drift = |p_pred - p_true| after 10 s, mean over windows (median too).
  rate     10 Hz (the files have no time column).
Published (strathe "armfix"): skill u/v/w/p/q/r = +0.72/+0.51/+0.59/-0.03/-0.10/+0.58; default physics
+0.52/-0.22/-1.29/-7.97/-11.25/+0.19; drift 0.84 m (default physics 3.2 m).

Baselines here are harness checks, not competitors: zero motion (skill 0 by construction), constant velocity (hold
the start velocity), and a per-axis linear equation-error model v+ = a v + b F_est + c on the dataset's own derived
wrench (fitted on the training dates only).

Usage: python bench/osl_protocol.py [--root ~/.cache/hydroid-data/osl/repo/dataset] [--out results/osl_baselines.csv]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab.data import osl  # noqa: E402

AXES = ["u", "v", "w", "p", "q", "r"]
WIN_S = 10.0
PUBLISHED = {"strathe_armfix": [0.72, 0.51, 0.59, -0.03, -0.10, 0.58],
             "strathe_default_physics": [0.52, -0.22, -1.29, -7.97, -11.25, 0.19]}
PUBLISHED_DRIFT = {"strathe_armfix": 0.84, "strathe_default_physics": 3.2}


def _R_b2n(rpy):
    phi, th, ps = rpy[:, 0], rpy[:, 1], rpy[:, 2]
    cph, sph, cth, sth, cps, sps = np.cos(phi), np.sin(phi), np.cos(th), np.sin(th), np.cos(ps), np.sin(ps)
    return np.stack([np.stack([cps * cth, -sps * cph + cps * sth * sph, sps * sph + cps * cph * sth], -1),
                     np.stack([sps * cth, cps * cph + sph * sth * sps, -cps * sph + sth * sps * cph], -1),
                     np.stack([-sth, cth * sph, cth * cph], -1)], -2)


def body_vel(log):
    return np.hstack([log["odom"]["lin"], log["odom"]["ang"]])


# ---------------------------------------------------------------------------------------------------------- models
class ZeroMotion:
    name = "zero_motion"

    def fit(self, logs):
        return self

    def replay(self, log, i0, n):
        return np.zeros((n, 6))


class ConstantVelocity:
    name = "constant_velocity"

    def fit(self, logs):
        return self

    def replay(self, log, i0, n):
        return np.repeat(body_vel(log)[i0:i0 + 1], n, axis=0)


class LinearAxis:
    """Per-axis v[k+1] = a v[k] + b F[k] + c, least squares (equation error) on the training runs."""
    name = "linear_axis_ee"

    def fit(self, logs):
        self.coef = np.zeros((6, 3))
        for j in range(6):
            A, y = [], []
            for g in logs:
                v, F = body_vel(g)[:, j], g["wrench_est"]["F"][:, j]
                A.append(np.column_stack([v[:-1], F[:-1], np.ones(len(v) - 1)]))
                y.append(v[1:])
            self.coef[j] = np.linalg.lstsq(np.vstack(A), np.concatenate(y), rcond=None)[0]
        return self

    def replay(self, log, i0, n):
        F = log["wrench_est"]["F"][i0:i0 + n]
        out = np.empty((n, 6))
        out[0] = body_vel(log)[i0]
        a, b, c = self.coef.T
        for k in range(n - 1):
            out[k + 1] = a * out[k] + b * F[k] + c
        return out


# ---------------------------------------------------------------------------------------------------------- scoring
def skill(models, test_logs):
    """Whole-run replay. Returns {model: (pooled skill (6,), mean per-run skill (6,), pooled rmse (6,))}."""
    out = {}
    se0 = sum((body_vel(g) ** 2).sum(0) for g in test_logs)
    n = sum(len(body_vel(g)) for g in test_logs)
    for m in models:
        se, per = np.zeros(6), []
        for g in test_logs:
            v = body_vel(g)
            e = m.replay(g, 0, len(v)) - v
            se += (e ** 2).sum(0)
            per.append(1 - np.sqrt((e ** 2).mean(0)) / np.sqrt((v ** 2).mean(0)))
        out[m.name] = (1 - np.sqrt(se / n) / np.sqrt(se0 / n), np.mean(per, 0), np.sqrt(se / n))
    return out


def drift(model, test_logs, win_s=WIN_S):
    """Position error after win_s of free running from logged pose/velocity, real orientation fed in."""
    errs = []
    for g in test_logs:
        o = g["odom"]
        w = int(round(win_s / osl.DT))
        N = len(o.t)
        R = _R_b2n(o["rpy"])
        for i0 in range(0, N - w, w):
            v = model.replay(g, i0, w)[:, :3]
            p = o["pos"][i0] + osl.DT * np.einsum("nij,nj->i", R[i0:i0 + w], v)
            errs.append(np.linalg.norm(p - o["pos"][i0 + w]))
    return np.array(errs)


def data_checks(logs):
    """Orientation jumps (> 20 deg between samples) and kinematic consistency, for the record."""
    jumps, corr = 0, []
    for g in logs:
        rpy = g["odom"]["rpy"]
        d = np.abs((np.diff(rpy, axis=0) + np.pi) % (2 * np.pi) - np.pi)
        jumps += int((d > np.radians(20)).any(1).sum())
        R = _R_b2n(rpy)
        vw = np.einsum("nij,nj->ni", R, g["odom"]["lin"])
        dp = np.gradient(g["odom"]["pos"], osl.DT, axis=0)
        corr.append([np.corrcoef(vw[:, k], dp[:, k])[0, 1] for k in range(3)])
    return jumps, np.median(corr, 0)


def run(root, out_csv):
    paths = osl.list_runs(root)
    logs = [osl.load_run(p) for p in paths]
    train = [g for g in logs if not g.meta["heldout_strathe"]]
    test = [g for g in logs if g.meta["heldout_strathe"]]
    rows = []

    def add(model, metric, axis, val):
        rows.append({"split": "heldout_16-02+19-02", "model": model, "metric": metric, "axis": axis,
                     "value": f"{val:.6g}"})

    add("-", "n_runs_train", "-", len(train))
    add("-", "n_runs_test", "-", len(test))
    add("-", "n_rows_total", "-", sum(len(g["odom"].t) for g in logs))
    jumps, corr = data_checks(logs)
    add("-", "orientation_jumps_gt20deg", "-", jumps)
    for k, ax in enumerate("xyz"):
        add("-", "median_corr_Rv_vs_dpos", ax, corr[k])
    models = [ZeroMotion(), ConstantVelocity(), LinearAxis().fit(train)]
    sk = skill(models, test)
    for m in models:
        pooled, perrun, rm = sk[m.name]
        for j, ax in enumerate(AXES):
            add(m.name, "skill_pooled", ax, pooled[j])
            add(m.name, "skill_mean_per_run", ax, perrun[j])
            add(m.name, "rmse_pooled", ax, rm[j])
        d = drift(m, test)
        add(m.name, "drift10s_mean_m", "-", d.mean())
        add(m.name, "drift10s_median_m", "-", np.median(d))
        add(m.name, "drift10s_n_windows", "-", len(d))
        print(f"{m.name:18s} skill " + " ".join(f"{ax}={pooled[j]:+.2f}" for j, ax in enumerate(AXES))
              + f" | drift10s mean {d.mean():.2f} m median {np.median(d):.2f} m (n={len(d)})")
    for name, vals in PUBLISHED.items():
        for j, ax in enumerate(AXES):
            add(name + "_published", "skill", ax, vals[j])
        add(name + "_published", "drift10s_m", "-", PUBLISHED_DRIFT[name])
    print(f"orientation jumps > 20 deg: {jumps}; median corr(R v, dpos/dt) xyz = {np.round(corr, 3)}")
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "model", "metric", "axis", "value"])
        w.writeheader()
        w.writerows(rows)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(osl.default_root()))
    ap.add_argument("--out", default=str(ROOT / "results/osl_baselines.csv"))
    a = ap.parse_args(argv)
    run(a.root, a.out)


if __name__ == "__main__":
    sys.exit(main())
