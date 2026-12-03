"""Worst-case regret over the confidence ellipsoid by ACTUAL closed-loop evaluation at its extreme points (instead of
the quadratic H_R map). Designer-side only: plant = identifier-class vehicle at the extreme point phi_e (template =
the prior card vehicle, no truth), controller = frozen recipe (lqr, mpc; Q1 hyperparameters) designed from phi_hat;
model-class regret R(phi_hat | phi_e) = mean over the suite of [J(K(phi_hat); phi_e) - J(K(phi_e); phi_e)]^+ /
J(K(phi_e); phi_e), averaged over the primary recipes.

Extreme points: +/- beta * Sigma^1/2 v_j along the top-k eigenvectors of Sigma^1/2 H Sigma^1/2 (k = 2 -> 4 points).
S_ext = max over the points + bias allowance. Not a maximum over the whole ellipsoid (non-convex in general):
labelled approximate.

  python -m hydroid_research.stop.extreme --raw DIR [--fams torpedo] [--covs fim sandwich] [--every 1]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

from . import analyze as A, rule as RU


class ModelClassRegret:
    def __init__(self, fam, n_var=3, recipes=("lqr", "mpc"), suite=None):
        from ..design import run as R, model as M, q1regret as Q
        from .. import planar as P
        self.M, self.P = M, P
        self.card = R.Cell(fam, "pool18x12", 0, source="gen").card
        self.v = self.card.v
        suite = list(suite) if suite else list(Q.frozen()["suite_final_Q1b"][fam])
        p0 = self.params(self.card.mu0)
        self.ev = Q.RegretEval(fam, self.v, p0, recipes=recipes, n_var=n_var, tasks=suite)

    def params(self, phi):
        return self.M.sanitize(self.card, self.M.assemble(self.v, self.card, phi))

    def regret(self, phi_hat, phi_e):
        """Model-class relative regret of K(phi_hat) when the plant is phi_e (primary = mean over lqr, mpc)."""
        ev = self.ev
        pe = self.params(phi_e)
        ev.tp = self.P.to_jax(pe)
        ph = self.params(phi_hat)
        out = []
        for r in ev.recipes:
            rel = []
            for k in ev.tasks:
                J = ev._J([ph, pe], r, k)
                if not (np.isfinite(J[1]) and J[1] > 0):
                    return np.nan          # the plant phi_e is not controllable by its own recipe: not a plausible truth
                rel.append(np.clip((J[0] - J[1]) / J[1], -1e3, 1e3) if np.isfinite(J[0]) else 1e3)
            out.append(np.mean(np.maximum(rel, 0.0)))
        return float(np.mean(out))


def ext_stat(mcr, snap, H, cfg, k=2):
    Sig = snap.cov_fim if cfg.cov == "fim" else snap.cov_sw
    b2 = RU.radius2(snap, cfg)
    card = mcr.card
    phi_hat = card.mu0 + card.sd0 * snap.psi
    vals = [mcr.regret(phi_hat, phi_hat + card.sd0 * d) for d in RU.extreme_points(Sig, H, b2, k)]
    B = RU.bias_allowance(snap, H, cfg.bias_scale)
    fin = [x for x in vals if np.isfinite(x)]
    return dict(W_ext=max(fin) if fin else np.nan, B=B, vals=vals, beta2=b2, n_implausible=len(vals) - len(fin))


def sample_stat(mcr, snap, cov, q, m=16, seed=0):
    """q-quantile of the model-class regret R(phi_hat | phi) over m posterior draws phi ~ N(phi_hat, Sigma)."""
    Sig = snap.cov_fim if cov == "fim" else snap.cov_sw
    R = RU._sqrtm_psd(Sig)
    z = np.random.default_rng(seed).standard_normal((m, len(snap.psi)))
    card = mcr.card
    phi_hat = card.mu0 + card.sd0 * snap.psi
    vals = [mcr.regret(phi_hat, phi_hat + card.sd0 * (R @ zi)) for zi in z]
    fin = [x for x in vals if np.isfinite(x)]
    return (float(np.quantile(fin, q)) if fin else np.nan), vals


def run_lqr(raw, fams, hr_path, m=16, suite=None):
    """LQR-only sub-study: every snapshot gets (i) the actual model-class regret at the extreme points (fim / sandwich,
    mixture / chi2 radius, directions from H_lqr) and (ii) the 0.95-quantile over m posterior draws."""
    from . import hr as HR
    hrs = HR.load(hr_path)
    mcrs = {}
    for tr in A.trajectories(raw):
        if tr["fam"] not in fams:
            continue
        tag = f'{tr["fam"]}_s{tr["seed"]}_{tr["arm"]}_{tr["view"]}'
        f = os.path.join(raw, f"extlqr_{tag}.json")
        if os.path.exists(f):
            continue
        if tr["fam"] not in mcrs:
            mcrs[tr["fam"]] = ModelClassRegret(tr["fam"], recipes=("lqr",), suite=suite)
        mcr = mcrs[tr["fam"]]
        e = hrs[tr["fam"]]
        s0 = np.asarray(e["sd0"])
        H = np.asarray(e["H_lqr"]) * np.outer(s0, s0)
        t0 = time.time()
        res = {}
        for cov in ("fim", "sandwich"):
            for radius in ("mixture", "chi2"):
                cfg = RU.StopConfig(cov=cov, radius=radius, bias=True)
                res[f"{cov}_{radius}"] = [ext_stat(mcr, s, H, cfg) for s in tr["snaps"]]
            res[f"{cov}_post"] = [dict(zip(("W_ext", "vals"), sample_stat(mcr, s, cov, 0.95, m)),
                                       B=RU.bias_allowance(s, H)) for s in tr["snaps"]]
        json.dump(dict(fam=tr["fam"], seed=tr["seed"], arm=tr["arm"], view=tr["view"], ext=res,
                       wall_s=time.time() - t0), open(f, "w"))
        print("lqr", tag, round(time.time() - t0), "s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--fams", nargs="+", default=["torpedo"])
    ap.add_argument("--covs", nargs="+", default=["fim", "sandwich"])
    ap.add_argument("--hr", default=None)
    ap.add_argument("--lqr", action="store_true", help="LQR-only sub-study (cheap; scored against true LQR regret)")
    a = ap.parse_args(argv)
    if a.lqr:
        return run_lqr(a.raw, a.fams, a.hr)
    from . import hr as HR
    hrs = HR.load(a.hr)
    mcrs = {}
    for tr in A.trajectories(a.raw):
        if tr["fam"] not in a.fams:
            continue
        tag = f'{tr["fam"]}_s{tr["seed"]}_{tr["arm"]}_{tr["view"]}'
        f = os.path.join(a.raw, f"ext_{tag}.json")
        if os.path.exists(f):
            continue
        if tr["fam"] not in mcrs:
            mcrs[tr["fam"]] = ModelClassRegret(tr["fam"])
        mcr = mcrs[tr["fam"]]
        H = HR.H_psi(hrs[tr["fam"]]) if tr["fam"] in hrs else tr["H"]
        t0 = time.time()
        res = {}
        for cov in a.covs:
            cfg = RU.StopConfig(cov=cov, radius="mixture", bias=True)
            res[cov] = [ext_stat(mcr, s, H, cfg) for s in tr["snaps"]]
        json.dump(dict(fam=tr["fam"], seed=tr["seed"], arm=tr["arm"], view=tr["view"], ext=res,
                       wall_s=time.time() - t0), open(f, "w"))
        print(tag, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
