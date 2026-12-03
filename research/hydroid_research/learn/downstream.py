"""Downstream value of a learned prior through hydroid_research.design (read-only API); MVE-2-PRIOR step 5, EXPLORATORY.

Two design cards per DEV vehicle differ ONLY in the prior over the identifier-class parameters (physics PRIOR chain
with its stated sd vs a learned prior over the scale-free targets of hydroid_research.learn.targets); they share one H_R
(computed on the physics card) and run the same design arms in the 18 x 12 m pool for a short budget. Metric:
posterior H_R error 1/2 d^T H_R d, d = posterior mean - pseudo-true phi*, at fixed water times (NaN when the
design module's H_R is non-finite, e.g. sway-underactuated ASVs), and perrP = RMS of d in the physics card's prior-sd
units (a prior-independent scale, comparable across priors).

Cluster cell runner:  python -m hydroid_research.learn.downstream --job J --cells cells.json --out DIR
job cell = {"vehicles": [{family, seed, card, priors: {name: {mu: [T], sd: [T]}}, design_arms: [...], budget}]}
(a dict, so the auto-prepended canary job can read the same cells.json). Failures are recorded as error rows.
The vehicle is regenerated from (family, seed) (seed-guarded, DEV only) and checked against the DEV card hash.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
import warnings

import numpy as np

from hydroid_research import fit as F, planar as P
from hydroid_research.learn import data as DA, targets as TG

ARENA = (18.0, 12.0)
BUDGET = 360.0
GRID = tuple(float(t) for t in range(0, 361, 30))
COR = {(0, P.IDX["vr"]), (1, P.IDX["ur"]), (2, P.IDX["uv"])}


def _design():
    from hydroid_research.design import genprior as GP, info as I, model as M, primitives as PR, run as R, baselines as BL
    return GP, I, M, PR, R, BL


def dev_item(family, seed, card=None):
    """Regenerate a DEV item (truth + prior planar vehicles, meta) from (family, seed); seed-guarded."""
    from hydroid_research.gen import coeffs, export, grammar
    DA.check_seed(seed, family)
    d = grammar.generate(family, int(seed))
    if card is not None and d.card_hash() != card:
        raise RuntimeError(f"card hash mismatch {family} {seed}")
    ex = export.export_card(coeffs.vehicle_card(d))
    return dict(vehicle=ex["vehicle"], prior_vehicle=ex["prior_vehicle"], meta=ex["meta"], design=d)


def _M():
    return _design()[2]


def _prior_sigma(d):
    from hydroid_research.gen import prior as PRI
    from hydroid_research.gen.grammar import CATALOG
    return PRI.coefficients(d, CATALOG)


def base_vehicle(it):
    """Prior-chain vehicle with the truth's weighed M_RB (genprior convention)."""
    tv, pv = it["vehicle"], copy.deepcopy(it["prior_vehicle"])
    p = pv.params
    M_old = np.asarray(p["M"], float)
    M_new = np.asarray(tv.mrb, float) + (M_old - np.asarray(pv.mrb, float))
    p["Theta"] = _design()[0].shift_coriolis(np.asarray(p["Theta"], float), M_old, M_new)
    p["M"] = M_new
    pv.mrb = np.asarray(tv.mrb, float).copy()
    return _M().in_class(pv)


def physics_card(it, d):
    v = base_vehicle(it)
    sig = _prior_sigma(d)["sigma"]
    names, known, free = _M().names_of(v)
    mu0 = _M().phi_of(v, v.params, names, free)
    Md = np.abs(np.diag(v.params["M"]))
    sd0 = np.zeros(len(free))
    for i, j in enumerate(free):
        nm = names[j]
        a = abs(mu0[i])
        if nm[0] == "MA":
            s = sig["Ma_r"] if (nm[1] == 2 or nm[1] != nm[2]) else sig["Ma_t"]
            sd0[i] = s * max(a, 0.05 * v.mrb[nm[1], nm[1]])
        elif nm[0] == "TH":
            dd, k = nm[1], nm[2]
            if (dd, k) in COR and v.kind == "thr":
                s = sig["Ma_t"]
            elif k in TG.LIN:
                s = sig["Dl"]
            elif k in TG.QUAD:
                s = sig["Dq"]
            else:
                s = sig["lift"]
            sd0[i] = min(s, 1.0) * max(a, 0.01 * Md[dd])
        elif nm[0] == "KR":
            sd0[i] = sig["thrust"] * max(a, 1e-3)
        elif nm[0] == "GD":
            sd0[i] = sig["lift"] * max(a, 0.1)
    card = _M().Card(v=v, names=names, free=free, known=known, mu0=mu0, sd0=sd0,
                  sig_eq=_M().SIG_A * np.abs(np.diag(v.params["M"])), half_len=float(it["meta"]["length"]) / 2)
    card.source = "gen"
    return card


def learned_card(pc, it, mu_t, sd_t):
    """Same names; prior mean/sd replaced where a learned target covers the parameter (added mass, diagonal linear
    and quadratic damping, reverse gains via the authority ratio, rudder gains); Coriolis follows the new M."""
    card = copy.deepcopy(pc)
    v = card.v
    m = float(v.mrb[0, 0])
    L = float(it["meta"]["length"])
    norm = np.array([m, m, m * L * L])
    p = {k: np.array(x, float, copy=True) for k, x in v.params.items()}
    M_old = p["M"].copy()
    Mn = M_old.copy()
    for dd in range(3):
        if np.isfinite(mu_t[dd]):
            Mn[dd, dd] = max(np.exp(mu_t[dd]) * norm[dd], 0.5 * v.mrb[dd, dd])
    Md = np.diag(Mn)
    p["Theta"] = _design()[0].shift_coriolis(p["Theta"], M_old, Mn)
    p["M"] = Mn
    auth_old = TG._authority(v) / np.diag(M_old)
    mu0, sd0 = card.mu0.copy(), card.sd0.copy()
    names = card.names
    for i, j in enumerate(card.free):
        nm = names[j]
        if nm[0] == "MA" and nm[1] == nm[2] and np.isfinite(mu_t[nm[1]]):
            dd = nm[1]
            mu0[i] = Md[dd] - v.mrb[dd, dd]
            sd0[i] = max(sd_t[dd] * Md[dd], 1e-3)
        elif nm[0] == "TH" and nm[2] in (TG.LIN[nm[1]], TG.QUAD[nm[1]]) and (nm[1], nm[2]) not in COR:
            dd = nm[1]
            t = (3 if nm[2] == TG.LIN[dd] else 6) + dd
            if np.isfinite(mu_t[t]):
                rate = np.exp(mu_t[t]) - TG.FLOOR
                mu0[i] = -max(rate, 1e-3) * Md[dd]
                sd0[i] = max(sd_t[t] * np.exp(mu_t[t]) * Md[dd], 1e-3 * Md[dd])
        elif nm[0] == "TH" and (nm[1], nm[2]) in COR and v.kind == "thr":
            mu0[i] = p["Theta"][nm[1], nm[2]]
        elif nm[0] == "KR":
            k = int(nm[1])
            # scale every reverse gain by the predicted/prior authority ratio of the thruster's dominant mode
            if v.kind == "fin":
                dd = 0                                       # propeller reverse gain: surge authority
            else:
                dd = int(np.argmax(np.abs(v.params["B"][:, k]) / np.maximum(np.diag(M_old), 1e-9)))
            if np.isfinite(mu_t[9 + dd]) and auth_old[dd] > 0:
                f = np.exp(mu_t[9 + dd]) * Md[dd] / (auth_old[dd] * M_old[dd, dd])
                mu0[i] = mu0[i] * f
                sd0[i] = max(sd_t[9 + dd] * abs(mu0[i]), 1e-3)
        elif nm[0] == "GD":
            dd = int(nm[1])
            if np.isfinite(mu_t[9 + dd]):
                mu0[i] = np.sign(mu0[i] or 1.0) * np.exp(mu_t[9 + dd]) * Md[dd]
                sd0[i] = max(sd_t[9 + dd] * abs(mu0[i]), 1e-3)
    card.mu0, card.sd0 = mu0, sd0
    v.params = p
    card.v = v
    return card


def make_cell(card, it, seed):
    c = object.__new__(_design()[4].Cell)
    c.card = card
    c.lib = _design()[3].build_library(card, ARENA)
    c.fam, c.arena_name, c.seed, c.source = it["meta"]["cls"], "pool18x12", seed, "dev"
    c.truth = it["vehicle"]
    c.p_rich, _ = F.fit_oracle(c.truth, anchor="bollard", cls="rich")
    p_star, _ = F.fit_oracle(c.truth, anchor="bollard")
    c.p_star = p_star
    c.phi_star = _M().phi_of(c.truth, p_star, card.names, card.free)
    c.w_params = _design()[1].plan_params(card)
    c.prior_pred = {lat: _design()[1].predict(c.lib, card, _design()[1].plan_params(card), latency=lat) for lat in (0.0, _design()[4].L_DEC)}
    return c


def run_vehicle(it, priors, design_arms=("protocol", "c2"), budget=BUDGET, log=print):
    """priors: {name: (mu (T,), sd (T,))}. Returns result rows (physics + each learned prior x design arm)."""
    GP, I, M, PR, R, BL = _design()
    t0 = time.time()
    pc = physics_card(it, it["design"])
    M.compute_HR(pc)
    cards = [("physics", pc)] + [(n, learned_card(pc, it, np.asarray(mu, float), np.asarray(sd, float)))
                                 for n, (mu, sd) in priors.items()]
    rows = []
    for pname, card in cards:
        card.H_R = pc.H_R.copy()
        card.hr_info = pc.hr_info
        cell = make_cell(card, it, seed=int(it["meta"]["seed"]))
        m0, _ = R.metrics(cell, M.Posterior(card))
        for an, arm in BL.make_arms(cell.truth, card, list(design_arms)).items():
            try:
                lg, phis, dec = R.run_arm(cell, arm, budget)
            except Exception as e:                       # noqa: BLE001  (design API failure: record, continue)
                rows.append(dict(family=it["meta"]["family"], seed=int(it["meta"]["seed"]), prior=pname, design=an,
                                 p=card.p, hr_err_prior=m0["hr_err"], error=repr(e)[:300]))
                log(pname, an, "ERROR", repr(e)[:120])
                continue
            ks = R.on_grid(lg, GRID)
            r = dict(family=it["meta"]["family"], seed=int(it["meta"]["seed"]), prior=pname, design=an, p=card.p,
                     hr_err_prior=m0["hr_err"], perr_prior=m0["perr"], incidents=lg[-1]["incidents"],
                     n_prims=len(lg) - 1)
            r["hr_finite"] = bool(np.all(np.isfinite(pc.H_R)))
            phi0 = card.mu0
            r["perrP_prior"] = float(np.sqrt(np.mean(((phi0 - cell.phi_star) / pc.sd0) ** 2)))
            for tg, k in zip(GRID, ks):
                r[f"hr_err_{int(tg)}"] = lg[k]["hr_err"]
                r[f"perr_{int(tg)}"] = lg[k]["perr"]
                # prior-independent: posterior error in the PHYSICS card's sd units (same scale for every prior)
                r[f"perrP_{int(tg)}"] = float(np.sqrt(np.mean(((phis[k] - cell.phi_star) / pc.sd0) ** 2)))
            rows.append(r)
            log(pname, an, {g: round(r[f"hr_err_{int(g)}"], 4) for g in GRID}, f"{time.time() - t0:.0f}s")
    return rows


def _free_memory():
    """Per-vehicle JIT caches and design-module caches grow without bound across vehicles (earlyoom kill at
    4.6 GB after ~3 vehicles locally): clear them between vehicles."""
    import gc
    import jax
    try:
        R = _design()[4]
        R.Cell._cards.clear()
        R.Cell._libs.clear()
        R.regret.__defaults__[-1].clear() if R.regret.__defaults__ else None
    except Exception:                                    # noqa: BLE001
        pass
    jax.clear_caches()
    gc.collect()


def main(argv=None):
    warnings.simplefilter("ignore", RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    raw = json.load(open(a.cells))
    cells = raw.get("jobs") if isinstance(raw, dict) else raw
    os.makedirs(a.out, exist_ok=True)
    allrows = []
    job = cells[a.job]
    for cell in job.get("vehicles", [job]):
        try:
            it = dev_item(cell["family"], cell["seed"], cell.get("card"))
        except Exception as e:                           # noqa: BLE001
            allrows.append(dict(family=cell["family"], seed=cell["seed"], prior="-", design="-", error=repr(e)[:300]))
            continue
        pri = {n: (v["mu"], v["sd"]) for n, v in cell["priors"].items()}
        mu = {n: np.array([np.nan if x is None else x for x in v[0]], float) for n, v in pri.items()}
        sd = {n: np.array([np.nan if x is None else x for x in v[1]], float) for n, v in pri.items()}
        try:
            rows = run_vehicle(it, {n: (mu[n], sd[n]) for n in pri}, cell.get("design_arms", ("protocol", "c2")),
                               cell.get("budget", BUDGET))
        except Exception as e:                           # noqa: BLE001  (card/H_R construction failure)
            rows = [dict(family=cell["family"], seed=cell["seed"], prior="-", design="-", error=repr(e)[:300])]
        allrows += rows
        _free_memory()
        json.dump(allrows, open(os.path.join(a.out, f"downstream_{a.job:04d}.json"), "w"), indent=1, default=float)
    met = {}
    for r in allrows:
        if r["prior"] not in ("physics", "-") and "error" not in r:
            ph = [q for q in allrows if q["seed"] == r["seed"] and q["prior"] == "physics" and q["design"] == r["design"]
                  and "error" not in q]
            if ph:
                met[f"logratio_{r['prior']}_{r['design']}_s{r['seed']}"] = float(np.log(max(r["perrP_360"], 1e-12) /
                                                                                     max(ph[0]["perrP_360"], 1e-12)))
    met["n_rows"] = float(len(allrows))
    met["n_errors"] = float(sum("error" in r for r in allrows))
    met["wall_s"] = time.time() - t0
    import resource
    met["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    json.dump({k: v for k, v in met.items() if np.isfinite(v)}, open(os.path.join(a.out, "metrics.json"), "w"))


if __name__ == "__main__":
    main()
