"""MVE-2-PRIOR step 5 (EXPLORATORY): downstream value of the learned prior. For ~10 DEV vehicles, build two
design cards that differ ONLY in the prior over the identifier-class parameters (physics PRIOR chain with its stated
sd vs the learned prior from run.py's cache), share one H_R (computed on the physics card) and run the same arms of
hydroid.design (read-only API) in the 18x12 pool for a short fixed budget. Reports posterior H_R error
1/2 d^T H_R d (d = posterior mean - pseudo-true phi*) at fixed water times.

Run: cd ~/hydroid && OMP_NUM_THREADS=4 JAX_PLATFORMS=cpu PYTHONPATH=. nice -n 15 \
     ~/.cache/hydroid-venv/bin/python docs/experiments/MVE-2-PRIOR/downstream.py [--arm H_ens_cal] [--n 10]
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import pathlib
import time
import warnings

import numpy as np

warnings.simplefilter("ignore", RuntimeWarning)
from hydroid import fit as F, planar as P  # noqa: E402
from hydroid.design import genprior as GP, info as I, model as M, primitives as PR, run as R  # noqa: E402
from hydroid.design import baselines as BL  # noqa: E402
from hydroid.gen import prior as PRI  # noqa: E402
from hydroid.gen.grammar import CATALOG  # noqa: E402
from hydroid.learn import data as DA, targets as TG  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent
ARENA = (18.0, 12.0)
BUDGET = 360.0
GRID = (120.0, 240.0, 360.0)
COR = {(0, P.IDX["vr"]), (1, P.IDX["ur"]), (2, P.IDX["uv"])}


def base_vehicle(it):
    """Prior-chain vehicle with the truth's weighed M_RB (genprior convention)."""
    tv, pv = it["vehicle"], copy.deepcopy(it["prior_vehicle"])
    p = pv.params
    M_old = np.asarray(p["M"], float)
    M_new = np.asarray(tv.mrb, float) + (M_old - np.asarray(pv.mrb, float))
    p["Theta"] = GP.shift_coriolis(np.asarray(p["Theta"], float), M_old, M_new)
    p["M"] = M_new
    pv.mrb = np.asarray(tv.mrb, float).copy()
    return M.in_class(pv)


def physics_card(it, d):
    v = base_vehicle(it)
    sig = PRI.coefficients(d, CATALOG)["sigma"]
    names, known, free = M.names_of(v)
    mu0 = M.phi_of(v, v.params, names, free)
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
    card = M.Card(v=v, names=names, free=free, known=known, mu0=mu0, sd0=sd0,
                  sig_eq=M.SIG_A * np.abs(np.diag(v.params["M"])), half_len=float(it["meta"]["length"]) / 2)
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
    p["Theta"] = GP.shift_coriolis(p["Theta"], M_old, Mn)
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
    c = object.__new__(R.Cell)
    c.card = card
    c.lib = PR.build_library(card, ARENA)
    c.fam, c.arena_name, c.seed, c.source = it["meta"]["cls"], "pool18x12", seed, "dev"
    c.truth = it["vehicle"]
    c.p_rich, _ = F.fit_oracle(c.truth, anchor="bollard", cls="rich")
    p_star, _ = F.fit_oracle(c.truth, anchor="bollard")
    c.p_star = p_star
    c.phi_star = M.phi_of(c.truth, p_star, card.names, card.free)
    c.w_params = I.plan_params(card)
    c.prior_pred = {lat: I.predict(c.lib, card, I.plan_params(card), latency=lat) for lat in (0.0, R.L_DEC)}
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="H_ens_cal")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--design_arms", nargs="+", default=["protocol", "c2"])
    a = ap.parse_args()
    t0 = time.time()
    items = DA.load()
    cache = np.load(OUT / "cache.npz")
    fam = np.array([it["meta"]["family"] for it in items])
    rng = np.random.default_rng(5)
    per = {"rov": 3, "torpedo": 2, "mono": 3, "multi": 2}
    pick = []
    for f, k in per.items():
        idx = np.where(fam == f)[0]
        pick += sorted(rng.choice(idx, size=k, replace=False).tolist())
    rows = []
    for i in pick:
        it = items[i]
        d = it["design"]
        try:
            pc = physics_card(it, d)
            M.compute_HR(pc)
        except Exception as e:                           # noqa: BLE001
            rows.append(dict(vehicle=i, family=fam[i], error=f"physics card/H_R: {e!r}"))
            print("skip", i, repr(e), flush=True)
            continue
        for split in ("cv5", "lofo"):
            mu_t, sd_t = cache[f"{split}_{a.arm}_0"][i], cache[f"{split}_{a.arm}_1"][i]
            for pname, card in (("physics", pc), (f"learned_{split}", learned_card(pc, it, mu_t, sd_t))):
                if pname == "physics" and split == "lofo":
                    continue
                card.H_R = pc.H_R.copy()
                card.hr_info = pc.hr_info
                try:
                    cell = make_cell(card, it, seed=int(it["meta"]["seed"]))
                except Exception as e:                   # noqa: BLE001
                    rows.append(dict(vehicle=i, family=fam[i], prior=pname, error=f"cell: {e!r}"))
                    print("cell fail", i, pname, repr(e), flush=True)
                    continue
                m0, _ = R.metrics(cell, M.Posterior(card))
                for an, arm in BL.make_arms(cell.truth, card, a.design_arms).items():
                    try:
                        log, phis, dec = R.run_arm(cell, arm, BUDGET)
                    except Exception as e:               # noqa: BLE001
                        rows.append(dict(vehicle=i, family=fam[i], prior=pname, design=an, error=f"run: {e!r}"))
                        print("run fail", i, pname, an, repr(e), flush=True)
                        continue
                    ks = R.on_grid(log, (0.0,) + GRID)
                    r = dict(vehicle=i, family=fam[i], seed=int(it["meta"]["seed"]), prior=pname, design=an,
                             p=card.p, hr_err_t0=m0["hr_err"])
                    for tg, k in zip((0.0,) + GRID, ks):
                        r[f"hr_err_{int(tg)}"] = log[k]["hr_err"]
                        r[f"perr_{int(tg)}"] = log[k]["perr"]
                    r["incidents"] = log[-1]["incidents"]
                    rows.append(r)
                    print(i, fam[i], pname, an, {g: round(r[f"hr_err_{int(g)}"], 4) for g in (0.0,) + GRID},
                          f"{time.time() - t0:.0f}s", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("vehicle", "family", "seed", "prior",
                                                                      "design"), k))
    with open(OUT / "downstream.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    # paired summary: log ratio learned/physics of hr_err per vehicle x design x time
    summ = {}
    ok = [r for r in rows if "error" not in r]
    for split in ("cv5", "lofo"):
        for an in a.design_arms:
            for tg in (0.0,) + GRID:
                lr = []
                for r in ok:
                    if r["prior"] != f"learned_{split}" or r["design"] != an:
                        continue
                    ph = [q for q in ok if q["vehicle"] == r["vehicle"] and q["prior"] == "physics" and q["design"] == an]
                    if ph:
                        lr.append(np.log(max(r[f"hr_err_{int(tg)}"], 1e-12) / max(ph[0][f"hr_err_{int(tg)}"], 1e-12)))
                lr = np.array(lr)
                if len(lr):
                    bs = [np.mean(np.random.default_rng(b).choice(lr, len(lr))) for b in range(2000)]
                    summ[f"{split}|{an}|t{int(tg)}"] = dict(n=len(lr), mean_log_ratio=float(lr.mean()),
                                                            ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                                            frac_learned_better=float(np.mean(lr < 0)))
    (OUT / "downstream_summary.json").write_text(json.dumps(dict(arm=a.arm, budget_s=BUDGET, arena=ARENA,
                                                                 vehicles=[int(i) for i in pick], summary=summ,
                                                                 label="EXPLORATORY", runtime_s=time.time() - t0),
                                                            indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
