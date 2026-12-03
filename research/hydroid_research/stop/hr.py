"""H_R for the stopping rule on the FROZEN Q1b suite (MVE-Q1 frozen_tasks.json "suite_final_Q1b": cat {station,
step, eight}, torpedo {speed}), primary recipes lqr + mpc (H = mean).

The design cards shipped with hydroid_research.design (q2r2_cards.json, wave hydroid-q2r2-card-1) carry H_R for the older
in-envelope suite (torpedo: heading, speed, line; heading dominates, tr 111 vs 0.65 for speed only), which is the
wrong objective for a readiness rule scored on the Q1b suite. Same procedure as design.model.compute_HR (Gauss-
Newton of the relative task-cost increase at the prior mean, plant = design model = prior card; designer-side, no
truth), restricted to the given tasks.

  python -m hydroid_research.stop.hr --out docs/experiments/C4-STOP/hr_suite.json [--fams cat torpedo]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np


def compute(fam, recipes=("lqr", "mpc"), rel_h=0.05, suite=None):
    """Per task and recipe: design.model.compute_HR restricted to that task, then re-normalised from the noise-free
    nominal task cost J0 (compute_HR's denominator) to the cost the frozen regret divides by, i.e. the mean over the
    frozen noisy task variants (current + sensor noise), here of the prior card controlling itself (designer-side:
    no truth). H_R = mean over recipes of the mean over tasks (the frozen w_tau = 1/|T|)."""
    from ..design import model as M, run as R, q1regret as Q
    from .. import tasks as T
    card = copy.copy(R.Cell(fam, "pool18x12", 0, source="gen").card)
    suite = list(suite) if suite else list(Q.frozen()["suite_final_Q1b"][fam])
    p0 = M.sanitize(card, M.assemble(card.v, card, card.mu0))
    ev = Q.RegretEval(fam, card.v, p0, recipes=recipes, n_var=3, tasks=suite)
    orig = M.design_tasks
    out = dict(fam=fam, suite=suite, sd0=card.sd0.tolist(), J_noisy={r: {k: float(v) for k, v in ev.J_star[r].items()}
                                                                     for r in recipes}, per_task={})
    Hs = []
    try:
        for r in recipes:
            Hr = []
            for tn in suite:
                t0 = time.time()
                M.design_tasks = lambda c, tn=tn: {tn: T.tasks_for(c.v)[tn]}
                c = copy.copy(card)
                H = np.asarray(M.compute_HR(c, recipe=r, rel_h=rel_h))
                J0 = c.hr_info["J_prior"][tn]
                Jn = float(ev.J_star[r][tn])
                Hr.append(H * J0 / Jn)
                out["per_task"][f"{r}@{tn}"] = dict(H=H.tolist(), J0=J0, J_noisy=Jn, wall_s=time.time() - t0,
                                                     tr_Hpsi_raw=float(np.trace(H * np.outer(card.sd0, card.sd0))))
            out[f"H_{r}"] = np.mean(Hr, 0).tolist()
            Hs.append(np.mean(Hr, 0))
    finally:
        M.design_tasks = orig
    out["H_R"] = np.mean(Hs, 0).tolist()
    out["recipes"] = list(recipes)
    if "H_lqr" not in out:
        out["H_lqr"] = out["H_R"]
    s = card.sd0
    out["tr_Hpsi"] = float(np.trace(np.asarray(out["H_R"]) * np.outer(s, s)))
    out["note"] = ("Gauss-Newton H_R per task x recipe at the prior mean (design.model.compute_HR), re-normalised "
                   "by J0/J_noisy so that 1/2 d^T H d approximates the frozen relative regret; designer-side")
    return out


def load(path):
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def H_psi(entry):
    s = np.asarray(entry["sd0"])
    return np.asarray(entry["H_R"]) * np.outer(s, s)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fams", nargs="+", default=["torpedo", "cat"])
    a = ap.parse_args(argv)
    res = load(a.out)
    for f in a.fams:
        if f in res:
            continue
        res[f] = compute(f)
        with open(a.out, "w") as fh:
            json.dump(res, fh)
        print(f, "tr_Hpsi", round(res[f]["tr_Hpsi"], 3), flush=True)


if __name__ == "__main__":
    main()
