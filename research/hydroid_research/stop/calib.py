"""C4-STOP calibration runner (local only). One job = one (family, seed, arm) on F1b in pool18x12, or one oracle-theta
10 x T_max reference run.

  python -m hydroid_research.stop.calib run --fam cat --seed 0 --arm c2 --out DIR
  python -m hydroid_research.stop.calib oracle --fam cat --seed 0 --out DIR

``run``: the arm runs through est.design_adapter.patched_design() (est.core estimator). Before every decision (i.e.
after every primitive completion, and at t = 0) the posterior is snapshotted (rule.snapshot) together with the
library information rate at the posterior mean (rule.library_rate). Stopping only truncates the sequence (the arm's
choices never depend on the rule), so every rule variant is applied offline to the same trajectory (analyze.py) and
the TRUE regret of the model at every primitive is evaluated once: frozen MVE-Q1 relative regret on the F1b truth,
recipes lqr + mpc (primary = mean), Q1b suite, 3 paired variants (design.run.regret_q1).
For protocol_ls the plain-LS posterior is the deployed model; a shadow est.core posterior (prior, EIV, lag profile)
receives exactly the same segments and direct observations, so the rule is also evaluated for "protocol data +
est.core".
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import rule as RU

ARENA = "pool18x12"
TRUTH = "F1b"
TUNING = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                      "docs", "experiments", "Q2-R2", "tuning.json")


def suite(fam):
    from ..design import q1regret as Q
    return list(Q.frozen()["suite_final_Q1b"][fam])


def tuned_h(fam, arm):
    try:
        with open(TUNING) as f:
            return json.load(f)[fam][arm]["best"]
    except (OSError, KeyError):
        return None


def _snap_dict(s):
    return dict(psi=s.psi, L=s.L, cov_fim=s.cov_fim, cov_sw=s.cov_sw, lam0=s.lam0, sigma2=s.sigma2, n_rows=s.n_rows,
                n_blocks=s.n_blocks, lag_scale=s.lag_scale,
                dpsi=np.array(s.dpsi_struct) if s.dpsi_struct else np.zeros((0, len(s.psi))))


def _patched(shadow):
    """patched_design() plus, for the LS arm, a shadow est.core posterior fed the same data."""
    import contextlib
    from ..design import model as M, run as R
    from ..est import design_adapter as DA

    class _CoreLag(DA.CorePosterior):
        def __init__(self, card):
            super().__init__(card, "core")

    class _CoreLS(DA.CorePosterior):
        def __init__(self, card):
            super().__init__(card, "ls")
            self.shadow = DA.CorePosterior(card, "core") if shadow else None

        def update(self, ctx, cmds, meas):
            super().update(ctx, cmds, meas)
            if self.shadow is not None:
                self.shadow.update(ctx, cmds, meas)

        def add_direct(self, idx, values, sds):
            super().add_direct(idx, values, sds)
            if self.shadow is not None:
                self.shadow.add_direct(idx, values, sds)

    @contextlib.contextmanager
    def cm():
        saved = (M.LagProfilePosterior, M.PlainLSPosterior, R.arm_credit)
        M.LagProfilePosterior, M.PlainLSPosterior, R.arm_credit = _CoreLag, _CoreLS, DA.credit
        try:
            yield
        finally:
            M.LagProfilePosterior, M.PlainLSPosterior, R.arm_credit = saved
    return cm()


def run_job(fam, seed, arm_name, out, budget=900.0, n_var=3, ls_regret=True, tasks=None, recipes=None, h=None):
    """tasks / recipes / h: explicit suite, regret recipes and arm hyperparameters (cluster cells: docs/ is not
    shipped); default = Q1b suite, primary recipes (lqr, mpc), Q2-R2 tuning.json."""
    from ..design import run as R, baselines as BL, info as I
    t0 = time.time()
    cell = R.Cell(fam, ARENA, seed, source="gen", truth=TRUTH)
    cell.suite = list(tasks) if tasks else suite(fam)
    card = cell.card
    h = tuned_h(fam, arm_name) if h is None else h
    rec = tuple(recipes) if recipes else None
    ck = os.path.join(out, f"ckpt_regret_{fam}_s{seed}_{arm_name}.json")

    def regret_ckpt(models, key):
        """Chunked regret with a checkpoint file (interruptible boxes)."""
        done = json.load(open(ck)) if os.path.exists(ck) else {}
        part = done.get(key, {})
        n0 = len(next(iter(part.values()))) if part else 0
        for i in range(n0, len(models), 8):
            rr = R.regret_q1(cell, models[i:i + 8], n_var=n_var, recipes=rec)
            for kk, vv in rr.items():
                part.setdefault(kk, []).extend(np.asarray(vv, float).tolist())
            done[key] = part
            json.dump(done, open(ck, "w"))
        return {kk: np.asarray(vv) for kk, vv in part.items()}
    arm = BL.make_arm(arm_name, cell.truth, card, h)
    snaps, shadow_snaps, rates, shadow_rates, shadow_phis = [], [], [], [], []
    orig = arm.choose

    def rate_at(post, ctx):
        p = I.plan_params(card, post.mean(), lag=getattr(post, "lag_scale", 1.0) * np.asarray(card.v.params["lag"]))
        pred = I.predict(ctx["lib"], card, p, v_anchor=ctx.get("v_anchor"), latency=ctx["latency"])
        return RU.library_rate(pred)

    def choose(ctx, remaining):
        post = ctx["post"]
        snaps.append(_snap_dict(RU.snapshot(post)))
        rates.append(rate_at(post, ctx))
        sh = getattr(post, "shadow", None)
        if sh is not None:
            shadow_snaps.append(_snap_dict(RU.snapshot(sh)))
            shadow_rates.append(rate_at(sh, ctx))
            shadow_phis.append(sh.mean())
        return orig(ctx, remaining)

    arm.choose = choose
    with _patched(shadow=(arm_name == "protocol_ls")):
        log, phis, dec = R.run_arm(cell, arm, budget)
    t_run = time.time() - t0
    assert len(snaps) == len(log), (len(snaps), len(log))
    if ls_regret or not shadow_phis:
        reg = regret_ckpt(phis, "deployed")
    else:          # deployed plain-LS model scored at the final primitive only (compute; see REPORT limitations)
        reg = {k: np.full(len(phis), np.nan) for k in ("primary",)}
        reg["primary"][-1] = R.regret_q1(cell, [phis[-1]], n_var=n_var, recipes=rec)["primary"][0]
    res = dict(fam=fam, seed=seed, arm=arm_name, h=h, truth=TRUTH, arena=ARENA, suite=cell.suite, budget=budget,
               recipes=list(rec) if rec else ["lqr", "mpc"],
               t=[r["t"] for r in log], prim=[r["prim"] for r in log], type=[r["type"] for r in log],
               hr_err=[r["hr_err"] for r in log], incidents=log[-1]["incidents"],
               regret={k: np.asarray(v).tolist() for k, v in reg.items()},
               hyper_source=next(iter(cell._reval.values())).hyper_source, wall_run_s=t_run,
               phis=np.asarray(phis, float).tolist())       # deployed model at every primitive (C4B validation)
    if shadow_phis:
        res["shadow_phis"] = np.asarray(shadow_phis, float).tolist()
        reg_s = regret_ckpt(shadow_phis, "shadow")
        res["regret_shadow"] = {k: np.asarray(v).tolist() for k, v in reg_s.items()}
    # model-class regret at the prior mean and at the pseudo-true phi* (the identifier class's own floor)
    reg0 = R.regret_q1(cell, [card.mu0, cell.phi_star], n_var=n_var, recipes=rec)
    res["regret_prior"] = float(reg0["primary"][0])
    res["regret_phistar"] = float(reg0["primary"][1])
    res["psi_star"] = ((cell.phi_star - card.mu0) / card.sd0).tolist()
    res["wall_s"] = time.time() - t0
    tag = f"{fam}_s{seed}_{arm_name}"
    np.savez_compressed(os.path.join(out, f"snaps_{tag}.npz"), H=card.H_R * np.outer(card.sd0, card.sd0),
                        rates=np.array(rates), shadow_rates=np.array(shadow_rates) if shadow_rates else np.zeros(0),
                        **{f"{k}_{i}": v for i, s in enumerate(snaps) for k, v in s.items()},
                        **{f"sh_{k}_{i}": v for i, s in enumerate(shadow_snaps) for k, v in s.items()})
    with open(os.path.join(out, f"run_{tag}.json"), "w") as f:
        json.dump(res, f)
    return res


def oracle_job(fam, seed, out, mult=10, grid=(900.0, 1800.0, 3600.0, 6300.0, 9000.0), n_var=3, tasks=None,
               recipes=None):
    """Ground truth for 'infeasible': the oracle-theta design (C2 criterion planned with the true parameters) with
    mult x T_max; true regret at the grid times. infeasible_true iff regret > eps at every grid time."""
    from ..design import run as R, baselines as BL
    t0 = time.time()
    cell = R.Cell(fam, ARENA, seed, source="gen", truth=TRUTH)
    cell.suite = list(tasks) if tasks else suite(fam)
    arm = BL.make_arm("oracle", cell.truth, cell.card)
    with _patched(shadow=False):
        log, phis, dec = R.run_arm(cell, arm, mult * 900.0)
    ks = R.on_grid(log, np.array(grid))
    reg = R.regret_q1(cell, [phis[k] for k in ks], n_var=n_var, recipes=tuple(recipes) if recipes else None)
    res = dict(fam=fam, seed=seed, arm="oracle", suite=cell.suite, recipes=list(recipes) if recipes else ["lqr", "mpc"], mult=mult, grid=list(grid), k=[int(k) for k in ks],
               n_prims=len(log) - 1, t_end=log[-1]["t"],
               regret={k: np.asarray(v).tolist() for k, v in reg.items()}, wall_s=time.time() - t0)
    with open(os.path.join(out, f"oracle_{fam}_s{seed}.json"), "w") as f:
        json.dump(res, f)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "oracle"])
    ap.add_argument("--fam", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", default="c2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ls-regret", default="all", choices=["all", "final"])
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.mode == "run":
        r = run_job(a.fam, a.seed, a.arm, a.out, ls_regret=a.ls_regret == "all")
        print(f"{a.fam} s{a.seed} {a.arm} n={len(r['t']) - 1} final={r['regret']['primary'][-1]:.3f} "
              f"wall={r['wall_s']:.0f}s", flush=True)
    else:
        r = oracle_job(a.fam, a.seed, a.out)
        print(f"oracle {a.fam} s{a.seed} n={r['n_prims']} reg={np.round(r['regret']['primary'], 3).tolist()} "
              f"wall={r['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
