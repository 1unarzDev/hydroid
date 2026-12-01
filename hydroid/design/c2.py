"""C2 prototype: vehicle-informed adaptive characterization (theory.md §4; owner D0015, D0017).

Design inputs, each generated from the vehicle description and each switchable for ablation:
  1. prior mean AND covariance over the identifiable combinations (directions the prior already pins down earn
     little; ``use_prior``);
  2. allocation B and its null space and the actuator type: they generate the shared primitive library
     (primitives.py: wrench-space steps/multisines through pinv(B), null-space thruster patterns, rudder patterns),
     and the planning model maps commands through B and the thrust law;
  3. actuator dynamics: rows whose force depends strongly on the uncertain lag (fast command changes on loaded
     actuators) are down-weighted by the variance the lag uncertainty adds (``lag_aware``), steering the spectrum
     away from where actuator and hydrodynamic effects are confounded;
  4. controllability/observability: the planning model simulates the coupled dynamics, so underactuated directions
     are credited through coupling (torpedo sway via yaw); directions the data cannot reach in this arena are
     routed to the anchor primitive (bollard) when that is the cheapest information per second;
  5. control architecture: H_R of the user's recipe and task suite (``crit="A_HR"``), i.e. the expected regret
     reduction 1/2 tr(H_R Sigma).
After every primitive the posterior is updated from what was actually executed and the next primitive is re-chosen
from the current posterior mean (greedy; optional one-step lookahead over the top-k).

Recommendation mode: ``recommend`` returns a human-executable instruction for the chosen primitive; ``credit``
updates the posterior from the commands the human actually executed (not the recommended ones).
"""
from __future__ import annotations

import numpy as np

from . import info as I
from . import model as M
from . import primitives as PR
from . import sim as S


class C2Planner:
    adaptive = True

    def __init__(self, name="c2", crit="A_HR", use_prior=True, lag_aware=True, lookahead=0, topk=6,
                 plan_truth=None):
        self.name, self.crit, self.use_prior, self.lag_aware = name, crit, use_prior, lag_aware
        self.lookahead, self.topk = lookahead, topk
        self.plan_truth = plan_truth           # oracle-θ: (truth params dict, relative lag error) instead of posterior

    def prepare(self, ctx):
        pass

    def _pred(self, ctx, post):
        card, lib = ctx["card"], ctx["lib"]
        if self.plan_truth is not None:
            p, lag_rel = self.plan_truth
            lag_rel = lag_rel if self.lag_aware else None
        else:
            p = I.plan_params(card, post.mean())
            lag_rel = M.REL_SD["LAG"] if self.lag_aware else None
        return I.predict(lib, card, p, lag_rel=lag_rel, v_anchor=ctx.get("v_anchor"), latency=ctx["latency"])

    def choose(self, ctx, remaining):
        post = ctx["post"]
        pred = self._pred(ctx, post)
        ctx["last_pred"] = pred
        L = post.precision(prior=self.use_prior)
        i, score = I.greedy_pick(ctx["card"], L, pred, remaining, self.crit)
        if i is None or not self.lookahead:
            return i
        # one-step lookahead: best pair (c1, c2) by total gain / total cost among the top-k first moves
        cand = np.argsort(-score)[:self.topk]
        cand = [c for c in cand if np.isfinite(score[c])]
        best, best_val = i, -np.inf
        for c1 in cand:
            L1 = L + pred["F"][c1]
            g1 = I.gains(ctx["card"], L, pred["F"][c1:c1 + 1], self.crit)[0]
            rem2 = remaining - pred["cost"][c1]
            ok = pred["ok"] & (pred["cost"] <= rem2)
            if np.any(ok):
                g2 = I.gains(ctx["card"], L1, pred["F"], self.crit)
                val = np.max(np.where(ok, (g1 + g2) / (pred["cost"][c1] + pred["cost"]), -np.inf))
            else:
                val = g1 / pred["cost"][c1]
            if val > best_val:
                best, best_val = int(c1), val
        return best

    # ------------------------------------------------------------------ recommendation mode
    def recommend(self, ctx, remaining):
        """Recommendation for a human driver: dict(index, label, instruction, cost_s, expected_gain, footprint)."""
        i = self.choose(ctx, remaining)
        if i is None:
            return None
        pr = ctx["lib"].prims[i]
        pred = ctx["last_pred"]
        L = ctx["post"].precision(prior=self.use_prior)
        g = float(I.gains(ctx["card"], L, pred["F"][i:i + 1], self.crit)[0])
        return dict(index=i, label=pr.label, instruction=PR.instruction(ctx["card"], pr), cost_s=float(pred["cost"][i]),
                    expected_gain=g, criterion=self.crit, footprint=pr.box)

    @staticmethod
    def credit(ctx, executed_cmds, meas):
        """Update the posterior from what was actually executed (commands as logged, measurements)."""
        card = ctx["card"]
        cmds = np.asarray(executed_cmds, float)
        Af, bf, a_est, _, _ = S.rows(ctx["v_anchor"], card, meas["nu"], meas["nudot"], cmds, eiv=False)
        # effective-variance weights at the prior-mean card (fixed, identical for every arm)
        w = M.row_weights(card, len(meas["nu"]), base_var=M.eff_var(card, ctx["w_params"], meas["nu"], a_est))
        corr = S.eiv_corr(ctx["v_anchor"], card, meas["nu"], meas["nudot"], a_est, w) if ctx.get("eiv", True) else None
        ctx["post"].add_rows(Af, bf, w, corr)
