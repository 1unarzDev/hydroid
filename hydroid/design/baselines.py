"""Baseline design arms. Every arm chooses from the SAME bounded library (primitives.py) for the same arena, under the
same water-time budget and accounting (run.py), and its data go to the same shared estimator (model.Posterior).

  protocol   written practitioner protocol: bollard pull + free decays + constant-speed runs (+ spins / turning
             circle / zig-zag for fin vehicles) + LS. Sources: Eidsvik & Schjølberg (2016), "Determination of
             hydrodynamic parameters for remotely operated vehicles", OMAE2016-54642 [verify]; Wu (2018), "6-DoF
             modelling and control of a remotely operated vehicle", MSc thesis, Flinders University (BlueROV2: thrust
             bench test, free decays, constant-speed drag runs) [verify]; IMO MSC.137(76) (2002) Standards for ship
             manoeuvrability (turning circle, 10/10 zig-zag) for the fin vehicle. Repeated until the budget is spent.
  multisine  Morelli orthogonal phase-optimised multisines (Morelli 2003, AIAA-2003-5393; SIDPAC): multisine
             primitives only; band/amplitude/duration chosen offline by D-optimality on the prior-mean model
             (the tuned version of the method), then repeated.
  rhD        receding-horizon D-optimal design (MPC-X / Heirung-style, classical data-only information): adaptive,
             re-planned after every primitive on the posterior-mean model; ``rhD_HR`` is the H_R-weighted
             (A-optimal on H_R) version required by experiment_design.md §3.
  ljung      Ljungberg-style dictionary design (Ljungberg 2020, PhD thesis, Linköping, marine greybox experiment
             design over a manoeuvre dictionary [verify]): one-shot, offline greedy selection of a sequence from the
             dictionary on the prior-mean model (D-opt; ``ljung_HR`` H_R-weighted), executed open loop.
  oracle     oracle-θ design: the C2 criterion with the TRUE parameters (incl. truth-only terms and the true lag)
             as planning model; the approximate headroom ceiling (greedy, so not a strict upper bound).
  random     uniformly random feasible primitive that fits the remaining budget.
"""
from __future__ import annotations

import numpy as np

from . import info as I
from . import model as M
from .c2 import C2Planner


class FixedSequence:
    """Arm whose sequence is fixed before getting wet (no decision latency charged)."""
    adaptive = False

    def __init__(self, name):
        self.name = name
        self.seq = []
        self.k = 0

    def choose(self, ctx, remaining):
        """Next item of the plan; items that no longer fit the remaining water time are skipped (a practitioner
        fills the end of the session with whatever still fits)."""
        pred = ctx["prior_pred"]
        while self.k < len(self.seq):
            i = self.seq[self.k]
            self.k += 1
            if pred["ok"][i] and pred["cost"][i] <= remaining:
                return i
        return None


def _offline_greedy(ctx, crit, use_prior, mask=None, budget=None):
    card, pred = ctx["card"], ctx["prior_pred"]
    L = ctx["post"].precision(prior=use_prior).copy()
    rem = ctx["budget"] if budget is None else budget
    seq = []
    while True:
        i, _ = I.greedy_pick(card, L, pred, rem, crit, mask)
        if i is None:
            break
        seq.append(i)
        L = L + pred["F"][i]
        rem -= pred["cost"][i]
    return seq


class Dictionary(FixedSequence):
    def __init__(self, name="ljung", crit="D", use_prior=False):
        super().__init__(name)
        self.crit, self.use_prior = crit, use_prior

    def prepare(self, ctx):
        self.seq = _offline_greedy(ctx, self.crit, self.use_prior)


class Multisine(FixedSequence):
    def __init__(self, name="multisine"):
        super().__init__(name)

    def prepare(self, ctx):
        lib = ctx["lib"]
        mask = np.array([p.type == "multisine" for p in lib.prims])
        if not mask.any():                    # no multisine fits this arena: the arm has nothing to fly
            self.seq = []
            return
        self.seq = _offline_greedy(ctx, "D", False, mask)


class Protocol(FixedSequence):
    """Written practitioner protocol; picks named primitives (largest feasible amplitude when the named one does
    not fit) and cycles through the list until the budget is spent."""

    def __init__(self, name="protocol"):
        super().__init__(name)

    @staticmethod
    def _find(lib, ok, typ, **match):
        best, best_amp = None, -1
        for i, p in enumerate(lib.prims):
            if p.type != typ or not ok[i]:
                continue
            q = p.params
            if all(q.get(k) == v for k, v in match.items() if k != "amp_pref"):
                amp = q.get("amp", q.get("prop", 0.0))
                pref = match.get("amp_pref")
                key = -abs(abs(amp) - pref) if pref is not None else abs(amp)
                if best is None or key > best_amp:
                    best, best_amp = i, key
        return best

    def prepare(self, ctx):
        lib, ok, kind = ctx["lib"], ctx["prior_pred"]["ok"], ctx["card"].v.kind
        items = []
        if kind == "thr":
            items.append(("bollard", {}))
            for d in ("+X", "+Y", "+N"):
                items.append(("decay", dict(dir=d, amp_pref=1.0)))
            for a in (0.35, 0.7, 1.0):                                  # constant-speed runs
                items.append(("step", dict(dir="+X", t_on=8.0, amp_pref=a)))
            items.append(("step", dict(dir="-X", t_on=8.0, amp_pref=0.7)))
            items.append(("step", dict(dir="+Y", t_on=8.0, amp_pref=0.7)))
            items.append(("spin", dict(sign=1, amp_pref=1.0)))
            items.append(("spin", dict(sign=-1, amp_pref=1.0)))
        else:
            items.append(("bollard", {}))
            for a in (0.25, 0.4, 0.7, 1.0):                              # constant-speed runs (prop steps)
                items.append(("prop_step", dict(amp_pref=a)))
            items.append(("decay", dict(rudder=0.0, amp_pref=1.0)))
            dmax = float(ctx["card"].v.cmd_hi[1])
            items.append(("turn", dict(rudder=dmax, amp_pref=1.0)))       # turning circle
            items.append(("turn", dict(rudder=-dmax, amp_pref=1.0)))
            items.append(("zigzag", dict(amp_pref=1.0)))                  # IMO zig-zag
        once = []
        for typ, m in items:
            i = self._find(lib, ok, typ, **m)
            if i is not None and i not in once:
                once.append(i)
        self.seq = once * 50


class RandomArm:
    adaptive = False

    def __init__(self, name="random"):
        self.name = name

    def prepare(self, ctx):
        self.rng = np.random.default_rng(ctx["arm_seed"])

    def choose(self, ctx, remaining):
        pred = ctx["prior_pred"]
        ok = np.flatnonzero(pred["ok"] & (pred["cost"] <= remaining))
        return int(self.rng.choice(ok)) if len(ok) else None


def oracle(truth_v, card):
    lag_rel = np.abs(np.asarray(truth_v.params["lag"]) / np.asarray(card.v.params["lag"]) - 1.0)
    p = {k: np.array(v, float, copy=True) for k, v in truth_v.params.items()}
    return C2Planner("oracle", crit="A_HR", use_prior=True, lag_aware=True, plan_truth=(p, lag_rel))


def make_arms(truth_v, card, which=None):
    arms = {
        "protocol": lambda: Protocol(),
        "multisine": lambda: Multisine(),
        "random": lambda: RandomArm(),
        "ljung_D": lambda: Dictionary("ljung_D", "D", False),
        "ljung_HR": lambda: Dictionary("ljung_HR", "A_HR", False),
        "rhD": lambda: C2Planner("rhD", crit="D", use_prior=False, lag_aware=False),
        "rhD_HR": lambda: C2Planner("rhD_HR", crit="A_HR", use_prior=False, lag_aware=False),
        "c2": lambda: C2Planner("c2", crit="A_HR", use_prior=True, lag_aware=True),
        "c2_noHR": lambda: C2Planner("c2_noHR", crit="D", use_prior=True, lag_aware=True),
        "c2_nolag": lambda: C2Planner("c2_nolag", crit="A_HR", use_prior=True, lag_aware=False),
        "oracle": lambda: oracle(truth_v, card),
        "c2_la": lambda: C2Planner("c2_la", crit="A_HR", use_prior=True, lag_aware=True, lookahead=1),
    }
    which = which or list(arms)
    return {k: arms[k]() for k in which}
