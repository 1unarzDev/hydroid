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


def _offline_greedy(ctx, crit, use_prior, mask=None, budget=None, ridge=1e-3):
    card, pred = ctx["card"], ctx["prior_pred"]
    L = ctx["post"].precision(prior=use_prior, ridge=ridge).copy()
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
    def __init__(self, name="ljung", crit="D", use_prior=False, ridge=1e-3):
        super().__init__(name)
        self.crit, self.use_prior, self.ridge = crit, use_prior, ridge

    def prepare(self, ctx):
        self.seq = _offline_greedy(ctx, self.crit, self.use_prior, ridge=self.ridge)


class Multisine(FixedSequence):
    """Hyperparameters: ``band`` (thr: low/high/None) or ``rudder`` (fin), and a minimum amplitude."""

    def __init__(self, name="multisine", band=None, amp_min=0.0, rudder=None):
        super().__init__(name)
        self.band, self.amp_min, self.rudder = band, amp_min, rudder

    def _keep(self, p):
        q = p.params
        if p.type != "multisine":
            return False
        if self.band is not None and q.get("band", self.band) != self.band:
            return False
        if self.rudder is not None and "rudder" in q and abs(q["rudder"] - self.rudder) > 1e-9:
            return False
        return q.get("amp", q.get("prop", 1.0)) >= self.amp_min

    def prepare(self, ctx):
        lib = ctx["lib"]
        mask = np.array([self._keep(p) for p in lib.prims])
        if not mask.any():                    # no multisine fits this arena: the arm has nothing to fly
            self.seq = []
            return
        self.seq = _offline_greedy(ctx, "D", False, mask)


class Protocol(FixedSequence):
    """Written practitioner protocol; picks named primitives (largest feasible amplitude when the named one does
    not fit) and cycles through the list until the budget is spent."""

    def __init__(self, name="protocol", amp_scale=1.0, t_on=None, rotations=True, uv=False):
        super().__init__(name)
        self.amp_scale, self.t_on, self.rotations, self.uv = amp_scale, t_on, rotations, uv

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
        sc = self.amp_scale
        items = []
        if kind == "thr":
            ton = 8.0 if self.t_on is None else self.t_on
            items.append(("bollard", {}))
            for d in ("+X", "+Y", "+N"):
                items.append(("decay", dict(dir=d, amp_pref=sc)))
            for a in (0.35, 0.7, 1.0):                                  # constant-speed runs
                items.append(("step", dict(dir="+X", t_on=ton, amp_pref=a * sc)))
            items.append(("step", dict(dir="-X", t_on=ton, amp_pref=0.7 * sc)))
            items.append(("step", dict(dir="+Y", t_on=ton, amp_pref=0.7 * sc)))
            if self.uv:             # REV-WAVES R1c: combined surge + sway (needs primitives.UV_DIRS)
                items.append(("step", dict(dir="X+Y", t_on=ton, amp_pref=0.7 * sc)))
                items.append(("step", dict(dir="X-Y", t_on=ton, amp_pref=0.7 * sc)))
            if self.rotations:
                items.append(("spin", dict(sign=1, amp_pref=sc)))
                items.append(("spin", dict(sign=-1, amp_pref=sc)))
        else:
            ton = 20.0 if self.t_on is None else self.t_on
            items.append(("bollard", {}))
            for a in (0.25, 0.4, 0.7, 1.0):                              # constant-speed runs (prop steps)
                items.append(("prop_step", dict(amp_pref=a * sc, t_on=ton)))
                items.append(("prop_step", dict(amp_pref=a * sc)))       # fallback when the long run does not fit
            items.append(("decay", dict(rudder=0.0, amp_pref=sc)))
            dmax = float(ctx["card"].v.cmd_hi[1])
            if self.rotations:
                items.append(("turn", dict(rudder=dmax, amp_pref=sc)))    # turning circle
                items.append(("turn", dict(rudder=-dmax, amp_pref=sc)))
                items.append(("zigzag", dict(amp_pref=sc)))               # IMO zig-zag
        once = []
        for typ, m in items:
            i = self._find(lib, ok, typ, **m)
            if i is not None and i not in once:
                once.append(i)
        self.seq = once * 50


class RandomArm:
    adaptive = False

    def __init__(self, name="random", exclude_bollard=False, amp_min=0.0):
        self.name, self.exclude_bollard, self.amp_min = name, exclude_bollard, amp_min

    def prepare(self, ctx):
        self.rng = np.random.default_rng(ctx["arm_seed"])
        lib = ctx["lib"]
        self.mask = np.array([not (p.bollard and self.exclude_bollard) and
                              abs(p.params.get("amp", p.params.get("prop", 1.0))) >= self.amp_min - 1e-9
                              for p in lib.prims])
        if not self.mask.any():
            self.mask[:] = True

    def choose(self, ctx, remaining):
        pred = ctx["prior_pred"]
        ok = np.flatnonzero(pred["ok"] & (pred["cost"] <= remaining) & self.mask)
        return int(self.rng.choice(ok)) if len(ok) else None


def oracle(truth_v, card):
    lag_rel = np.abs(np.asarray(truth_v.params["lag"]) / np.asarray(card.v.params["lag"]) - 1.0)
    p = {k: np.array(v, float, copy=True) for k, v in truth_v.params.items()}
    return C2Planner("oracle", crit="A_HR", use_prior=True, lag_aware=True, plan_truth=(p, lag_rel))


class RolloutCeiling:
    """Regret-aware, non-myopic oracle ceiling (headroom P1). At each decision the top-M primitives of a truth-planned
    base policy are each rolled out on the TRUTH (clairvoyant: the same noise stream the execution will use), the
    rest of the budget is completed with the base policy, and the candidate whose rollout has the lowest mean
    closed-loop regret (MVE-Q1 relative regret, LQR, one variant: the cheap primary recipe) over the remaining
    regret-grid times is executed (one-step rollout policy improvement,
    Bertsekas). Base policy: greedy C2 criterion with the true parameters as planning model. Expensive; oracle only
    (its compute is not a method cost)."""
    adaptive = True

    def __init__(self, truth_v, card, name="ceiling", M=5):
        self.name, self.M = name, M
        self.truth_v, self.card = truth_v, card

    def prepare(self, ctx):
        lag_rel = np.abs(np.asarray(self.truth_v.params["lag"]) / np.asarray(self.card.v.params["lag"]) - 1.0)
        p = {k: np.array(v, float, copy=True) for k, v in self.truth_v.params.items()}
        self.pred = I.predict(ctx["lib"], ctx["card"], p, lag_rel=lag_rel, latency=ctx["latency"])

    def _base(self, card, post, rem):
        return I.greedy_pick(card, post.precision(True), self.pred, rem, "A_HR")

    def choose(self, ctx, remaining):
        import copy
        from . import run as R
        card, cell = ctx["card"], ctx["cell"]
        t0 = ctx["budget"] - remaining
        i0, score = self._base(card, ctx["post"], remaining)
        if i0 is None:
            return None
        cand = [int(c) for c in np.argsort(-score)[:self.M] if np.isfinite(score[c])]
        grid = [g for g in R.REGRET_GRID if g > t0 + 1e-9] or [ctx["budget"]]
        best, best_val = i0, np.inf
        for c in cand:
            post, rng = ctx["post"].copy(), copy.deepcopy(ctx["rng"])
            t, k, phis, ts = t0, c, [], []
            while k is not None:
                used, _ = R.do_step(cell, ctx, ctx["lib"].prims[k], rng, post=post)
                t += ctx["latency"] + used
                ts.append(t)
                phis.append(post.mean())
                k, _ = self._base(card, post, ctx["budget"] - t)
            vals = []
            for g in grid:
                done = [j for j, tt in enumerate(ts) if tt <= g + 1e-9]
                phi = phis[done[-1]] if done else ctx["post"].mean()
                vals.append(R.regret_fast(cell, phi))
            val = float(np.mean(vals))
            if val < best_val:
                best, best_val = c, val
        return best


class RolloutCeilingTTR(RolloutCeiling):
    """TTR-optimal variant of the rollout ceiling (P1 must compare time-to-readiness): each top-M candidate is rolled
    out on the truth (clairvoyant noise stream) with greedy completion, and scored by the FIRST completion time whose
    regret is <= eps (frozen Q1 relative regret; default LQR one variant as in RolloutCeiling, ``recipes`` to change),
    unready rollouts scored budget + their final regret (so they rank below every ready one and among themselves by
    regret). Rollouts stop at the first ready completion (that is all the score needs)."""

    def __init__(self, truth_v, card, name="ceiling_ttr", M=5, eps=None, recipes=("lqr",), chunk=None):
        super().__init__(truth_v, card, name=name, M=M)
        self.chunk = chunk          # MPC-WAVE: vmap chunk of the 1-variant objective (None = RegretEval default 8)
        from . import q1regret as Q
        self.eps = Q.eps() if eps is None else eps
        self.recipes = tuple(recipes)

    def _reg(self, cell, phi):
        from . import run as R
        r = R.regret_q1(cell, [phi], recipes=self.recipes, n_var=1, chunk=self.chunk)
        return float(np.mean([r[x][0] for x in self.recipes]))

    def choose(self, ctx, remaining):
        import copy
        from . import run as R
        card, cell = ctx["card"], ctx["cell"]
        t0 = ctx["budget"] - remaining
        i0, score = self._base(card, ctx["post"], remaining)
        if i0 is None:
            return None
        cand = [int(c) for c in np.argsort(-score)[:self.M] if np.isfinite(score[c])]
        best, best_val = i0, np.inf
        for c in cand:
            post, rng = ctx["post"].copy(), copy.deepcopy(ctx["rng"])
            t, k, val, last = t0, c, None, np.inf
            while k is not None:
                used, _ = R.do_step(cell, ctx, ctx["lib"].prims[k], rng, post=post)
                t += ctx["latency"] + used
                if t > ctx["budget"] + 1e-9:
                    break
                last = self._reg(cell, post.mean())
                if last <= self.eps:
                    val = t
                    break
                k, _ = self._base(card, post, ctx["budget"] - t)
            if val is None:
                val = ctx["budget"] + (last if np.isfinite(last) else 1e3)
            if val < best_val:
                best, best_val = c, val
        return best


# hyperparameter grids for the equal tuning budget (same number of evaluations per arm; round 2 item 3)
N_EVAL = 6
HYPER_GRIDS = {
    "protocol": [dict(amp_scale=1.0, t_on=None, rotations=True), dict(amp_scale=1.0, t_on=None, rotations=False),
                 dict(amp_scale=1.0, t_on=3.0, rotations=True), dict(amp_scale=0.6, t_on=None, rotations=True),
                 dict(amp_scale=0.6, t_on=3.0, rotations=True), dict(amp_scale=1.0, t_on=3.0, rotations=False)],
    "multisine": [dict(band=b, amp_min=a) for b in ("low", "high", None) for a in (0.7, 0.0)],
    "random": [dict(exclude_bollard=e, amp_min=a) for e in (False, True) for a in (0.0, 0.5, 0.9)],
    "ljung_D": [dict(use_prior=u, ridge=r) for u in (False, True) for r in (1e-4, 1e-2, 1.0)],
    "ljung_HR": [dict(use_prior=u, ridge=r) for u in (False, True) for r in (1e-4, 1e-2, 1.0)],
    "rhD": [dict(use_prior=u, ridge=r) for u in (False, True) for r in (1e-4, 1e-2, 1.0)],
    "rhD_HR": [dict(use_prior=u, ridge=r) for u in (False, True) for r in (1e-4, 1e-2, 1.0)],
    "c2": [dict(lag_rel=l, lookahead=k) for l in (0.0, 0.3, 0.6) for k in (0, 1)],
    "c2_bias": [dict(bias_w=w, lookahead=k) for w in (0.5, 1.0, 2.0) for k in (0, 1)],
}
HYPER_GRIDS["protocol_ls"] = HYPER_GRIDS["protocol"]
FIN_MULTISINE = [dict(rudder=r, amp_min=a) for r in (0.2, 0.35, None) for a in (0.5, 0.0)]


def make_arm(name, truth_v, card, h=None):
    """Arm by name with hyperparameters h (None = default)."""
    h = dict(h or {})
    if name == "protocol":
        return Protocol(**h)
    if name == "protocol_ls":                 # written protocol + plain LS (no prior/EIV/lag profile)
        a = Protocol("protocol_ls", **h)
        a.estimator = "ls"
        return a
    if name == "multisine":
        return Multisine(**h)
    if name == "random":
        return RandomArm(**h)
    if name in ("ljung_D", "ljung_HR"):
        return Dictionary(name, "D" if name == "ljung_D" else "A_HR", h.get("use_prior", False),
                          h.get("ridge", 1e-3))
    if name in ("rhD", "rhD_HR"):
        return C2Planner(name, crit="D" if name == "rhD" else "A_HR", use_prior=h.get("use_prior", False),
                         lag_aware=False, ridge=h.get("ridge", 1e-3))
    if name == "c2":
        return C2Planner("c2", lag_rel=h.get("lag_rel", 0.3), lag_aware=h.get("lag_rel", 0.3) > 0,
                         lookahead=h.get("lookahead", 0))
    if name == "c2_bias":
        return C2Planner("c2_bias", bias_w=h.get("bias_w", 1.0), lookahead=h.get("lookahead", 0))
    if name in ("c2_bias_Hlqr", "c2_bias_Hmpc"):      # H12 ablation: c2_bias (its tuned h) with one recipe's H_R
        return C2Planner(name, bias_w=h.get("bias_w", 1.0), lookahead=h.get("lookahead", 0),
                         hr="lqr" if name.endswith("lqr") else "mpc")
    if name == "oracle":
        return oracle(truth_v, card)
    if name == "ceiling":
        return RolloutCeiling(truth_v, card)
    if name == "ceiling_ttr":
        return RolloutCeilingTTR(truth_v, card, **h)
    if name == "c2b":                         # readiness-aimed planner on posterior samples (c2b.py)
        from .c2b import C2bPlanner
        return C2bPlanner(**h)
    return make_arms(truth_v, card, [name])[name]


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
