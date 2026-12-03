"""Adapter: hydroid_research.design arms -> the est.core estimator (EST-CORE item 3). hydroid/design is not edited.

The design study updates its posterior through ``credit(ctx, executed_cmds, meas)`` (hydroid_research.design.c2.C2Planner.credit,
called by hydroid_research.design.run.arm_credit for every arm) on a posterior object created in run.run_arm
(model.LagProfilePosterior for the shared estimator, model.PlainLSPosterior for the protocol_ls arm). This module
provides drop-ins with the same signatures:

  CorePosterior(card, estimator="core" | "ls")   the posterior object (planner interface: mean, precision, logdet,
                                                 a_hr, copy, structures, FAE, lag_scale, add_direct), backed by
                                                 est.core.SegmentEstimator (est.core.GaussianLinear / LagProfiled)
  credit(ctx, executed_cmds, meas)               the posterior update: est.core computes the rows (fit.regressor,
                                                 bollard anchors from ctx["v_anchor"]), effective-variance + lag
                                                 weights at ctx["w_params"], Soederstroem EIV terms, structure-ensemble
                                                 columns and the lag-profile members
  result(post)                                   est.core.EstimateResult (scale-free mean, fim / sandwich covariances,
                                                 ModelCard) of the current posterior
  patched_design()                               context manager: run hydroid_research.design.run.run_arm with every arm on
                                                 est.core (used by tests/test_est_core.py for the equivalence check)

Equivalence: the arithmetic is a port of design.model.Posterior / LagProfilePosterior / design.sim rows, eiv_corr,
lag_extra_var and design.model.eff_var; tests show identical posterior means along a design run (rel. diff ~1e-12).
"""
from __future__ import annotations

import contextlib
import copy

import numpy as np

from . import core as EC


def _structure(card, estimator):
    lag = "profile" if estimator == "core" else "fixed"
    return EC.CoreStructure.anchored(card.v, lag=lag, extras=getattr(card, "extras", None) or [],
                                     extra_sets=getattr(card, "extra_sets", None) or [],
                                     extra_sd=getattr(card, "sdE", None))


def _prior(card, estimator):
    if estimator == "ls":
        return EC.GaussianPrior(card.free_names, card.mu0, sd=card.sd0, informative=False, ridge=1e-6)
    return EC.GaussianPrior(card.free_names, card.mu0, sd=card.sd0)


class CorePosterior:
    """Design-planner posterior interface on top of est.core.SegmentEstimator."""

    def __init__(self, card, estimator="core"):
        self.card = card
        self.estimator = estimator
        opts = EC.SegmentOptions(eq_sd=np.asarray(card.sig_eq, float))
        if estimator == "ls":
            opts.weighting, opts.eiv, opts.structure_ensemble = "plain", False, False
        self.est = EC.SegmentEstimator(_structure(card, estimator), _prior(card, estimator), None, opts)

    # ---- update
    def configure(self, ctx):
        """Bind the per-run quantities the design context carries: calibrated anchor vehicle, weight linearisation
        point and the eiv / lag-weight switches."""
        if self.est.anchors is None or self.est.anchors.vehicle is not ctx["v_anchor"]:
            self.est.anchors = EC.AnchorSet.bollard(ctx["v_anchor"])
        o = self.est.opts
        if self.estimator != "ls":
            o.weight_params = ctx["w_params"]
            o.eiv = bool(ctx.get("eiv", True))
            o.lag_weight = bool(ctx.get("lag_w", True))

    def update(self, ctx, executed_cmds, meas):
        self.configure(ctx)
        self.est.add_segment(dict(nu=meas["nu"], nudot=meas["nudot"], cmds=np.asarray(executed_cmds, float)))

    def add_direct(self, idx, values, sds):
        self.est.add_segment({"direct": dict(idx=list(idx), values=list(values), sds=list(sds))})

    # ---- planner interface
    @property
    def _p(self):
        return self.est.post

    def precision(self, prior=True, F_extra=None, ridge=1e-3):
        return self._p.precision(prior, F_extra, ridge)

    def mean(self):
        return self._p.mean()

    def cov(self):
        return self._p.cov()

    def cov_psi(self, prior=True):
        return self._p.cov_psi(prior)

    def logdet(self, prior=True):
        return self._p.logdet(prior)

    def a_hr(self, prior=True):
        s = self.card.sd0
        return float(np.trace(np.linalg.solve(self.precision(prior), self.card.H_R * np.outer(s, s))))

    def structures(self):
        return self._p.structures()

    def __getattr__(self, k):              # F, F_raw, g, n_rows, FAE, FEE, gE, rWr, lag_scale, members
        if k in ("est", "card", "estimator"):
            raise AttributeError(k)
        p = self.est.post
        if k == "members" and isinstance(p, EC.LagProfiled):
            return p.members
        return getattr(p, k)

    def copy(self):
        q = CorePosterior.__new__(CorePosterior)
        q.card, q.estimator = self.card, self.estimator
        q.est = copy.copy(self.est)
        q.est.post = self.est.post.copy()
        q.est.segments = list(self.est.segments)
        q.est.opts = copy.copy(self.est.opts)
        return q


def credit(ctx, executed_cmds, meas):
    """Drop-in for hydroid_research.design.c2.C2Planner.credit / run.arm_credit: posterior update by est.core."""
    post = ctx["post"]
    if not isinstance(post, CorePosterior):
        raise TypeError("est.design_adapter.credit needs a CorePosterior (create it with CorePosterior(card) or run "
                        "inside patched_design())")
    post.update(ctx, executed_cmds, meas)


def result(post, cov="fim", n_boot=0):
    """EstimateResult of a CorePosterior (scale-free coordinates via the delta method, ModelCard)."""
    return post.est.result(cov=cov, n_boot=n_boot)


@contextlib.contextmanager
def patched_design():
    """Run hydroid_research.design with est.core as the estimator of every arm (monkeypatch for the duration; design files
    untouched): run_arm's posterior constructors -> CorePosterior, run.arm_credit -> credit."""
    from ..design import model as M
    from ..design import run as R

    class _CoreLag(CorePosterior):
        def __init__(self, card):
            super().__init__(card, "core")

    class _CoreLS(CorePosterior):
        def __init__(self, card):
            super().__init__(card, "ls")

    saved = (M.LagProfilePosterior, M.PlainLSPosterior, R.arm_credit)
    M.LagProfilePosterior, M.PlainLSPosterior, R.arm_credit = _CoreLag, _CoreLS, credit
    try:
        yield
    finally:
        M.LagProfilePosterior, M.PlainLSPosterior, R.arm_credit = saved
