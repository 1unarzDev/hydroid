"""C4: control-calibrated stopping rule and infeasibility verdicts (theory.md §6, RQ4, H6).

At every primitive completion the rule reads the estimator's posterior (est.core GaussianLinear / LagProfiled, the
design-segment EE pathway) and computes the stopping statistic

    S_t = W_t + B_t

  W_t  worst-case in-envelope regret over a confidence ellipsoid E_t = {psi : (psi - psi_hat)^T Sigma^-1 (psi -
       psi_hat) <= beta_t^2} mapped through the control-regret Hessian H_R (theory §1, application-set stopping,
       Bombois 2006 / Annergren 2017):  W_t = 1/2 beta_t^2 lambda_max(Sigma^1/2 H_psi Sigma^1/2).
       Sigma: "fim" = L^-1 (the information-form precision of the estimator; trusts the noise model) or
       "sandwich" = the block-sandwich covariance L^-1 (sum_b s_b s_b^T + P0) L^-1 (one block per executed
       primitive; EST-CORE default).
       beta_t^2 ("mixture", anytime-valid): Ville's inequality on the Gaussian-mixture martingale p(D_t)/p(D_t|psi*)
       (Abbasi-Yadkori, Pal, Szepesvari 2011, in prior-whitened coordinates psi, mixing measure = the prior N(0, I)):
       with prob. >= 1 - delta1 simultaneously for all t,
           ||psi* - psi_hat_t||^2_{L_t} <= logdet(L_t / lambda0) + 2 log(1/delta1) + lambda0 ||psi*||^2,
       and ||psi*||^2 <= chi2_p(1 - delta2) with prior probability >= 1 - delta2 (the prior is calibrated on DEV300).
       Valid for EE with adaptively chosen regressors if the weighted equation error is conditionally 1-sub-Gaussian
       (A1). Under misspecification (F1b) it is NOT guaranteed: the sandwich shape is the approximate repair, labelled.
       "chi2" (fixed-time credible radius chi2_p(1 - delta), not anytime-valid) and "unit" (beta = 1) are reported
       as ablations only.
  B_t  bias (model-form) allowance, NOT anytime-valid: structure-ensemble disagreement mapped through H_R,
       B_t = c_B * max_j 1/2 dpsi_j^T H_psi dpsi_j, where dpsi_j is the shift of the identifier-class estimate when
       the alternative structure j (identifier mask + extra-term set j, est.core structure ensemble) is fitted to the
       same data.

Decisions (``StopRule.update``):
  "sufficient"   S_t <= eps                                      (and at least ``min_prims`` primitives)
  "information"  the parameter part at the arena's information capacity over the remaining horizon is still > eps:
                 W(L_t + T_rem * C_bar) > eps, with C_bar = sum_c F_c / cost_c over the feasible library (a Loewner
                 upper bound on the information rate of ANY sequence from the bounded library, under the planning
                 model at the posterior mean; approximate because the planning model is not the truth).
  "futility"     log-linear extrapolation of S over the last ``fut_window`` primitives exceeds eps at T_max
                 (empirical; scored separately).
  "envelope"     ``envelope_verdict``: a task whose operating region (peak speed / yaw rate) no feasible library
                 primitive reaches under the prior's planning model (theory §2 envelope certificate).
Verdicts never shorten time-to-readiness; they are scored separately against the reference written in advance
(theory §6: infeasible-true iff the oracle-theta design with 10 x T_max fails; the C1 3-DOF bound is not arena-
informative (C1-SPARSE), so criterion (i) is not usable on these vehicles).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
from scipy import stats

VARIANTS = {
    # name: (cov, radius, bias)
    "fim": ("fim", "mixture", False),           # ablation (a): FIM ellipsoid, no bias allowance
    "sandwich": ("sandwich", "mixture", False),  # ablation (b): block-sandwich ellipsoid
    "sandwich_bias": ("sandwich", "mixture", True),  # (c) = the C4 rule
    "fim_bias": ("fim", "mixture", True),
    "fim_chi2": ("fim", "chi2", False),          # fixed-time credible radius (not anytime)
    "sandwich_bias_chi2": ("sandwich", "chi2", True),
    "fim_expected": ("fim", "expected", False),  # naive plug-in 1/2 tr(H Sigma): the design objective as a stop rule
    # posterior regret quantile (Bayes-valid under optional stopping if prior and noise model hold; not frequentist
    # anytime): the (1 - delta) quantile of 1/2 d^T H d, d ~ N(0, Sigma)
    "fim_q": ("fim", "quantile", False),
    "sandwich_q": ("sandwich", "quantile", False),
    "sandwich_bias_q": ("sandwich", "quantile", True),
}


@dataclass
class StopConfig:
    eps: float = 0.10
    delta1: float = 0.025          # noise part of the anytime radius
    delta2: float = 0.025          # prior-radius part
    cov: str = "sandwich"          # fim | sandwich
    radius: str = "mixture"        # mixture | chi2 | unit | expected | quantile
    bias: bool = True
    bias_scale: float = 1.0
    T_max: float = 900.0           # water-time budget of a characterization session (s)
    info_horizon: float = 9000.0   # horizon of the information verdict (10 x T_max, = the ground-truth reference)
    fut_window: int = 5
    fut_min_t: float = 300.0
    min_prims: int = 1

    @classmethod
    def variant(cls, name, **kw):
        cov, radius, bias = VARIANTS[name]
        return cls(cov=cov, radius=radius, bias=bias, **kw)


# ------------------------------------------------------------------------------------------------ posterior snapshot
@dataclass
class Snapshot:
    """Everything the rule needs from one posterior state (prior-whitened coordinates psi = (phi - mu0) / sd0)."""
    psi: np.ndarray
    L: np.ndarray                  # precision used by the estimator (prior or ridge included)
    cov_fim: np.ndarray            # L^-1
    cov_sw: np.ndarray             # block sandwich
    lam0: float                    # prior / ridge precision scale (1 for an informative prior)
    informative: bool
    sigma2: float                  # profile residual / rows (misfit indicator; ~1 if the noise model holds)
    n_rows: int
    n_blocks: int
    dpsi_struct: list = field(default_factory=list)
    lag_scale: float = 1.0

    @property
    def p(self):
        return len(self.psi)

    def logdet_ratio(self):
        return float(np.linalg.slogdet(self.L)[1] - self.p * np.log(self.lam0))


def _member(post):
    """est.core GaussianLinear behind a CorePosterior / LagProfiled / GaussianLinear."""
    p = getattr(post, "est", None)
    p = p.post if p is not None else post
    return getattr(p, "active", p)


def structure_shifts(m):
    """Shift of the identifier-class estimate psi_hat when each alternative structure (mask + extra set j) is fitted to
    the same data (block solve on the stored extra-term statistics FAE, FEE, gE)."""
    out = []
    if not m.extra_sets or not np.any(m.FEE):
        return out
    L0 = m.precision(True)
    psi = np.linalg.solve(L0, m.g)
    for idx in m.extra_sets:
        idx = list(idx)
        Lj = np.block([[L0, m.FAE[:, idx]],
                       [m.FAE[:, idx].T, m.FEE[np.ix_(idx, idx)] + np.diag(1.0 / m.extra_sd[idx] ** 2)]])
        gj = np.concatenate([m.g, m.gE[idx]])
        sol = np.linalg.solve(Lj, gj)
        out.append(sol[:m.p] - psi)
    return out


def snapshot(post):
    m = _member(post)
    pr = m.prior
    L = m.precision(True)
    Li = np.linalg.inv(L)
    Csw = m.cov_sandwich()
    if pr.diag:
        Csw_psi = Csw / np.outer(pr.sd, pr.sd)
    else:
        Lwi = np.linalg.inv(pr.Lw)
        Csw_psi = Lwi @ Csw @ Lwi.T
    nr = max(int(m.n_rows), 1)
    sig2 = float(max(m.objective(), 0.0) / nr) if m.n_rows else 1.0
    return Snapshot(psi=np.linalg.solve(L, m.g), L=L, cov_fim=Li, cov_sw=0.5 * (Csw_psi + Csw_psi.T),
                    lam0=1.0 if pr.informative else float(pr.ridge), informative=bool(pr.informative),
                    sigma2=sig2, n_rows=int(m.n_rows), n_blocks=len(m.blocks), dpsi_struct=structure_shifts(m),
                    lag_scale=float(getattr(m, "lag_scale", 1.0)))


# ------------------------------------------------------------------------------------------------------ statistic
def radius2(snap, cfg):
    p = snap.p
    if cfg.radius == "mixture":
        return snap.logdet_ratio() + 2.0 * np.log(1.0 / cfg.delta1) + snap.lam0 * stats.chi2.ppf(1 - cfg.delta2, p)
    if cfg.radius == "chi2":
        return float(stats.chi2.ppf(1 - cfg.delta1 - cfg.delta2, p))
    if cfg.radius == "unit":
        return 1.0
    raise ValueError(cfg.radius)


def _sqrtm_psd(S):
    w, V = np.linalg.eigh(0.5 * (S + S.T))
    return (V * np.sqrt(np.maximum(w, 0.0))) @ V.T


def worst_case(Sigma, H, beta2):
    """max over {d : d^T Sigma^-1 d <= beta2} of 1/2 d^T H d, and the maximising direction (unit-radius scaled)."""
    R = _sqrtm_psd(Sigma)
    w, V = np.linalg.eigh(R @ H @ R)
    k = int(np.argmax(w))
    return 0.5 * beta2 * max(float(w[k]), 0.0), R @ V[:, k]


def extreme_points(Sigma, H, beta2, k=2):
    """psi offsets at the ellipsoid's extreme points along the top-k regret directions (+/-): for an actual regret
    evaluation at the ellipsoid boundary instead of the quadratic map."""
    R = _sqrtm_psd(Sigma)
    w, V = np.linalg.eigh(R @ H @ R)
    order = np.argsort(-w)[:k]
    pts = []
    for j in order:
        d = np.sqrt(beta2) * (R @ V[:, j])
        pts += [d, -d]
    return pts


_Z = np.random.default_rng(12345).standard_normal((20000, 64)) ** 2


def quantile_regret(Sigma, H, q):
    """q-quantile of 1/2 d^T H d for d ~ N(0, Sigma) (weighted chi-square, fixed-seed Monte Carlo)."""
    R = _sqrtm_psd(Sigma)
    w = np.maximum(np.linalg.eigvalsh(R @ H @ R), 0.0)
    return 0.5 * float(np.quantile(_Z[:, :len(w)] @ w, q))


def param_part(Sig, H, snap, cfg):
    """(W, beta2) for covariance Sig under the config's radius rule."""
    if cfg.radius == "expected":
        return 0.5 * float(np.trace(H @ Sig)), np.nan
    if cfg.radius == "quantile":
        return quantile_regret(Sig, H, 1 - cfg.delta1 - cfg.delta2), np.nan
    b2 = radius2(snap, cfg)
    return worst_case(Sig, H, b2)[0], b2


def bias_allowance(snap, H, scale=1.0):
    if not snap.dpsi_struct:
        return 0.0
    return scale * max(0.5 * float(d @ H @ d) for d in snap.dpsi_struct)


def statistic(snap, H, cfg):
    """dict(S, W, B, beta2): the stopping statistic of a snapshot under config ``cfg`` (H = H_R in psi coordinates)."""
    Sig = snap.cov_fim if cfg.cov == "fim" else snap.cov_sw
    W, b2 = param_part(Sig, H, snap, cfg)
    B = bias_allowance(snap, H, cfg.bias_scale) if cfg.bias else 0.0
    return dict(S=W + B, W=W, B=B, beta2=b2)


# ------------------------------------------------------------------------------------------------------- verdicts
def library_rate(pred):
    """C_bar = sum over feasible primitives of F_c / cost_c (psi coordinates): a Loewner upper bound on the
    information per second of any sequence drawn from the library (each primitive's rate <= the sum)."""
    ok = pred["ok"] & np.isfinite(pred["cost"]) & (pred["cost"] > 0)
    if not np.any(ok):
        return np.zeros(pred["F"].shape[1:])
    return np.einsum("c,cij->ij", 1.0 / pred["cost"][ok], pred["F"][ok])


def information_statistic(snap, H, cfg, C_bar, t):
    """Parameter part of S at the precision the arena could deliver by ``info_horizon`` (FIM shape: more data of the
    same kind; the radius is held at its current value). Returns W_inf."""
    T_rem = max(cfg.info_horizon - t, 0.0)
    L_inf = snap.L + T_rem * C_bar
    return param_part(np.linalg.inv(L_inf), H, snap, cfg)[0]


def futility(ts, Ss, cfg):
    """True when the log-linear trend of S over the last fut_window primitives (t >= fut_min_t) stays above eps at
    T_max. Returns (fires, predicted S at T_max)."""
    ts, Ss = np.asarray(ts, float), np.asarray(Ss, float)
    keep = (ts >= cfg.fut_min_t) & np.isfinite(Ss) & (Ss > 0)
    ts, Ss = ts[keep][-cfg.fut_window:], Ss[keep][-cfg.fut_window:]
    if len(ts) < cfg.fut_window or ts[-1] - ts[0] <= 0:
        return False, np.nan
    b, a = np.polyfit(ts, np.log(Ss), 1)
    pred = float(np.exp(a + b * cfg.T_max))
    return bool(pred > cfg.eps and Ss[-1] > cfg.eps), pred


def envelope_verdict(card, lib, tasks, tol=1.0):
    """Per task: does any feasible library primitive reach the task's operating region (peak speed, and peak yaw rate
    for thruster vehicles) under the prior-mean planning model? {task: dict(reachable, need, have)}.
    Theory §2: an envelope verdict is trivially valid given the arena; here it is computed from the shipped library."""
    from ..design import info as I, sim as S
    v = card.v
    p = I.plan_params(card)
    mov = [i for i, pr in enumerate(lib.prims) if not pr.bollard]
    _, many, _ = S.simulator(v.kind, v.n_act, lib.T_max, S.PLAN_SUB, S.delay_sub(v, S.PLAN_SUB))
    xs, *_ = many(S.jparams(p), S.jnp.asarray(lib.cmds[mov], S.jnp.float32), S.jnp.zeros(6, S.jnp.float32),
                  S.jnp.zeros(2, S.jnp.float32))
    xs = np.asarray(xs, float)
    spd, yaw = 0.0, 0.0
    for k, i in enumerate(mov):
        x = xs[k, :lib.prims[i].L]
        if not np.all(np.isfinite(x)):
            continue
        spd = max(spd, float(np.max(np.hypot(x[:, 3], x[:, 4]))))
        yaw = max(yaw, float(np.max(np.abs(x[:, 5]))))
    out = {}
    for tn, tk in tasks.items():
        ref = np.asarray(tk["ref"])
        if v.kind == "thr":
            need_s = float(np.max(np.hypot(ref[:, 3], ref[:, 4])))
            need_r = float(np.max(np.abs(ref[:, 5])))
        else:
            need_s = float(np.max(ref[:, 3]))
            need_r = float(np.max(np.abs(ref[:, 1])))
        ok = need_s <= tol * spd and need_r <= tol * max(yaw, 1e-9)
        out[tn] = dict(reachable=bool(ok), need_speed=need_s, have_speed=spd, need_yaw=need_r, have_yaw=yaw)
    return out


# ------------------------------------------------------------------------------------------------------ the rule
@dataclass
class Decision:
    t: float
    k: int
    S: float
    W: float
    B: float
    beta2: float
    W_inf: float
    fut_pred: float
    decision: str                  # continue | sufficient | information | futility


class StopRule:
    """Online rule: call ``update(post, t)`` after every primitive completion (k = number completed). ``pred`` (a
    design.info.predict dict at the current posterior mean) enables the information verdict."""

    def __init__(self, card, cfg: StopConfig = None, H=None):
        self.card = card
        self.cfg = cfg or StopConfig()
        if H is None:
            from ..design import model as M
            H = M.H_psi(card)
        self.H = np.asarray(H, float)
        self.ts, self.Ss, self.history = [], [], []
        self.stopped = None

    def evaluate(self, snap, t, k, C_bar=None):
        cfg = self.cfg
        st = statistic(snap, self.H, cfg)
        self.ts.append(t)
        self.Ss.append(st["S"])
        W_inf = information_statistic(snap, self.H, cfg, C_bar, t) if C_bar is not None else np.nan
        fires, fut_pred = futility(self.ts, self.Ss, cfg)
        if st["S"] <= cfg.eps and k >= cfg.min_prims:
            dec = "sufficient"
        elif np.isfinite(W_inf) and W_inf > cfg.eps:
            dec = "information"
        elif fires:
            dec = "futility"
        else:
            dec = "continue"
        d = Decision(t=float(t), k=int(k), S=st["S"], W=st["W"], B=st["B"], beta2=st["beta2"], W_inf=W_inf,
                     fut_pred=fut_pred, decision=dec)
        self.history.append(d)
        if dec != "continue" and self.stopped is None:
            self.stopped = d
        return d

    def update(self, post, t, k, pred=None):
        return self.evaluate(snapshot(post), t, k, None if pred is None else library_rate(pred))

    def summary(self):
        return dict(config=asdict(self.cfg), stopped=None if self.stopped is None else asdict(self.stopped),
                    n_evals=len(self.history))
