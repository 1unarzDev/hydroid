"""Fit-structure selection: a small set of fit configurations, checked on the session's own held-back data
(SYSTEM §9, G2). The learned proposal ranks them from context; the vehicle's own data decide.

Why: every structure choice the product made by a hand rule (speed terms, the yaw-bias gate, PEM horizon 6 s, the
degraded-label weight, IMU levelling, EE vs PEM as primary, submerged -> EE) has lost on some platform. Here each
choice is a candidate; the session's log is split by time into fit blocks and held-back blocks; every candidate is
fitted on the fit blocks (warm-started from each other, so the set stays cheap) and scored by free-run prediction
on the held-back blocks against the MEASURED pose (no truth); the best is kept, or the candidates' predictions are
stacked (Wolpert 1992; Breiman 1996 non-negative weights summing to one; Yao et al. 2018) when stacking wins a
leave-one-block-out check, or one candidate is kept per yaw-rate regime when that wins the same check. The winner
(or the stack's members) is then refitted on all the data, warm-started from its split fit.

    sel = verify(log, spec, labels, ee=None)           # all candidates the vehicle supports
    sel = verify(..., cands=propose(ctx, k=3))         # the learned proposal's top-k only (the poolside budget)
    sel.info                                          # the card's 'selection' section: candidates, held-out scores,
                                                      # weights, why
    run = sel.predictor(spec)                         # run(a_hist, dt, P, eta0, nu0) -> eta (B, K+1, 6)

Predictors share the batched interface of the bench scorers: ``run(a_hist (B, P+K, n), dt, P, eta0 (B, 6),
nu0 (B, 6)) -> eta (B, K+1, 6)`` (x, y, z, roll, pitch, yaw; nu = u, v, w, p, q, r body FRD).
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

HOLD_FRAC = 0.3           # share of the session held back (every ~3rd block)
BLOCK_S = 30.0            # block length (s): a held-back block holds anchors over its first BLOCK_S - HORIZON s
HORIZON = 10.0            # scoring horizon (s): the paper's held-out metric
HORIZONS = (3.0, 10.0)
EVERY = 2.0               # anchor spacing in held-back blocks (s)
PRE = 2.0                 # command history before an anchor (warms delay/lag)
DT = 0.02
MIN_ANCHORS = 6           # fewer held-back anchors: no verification (the rules decide, the card says why)
REGIME_MIN = 6            # anchors per regime before a per-regime choice is even tried
CV_MARGIN = 0.03          # stack / per-regime must beat plain selection by this share in leave-one-block-out
STACK_MIN_W = 0.05        # stack members below this weight are dropped (and the rest renormalised)
STACK_SHRINK = 0.5        # stack weights shrunk halfway toward the default candidate (the current method): dev configs
                          # 40000-40999 (12-06), surface 10 s error vs rules mean log -0.095 (31 W / 4 L) against -0.044
                          # (20 / 15) for the unshrunk CV-gated choice and +0.04 for the plain best; submerged -0.037
                          # (77 / 4). Validated on configs >= 41000 (not looked at before this change).
SHRINK_TARGET = dict(surface='pem6_noyb', submerged='ee_learned')
                          # the shrink's default: the best-on-average candidate per class on dev configs 40000-40999
                          # (mean log 10 s error vs rules: surface pem6_noyb -0.010, submerged ee_learned -0.049; the
                          # same pick leaving out each family). Design review 12-07 ~04:15Z, decided on dev only
                          # (configs >= 41000 not used), mean log ratio vs rules (W/L), default -> this target:
                          # dev (leave-one-family-out) -0.061 (431/63) -> -0.079 (490/94); indep dev -0.062 (129/14) ->
                          # -0.075 (136/29); PX4 -0.050 (30/13) -> -0.074 (30/16). When the target has no finite
                          # held-back prediction: the rules' candidate (RULES on the surface, 'ee' submerged).
CV_GUARD = False          # True: the default alone when leave-one-block-out says no stack beats it. Off: on dev configs
                          # 40000-40999 it costs (all -0.054 -> -0.049 mean log vs rules, 215/29 -> 192/26 W/L; indep
                          # -0.036 -> -0.032). Suggested by the owner-boat check (CV preferred pem6, the stack lost), so
                          # that bag cannot be evidence for it.
EVIDENCE_GUARD = False    # True: keep the default when the held-back evidence cannot separate the chosen stack from it
                          # (anchors < EVIDENCE_MIN_ANCHORS, or the block-bootstrap interval of the leave-one-block-out
                          # paired difference stack - default includes 0). Off: tested 12-07 ~01:45Z before any look at
                          # configs >= 41000, it loses much of the dev gain. Cheap set, mean log vs rules (W/L):
                          # dev 40000-40999 n=734: off -0.055 (381/44); CI90 -0.034 (201/20); CI90+anchors>=12 -0.033
                          # (188/20); anchors>=12 only -0.039 (265/31); CI50 -0.036 (220/23). Indep dev n=157: off
                          # -0.056 (81/10); CI90+anchors -0.033 (40/5). Fewer losses, but about 40 % of the gain gone.
EVIDENCE_MIN_ANCHORS = 12 # fewer held-back anchors than this: the default
EVIDENCE_LEVEL = 0.90     # two-sided block-bootstrap interval, leave-one-block-out paired difference (stack - default)
EVIDENCE_BOOT = 400       # bootstrap resamples (over held-back blocks; fixed seed)
REGIME_R = 0.5            # turning regime: |r0| above REGIME_R x the session's 90th-percentile |r| (and >= 0.1 rad/s)

WEIGHT_SETS = {'labels': None,                                            # hydroid.quality.WEIGHT (1 / 0.3 / 0 / 0)
               'flat': {'trusted': 1.0, 'degraded': 1.0, 'suspect': 0.0, 'invalid': 0.0},
               'strict': {'trusted': 1.0, 'degraded': 0.0, 'suspect': 0.0, 'invalid': 0.0}}


@dataclass(frozen=True)
class Candidate:
    """One fit configuration. ``kind`` 'ee' (equation error, hydroid.est.fit) or 'pem' (multi-step prediction error,
    hydroid.est.pem); ``h`` the PEM free-run horizon (s); ``speed`` the speed-dependent sway-yaw terms; ``yaw_bias``
    None = the product gate, True/False forced; ``weights`` a WEIGHT_SETS key; ``level`` IMU levelling ('auto' or
    None: off); ``current`` (EE) 'auto' (the still-water current search) or 'off' (current fixed at 0: in a small pool
    short excursions may not identify it); ``prior`` 'default' or 'learned' (G1's context-conditioned prior,
    hydroid.est.prior_learned, through the fits' ``prior='learned'``; offered only when its trained model loads);
    ``warm`` the candidate whose split fit warm-starts this one (None: the EE fit)."""
    name: str
    kind: str = 'pem'
    h: float = 6.0
    speed: bool = True
    yaw_bias: object = None
    weights: str = 'labels'
    level: object = 'auto'
    prior: str = 'default'
    warm: str = 'pem6'
    current: str = 'auto'

    def describe(self):
        if self.kind == 'prior':
            return f'the {"description" if self.prior == "default" else "learned"} prior, not fitted'
        if self.kind == 'ee' and self.prior == 'pinned':
            return 'EE statics only (current, bias, trim), dynamics pinned at the description prior'
        if self.kind == 'ee':
            return (f'EE{" + speed terms" if self.speed else ""}, weights {self.weights}'
                    + (', no current term' if self.current == 'off' else '')
                    + ('' if self.prior == 'default' else f', {self.prior} prior'))
        yb = {None: 'gated', True: 'on', False: 'off'}[self.yaw_bias]
        return (f'PEM h {self.h:g} s{" + speed terms" if self.speed else ""}, yaw-bias {yb}, weights {self.weights}'
                + ('' if self.level == 'auto' else ', no IMU levelling')
                + ('' if self.prior == 'default' else f', {self.prior} prior'))


RULES = 'pem6'            # what the hand rules pick on a surface vehicle (api.identify: EE -> PEM h 6, speed on,
                          # yaw-bias gated, label weights, levelled); submerged: 'ee'
CANDIDATES = (
    Candidate('ee', 'ee', speed=False, warm=None),
    Candidate('ee_speed', 'ee', speed=True, warm=None),
    Candidate('ee_flat', 'ee', speed=False, weights='flat', warm=None),
    Candidate('ee_nocur', 'ee', speed=False, current='off', warm=None),
    Candidate('ee_learned', 'ee', speed=False, prior='learned', warm=None),
    Candidate('pem6', warm=None),
    Candidate('pem2', h=2.0),
    Candidate('pem6_nospeed', speed=False),
    Candidate('pem6_yb', yaw_bias=True),
    Candidate('pem6_noyb', yaw_bias=False),
    Candidate('pem6_flat', weights='flat'),
    Candidate('pem6_strict', weights='strict'),
    Candidate('pem6_nolevel', level=None),
    Candidate('pem6_learned', prior='learned', warm='ee_learned'),
    Candidate('prior', 'prior', speed=False, warm=None),                       # no fit: the description prior
    Candidate('prior_learned', 'prior', speed=False, prior='learned', warm=None),   # no fit: G1's learned prior
    Candidate('statics', 'ee', speed=False, prior='pinned', warm=None),   # EE on all data, dynamics pinned at the
)                                                                         # prior: current, bias, trim fitted
BY_NAME = {c.name: c for c in CANDIDATES}
PRIOR_CANDIDATES = True   # the unfitted description and learned priors as stack candidates (no fit cost). Design
                          # review 12-07, dev configs 40017-40997 (60 drawn from 40000-40999; >= 41000 not used) and
                          # PX4 prior role (it contributed), mean log 10 s error vs rules (W/L) without -> with: dev
                          # n=52 -0.061 (24/2) -> -0.066 (27/3) (surface -0.097 -> -0.104, submerged -0.020 -> -0.021);
                          # PX4 n=62 -0.063 (27/13) -> -0.082 (30/12). Alone each prior is far worse than rules.
ENVELOPE_HOLD = False     # also hold back the blocks with the session's top speed and top yaw rate (extrapolation).
                          # Off: same dev slice n=52 -0.066 (27/3) -> -0.065 (25/7); envelope vs standard 9 W / 12 L.
STATICS_CANDIDATE = False # 'statics' (EE with the dynamics pinned at the prior) as a candidate. Off: dev n=52
                          # -0.066 -> -0.068 (29/3), PX4 n=59 -0.054 -> -0.050 (28/13); alone +0.48 / +0.85.


class PriorFit:
    """An unfitted prior as a 'fit' (EERun interface: physical(), current, actuator)."""

    def __init__(self, ph):
        self.ph, self.current, self.actuator, self.card = ph, np.zeros(2), 'thrusters', None

    def physical(self):
        return self.ph


def fit_prior(c, spec):
    from ..model.physical import nominal
    if c.prior == 'learned':
        from . import prior_learned as PLD
        return PriorFit(PLD.physical(spec)[0])
    return PriorFit(nominal(spec))


def learned_prior_available():
    """G1's learned prior (hydroid.est.prior_learned) exists and its trained model loads."""
    try:
        from . import prior_learned as PLD
        PLD.get()
        return True
    except Exception:
        return False


def available(spec, log=None, allow_6dof=False):
    """Candidates the vehicle supports: PEM needs per-thruster commands and jax, has no control surfaces, and on a
    submerged vehicle runs 6-DOF (minutes per fit: offline only unless ``allow_6dof``); the IMU-levelling variant only
    with an IMU; the yaw-bias variants only on surface vehicles; the learned prior only when it exists."""
    from .. import api as A
    out = []
    has_thr = log is None or ('thrusters' in log and len(log['thrusters'].t) >= 10)
    surf = bool(getattr(spec, 'surfaces', None))
    pem_ok = (has_thr and A.pem_available() and os.environ.get('HYDROID_PEM', '1') != '0' and not surf
              and (not spec.submerged or allow_6dof))           # HYDROID_PEM=0: no PEM anywhere (as api.fit_pem)
    has_imu = log is None or 'imu' in log
    for c in CANDIDATES:
        if c.prior == 'learned' and not learned_prior_available():
            continue
        if c.kind == 'prior' and not (PRIOR_CANDIDATES and has_thr):
            continue
        if c.prior == 'pinned' and not (STATICS_CANDIDATE and has_thr):
            continue
        if c.kind == 'pem':
            if not pem_ok:
                continue
            if c.yaw_bias is not None and spec.submerged:
                continue
            if c.level is None and not has_imu:
                continue
            if spec.submerged and c.name not in ('pem6', 'pem2', 'pem6_nospeed'):
                continue                            # 6-DOF: keep the set small (each fit takes minutes)
        out.append(c)
    return out


# ============================================================================================ split
def _labels_or_flat(log, labels, win_s=2.0):
    """Labels as given, or every 2 s window trusted over the log's span (quality labels off)."""
    if labels is not None:
        return labels
    from ..quality import Labels, Window
    a, b = log.span()
    edges = np.arange(a, b, win_s)
    return Labels([Window(float(t), float(min(t + win_s, b)), 'trusted') for t in edges], meta=dict(win_s=win_s))


STATIC_FREE = re.compile(r'b\d+|fnet|off_roll|off_pitch')   # force/moment bias, net buoyancy, roll/pitch trim
PIN_SD = 1e-3                    # every other EE parameter and mass: prior sd x this (pinned at the description)


@contextmanager
def pinned_dynamics(free=STATIC_FREE, scale=PIN_SD):
    """Within the block, every EE solve (hydroid.est.fit) keeps its dynamics at the prior: the sd of each mass and
    of each parameter not matching ``free`` is scaled by ``scale``. The current search, bias and trim stay free, so
    the fit is 'statics fitted, dynamics at the description prior' on all the data (no stills needed)."""
    from . import fit as F
    orig = F._assemble

    def assemble(*a, **k):
        md = orig(*a, **k)
        md.params = {n: (mu, sd if free.fullmatch(n) else max(sd * scale, 1e-9)) for n, (mu, sd) in md.params.items()}
        md.masses = {n: (mu, max(sd * scale, 1e-9)) for n, (mu, sd) in md.masses.items()}
        return md
    F._assemble = assemble
    try:
        yield
    finally:
        F._assemble = orig


def with_weights(labels, key):
    """A copy of ``labels`` with the WEIGHT_SETS[key] weights (same windows)."""
    w = WEIGHT_SETS[key]
    return labels if w is None else replace(labels, weights=dict(w))


def mask_labels(labels, spans):
    """A copy of ``labels`` with every window that overlaps one of ``spans`` marked invalid (so neither fit sees it)."""
    wins = []
    for w in labels.windows:
        hit = any(w.t0 < b and w.t1 > a for a, b in spans)
        wins.append(replace(w, label='invalid', evidence=['held back for verification']) if hit else w)
    return replace(labels, windows=wins)


def split(log, labels, hold_frac=HOLD_FRAC, block_s=BLOCK_S, horizon=HORIZON, envelope=None):
    """Held-back blocks by time: the usable span cut into ``block_s`` blocks, every round(1/hold_frac)-th held back
    (starting with the second block, so the session's start is fit data). ``envelope`` (ENVELOPE_HOLD): also the
    blocks holding the session's top |surge speed| and top |yaw rate| (odometry twist), so verification also scores
    extrapolation past what the fit saw. Returns [(t0, t1)] held-back spans."""
    envelope = ENVELOPE_HOLD if envelope is None else envelope
    segs = labels.segments(min_s=0.0)
    if not segs:
        return []
    a, b = segs[0][0], segs[-1][1]
    m = max(2, int(round(1.0 / max(hold_frac, 1e-3))))
    edges = np.arange(a, b - horizon - 1.0, block_s)
    pick = {i for i in range(len(edges)) if i % m == 1}
    if envelope and log is not None and 'odom' in log and len(edges) >= 3:
        od = log['odom']
        t = np.asarray(od.t, float)
        ok = np.asarray(labels.label_at(t)) <= 1 if hasattr(labels, 'label_at') else np.ones(len(t), bool)
        for col, j in (('lin', 0), ('ang', 2)):
            v = np.abs(np.asarray(od[col], float)[:, j])
            v = np.where(ok & np.isfinite(v), v, -1.0)
            if np.max(v) <= 0:
                continue
            k = int(np.clip(np.searchsorted(edges, t[int(np.argmax(v))], side='right') - 1, 1, len(edges) - 1))
            pick.add(k)                            # never block 0: the session's start stays fit data
    hold = [(float(edges[i]), float(min(edges[i] + block_s, b))) for i in sorted(pick)]
    return [h for h in hold if h[1] - h[0] >= horizon + 2.0]


# ============================================================================================ held-out windows
@dataclass
class Windows:
    t0: np.ndarray            # (B,) anchor times
    block: np.ndarray         # (B,) held-back block index
    a: np.ndarray             # (B, P+K, n) commands (thrusters, then surfaces)
    eta0: np.ndarray          # (B, 6) measured start pose
    nu0: np.ndarray           # (B, 6) measured start velocity (odometry twist)
    y: dict                   # horizon -> (B, 4) measured x, y, z, yaw (unwrapped) at t0 + h (NaN: no sample)
    r0: np.ndarray            # (B,) |yaw rate| at the anchor
    sub: bool
    P: int
    dt: float = DT

    def __len__(self):
        return len(self.t0)


def windows(log, labels, spans, sub, horizons=HORIZONS, every=EVERY, pre=PRE, dt=DT):
    """Anchors every ``every`` s inside each held-back span whose whole window [t0, t0 + h_max] is usable (labels
    trusted/degraded) and has odometry; the measured pose at t0 + h is the target (no truth)."""
    od = log['odom']
    th = log['thrusters']
    hmax = max(horizons)
    t0s, blk = [], []
    for i, (a, b) in enumerate(spans):
        for t in np.arange(a + 0.5, b - hmax - 1e-6, every):
            tt = np.linspace(t, t + hmax, 11)
            if np.all(labels.label_at(tt) <= 1):
                t0s.append(float(t))
                blk.append(i)
    t0s = np.array(t0s)
    if not len(t0s):
        return None
    K = int(np.ceil((hmax + 0.1) / dt))
    P = int(round(pre / dt))
    tq = t0s[:, None] + dt * np.arange(-P, K)[None, :]
    idx = np.clip(np.searchsorted(th.t, tq, side='right') - 1, 0, len(th.t) - 1)
    a = np.nan_to_num(np.asarray(th['a'], float).reshape(len(th.t), -1)[idx])
    if 'surfaces' in log:
        sf = log['surfaces']
        js = np.clip(np.searchsorted(sf.t, tq, side='right') - 1, 0, len(sf.t) - 1)
        a = np.concatenate([a, np.nan_to_num(np.asarray(sf['a'], float).reshape(len(sf.t), -1)[js])], axis=2)
    pos = np.asarray(od['pos'], float)
    rpy = np.asarray(od['rpy'], float)
    yaw = np.unwrap(rpy[:, 2])
    lin = np.asarray(od['lin'], float) if 'lin' in od.data else np.zeros_like(pos)
    ang = np.asarray(od['ang'], float) if 'ang' in od.data else np.zeros_like(pos)

    def at(t):
        k = np.clip(np.searchsorted(od.t, t), 1, len(od.t) - 1)
        k = np.where(np.abs(od.t[k - 1] - t) < np.abs(od.t[k] - t), k - 1, k)
        ok = np.abs(od.t[k] - t) < 0.15
        return k, ok
    k0, ok0 = at(t0s)
    eta0 = np.concatenate([pos[k0], rpy[k0, :2], yaw[k0, None]], axis=1)
    nu0 = np.concatenate([lin[k0], ang[k0]], axis=1)
    if not sub:
        eta0[:, 2:5] = 0.0
        nu0[:, 2:5] = 0.0
    y = {}
    for h in horizons:
        kh, okh = at(t0s + h)
        yy = np.column_stack([pos[kh], yaw[kh]])
        yy[~(okh & ok0)] = np.nan
        y[float(h)] = yy
    good = ok0 & np.all(np.isfinite(eta0), axis=1) & np.all(np.isfinite(nu0), axis=1)
    w = Windows(t0s[good], np.array(blk)[good], a[good], eta0[good], nu0[good], {h: v[good] for h, v in y.items()},
                np.abs(nu0[good, 5]), sub, P, dt)
    return w


def errors(eta, w, horizons=HORIZONS):
    """Per anchor and horizon: position error (3-D for submerged, horizontal for surface) and |yaw| error of a
    predictor's free runs ``eta`` (B, K+1, 6) against the measured pose."""
    out = {}
    for h in horizons:
        i = int(round(h / w.dt))
        p = eta[:, min(i, eta.shape[1] - 1)]
        y = w.y[float(h)]
        dxy = p[:, :2] - y[:, :2]
        ez = (p[:, 2] - y[:, 2]) if w.sub else 0.0 * dxy[:, 0]
        pos = np.sqrt(np.sum(dxy ** 2, axis=1) + ez ** 2)
        yaw = np.abs((p[:, 5] - y[:, 3] + np.pi) % (2 * np.pi) - np.pi)
        out[float(h)] = dict(pos=pos, yaw=yaw)
    return out


def end_points(eta, w, h=HORIZON):
    """(B, 4) predicted x, y, z, yaw at t0 + h."""
    i = int(round(h / w.dt))
    return eta[:, min(i, eta.shape[1] - 1)][:, [0, 1, 2, 5]]


# ============================================================================================ predictors
class EERun:
    """The product's planar + decoupled vertical model (hydroid.model.physical.Physical, what hydroid.est.fit fits):
    planar (u, v, r) with the fitted Theta, bias and world current; heave, roll, pitch one DOF each
    (hydroid.model.vertical); command delay and per-thruster first-order lag; fitted control surfaces; RK4. A
    body-actuated fit has no per-thruster model: NaN."""

    def __init__(self, fit, n_thr):
        from ..model import planar as PL
        self.PL = PL
        self.ph = fit.physical()
        self.cur = np.asarray(getattr(fit, 'current', None) if getattr(fit, 'current', None) is not None
                              else (0.0, 0.0), float)
        self.th = self.ph.theta()
        self.Minv = np.linalg.inv(self.ph.M)
        self.n = n_thr
        self.ok = getattr(fit, 'actuator', 'thrusters') == 'thrusters'

    def _deriv(self, x, a):
        ph = self.ph
        W = ph.thr.thrust(a[:, :self.n]) @ ph.thr.A.T
        if ph.surf is not None and a.shape[1] > self.n:
            CL, CD = ph.surf.columns()
            q = x[:, 6] * np.abs(x[:, 6])
            dl = a[:, self.n:]
            W = W + (ph.surf.cL * q[:, None] * dl) @ CL + (ph.surf.cD * q[:, None] * dl * dl) @ CD
        psi = x[:, 5]
        c, s = np.cos(psi), np.sin(psi)
        nu_c = np.stack([c * self.cur[0] + s * self.cur[1], -s * self.cur[0] + c * self.cur[1], 0 * psi], -1)
        nu = x[:, [6, 7, 11]]
        f = self.PL.phi(nu - nu_c) @ self.th.T + W[:, [0, 1, 5]] + ph.bias
        nud = f @ self.Minv.T
        r = nu[:, 2]
        nud = nud + np.stack([r * nu_c[:, 1], -r * nu_c[:, 0], 0 * r], -1)
        d = np.zeros_like(x)
        d[:, 0] = c * nu[:, 0] - s * nu[:, 1]
        d[:, 1] = s * nu[:, 0] + c * nu[:, 1]
        d[:, 5] = nu[:, 2]
        d[:, [6, 7, 11]] = nud
        v = ph.vertical
        if v is not None:
            w, p, q = x[:, 8], x[:, 9], x[:, 10]
            d[:, 8] = (-v.d1_w * w - v.d2_w * w * np.abs(w) + v.F_net + W[:, 2]) / v.m_w
            d[:, 9] = (-v.d1_p * p - v.k_p * np.sin(x[:, 3]) + v.L_0 + W[:, 3]) / v.I_p
            d[:, 10] = (-v.d1_q * q - v.k_q * np.sin(x[:, 4]) + v.M_0 + W[:, 4]) / v.I_q
            d[:, 2], d[:, 3], d[:, 4] = w, p, q
            d[:, 2] = np.where((x[:, 2] <= 0) & (d[:, 2] < 0), 0.0, d[:, 2])
        return d

    def run(self, a_hist, dt, P, eta0, nu0):
        B, N, n = a_hist.shape
        K = N - P
        if not self.ok:
            return np.full((B, K + 1, 6), np.nan)
        ph = self.ph
        kd = int(round(ph.delay / dt))
        idx = np.clip(np.arange(N) - kd, 0, N - 1)
        ad = a_hist[:, idx].copy()
        nt = self.n
        lag = np.broadcast_to(np.asarray(ph.thr.lag if ph.thr.lag is not None else 0.05, float), (nt,))
        al = 1.0 - np.exp(-dt / np.maximum(lag, 1e-6))
        st = ad[:, 0, :nt].copy()
        for k in range(N):
            st = st + al * (ad[:, k, :nt] - st)
            ad[:, k, :nt] = st
        x = np.concatenate([np.asarray(eta0, float), np.asarray(nu0, float)], axis=1)
        out = np.empty((B, K + 1, 6))
        out[:, 0] = x[:, :6]
        bad = np.zeros(B, bool)
        with np.errstate(all='ignore'):
            for k in range(K):
                a0 = ad[:, P + k - 1] if P + k >= 1 else ad[:, 0]
                a1 = ad[:, P + k]
                am = 0.5 * (a0 + a1)
                k1 = self._deriv(x, a0)
                k2 = self._deriv(x + 0.5 * dt * k1, am)
                k3 = self._deriv(x + 0.5 * dt * k2, am)
                k4 = self._deriv(x + dt * k3, a1)
                x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                x[:, 2] = np.maximum(x[:, 2], 0.0) if ph.vertical is not None else x[:, 2]
                x[:, 6:9] = np.clip(x[:, 6:9], -5.0, 5.0)
                x[:, 9:] = np.clip(x[:, 9:], -6.0, 6.0)
                bad |= ~np.all(np.isfinite(x), axis=1)
                out[:, k + 1] = x[:, :6]
        out[bad] = np.nan
        return out


_CARD_FNS = {}


class CardRun:
    """A hydroid.model.six.Card free run (disturbance 0, as at prediction time), all windows at once: jax.vmap over
    the product's own functions (six.effective_commands, thrust with the spec's tables, allocation, accel, eta_dot)
    with Heun substeps and the velocity bounds of hydroid.est.pem.simulate. Planar cards fill x, y, yaw (z, roll,
    pitch held at the start values). The jitted function takes theta as an argument, so candidates with the same
    layout share one compile."""

    def __init__(self, card, spec):
        self.card, self.spec = card, spec

    def _fn(self, dt, P, K, ns, n):
        from . import pem as PEM
        from ..model import six as SX
        L = self.card.layout
        key = (tuple(L.names), tuple(L.dofs), dt, P, K, ns, n, id(self.spec))
        if key in _CARD_FNS:
            return _CARD_FNS[key]
        jax, jnp = PEM._jax()
        pos = jnp.asarray(np.array([t.pos for t in self.spec.thrusters], float))
        dirs = jnp.asarray(np.array([t.dir for t in self.spec.thrusters], float))
        db = jnp.asarray(np.array([t.deadband for t in self.spec.thrusters], float))
        tables = SX.thrust_tables(self.spec)
        vb = jnp.asarray(PEM.vbound(L.dofs))
        na = len(L.dofs)
        h = dt / ns
        i_d, i_l = L.sl['logdelay'], L.sl['loglag']

        def one(th, a, e0, n0):
            delay, lag = jnp.exp(th[i_d][0]), jnp.exp(th[i_l][0])
            ae = SX.effective_commands(jnp, a, dt, delay, lag)
            A = SX.allocation(jnp, (pos, dirs), th, L)
            tau = SX.thrust(jnp, L, th, ae, db, tables=tables) @ A.T
            M = SX.mass_matrix(jnp, L, th)
            zb = jnp.zeros(na)

            def f(e, nn, t6):
                _, rpy = SX.pose_full(jnp, L, e)
                return SX.eta_dot(jnp, L, e, nn), SX.accel(jnp, L, th, rpy, nn, t6, zb, M=M)

            def stp(x, t6):
                e, nn = x
                for _ in range(ns):
                    e1, n1 = f(e, nn, t6)
                    e2, n2 = f(e + h * e1, nn + h * n1, t6)
                    e, nn = e + 0.5 * h * (e1 + e2), jnp.clip(nn + 0.5 * h * (n1 + n2), -vb, vb)
                return (e, nn), e
            _, E = jax.lax.scan(stp, (e0, n0), tau[P:P + K])
            return jnp.concatenate([e0[None], E], axis=0)
        fn = jax.jit(jax.vmap(one, in_axes=(None, 0, 0, 0)))
        _CARD_FNS[key] = fn
        return fn

    def run(self, a_hist, dt, P, eta0, nu0):
        from . import pem as PEM
        B, N, _ = a_hist.shape
        K = N - P
        L = self.card.layout
        th = np.asarray(self.card.theta, float)
        n = len(self.spec.thrusters)
        ns = int(PEM.stiff_nsub(L, th, dt, cap=PEM.NSUB_CAP, bucket=True))
        if ns > PEM.NSUB_CAP:
            return np.full((B, K + 1, 6), np.nan)
        dofs = list(L.dofs)
        e0 = np.asarray(eta0, float)[:, dofs]
        n0 = np.asarray(nu0, float)[:, dofs]
        E = np.asarray(self._fn(dt, P, K, ns, n)(th, np.asarray(a_hist[:, :, :n], float), e0, n0))
        out = np.repeat(np.asarray(eta0, float)[:, None, :], K + 1, axis=1)
        out[:, :, dofs] = E
        out[~np.all(np.isfinite(out), axis=(1, 2))] = np.nan
        return out


def runner(c, fit, spec):
    """The batched predictor of candidate ``c``'s fit."""
    if fit is None:
        return None
    if c.kind in ('ee', 'prior'):
        return EERun(fit, len(spec.thrusters))
    return CardRun(fit.card, spec)


class Stack:
    """Weighted mean of the members' free runs (positions linear, yaw as a circular mean); with ``regime`` the
    weights depend on the anchor's |yaw rate|: {'threshold': r, 'low': {name: w}, 'high': {name: w}}."""

    def __init__(self, runs, weights, regime=None):
        self.runs, self.weights, self.regime = runs, weights, regime

    def run(self, a_hist, dt, P, eta0, nu0):
        names = sorted({n for d in ([self.weights] if self.regime is None else
                                    [self.regime['low'], self.regime['high']]) for n in d})
        etas = {n: self.runs[n].run(a_hist, dt, P, eta0, nu0) for n in names}
        B = a_hist.shape[0]
        if self.regime is None:
            W = np.array([[self.weights.get(n, 0.0) for n in names]] * B)
        else:
            hi = np.abs(np.asarray(nu0, float)[:, 5]) > self.regime['threshold']
            wl = np.array([self.regime['low'].get(n, 0.0) for n in names])
            wh = np.array([self.regime['high'].get(n, 0.0) for n in names])
            W = np.where(hi[:, None], wh[None], wl[None])
        return combine([etas[n] for n in names], W)


def combine(etas, W):
    """Weighted mean of free runs (B, K+1, 6) with per-anchor weights W (B, C); yaw/roll/pitch circular."""
    E = np.stack(etas, axis=1)                                      # (B, C, K+1, 6)
    Wn = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    w4 = Wn[:, :, None, None]
    out = np.sum(w4 * E, axis=1)
    for j in (3, 4, 5):
        out[..., j] = np.arctan2(np.sum(w4[..., 0] * np.sin(E[..., j]), axis=1),
                                 np.sum(w4[..., 0] * np.cos(E[..., j]), axis=1))
        out[..., j] = E[:, 0, :, j] + ((out[..., j] - E[:, 0, :, j] + np.pi) % (2 * np.pi) - np.pi)
    return out


# ============================================================================================ fitting
def fit_ee(c, log, spec, labels, actuator='auto'):
    from . import dataset as D, fit as F
    ds = D.build(log, labels=with_weights(labels, c.weights))
    kw = dict(actuator=actuator, speed_terms=c.speed, prior='learned' if c.prior == 'learned' else None,
              current=np.zeros(2) if c.current == 'off' else 'auto')
    if c.prior == 'pinned':
        with pinned_dynamics():
            return F.fit(ds, spec, **kw)
    return F.fit(ds, spec, **kw)


def fit_pem(c, log, spec, labels, start, maxiter=200, ctx=None, cap=None, extra=None):
    """PEM on the usable stretches of ``labels`` (the api.fit_pem settings: odometry pose, IMU, multi-step h,
    label weights, the most excited <= PEM_MAX_S s)."""
    from .. import api as A
    from . import pem as PEM
    lab = with_weights(labels, c.weights)
    segs = lab.segments(min_s=A.PEM_MIN_SEG_S)
    tot = sum(b - a for a, b in segs)
    if tot < A.PEM_MIN_TOTAL_S:
        raise ValueError(f'only {tot:.0f} s of usable stretches')
    segs = A.pick_segments(log, segs, cap or A.PEM_MAX_S, min_s=A.PEM_MIN_SEG_S)
    kw = dict(pose_stream='odom', r_imu=np.zeros(3), theta0=start, maxiter=maxiter, multistep=dict(h=c.h),
              weight=lab.weight_at, yaw_bias=c.yaw_bias, card_kw=dict(speed_terms=c.speed), imu_level=c.level)
    if c.prior == 'learned':
        kw['prior'] = 'learned'
    kw.update(extra or {})
    fp = PEM.fit(log, spec, segs, **kw)
    fp.card.info['segments'] = [(round(a, 2), round(b, 2)) for a, b in segs]
    return fp


def _pem_failed(fp):
    if fp is None:
        return True
    w = fp.card.info.get('warnings') or []
    return any('FALLBACK' in x for x in w) or not np.all(np.isfinite(fp.card.theta))


def fit_all(cands, log, spec, labels, ee=None, actuator='auto', warm=None, maxiter=200, ctx=None, budget_s=None,
            say=None, extra=None, theta0=None, cap=None):
    """Fit ``cands`` in dependency order (a candidate warm-starts from its ``warm`` candidate's fit in ``warm``
    (split fits when refitting on all data) or this round's fits; PEM roots from the EE fit). Returns
    ({name: fit or None}, {name: seconds}, {name: error})."""
    fits, secs, errs = {}, {}, {}
    T0 = time.time()
    order = sorted(cands, key=lambda c: (c.kind == 'pem', c.warm is not None))
    ee_fit = ee
    for c in order:
        if budget_s is not None and time.time() - T0 > budget_s:
            errs[c.name] = f'skipped: over the {budget_s:g} s budget'
            fits[c.name] = None
            continue
        t = time.time()
        try:
            if c.kind == 'prior':
                f = fit_prior(c, spec)
            elif c.kind == 'ee':
                f = fit_ee(c, log, spec, labels, actuator=actuator)
                if c.name == 'ee':
                    ee_fit = f
            else:
                start = None
                if warm is not None and warm.get(c.name) is not None:
                    start = warm[c.name]
                elif c.warm is not None and fits.get(c.warm) is not None:
                    start = fits[c.warm]
                    if BY_NAME[c.warm].kind == 'ee':
                        start = start.physical() if getattr(start, 'actuator', '') == 'thrusters' else None
                if start is None and theta0 is not None:
                    start = theta0
                if start is None:
                    e = ee_fit if ee_fit is not None else fits.get('ee')
                    start = e.physical() if e is not None and getattr(e, 'actuator', '') == 'thrusters' else None
                f = fit_pem(c, log, spec, labels, start, maxiter=maxiter, ctx=ctx, extra=extra, cap=cap)
                if _pem_failed(f):
                    errs[c.name] = 'fell back to its start / non-finite'
            fits[c.name] = f
        except Exception as e:      # a candidate that cannot be fitted is out of the running; say why
            fits[c.name] = None
            errs[c.name] = f'{type(e).__name__}: {e}'[:300]
        secs[c.name] = round(time.time() - t, 2)
        if say:
            say(f'  {c.name}: {secs[c.name]:.1f} s {errs.get(c.name, "")}')
    return fits, secs, errs


# ============================================================================================ choosing
def stack_weights(P, y, ridge=1e-3):
    """Non-negative weights summing to one minimising sum ||P w - y||^2 (P: (B, C, d) candidate end points, y: (B,
    d)); a small ridge toward equal weights. NNLS with the sum constraint as a heavy row."""
    from scipy.optimize import nnls
    B, C, d = P.shape
    A = P.transpose(0, 2, 1).reshape(B * d, C)
    b = y.reshape(B * d)
    sc = max(float(np.sqrt(np.mean(b ** 2))), 1e-6)
    lam = 1e3 * sc * np.sqrt(B * d)
    A2 = np.vstack([A, lam * np.ones((1, C)), np.sqrt(ridge) * sc * np.sqrt(B) * np.eye(C)])
    b2 = np.concatenate([b, [lam], np.sqrt(ridge) * sc * np.sqrt(B) * np.full(C, 1.0 / C)])
    w, _ = nnls(A2, b2)
    w = np.maximum(w, 0)
    return w / max(w.sum(), 1e-12)


def _stack_err(P, y, w):
    return np.sqrt(np.sum((np.einsum('bcd,c->bd', P, w) - y) ** 2, axis=1))


def _shrunk(w, names, default, shrink):
    """Stack weights shrunk toward the default candidate (all weight on it); members below STACK_MIN_W dropped."""
    w = np.asarray(w, float)
    if default in names and shrink > 0:
        w0 = np.array([1.0 if n == default else 0.0 for n in names])
        w = (1 - shrink) * w + shrink * w0
    w = np.where(w < STACK_MIN_W, 0.0, w)
    return w / max(w.sum(), 1e-12)


SHRINK_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
SHRINK_TOL = 0.01


def _cv_shrink(names, E, Pend, y, blocks, default):
    """The shrink toward the default chosen by leave-one-block-out on the held-back anchors: the largest value in
    SHRINK_GRID whose CV error is within SHRINK_TOL of the best (prefer the incumbent when the data do not
    separate them). STACK_SHRINK when there are fewer than 3 blocks or no default."""
    ok = np.all(np.isfinite(E), axis=0)
    gn = [names[i] for i in range(len(names)) if ok[i]]
    ub = np.unique(blocks)
    if default not in gn or len(ub) < 3:
        return STACK_SHRINK
    Pg = Pend[:, ok]
    cv = []
    for lam in SHRINK_GRID:
        e = []
        for b in ub:
            tr, te = blocks != b, blocks == b
            w = _shrunk(stack_weights(Pg[tr], y[tr]), gn, default, lam)
            e.append(_stack_err(Pg[te], y[te], w))
        cv.append(float(np.mean(np.concatenate(e))))
    best = min(cv)
    return max(lam for lam, c in zip(SHRINK_GRID, cv) if c <= best * (1 + SHRINK_TOL))


def _paired_ci(diffs, level=None, n_boot=None, seed=0):
    """Block-bootstrap interval of the mean of per-anchor differences; ``diffs``: one array per held-back block (the
    anchors of a block share a fit residual, so blocks are the resampling unit)."""
    level = EVIDENCE_LEVEL if level is None else level
    n_boot = EVIDENCE_BOOT if n_boot is None else n_boot
    rng = np.random.default_rng(seed)
    k = len(diffs)
    sums = np.array([float(np.sum(d)) for d in diffs])
    cnts = np.array([len(d) for d in diffs], float)
    idx = rng.integers(0, k, size=(n_boot, k))
    means = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1.0)
    a = (1.0 - level) / 2.0
    return float(np.quantile(means, a)), float(np.quantile(means, 1.0 - a))


def choose(names, E, Pend, y, blocks, r0, sub, r_thr=None, stack=True, regime=True, margin=CV_MARGIN, default=None,
           shrink=None, guard=None, evidence=None):
    """From held-out errors: the stacked combination of the candidates' predictions (non-negative weights summing
    to one, fitted to the held-back end points) shrunk toward the ``default`` candidate by ``shrink`` (STACK_SHRINK),
    optionally one such stack per yaw-rate regime when that beats the single stack by ``margin`` in leave-one-block-
    out. ``stack=False``: the plain best candidate. ``E`` (B, C) position errors at the horizon (NaN: failed),
    ``Pend`` (B, C, d) end positions, ``y`` (B, d) measured. Returns dict(mode, winner, weights, regime, cv, why)."""
    shrink = STACK_SHRINK if shrink is None else shrink
    guard = CV_GUARD if guard is None else guard
    evidence = EVIDENCE_GUARD if evidence is None else evidence
    if isinstance(shrink, str) and shrink == 'cv':
        shrink = _cv_shrink(names, E, Pend, y, blocks, default)
    ok = np.all(np.isfinite(E), axis=0)                    # candidates that predicted every anchor
    good = [i for i in range(len(names)) if ok[i]]
    if not good:
        return dict(mode='none', winner=None, weights={}, regime=None, cv={}, why='no candidate predicted the '
                    'held-back anchors')
    gn = [names[i] for i in good]
    dflt = default if default in gn else None
    mean = np.nanmean(E[:, good], axis=0)
    jb = int(np.argmin(mean))
    out = dict(mode='select', winner=gn[jb], weights={gn[jb]: 1.0}, regime=None, cv={})
    if not stack:
        out['why'] = f'lowest held-out {HORIZON:g} s error'
        return out
    Pg, Eg = Pend[:, good], E[:, good]
    hi = r0 > r_thr if r_thr is not None else np.zeros(len(r0), bool)
    use_reg = regime and r_thr is not None and min(hi.sum(), (~hi).sum()) >= REGIME_MIN
    ub = np.unique(blocks)
    if len(ub) >= 3:
        cv_sel, cv_stk, cv_reg, cv_def = [], [], [], []
        d_stk, d_reg = [], []                                   # per block: stack (regime) - default, per anchor
        for b in ub:
            tr, te = blocks != b, blocks == b
            j = int(np.argmin(np.nanmean(Eg[tr], axis=0)))
            cv_sel.append(Eg[te, j])
            if dflt is not None:
                cv_def.append(Eg[te, gn.index(dflt)])
            w = _shrunk(stack_weights(Pg[tr], y[tr]), gn, dflt, shrink)
            cv_stk.append(_stack_err(Pg[te], y[te], w))
            if dflt is not None:
                d_stk.append(cv_stk[-1] - cv_def[-1])
            if use_reg:
                e = np.empty(te.sum())
                for flag in (False, True):
                    m_tr, m_te = tr & (hi == flag), (hi == flag)[te]
                    wr = _shrunk(stack_weights(Pg[m_tr], y[m_tr]), gn, dflt, shrink) if m_tr.sum() >= 3 else w
                    e[m_te] = _stack_err(Pg[te][m_te], y[te][m_te], wr)
                cv_reg.append(e)
                if dflt is not None:
                    d_reg.append(e - cv_def[-1])
        out['cv'] = dict(select=round(float(np.mean(np.concatenate(cv_sel))), 4),
                         stack=round(float(np.mean(np.concatenate(cv_stk))), 4))
        if cv_def:
            out['cv']['default'] = round(float(np.mean(np.concatenate(cv_def))), 4)
        if use_reg:
            out['cv']['regime'] = round(float(np.mean(np.concatenate(cv_reg))), 4)
    else:
        use_reg = False
    if (guard and dflt is not None and 'default' in out['cv']
            and out['cv']['default'] <= min(out['cv']['stack'], out['cv'].get('regime', np.inf))):
        out.update(mode='select', winner=dflt, weights={dflt: 1.0},
                   why=f'the default {dflt}: in leave-one-block-out no stack beats it {out["cv"]}')
        return out
    if evidence and dflt is not None:
        n_anch = int(np.sum(np.isfinite(Eg).all(axis=1)))
        if n_anch < EVIDENCE_MIN_ANCHORS or len(ub) < 3:
            out.update(mode='select', winner=dflt, weights={dflt: 1.0}, evidence=dict(anchors=n_anch, blocks=len(ub)),
                       why=f'the default {dflt}: {n_anch} held-back anchors in {len(ub)} blocks are too few to '
                           f'choose (< {EVIDENCE_MIN_ANCHORS} anchors or < 3 blocks)')
            return out
        use_r = use_reg and out['cv']['regime'] < out['cv']['stack'] * (1 - margin)
        ci_lo, ci_hi = _paired_ci(d_reg if use_r else d_stk)
        out['evidence'] = dict(anchors=n_anch, blocks=len(ub), diff_ci=[round(ci_lo, 4), round(ci_hi, 4)],
                               level=EVIDENCE_LEVEL, vs=dflt, of='regime' if use_r else 'stack')
        if EVIDENCE_LEVEL > 0 and ci_hi >= 0.0:
            out.update(mode='select', winner=dflt, weights={dflt: 1.0},
                       why=f'the default {dflt}: the held-back evidence cannot separate the '
                           f'{"per-regime " if use_r else ""}stack from it (leave-one-block-out paired difference '
                           f'{EVIDENCE_LEVEL:.0%} interval [{ci_lo:+.3f}, {ci_hi:+.3f}] m includes 0; '
                           f'{n_anch} anchors)')
            return out
    w = _shrunk(stack_weights(Pg, y), gn, dflt, shrink)
    weights = {gn[i]: round(float(w[i]), 4) for i in range(len(gn)) if w[i] > 0}
    out.update(mode='stack', weights=weights, winner=max(weights, key=weights.get))
    out['why'] = (f'stack of the held-back predictions shrunk {shrink:.0%} toward {dflt or "(no default)"}'
                  + (f'; leave-one-block-out {out["cv"]}' if out['cv'] else ''))
    if use_reg and out['cv']['regime'] < out['cv']['stack'] * (1 - margin):
        reg = {}
        for flag, key in ((False, 'low'), (True, 'high')):
            wr = _shrunk(stack_weights(Pg[hi == flag], y[hi == flag]), gn, dflt, shrink)
            reg[key] = {gn[i]: round(float(wr[i]), 4) for i in range(len(gn)) if wr[i] > 0}
        reg.update(feature='abs_r0', threshold=round(float(r_thr), 4))
        allw = {}
        for key in ('low', 'high'):
            for n, v in reg[key].items():
                allw[n] = allw.get(n, 0.0) + 0.5 * v
        out.update(mode='regime', regime=reg, weights={n: round(v, 4) for n, v in allw.items()},
                   winner=max(allw, key=allw.get))
        out['why'] = (f'one shrunk stack per yaw-rate regime (|r0| > {r_thr:.2f} rad/s): leave-one-block-out '
                      f'{out["cv"]["regime"]:.3f} vs single stack {out["cv"]["stack"]:.3f}')
    return out


def regime_threshold(log, labels):
    """REGIME_R x the 90th percentile of |yaw rate| over the usable data (>= 0.1 rad/s)."""
    od = log['odom']
    if 'ang' not in od.data:
        return None
    r = np.abs(np.asarray(od['ang'], float)[:, 2])
    ok = labels.label_at(od.t) <= 1
    if ok.sum() < 50:
        return None
    return max(0.1, REGIME_R * float(np.nanpercentile(r[ok], 90)))


# ============================================================================================ the selection
@dataclass
class Selection:
    mode: str                                   # select | stack | regime | none (verification not possible)
    winner: str = None
    weights: dict = field(default_factory=dict)
    regime: dict = None
    scores: dict = field(default_factory=dict)  # name -> held-out metrics (split fits)
    fits: dict = field(default_factory=dict)    # name -> fit on all data (winner / members; all with refit='all')
    split_fits: dict = field(default_factory=dict)
    cands: list = field(default_factory=list)
    info: dict = field(default_factory=dict)
    held: object = None                         # Windows
    held_pred: dict = field(default_factory=dict)   # name -> (B, 4) end points at HORIZON (split fits)

    def members(self):
        if self.regime is not None:
            return sorted(set(self.regime['low']) | set(self.regime['high']))
        return sorted(self.weights)

    def predictor(self, spec, fits=None):
        """The selection's predictor on the refitted (all-data) fits (or ``fits``)."""
        fits = fits or self.fits
        runs = {n: runner(BY_NAME[n], fits.get(n), spec) for n in self.members()}
        if not runs or any(r is None for r in runs.values()):
            return None
        if self.mode in ('select', 'none') or len(runs) == 1:
            return runs[self.members()[0]]
        return Stack(runs, self.weights, self.regime if self.mode == 'regime' else None)


def verify(log, spec, labels=None, ee=None, cands=None, actuator='auto', hold_frac=HOLD_FRAC, block_s=BLOCK_S,
           stack=True, regime=True, refit='winner', maxiter=200, budget_s=None, ctx=None, say=None,
           allow_6dof=False, extra=None, theta0=None, default=None):
    """In-session verification. ``cands``: Candidates (default ``available``); ``ee``: the product's EE fit on all
    data (reused as the 'ee' candidate's refit when its settings match). ``refit``: 'winner' (the chosen candidate
    or the stack's members), 'all' (every candidate: the bench) or 'none'. ``budget_s``: candidate fits stop once
    the split round has used this much wall time (the rest are recorded as skipped). ``theta0``: a previous PEM card
    (watch mode): PEM candidates without a fitted parent start from it, on at most api.PEM_WARM_MAX_S s of data (the
    poolside refit). Returns a Selection."""
    from .. import api as A
    cap = A.PEM_WARM_MAX_S if theta0 is not None else None
    T0 = time.time()
    labels = _labels_or_flat(log, labels)
    cands = list(cands) if cands is not None else available(spec, log, allow_6dof=allow_6dof)
    # a PEM candidate whose warm-start parent is not in the set starts from the EE fit (fitted for that if needed)
    names = {c.name for c in cands}
    need = list(cands)
    if any(c.kind == 'pem' for c in need) and 'ee' not in names:
        need.append(BY_NAME['ee'])
    info = dict(candidates={c.name: c.describe() for c in cands}, hold_frac=hold_frac, block_s=block_s,
                horizon_s=HORIZON)
    hold = split(log, labels, hold_frac, block_s)
    sub = bool(spec.submerged) and 'odom' in log and np.ptp(np.asarray(log['odom']['pos'], float)[:, 2]) > 1e-6
    w = windows(log, labels, hold, sub) if hold else None
    if w is None or len(w) < MIN_ANCHORS:
        info.update(mode='none', why=f'only {0 if w is None else len(w)} held-back anchors (need {MIN_ANCHORS}): '
                    f'the session is too short to verify; the rules decide')
        return Selection('none', cands=cands, info=info, held=w)
    info['held_back'] = [(round(a, 1), round(b, 1)) for a, b in hold]
    info['anchors'] = int(len(w))
    lab_fit = mask_labels(labels, hold)
    t = time.time()
    split_fits, secs, errs = fit_all(need, log, spec, lab_fit, ee=None, actuator=actuator, maxiter=maxiter, ctx=ctx,
                                     budget_s=budget_s, say=say, extra=extra, theta0=theta0, cap=cap)
    t_split = time.time() - t
    # ---- held-out scores
    cn = [c.name for c in cands]
    E = np.full((len(w), len(cn)), np.nan)
    Pend = np.full((len(w), len(cn), 3 if sub else 2), np.nan)
    scores, held_pred = {}, {}
    y = w.y[HORIZON][:, :3] if sub else w.y[HORIZON][:, :2]
    t = time.time()
    for j, c in enumerate(cands):
        f = split_fits.get(c.name)
        if f is None or c.name in errs:
            scores[c.name] = dict(error=errs.get(c.name, 'no fit'))
            continue
        try:
            eta = runner(c, f, spec).run(w.a, w.dt, w.P, w.eta0, w.nu0)
        except Exception as e:
            scores[c.name] = dict(error=f'predict: {type(e).__name__}: {e}'[:300])
            continue
        er = errors(eta, w)
        ep = end_points(eta, w)
        held_pred[c.name] = ep
        E[:, j] = er[HORIZON]['pos']
        Pend[:, j] = ep[:, :Pend.shape[2]]
        scores[c.name] = {f'pos{h:g}': round(float(np.nanmean(er[h]['pos'])), 4) for h in HORIZONS}
        scores[c.name].update({f'yaw{h:g}': round(float(np.nanmean(er[h]['yaw'])), 4) for h in HORIZONS})
        scores[c.name]['fit_s'] = secs.get(c.name)
        scores[c.name]['failed_anchors'] = int(np.sum(~np.isfinite(E[:, j])))
    t_score = time.time() - t
    r_thr = regime_threshold(log, labels) if regime else None
    # rows where any measured target is missing are dropped from the choice
    rows = np.all(np.isfinite(y), axis=1)
    if default is None:
        ok = {n for j, n in enumerate(cn) if np.isfinite(E[rows, j]).any()}
        tgt = (SHRINK_TARGET or {}).get('submerged' if spec.submerged else 'surface')
        default = tgt if tgt in ok else (RULES if (not spec.submerged and RULES in ok) else 'ee')
    ch = choose(cn, E[rows], Pend[rows], y[rows], w.block[rows], w.r0[rows], sub, r_thr=r_thr, stack=stack,
                regime=regime, default=default)
    info['default'] = default
    sel = Selection(ch['mode'], ch['winner'], ch['weights'], ch['regime'], scores, {}, split_fits, cands, info, w,
                    held_pred)
    # ---- refit on all data
    t = time.time()
    if refit != 'none' and ch['winner'] is not None:
        todo = cands if refit == 'all' else [BY_NAME[n] for n in sel.members()]
        warm = {c.name: split_fits.get(c.name) for c in todo if c.kind == 'pem'}
        if any(c.kind == 'pem' for c in todo) and not any(c.name == 'ee' for c in todo):
            todo = [BY_NAME['ee']] + list(todo)
        fits, rsecs, rerrs = fit_all(todo, log, spec, labels, ee=ee, actuator=actuator, warm=warm, maxiter=maxiter,
                                     ctx=ctx, say=say, extra=extra, cap=cap)
        sel.fits = fits
        info['refit_s'] = rsecs
        info['refit_errors'] = rerrs
        for n in sel.members():
            if fits.get(n) is None or n in rerrs:
                # the refit failed: the split fit stands (fitted on less data, but verified)
                fits[n] = split_fits.get(n)
                info.setdefault('notes', []).append(f'{n}: refit on all data failed ({rerrs.get(n)}); split fit kept')
    t_refit = time.time() - t
    info.update(mode=ch['mode'], winner=ch['winner'], weights=ch['weights'], regime=ch['regime'], cv=ch['cv'],
                regime_threshold=None if r_thr is None else round(float(r_thr), 4),
                why=ch.get('why', ''), scores=scores, errors=errs,
                seconds=dict(split_fits=round(t_split, 1), score=round(t_score, 1), refit=round(t_refit, 1),
                             total=round(time.time() - T0, 1), per_candidate=secs))
    return sel


# ============================================================================================ context + proposal
def context(log, spec, labels=None, ee=None):
    """Context features (no truth): the vehicle description and a summary of the data. Floats, NaN where unknown."""
    f = {}
    sub = bool(spec.submerged)
    f['submerged'] = float(sub)
    n = len(spec.thrusters)
    f['n_thr'] = float(n)
    f['log_mass'] = math.log(max(float(spec.mass), 1e-3))
    pos = np.array([t.pos for t in spec.thrusters], float)
    dirs = np.array([t.dir for t in spec.thrusters], float)
    L = float(np.ptp(pos[:, 0])) if n > 1 else 0.3
    f['length'] = max(L, 0.1)
    I = np.asarray(spec.inertia, float)
    f['log_izz_ml2'] = math.log(max(float(I[2, 2]), 1e-6) / (float(spec.mass) * f['length'] ** 2))
    A = spec.allocation()
    k = np.array([0.5 * (t.kf + t.kr) for t in spec.thrusters])
    auth = np.abs(A) @ k + 1e-9
    f['auth_sway_surge'] = float(auth[1] / auth[0])
    f['auth_yaw_surgeL'] = float(auth[5] / (auth[0] * f['length']))
    f['log_accel_surge'] = math.log(float(auth[0]) / float(spec.mass) + 1e-6)
    f['kr_kf'] = float(np.mean([t.kr / max(t.kf, 1e-6) for t in spec.thrusters]))
    f['deadband'] = float(np.mean([t.deadband for t in spec.thrusters]))
    f['surfaces'] = float(bool(getattr(spec, 'surfaces', None)))
    f['vertical_thr'] = float(np.sum(np.abs(dirs[:, 2]) > 0.5))
    labels = _labels_or_flat(log, labels)
    s = labels.seconds()
    tot = max(sum(s.values()), 1e-9)
    f['duration'] = tot
    for kk in ('trusted', 'degraded', 'suspect', 'invalid'):
        f[f'frac_{kk}'] = s[kk] / tot
    od = log['odom']
    ok = labels.label_at(od.t) <= 1
    lin = np.asarray(od['lin'], float) if 'lin' in od.data else np.full((len(od.t), 3), np.nan)
    ang = np.asarray(od['ang'], float) if 'ang' in od.data else np.full((len(od.t), 3), np.nan)
    for j, nm in ((0, 'u'), (1, 'v')):
        f[f'p95_{nm}'] = float(np.nanpercentile(np.abs(lin[ok, j]), 95)) if ok.any() else np.nan
    f['p95_r'] = float(np.nanpercentile(np.abs(ang[ok, 2]), 95)) if ok.any() else np.nan
    f['p95_u_L'] = f['p95_u'] / f['length']
    f['frac_spin'] = float(np.nanmean(np.abs(ang[ok, 2]) > 0.5)) if ok.any() else np.nan
    if sub:
        z = np.asarray(od['pos'], float)[ok, 2]
        f['depth_span'] = float(np.ptp(z)) if len(z) else np.nan
    else:
        f['depth_span'] = 0.0
    f['odom_hz'] = float((len(od.t) - 1) / max(od.t[-1] - od.t[0], 1e-6))
    # excitation per body axis: commanded wrench (description allocation, a|a| thrust) normalised by authority
    if 'thrusters' in log:
        th = log['thrusters']
        a = np.nan_to_num(np.asarray(th['a'], float).reshape(len(th.t), -1))[:, :n]
        okc = labels.label_at(th.t) <= 1
        T = np.where(a >= 0, a * np.abs(a) * np.array([t.kf for t in spec.thrusters]),
                     a * np.abs(a) * np.array([t.kr for t in spec.thrusters]))
        wr = (T @ A.T) / auth
        for j, nm in ((0, 'X'), (1, 'Y'), (5, 'N'), (2, 'Z')):
            f[f'exc_{nm}'] = float(np.std(wr[okc, j])) if okc.sum() > 10 else np.nan
        if okc.sum() > 10:
            C = np.corrcoef(wr[okc][:, [0, 1, 5]].T)
            f['cmd_corr_max'] = float(np.nanmax(np.abs(C[np.triu_indices(3, 1)])))
            f['cmd_active'] = float(np.mean(np.any(np.abs(a[okc]) > 0.05, axis=1)))
        else:
            f['cmd_corr_max'] = f['cmd_active'] = np.nan
    f['has_imu'] = float('imu' in log)
    f['has_acc'] = float('imu' in log and 'acc' in log['imu'].data)
    chk = labels.meta.get('checks', {}) if labels.meta else {}
    hd = chk.get('heading') or {}
    f['heading_offset'] = abs(float(hd.get('offset_deg', 0.0) or 0.0))
    f['heading_spread'] = float(hd.get('spread_deg', np.nan) or np.nan) if hd else np.nan
    reg = chk.get('regression') or {}
    f['qual_r2'] = float(reg.get('r2', np.nan)) if reg else np.nan
    try:
        from ..check import kinematic as KC
        tl = KC.imu_tilt(log)
        f['imu_tilt_deg'] = float(tl['deg']) if tl else np.nan
    except Exception:
        f['imu_tilt_deg'] = np.nan
    if ee is not None:
        try:
            ph = ee.physical()
            nom = None
            from ..model.physical import nominal
            nom = nominal(spec)
            f['ee_m_ratio'] = math.log(max(float(ph.M[0, 0]), 1e-6) / max(float(nom.M[0, 0]), 1e-6))
            f['ee_delay'] = float(ee.delay)
            sig = getattr(ee.sol, 'sigma', {}) or {}
            f['ee_sigma_mean'] = float(np.mean([float(np.mean(v)) for v in sig.values()])) if sig else np.nan
        except Exception:
            pass
    return {kk: float(v) if v is not None else np.nan for kk, v in f.items()}


FEATURES = ('submerged', 'n_thr', 'log_mass', 'length', 'log_izz_ml2', 'auth_sway_surge', 'auth_yaw_surgeL',
            'log_accel_surge', 'kr_kf', 'deadband', 'surfaces', 'vertical_thr', 'duration', 'frac_trusted',
            'frac_degraded', 'frac_suspect', 'frac_invalid', 'p95_u', 'p95_v', 'p95_r', 'p95_u_L', 'frac_spin',
            'depth_span', 'odom_hz', 'exc_X', 'exc_Y', 'exc_N', 'exc_Z', 'cmd_corr_max', 'cmd_active', 'has_imu',
            'has_acc', 'heading_offset', 'heading_spread', 'qual_r2', 'imu_tilt_deg', 'ee_m_ratio', 'ee_delay',
            'ee_sigma_mean', 'ho_ee', 'ho_ee_yaw', 'ho_rel_ee_speed', 'ho_rel_ee_flat', 'ho_rel_ee_nocur',
            'ho_rel_ee_learned', 'ho_ee_over_motion')
VERIFY_SET = ('ee', 'ee_speed', 'ee_flat', 'ee_nocur', 'ee_learned', 'pem6', 'pem6_noyb')
# select='verify' (the poolside set; offline logs use 'verify_all'). Chosen 12-07 ~02:35Z before any look at configs
# >= 41000, on dev configs 40000-40999, the indep dev tier and PX4 public (prior role). Surface, mean log vs rules
# (W/L),
# median single-core wall: gen dev n=260 EE+pem6 -0.098 (178/25) 403 s, + pem6_noyb -0.101 (177/23) 452 s, all 14
# -0.098 (178/39) 1403 s, rules 286 s; indep n=62 -0.104 / -0.108 / -0.102; PX4 boats n=29 +0.016 (10/9) 294 s / -0.010
# (13/10) 375 s / -0.041 (14/7) 1177 s, rules 193 s. Adding pem6_learned reaches the all-14 PX4 number (-0.042) but
# doubles the wall time (870 s), too slow for poolside. Submerged: EE variants only (identical across sets).
EE_FIRST = ('ee', 'ee_speed', 'ee_flat', 'ee_nocur', 'ee_learned')


def holdout_features(scores, w=None):
    """Context from the cheap first stage: the EE candidates' held-back scores (seconds to get), as features for the
    proposal that decides which PEM candidates are worth fitting. ``scores``: Selection.scores; ``w``: the Windows
    (for the motion scale: mean measured displacement over the horizon)."""
    f = {}
    e = scores.get('ee', {}).get('pos10')
    if e is None:
        return f
    f['ho_ee'] = float(e)
    f['ho_ee_yaw'] = float(scores['ee'].get('yaw10', np.nan))
    for n in EE_FIRST[1:]:
        v = scores.get(n, {}).get('pos10')
        if v is not None and e > 0:
            f[f'ho_rel_{n}'] = math.log(max(float(v), 1e-6) / float(e))
    if w is not None and len(w):
        d = np.linalg.norm(w.y[HORIZON][:, :2] - w.eta0[:, :2], axis=1)
        f['ho_ee_over_motion'] = float(e) / max(float(np.nanmean(d)), 1e-3)
    return f
PROPOSAL_PATH = Path(__file__).with_name('select_proposal.json')


class Proposal:
    """Learned ranking of candidates from context: per candidate, a boosted tree ensemble (trained by bench/select.py
    on generated sessions, exported as plain arrays) predicting the candidate's log held-out error relative to the
    session mean. No sklearn at run time."""

    def __init__(self, model):
        self.m = model
        self.features = list(model['features'])

    @classmethod
    def load(cls, path=None):
        p = Path(path) if path else PROPOSAL_PATH
        if not p.exists():
            return None
        return cls(json.loads(p.read_text()))

    def _x(self, ctx):
        x = np.array([float(ctx.get(k, np.nan)) for k in self.features])
        fill = np.asarray(self.m['fill'], float)
        return np.where(np.isfinite(x), x, fill)

    @staticmethod
    def _tree(t, x):
        i = 0
        left, right, feat, thr, val = t['l'], t['r'], t['f'], t['t'], t['v']
        while left[i] != -1:
            i = left[i] if x[feat[i]] <= thr[i] else right[i]
        return val[i]

    def predict(self, ctx, names=None):
        x = self._x(ctx)
        out = {}
        for nm, g in self.m['models'].items():
            if names is not None and nm not in names:
                continue
            out[nm] = float(g['init'] + g['lr'] * sum(self._tree(t, x) for t in g['trees']))
        return out

    def rank(self, ctx, cands):
        p = self.predict(ctx, [c.name for c in cands])
        known = [c for c in cands if c.name in p]
        unknown = [c for c in cands if c.name not in p]
        return sorted(known, key=lambda c: p[c.name]) + unknown, p


def propose(ctx, cands, k=2, proposal=None, always=EE_FIRST):
    """The top-k PEM candidates by the learned proposal, plus ``always`` (the EE candidates: seconds each, and their
    held-back scores are the proposal's inputs). Returns (cands, info)."""
    prop = proposal or Proposal.load()
    if prop is None:
        return list(cands), dict(proposal='none (no trained model): all candidates')
    ranked, pred = prop.rank(ctx, [c for c in cands if c.name not in always and c.kind != 'prior'])
    top = ranked[:k] + [c for c in cands if c.kind == 'prior']        # unfitted priors cost nothing: always in
    for nm in always:
        c = BY_NAME.get(nm)
        if c is not None and c in cands and c not in top:
            top.append(c)
    return top, dict(proposal='learned', predicted={k_: round(v, 4) for k_, v in pred.items()},
                     kept=[c.name for c in top], k=k)


def identify_select(log, spec, labels, ee, mode='verify', actuator='auto', k=2, budget_s=None, say=None, cands=None,
                    allow_6dof=None, **kw):
    """api.identify's hook: verification over VERIFY_SET ('verify': the EE variants and the rules' model), over every
    candidate ('verify_all') or over the learned proposal's top-k ('learned'). ``cands``: candidate names to
    consider (default: as the mode says, of those the vehicle supports). Returns the Selection (``info``
    is the card's 'selection' section, with the proposal's ranking when used)."""
    if allow_6dof is None:          # offline logs ('verify_all'): a submerged vehicle's 6-DOF PEM candidates too
        allow_6dof = mode == 'verify_all'         # (minutes per fit; a failed or diverged fit drops out)
    if cands is None:
        cands = available(spec, log, allow_6dof=allow_6dof)
        if mode == 'verify':                      # the cheap set: EE variants + the rules' model (the shrink target)
            cands = [c for c in cands if c.name in VERIFY_SET or c.kind == 'prior'] or cands
    else:
        cands = [BY_NAME[c] if isinstance(c, str) else c for c in cands]
    pinfo = {}
    if mode == 'learned':
        ctx = context(log, spec, labels, ee)
        first = [c for c in cands if c.name in EE_FIRST]
        if len(first) < len(cands):
            s1 = verify(log, spec, labels, ee=ee, cands=first, actuator=actuator, refit='none', **kw)
            ctx.update(holdout_features(s1.scores, s1.held))
            cands, pinfo = propose(ctx, cands, k=k, always=EE_FIRST + (RULES,))   # the default is the shrink target
    sel = verify(log, spec, labels, ee=ee, cands=cands, actuator=actuator, budget_s=budget_s, say=say,
                 allow_6dof=allow_6dof, **kw)
    sel.info.update(pinfo)
    sel.info['select'] = mode
    return sel
