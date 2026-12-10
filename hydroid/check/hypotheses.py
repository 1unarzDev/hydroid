"""Which setup error explains each channel's measured effect column? A Bayesian hypothesis test against the
description's allocation (in the spirit of the GLRT of Panetsos & Kyriakopoulos, IROS 2026, with the column
estimate of Doniec, Detweiler & Rus, ISER 2010).

The description predicts channel j's column as b_j = D A_j g_j: A_j the described allocation column (direction and
lever arm), D the inverse effective inertia (per body row 1/M_eff, mass + added mass, plus bounded sway-yaw, surge-pitch
and sway-roll couplings; unknown, but shared by all channels, so it cannot hide one channel's fault), g_j a gain (1 = as described, after normalising each group of thrusters that share body rows to a
median of 1, which removes the common installed-thrust factor and battery level).

Per channel, hypotheses (direction x gain range), each with a marginal likelihood (Gaussian column error, gain
integrated analytically over its range, direction averaged over a grid):

  ok           described direction (within a 3 deg assembly cone), gain in [0.85, 1.6]
  derated      described direction, gain in [0.15, 0.85]
  dead         gain in [-0.12, 0.12]
  reversed     negated direction, gain in [0.4, 1.6] (a phase-swapped motor gives the reverse curve)
  misoriented  axis rotated 6-60 deg about any perpendicular axis, gain in [0.4, 1.6]
  permuted     the channel drives another thruster slot k (joint assignment over channels: Hungarian on the
               slot log-likelihoods, so a swap is explained once, consistently)

The column covariance (HAC from the regression) is floored by a relative model error (``KAPPA``, unmodelled
coupling: off-diagonal added mass, CG offset, thrust-shape error) so that a vehicle that is only imperfectly
described does not light up. Posterior = likelihood x prior, normalised; the verdict is the most probable
hypothesis, or ``inconclusive`` when the column carries too little information (gain sd above ``MAX_GAIN_SD``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import log_ndtr, logsumexp

# machine-readable reasons for an 'inconclusive' verdict (Verdict.reason)
REASONS = {
    'weak_excitation': 'not enough data',                       # too little (independent) excitation to judge
    'unexplained': 'matches no thruster hypothesis',            # fits no hypothesis: external force / description
    'depends_on_speed': 'depends on speed',                     # verdict differs between all and low-speed data
    'possible_swap': 'possible swap',                           # swap not carried by the evidence
    'external_force': 'explained by an external force',         # a pool-fixed force explains the misfit as well
}
PRIOR = {'ok': 0.80, 'derated': 0.05, 'dead': 0.02, 'reversed': 0.05, 'misoriented': 0.05, 'permuted': 0.03}
GAIN = {'ok': (0.85, 1.6), 'derated': (0.15, 0.85), 'dead': (-0.12, 0.12), 'reversed': (0.4, 1.6),
        'misoriented': (0.4, 1.6), 'permuted': (0.4, 1.6)}
KAPPA = 0.12                    # relative column model error (fraction of the column entry)
KAPPA0 = 0.06                   # ... plus this fraction of the row's typical entry (coupling into small/zero rows)
COL_FRAC = 1.0                  # ... but never less than this fraction of the channel's column RMS
OK_CONE_DEG = (0.0, 3.0)
ROT_DEG = (6.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0)
N_AZ = 12
MAX_GAIN_SD = 0.25
E_MIN = 0.33                    # per-row inverse-inertia factor bounded to [E_MIN, 1/E_MIN] x the rows' median
NULL_SD = 10.0                  # sd of an unexcited channel combination, in units of the row's typical column entry


@dataclass
class Verdict:
    index: int
    name: str
    verdict: str                   # ok | reversed | misoriented | permuted | dead | derated | inconclusive
    posterior: dict                # hypothesis -> probability
    gain: float                    # relative gain along the described direction (1 = as described)
    gain_sd: float
    angle_deg: float = float('nan')     # most likely misorientation angle (misoriented only)
    slot: int | None = None             # thruster slot this channel drives (permuted only)
    measured: np.ndarray = None         # (6,) measured column (acc per N), NaN rows unmeasured
    predicted: np.ndarray = None        # (6,) described column scaled by the fitted D (gain 1)
    evidence: str = ''
    reason: str = ''                    # why a channel is inconclusive (one of REASONS), '' otherwise

    @property
    def confidence(self):
        return float(self.posterior.get(self.verdict, float('nan'))) if self.verdict != 'inconclusive' else float('nan')

    @property
    def bad(self):
        return self.verdict not in ('ok', 'inconclusive')


@dataclass
class TestResult:
    verdicts: list
    D: np.ndarray                  # (6,) fitted inverse effective inertias (NaN rows unmeasured)
    groups: list                   # lists of channel indices sharing body rows
    assignment: list               # channel -> slot (identity when no permutation is supported)
    log_lr_perm: float             # log likelihood ratio of the best assignment against identity
    meta: dict = field(default_factory=dict)
    model: np.ndarray = None       # (6, n) session model columns: each channel's hypothesised column x its gain


# ----------------------------------------------------------------------------- likelihood pieces
def _log_phi_diff(a, b):
    """log(Phi(b) - Phi(a)), b > a, stable in both tails."""
    if a > 0:
        a, b = -b, -a
    lb, la = log_ndtr(b), log_ndtr(a)
    return lb + np.log1p(-np.exp(min(la - lb, -1e-300)))


def log_marg(b, Pi, logdet, p, lo, hi):
    """log of the integral over g ~ U[lo, hi] of N(b; g p, Sigma), Pi = Sigma^-1 (diagonal as a vector)."""
    bPb = float(np.sum(b * b * Pi))
    s = float(np.sum(p * p * Pi))
    base = -0.5 * (len(b) * np.log(2 * np.pi) + logdet)
    if s < 1e-300:
        return base - 0.5 * bPb
    gh = float(np.sum(p * b * Pi)) / s
    sg = 1.0 / np.sqrt(s)
    rss = bPb - gh * gh * s
    return (base - 0.5 * rss + np.log(sg * np.sqrt(2 * np.pi)) + _log_phi_diff((lo - gh) / sg, (hi - gh) / sg)
            - np.log(hi - lo))


def gain_hat(b, Pi, p):
    s = float(np.sum(p * p * Pi))
    if s < 1e-300:
        return float('nan'), float('inf')
    return float(np.sum(p * b * Pi)) / s, 1.0 / np.sqrt(s)


def column(d, r):
    d = np.asarray(d, float)
    return np.r_[d, np.cross(r, d)]


def rotated_dirs(d, angles_deg, n_az=N_AZ):
    """Unit directions at each angle from d (rows), over n_az azimuths; and the angle of each."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    e1 = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    out, ang = [], []
    for a in angles_deg:
        ar = np.deg2rad(a)
        for k in range(n_az if a > 0 else 1):
            bt = 2 * np.pi * k / n_az
            out.append(np.cos(ar) * d + np.sin(ar) * (np.cos(bt) * e1 + np.sin(bt) * e2))
            ang.append(a)
    return np.array(out), np.array(ang)


# ----------------------------------------------------------------------------- D, g and groups
def groups_of(A, rows, frac=0.2, weak=0.25):
    """Channels that share body rows (union-find on rows where |A| > frac x the row's largest entry). Rows the
    allocation barely actuates (largest entry below ``weak`` x the largest of the same kind: forces X Y Z, moments
    K M N; e.g. the pitch row of a vehicle whose thrusters all sit near the CG height) do not join groups: their
    entries are lever-arm residue, and joining through them put a vehicle's vertical and horizontal thrusters under
    one gain gauge, so the verticals' (often much larger) heave added mass read as a derate."""
    n = A.shape[1]
    parent = list(range(n))
    big = {}
    for kind in ((0, 1, 2), (3, 4, 5)):
        rr = [i for i in rows if i in kind]
        mx = max([np.abs(A[i]).max() for i in rr], default=0.0)
        for i in rr:
            big[i] = np.abs(A[i]).max() >= weak * mx

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i in rows:
        row = np.abs(A[i])
        if row.max() <= 0 or not big.get(i, True):
            continue
        on = np.flatnonzero(row > frac * row.max())
        for j in on[1:]:
            parent[find(j)] = find(on[0])
    gs = {}
    for j in range(n):
        gs.setdefault(find(j), []).append(j)
    return list(gs.values())


# body-row pairs whose inverse effective inertia may couple (off-diagonal added mass and CG offset: sway-yaw on a
# hull with fore/aft asymmetry, surge-pitch and sway-roll on a vehicle whose CG sits below the thrust plane)
PAIRS = ((1, 5), (0, 4), (1, 3))
RHO_MAX = 0.6                   # |coupling| <= RHO_MAX sqrt(D_i D_k) (a positive definite inverse inertia)
RHO_SD = 0.15                   # ... with a Gaussian prior of this sd (same units) pulling it to 0


def fit_D(Bm, var, Ah, Dinit, rows, iters=30, huber=2.0, D0=None, couple=True):
    """Alternating weighted LS for b_j = Mi Ah_j g_j: Mi the inverse effective inertia (diagonal per row, bounded
    relative to the prior D0, plus the couplings in ``PAIRS`` between measured rows), g_j a per-channel gain,
    Huber-weighted per channel. Dinit, D0: (6,) or (6, 6). Returns Mi (6, 6), g."""
    Mi = np.diag(Dinit) if np.ndim(Dinit) == 1 else Dinit.copy()
    D0 = np.diag(Mi).copy() if D0 is None else (np.diag(D0).copy() if np.ndim(D0) == 2 else np.asarray(D0, float))
    n = Bm.shape[1]
    rows = list(rows)
    rs = set(rows)
    pairs = [(a, b) for a, b in PAIRS if a in rs and b in rs] if couple else []
    w = np.ones(n)
    g = np.ones(n)
    act = np.array([np.abs(Ah[i]).max() > 0 for i in rows])
    for _ in range(iters):
        P = Mi @ Ah
        for j in range(n):
            p = P[rows, j]
            s = np.sum(p * p / var[rows, j])
            g[j] = np.sum(p * Bm[rows, j] / var[rows, j]) / s if s > 0 else 0.0
        F = Ah * g[None, :]                                   # (6, n) wrench per channel at its gain
        # joint weighted LS over theta = (D_i for the rows, c_p for the coupled pairs); Mi symmetric (an inverse
        # inertia), b_ij = D_i F_ij + sum_p c_p F_kj
        npar = len(rows) + len(pairs)
        G = np.zeros((npar, npar))
        h = np.zeros(npar)
        for r_, i in enumerate(rows):
            X = np.zeros((n, npar))
            X[:, r_] = F[i]
            for q, (a_, b_) in enumerate(pairs):
                if i == a_:
                    X[:, len(rows) + q] = F[b_]
                elif i == b_:
                    X[:, len(rows) + q] = F[a_]
            wi = w / var[i]
            G += (X * wi[:, None]).T @ X
            h += (X * wi[:, None]).T @ Bm[i]
        # weak prior pulling each coupling to 0 (sd: RHO_SD of the geometric mean of the prior diagonals)
        for q, (a_, b_) in enumerate(pairs):
            G[len(rows) + q, len(rows) + q] += 1.0 / (RHO_SD ** 2 * D0[a_] * D0[b_])
        G[np.diag_indices(npar)] += 1e-12 * max(np.trace(G), 1e-300)
        th = np.linalg.solve(G, h)
        for r_, i in enumerate(rows):
            Mi[i, i] = th[r_]
        for q, (a_, b_) in enumerate(pairs):
            Mi[a_, b_] = Mi[b_, a_] = th[len(rows) + q]
        # per-row factor e_i = D_i / D0_i is an added-mass factor: bounded so that a row cannot collapse to zero when
        # half the channels disagree (a swap), which would hide the fault
        d = np.array([Mi[i, i] for i in rows])
        e = d / D0[rows]
        pos_ = act & (e > 0)
        emed = float(np.median(e[pos_])) if pos_.any() else 1.0
        e = np.clip(e / emed, E_MIN, 1.0 / E_MIN)          # the gauge stays on the prior's scale; g carries the rest
        e[~act] = 1.0
        for k_, i in enumerate(rows):
            Mi[i, i] = D0[i] * e[k_]
        for (a_, b_) in pairs:
            lim = RHO_MAX * np.sqrt(Mi[a_, a_] * Mi[b_, b_])
            Mi[a_, b_] = Mi[b_, a_] = float(np.clip(Mi[a_, b_] / emed, -lim, lim))
        P = Mi @ Ah
        chi = np.array([np.sqrt(np.mean((Bm[rows, j] - g[j] * P[rows, j]) ** 2 / var[rows, j])) for j in range(n)])
        sc = max(np.median(chi), 1.0)
        z = chi / (huber * sc)
        w = np.where(z <= 1, 1.0, 1.0 / np.maximum(z, 1e-12) ** 2)
    P = Mi @ Ah
    sse = float(sum(np.sum((Bm[rows, j] - g[j] * P[rows, j]) ** 2 / var[rows, j]) for j in range(n)))
    fit_D.last_sse = sse
    return Mi, g


def _var(fit, j, rows, pnom, rsc=None):
    """Column error variance per row (diagonal): HAC variance + model-error floor."""
    v = np.array([fit.cov[j, i, i] for i in range(6)])
    if rsc is None:
        b = np.nan_to_num(fit.B[:, j])
        rsc = np.full(6, np.sqrt(np.mean(pnom[list(rows)] ** 2)) if np.any(pnom[list(rows)])
                      else np.sqrt(np.mean(b[list(rows)] ** 2)))
    return v + _floor(fit, j, rows, pnom, rsc)


# ----------------------------------------------------------------------------- the test
def log_marg_st(s, t, lo, hi):
    """log of the integral over g ~ U[lo, hi] of exp(t g - s g^2 / 2) (the channel's gain-dependent likelihood part,
    given the other channels), up to a constant shared by every hypothesis of that channel."""
    if s < 1e-300:
        return 0.0
    gh = t / s
    sg = 1.0 / np.sqrt(s)
    return 0.5 * t * t / s + np.log(sg * np.sqrt(2 * np.pi)) + _log_phi_diff((lo - gh) / sg, (hi - gh) / sg) - np.log(hi - lo)


def row_scale(P, rows):
    """Typical column entry per row (RMS over channels); rows with nearly no described effect (an unactuated axis)
    get a quarter of the largest row of the same kind (forces X Y Z, moments K M N)."""
    sc = np.zeros(6)
    for i in rows:
        sc[i] = np.sqrt(np.mean(P[i] ** 2))
    for kind in ((0, 1, 2), (3, 4, 5)):
        rr = [i for i in rows if i in kind]
        if rr:
            mx = max(sc[i] for i in rr)
            for i in rr:
                sc[i] = max(sc[i], 0.25 * mx)
    return sc


def _floor(fit, j, rows, pnom, rsc):
    """Model-error variance of channel j's column per row: KAPPA of the entry + KAPPA0 of the row's typical entry."""
    b = np.nan_to_num(fit.B[:, j])
    r = list(rows)
    col = np.sqrt(np.mean(pnom[r] ** 2)) if np.any(pnom[r]) else np.sqrt(np.mean(b[r] ** 2))
    return (KAPPA * np.maximum(np.abs(b), np.abs(pnom))) ** 2 + (KAPPA0 * np.maximum(rsc, COL_FRAC * col)) ** 2


SEARCH_ROT_DEG = (10.0, 20.0, 30.0, 45.0)    # coarse misorientation grid inside the assignment search
SEARCH_N_AZ = 6
MIN_ACTIVE = 0.05               # minimum fraction of samples with the channel commanded outside its deadband
MIN_EXC_REL = 0.25              # ... and its command sd at least this fraction of the median channel's
SAT_FRAC = 0.5                  # pinned at the command limit more than this fraction: no dead/derated claim
# a 'permuted' verdict makes a team rewire: issued only when the evidence carries it, else "possible swap"
PERM_MARGIN = 8.0               # log posterior margin over the described wiring, x the residual dispersion
PERM_BAD_FRAC = 0.5             # ... and at most this fraction of the other channels faulty or abstaining


class _Ctx:
    """Everything the hypothesis passes share: the measured columns, the description, the candidate columns per
    thruster slot (direction cone, rotations), the priors."""

    def __init__(self, fit, spec, prior):
        self.fit, self.spec = fit, spec
        self.prior = dict(PRIOR, **(prior or {}))
        self.rows = list(fit.rows)
        self.n = fit.n
        self.A = spec.allocation()
        M = np.r_[np.full(3, spec.mass), np.diag(np.asarray(spec.inertia, float))]
        self.Dprior = np.where(M > 0, 1.0 / np.maximum(M, 1e-9), 1.0)
        self.Bm = np.nan_to_num(fit.B)
        n = self.n
        pos = [np.asarray(t.pos, float) for t in spec.thrusters]
        dirs = [np.asarray(t.dir, float) / np.linalg.norm(t.dir) for t in spec.thrusters]
        self.cone = [[column(d, pos[k]) for d in rotated_dirs(dirs[k], OK_CONE_DEG, 6)[0]] for k in range(n)]
        self.rot = []
        for k in range(n):
            ds, ang = rotated_dirs(dirs[k], ROT_DEG)
            self.rot.append(([column(d, pos[k]) for d in ds], ang))
        self.rot_coarse = []
        for k in range(n):
            ds, ang = rotated_dirs(dirs[k], SEARCH_ROT_DEG, SEARCH_N_AZ)
            self.rot_coarse.append(([column(d, pos[k]) for d in ds], ang))
        self.rot_power = [[column(d, pos[k]) for d in rotated_dirs(dirs[k], (ROT_POWER_DEG,))[0]] for k in range(n)]
        # per-channel prior without the permutation mass (that is spent by the assignment search)
        pp = self.prior['permuted']
        self.hp = {h: self.prior[h] / (1.0 - pp) for h in ('ok', 'derated', 'dead', 'reversed', 'misoriented')}
        self.log_move = np.log(pp / max(n - 1, 1)) - np.log(1.0 - pp)


def _pass(cx, perm, Ah, D, dead_prev, full):
    """One pass for assignment ``perm`` (channel j drives slot perm[j]) with hypothesised columns Ah: fit the
    inverse effective inertia and gains, the per-group gauge, the row precisions, and each channel's marginal
    likelihood per hypothesis (relative to its slot). Returns a dict."""
    fit, rows, n, A = cx.fit, cx.rows, cx.n, cx.A
    Bm = cx.Bm
    var = np.ones((6, n))
    rsc0 = row_scale(D @ Ah, rows)
    for j in range(n):
        var[:, j] = _var(fit, j, rows, D @ Ah[:, j], rsc0)
    D, g = fit_D(Bm, var, Ah, D, rows, D0=cx.Dprior)
    # gain gauge groups from the description's geometry (a hypothesised rotation must not merge a thruster into a
    # group it does not share rows with: a vertical read as rotated set the twin horizontals' gauge -> "derated")
    groups = groups_of(A[:, list(perm)], rows)
    ref = np.ones(n)
    for grp in groups:
        live = [j for j in grp if not dead_prev[j]] or grp
        ga = np.abs(g[live])
        q = float(ga.max() if len(ga) <= 2 else np.percentile(ga, 75))
        ref[grp] = q if q > 1e-12 else 1.0
    DA = D @ Ah
    rsc = row_scale(ref[None, :] * DA, rows)
    Prow, logdet = {}, 0.0
    for i in rows:
        C = fit.crow[i].copy()
        fl = np.array([_floor(fit, j, rows, ref[j] * DA[:, j], rsc)[i] for j in range(n)])
        C[np.diag_indices(n)] += fl
        if fit.null is not None and len(fit.null):
            big = (NULL_SD * np.sqrt(np.mean(np.concatenate([[1e-30], (ref * DA[i]) ** 2]))))
            C += big ** 2 * fit.null.T @ fit.null
        Prow[i] = np.linalg.inv(C)
        logdet += float(np.linalg.slogdet(C)[1])
    mu = (D @ Ah) * g[None, :]
    Rres = Bm[rows] - mu[rows]
    Pst = np.stack([Prow[i] for i in rows])
    Pjj = np.stack([np.diag(Prow[i]) for i in rows])
    PR = np.einsum('rjk,rk->rj', Pst, Rres)

    def st(j, a_col, scale):
        pr = PR[:, j] + Pst[:, j, j] * mu[rows, j]
        p = scale * (D[rows] @ a_col)
        return float(np.sum(p * p * Pjj[:, j])), float(np.sum(p * pr))
    rotset = cx.rot if full else cx.rot_coarse
    L, best_rot = [], []
    for j in range(n):
        k = perm[j]
        Lj = {}
        S_ok = [st(j, c, ref[j]) for c in cx.cone[k]]
        lnc = np.log(len(S_ok))
        Lj['ok'] = logsumexp([log_marg_st(s, t, *GAIN['ok']) for s, t in S_ok]) - lnc
        Lj['derated'] = logsumexp([log_marg_st(s, t, *GAIN['derated']) for s, t in S_ok]) - lnc
        Lj['dead'] = log_marg_st(*st(j, A[:, k], ref[j]), *GAIN['dead'])
        Lj['reversed'] = logsumexp([log_marg_st(s, -t, *GAIN['reversed']) for s, t in S_ok]) - lnc
        cols, ra = rotset[k]
        lr = np.array([log_marg_st(*st(j, c, ref[j]), *GAIN['misoriented']) for c in cols])
        angs = np.unique(ra)
        per_ang = [logsumexp(lr[ra == a]) - np.log(np.sum(ra == a)) for a in angs]
        Lj['misoriented'] = logsumexp(per_ang) - np.log(len(angs))
        b = int(np.argmax(lr))
        best_rot.append((cols[b], float(ra[b])))
        L.append(Lj)
    return dict(D=D, g=g, ref=ref, groups=groups, Prow=Prow, logdet=logdet, st=st, L=L, best_rot=best_rot, DA=DA)


def _classify(cx, perm, pas):
    """Per channel: the most probable hypothesis (with the per-channel prior) and the column it implies."""
    out, cols = [], np.zeros((6, cx.n))
    for j in range(cx.n):
        k = perm[j]
        lp = {h: pas['L'][j][h] + np.log(cx.hp[h]) for h in cx.hp}
        h = max(lp, key=lp.get)
        out.append(h)
        if h == 'reversed':
            cols[:, j] = -cx.A[:, k]
        elif h == 'misoriented':
            cols[:, j] = pas['best_rot'][j][0]
        else:
            cols[:, j] = cx.A[:, k]
    return out, cols


def _score(cx, perm, pas, cls, cols):
    """Total log posterior of a configuration (assignment + per-channel class): Gaussian column likelihood over the
    rows with the gains at their joint MAP inside each class's range, Laplace (Occam) factor per gain, priors."""
    rows, n, Bm = cx.rows, cx.n, cx.Bm
    D, ref = pas['D'], pas['ref']
    Q = (D @ cols) * ref[None, :]
    H = np.zeros((n, n))
    h = np.zeros(n)
    for i in rows:
        P = pas['Prow'][i]
        H += Q[i][:, None] * P * Q[i][None, :]
        h += Q[i] * (P @ Bm[i])
    H[np.diag_indices(n)] += 1e-12 * max(np.trace(H), 1e-300)
    g = np.linalg.solve(H, h)
    pas['H'] = H
    lo = np.array([GAIN[c][0] if c != 'reversed' else GAIN['reversed'][0] for c in cls])
    hi = np.array([GAIN[c][1] for c in cls])
    g = np.clip(g, lo, hi)
    S = -0.5 * pas['logdet']
    chi2 = 0.0
    for i in rows:
        r = Bm[i] - Q[i] * g
        chi2 += float(r @ pas['Prow'][i] @ r)
    S -= 0.5 * chi2
    pas['chi2'] = chi2
    for j in range(n):
        sg = 1.0 / np.sqrt(max(H[j, j], 1e-300))
        S += np.log(min(sg * np.sqrt(2 * np.pi), hi[j] - lo[j]) / (hi[j] - lo[j]))
        S += np.log(cx.hp[cls[j]])
        if perm[j] != j and cls[j] != 'dead':
            S += cx.log_move            # a dead channel's slot is unobservable: moving it costs nothing
    return float(S)


def _evaluate(cx, perm, passes=2, full=False):
    """Fit and score assignment ``perm``: passes alternate the fit with the per-channel classification (reversed /
    misoriented columns feed the next pass, so one fault does not bend the shared inertia fit)."""
    n = cx.n
    Ah = cx.A[:, perm].copy()
    D = np.diag(cx.Dprior)
    dead = np.zeros(n, bool)
    for _ in range(passes):
        pas = _pass(cx, perm, Ah, D, dead, full)
        cls, cols = _classify(cx, perm, pas)
        D = pas['D']
        dead = np.array([c == 'dead' for c in cls])
        Ah = cols
    return _score(cx, perm, pas, cls, cols), pas, cls, cols


def _transpositions(perm):
    n = len(perm)
    for a in range(n):
        for b in range(a + 1, n):
            p = list(perm)
            p[a], p[b] = p[b], p[a]
            yield tuple(p)


def _hungarian(cx, pas):
    """Assignment maximising the per-channel slot likelihoods (either sign, live gain range) given the identity fit;
    each channel is scored against slot k on slot k's group gauge."""
    n, A, ref, st = cx.n, cx.A, pas['ref'], pas['st']
    W = np.zeros((n, n))
    for j in range(n):
        for k in range(n):
            s1, t1 = st(j, A[:, k], ref[k])
            live = logsumexp([log_marg_st(s1, t1, 0.15, 1.6), log_marg_st(s1, -t1, 0.4, 1.6)])
            W[j, k] = np.logaddexp(live + np.log(1 - cx.hp['dead']), pas['L'][j]['dead'] + np.log(cx.hp['dead']))
    Wp = W + np.where(np.eye(n, dtype=bool), 0.0, cx.log_move)
    r_, c_ = linear_sum_assignment(-Wp)
    return tuple(int(c) for c in c_[np.argsort(r_)])


def excitation_ok(fit, j, deadband=0.0):
    """Minimum-excitation test before a dead or derated claim. The channel must have moved inside its range (not
    in the deadband, not pinned at the limit) in at least MIN_ACTIVE of the samples, and its command must vary (sd)
    by at least MIN_EXC_REL x the median channel's: a constant command is absorbed by the bias term and says
    nothing about the thruster. A channel pinned at its limit most of the time is the signature of a hold loop
    fighting it (a reversed or dead unit on a held axis): reported, not judged. Returns (ok, why)."""
    sig = fit.sig
    if sig is None or sig.a is None:
        return True, ''
    a = sig.a[sig.valid]
    aj = np.abs(a[:, j])
    act = float(np.mean((aj > deadband + 0.02) & (aj < 0.97)))
    sat = float(np.mean(aj >= 0.97))
    sd = a.std(axis=0)
    rel = float(sd[j] / max(np.median(sd), 1e-12))
    why = []
    if act < MIN_ACTIVE:
        why.append(f'moved inside its range {act:.0%} of the time')
    if rel < MIN_EXC_REL:
        why.append(f'command sd {rel:.2f} x the median channel')
    if sat > SAT_FRAC:
        why.append(f'pinned at its limit {sat:.0%} of the time (a hold loop fighting it: reversed or dead both '
                   f'look like this; pulse it on its own)')
    return not why, '; '.join(why)


# ----------------------------------------------------------------------------- direction (misorientation) test
# The joint test's column error floor (KAPPA, COL_FRAC) is sized for coupling the shared inverse inertia cannot
# carry, and COL_FRAC ties it to the channel's column RMS over all rows: on a vectored ROV the yaw-moment entry
# (rad/s^2 per N) dwarfs the force entries (m/s^2 per N), so the X/Y rows a yaw misalignment moves carried a floor of
# ~35 % of their entry and a 30 deg rotation read "ok" (adversary rov_rot30). The direction test refits the inverse
# inertia without the channel (leave-one-out, couplings included) and judges the channel's direction on its own
# column with a floor per row kind (forces / moments), against every rotation of the described axis.
ROT_KAPPA = 0.06                # relative column error per entry (direction test)
ROT_KAPPA0 = 0.04               # ... plus this fraction of max(row typical entry, channel's RMS over rows of the kind)
ROT_LR = 50.0                   # chi2 drop the best rotation must buy over the described direction (gain free) to
#                                 overrule an ok / derated joint verdict ...
ROT_LR_CONF = 20.0              # ... and to confirm a joint 'misoriented' verdict (independent evidence agrees)
ROT_REL = 3.0                   # ... and at least this x the median drop of the other judged channels (common misfit)
ROT_MIN_DEG = 10.0              # smallest rotation reported as a misorientation
ROT_POWER_DEG = 20.0            # power check: chi2 drop a rotation this large (best-seen azimuth) gives ...
ROT_POWER = 20.0                # ... below this the directions a rotation would move were not excited: no claim
ROT_GOF = 6.0                   # ... and the rotated column must fit: conditional chi2 <= this x the measured rows
MAX_GAIN_SD_M = 0.5             # gain sd with the other gains and the inertia free above which derated abstains


def _kind_rms(p, rows):
    out = np.zeros(6)
    for kind in ((0, 1, 2), (3, 4, 5)):
        rr = [i for i in rows if i in kind]
        if rr:
            out[rr] = np.sqrt(np.mean(np.asarray(p)[rr] ** 2))
    return out


def rotation_test(cx, pas, perm, cls, cols):
    """Per channel on its own slot (not dead / reversed): dict(lam = chi2 drop of the best rotated axis over the
    described one (gain free), angle (deg), power = the chi2 drop a ROT_POWER_DEG rotation in that azimuth would give
    a thruster at its fitted gain, gain), else None. The channel is judged by its likelihood conditional on the other
    channels at their hypothesised columns, with the column errors' cross-channel covariance (mixed driving
    correlates them; the never-excited combinations are free), so a fault on one channel that leaks into its
    partners' estimates is not blamed on them."""
    fit, rows, n, A, Bm = cx.fit, cx.rows, cx.n, cx.A, cx.Bm
    r = list(rows)
    D, g = pas['D'], pas['g']
    P = (D @ cols) * g[None, :]
    rsc = row_scale(P, rows)
    fl = np.zeros((6, n))
    for j in range(n):
        fl[:, j] = (ROT_KAPPA * np.maximum(np.abs(Bm[:, j]), np.abs(P[:, j]))) ** 2 + \
            (ROT_KAPPA0 * np.maximum(rsc, _kind_rms(P[:, j], rows))) ** 2
    var = np.maximum(np.array([[fit.cov[j, i, i] for j in range(n)] for i in range(6)]) + fl, 1e-30)
    Prow, Cdiag = {}, {}
    for i in r:
        C = fit.crow[i].copy()
        C[np.diag_indices(n)] += fl[i]
        if fit.null is not None and len(fit.null):
            big = NULL_SD * np.sqrt(np.mean(np.concatenate([[1e-30], P[i] ** 2])))
            C += big ** 2 * fit.null.T @ fit.null
        Cdiag[i] = np.maximum(np.diag(C).copy(), 1e-300)
        try:
            Prow[i] = np.linalg.inv(C)
        except np.linalg.LinAlgError:
            Prow[i] = np.linalg.pinv(C)
    judged = [j for j in range(n) if perm[j] == j and cls[j] not in ('dead', 'reversed')]
    fixed = cols.copy()
    for j in judged:                                      # misorientation is decided here, from the described axis
        fixed[:, j] = A[:, j]

    def stats(j, Ah0):
        k = perm[j]
        vj = var.copy()
        vj[:, j] *= 1e4                                   # leave the channel out of the inertia fit
        Ah = Ah0.copy()
        Ah[:, j] = A[:, k]
        try:
            Mi, gg = fit_D(Bm, vj, Ah, D, rows, D0=cx.Dprior)
        except np.linalg.LinAlgError:
            return None
        mu = (Mi @ Ah) * gg[None, :]
        Pjj = np.array([Prow[i][j, j] for i in r])
        # (P e)_j: what the others' residuals say about channel j's column error (correlated estimates)
        Pe = np.array([Prow[i][j] @ np.r_[Bm[i, :j] - mu[i, :j], 0.0, Bm[i, j + 1:] - mu[i, j + 1:]] for i in r])
        bj = Bm[r, j]
        c0 = float(np.sum((Pjj * bj + Pe) ** 2 / np.maximum(Pjj, 1e-300)))   # conditional chi2 at gain 0

        def gain_chi(c):
            p = Mi[r] @ c
            sv = float(np.sum(p * p * Pjj))
            tv = float(np.sum(p * (Pjj * bj + Pe)))
            if sv <= 0 or tv <= 0:
                return 0.0, 0.0
            return tv * tv / sv, tv / sv                  # chi2 reduction at the best gain (>= 0), the gain
        ok = [gain_chi(c) for c in cx.cone[k]]
        i0 = int(np.argmax([o[0] for o in ok]))
        red_ok, g_ok = ok[i0]
        rc, ra = cx.rot[k]
        rr = [gain_chi(c)[0] for c in rc]
        ib = int(np.argmax(rr))
        # power: the chi2 drop a ROT_POWER_DEG rotation would give a thruster at its fitted gain, in the azimuth
        # the data see best -- small when the rows any rotation moves were not excited by the channel's commands
        # (the marginal variance is no use here: mixer-driven channels share a never-commanded combination)
        Wm = Pjj
        p_d = Mi[r] @ np.asarray(cx.cone[k][0])
        s0 = float(np.sum(p_d * p_d * Wm))
        g_pw = max(g_ok, gain_chi(rc[ib])[1], 0.3)       # the thruster's own gain, whichever axis it has
        pw = 0.0
        for c in cx.rot_power[k]:
            y = g_pw * (Mi[r] @ c)
            gh = float(np.sum(p_d * y * Wm)) / s0 if s0 > 0 else 0.0
            pw = max(pw, float(np.sum((y - gh * p_d) ** 2 * Wm)))
        return dict(lam=float(rr[ib] - red_ok), angle=float(ra[ib]), power=pw, gain=g_ok, col=np.asarray(rc[ib]),
                    chi_ok=c0 - red_ok, chi_rot=c0 - rr[ib], nrow=len(r))

    def cand(j, x):
        lr = ROT_LR_CONF if cls[j] == 'misoriented' else ROT_LR
        return (x is not None and x['lam'] >= lr and x['angle'] >= ROT_MIN_DEG and x['power'] >= ROT_POWER
                and x['chi_rot'] <= ROT_GOF * x['nrow'])
    out = [None] * n
    found = []
    for _ in range(len(judged)):
        cur = {j: stats(j, fixed) for j in judged if j not in found}
        for j, x in cur.items():
            out[j] = x
        cs = [j for j, x in cur.items() if cand(j, x)]
        if not cs:
            break
        # one rotation bends the shared inertia fit and leaks into its partners' columns: the rotation kept is the
        # one that explains all channels best (total weighted misfit of the refitted inertia), then the rest are
        # judged again with it in the model. Channels whose own claim fails only for power or fit still compete:
        # if one of them explains the data best, the leak may run from it, and no claim is made
        pool = sorted(set(cs) | {j for j, x in cur.items()
                                 if x is not None and x['lam'] >= ROT_LR_CONF and x['angle'] >= ROT_MIN_DEG})
        sse = {}
        for j in pool:
            Ah = fixed.copy()
            Ah[:, j] = cur[j]['col']
            try:
                fit_D(Bm, var, Ah, D, rows, D0=cx.Dprior)
                sse[j] = fit_D.last_sse
            except np.linalg.LinAlgError:
                sse[j] = np.inf
        jb = min(sse, key=sse.get)
        if jb not in cs:
            break
        found.append(jb)
        out[jb] = dict(cur[jb], found=True)
        fixed[:, jb] = cur[jb]['col']
    return out


def _marginal_gain_sd(cx, pas, cols):
    """Gain sd of each channel (relative to its group gauge) with every other channel's gain AND the inverse
    effective inertia (each measured row's diagonal and the couplings) free, from the row precisions the verdicts
    use (column covariance + model-error floor, never-excited combinations free). Large when the data cannot split
    this channel's gain from the inertia of the rows it drives and the other channels' gains: a surge+yaw-only log
    drives a boat's front and rear pairs through the same two combinations, so a front/rear gain ratio trades freely
    against the surge/yaw inertia ratio, and a "derated" front pair is then a choice of gauge, not evidence. Returned
    as the sd of the gain relative to the other live gains of its group (gauge free), in units of the group gauge.
    (The column covariance alone, without the floor and with the inertia fixed, gave 0.01-0.07 everywhere.)"""
    rows, n = list(cx.rows), cx.n
    D, g, ref, Prow = pas['D'], pas['g'], pas['ref'], pas['Prow']
    rs = set(rows)
    pairs = [(a_, b_) for a_, b_ in PAIRS if a_ in rs and b_ in rs]
    F = cols * g[None, :]                                   # wrench per channel at its gain
    nr, npar = len(rows), n + len(rows) + len(pairs)
    I = np.zeros((npar, npar))
    for r_, i in enumerate(rows):
        J = np.zeros((n, npar))                             # d column-entries (row i, all channels) / d theta
        J[np.arange(n), np.arange(n)] = (D[i] @ cols)       # d mu_ij / d g_j
        J[:, n + r_] = D[i, i] * F[i]                       # d mu_ij / d log D_ii
        for q, (a_, b_) in enumerate(pairs):
            if i == a_:
                J[:, n + nr + q] = F[b_]
            elif i == b_:
                J[:, n + nr + q] = F[a_]
        I += J.T @ Prow[i] @ J
    C = np.linalg.pinv(I, rcond=1e-10, hermitian=True)
    # gauge-free contrast: the channel's gain over the geometric mean of the other live gains in its group (a common
    # scale of the gains against the inertia, per group, is not observable and is not what a derate claims)
    out = np.zeros(n)
    live = np.abs(g) > 0.05 * np.maximum(np.abs(ref), 1e-12)
    for grp in pas['groups']:
        for j in grp:
            oth = [k for k in grp if k != j and live[k]]
            if not oth:
                continue
            G = float(np.exp(np.mean(np.log(np.abs(g[oth])))))
            c = np.zeros(npar)
            c[j] = 1.0 / G
            for k in oth:
                c[k] -= (g[j] / G) / (len(oth) * g[k])
            out[j] = np.sqrt(max(float(c @ C @ c), 0.0)) * G / max(abs(ref[j]), 1e-12)
    return out


def test(fit, spec, prior=None, iters=3, max_rounds=2):
    """Hypothesis test of every channel against ``spec``.

    Joint search over the channel -> slot assignment x per-channel class (ok / derated / dead / reversed /
    misoriented): every candidate assignment (identity, every transposition, the slot-likelihood Hungarian
    assignment, then transpositions on top of the best, ``max_rounds`` rounds) is refitted from scratch (its own
    inverse-inertia fit and group gauges, so a swap across axes or with a dead unit does not bend the shared fit
    that judges it) and scored by its total log posterior. A dead channel's slot costs nothing (it is unobservable),
    so a swap involving a dead thruster is still found from its live partner. Rows are independent; within a row
    the channels' column entries are correlated (mixed driving excites only the combinations the mixer sends), so
    each channel's class is judged by its conditional likelihood given the others at their current hypotheses."""
    cx = _Ctx(fit, spec, prior)
    n, rows, A = cx.n, cx.rows, cx.A
    ident = tuple(range(n))
    cache = {}

    def ev(p, full=False, passes=2):
        key = (p, full)
        if key not in cache:
            cache[key] = _evaluate(cx, list(p), passes=passes, full=full)
        return cache[key]
    # every candidate is scored the same way (coarse misorientation grid, two passes) so scores are comparable; the
    # chosen assignment is then re-evaluated on the full grid for the verdicts
    S_id, pas_id, _, _ = ev(ident)
    scores = {ident: S_id}
    best = ident
    if n > 1:
        cands = set(_transpositions(ident))
        cands.add(_hungarian(cx, pas_id))
        for rnd in range(max_rounds):
            for p in cands:
                if p not in scores:
                    scores[p] = ev(p)[0]
            nb = max(scores, key=scores.get)
            if nb == best or scores[nb] <= scores[best]:
                break
            best = nb
            cands = set(_transpositions(best))
    # posterior over the evaluated assignments
    ks = list(scores)
    sv = np.array([scores[k] for k in ks])
    w = np.exp(sv - sv.max())
    w /= w.sum()
    S_f, pas, cls, cols = ev(best, full=True, passes=iters)       # verdicts on the full grid
    p_moved = np.zeros(n)
    for k_, wk in zip(ks, w):
        p_moved += wk * (np.asarray(k_) != np.arange(n))
    D, g, ref, st, DA = pas['D'], pas['g'], pas['ref'], pas['st'], pas['DA']
    perm = list(best)
    rot = rotation_test(cx, pas, perm, cls, cols)
    gsd_m = _marginal_gain_sd(cx, pas, cols)
    verdicts = []
    rot_meta = []
    for j in range(n):
        k = perm[j]
        lp = {h: pas['L'][j][h] + np.log(cx.hp[h]) for h in cx.hp}
        Z = logsumexp(list(lp.values()))
        q = {h: float(np.exp(v - Z)) for h, v in lp.items()}
        if k != j:
            post = {'dead': q['dead'], 'permuted': (1 - q['dead']) * p_moved[j],
                    'ok': (1 - q['dead']) * (1 - p_moved[j])}
            best_h = 'dead' if q['dead'] > 0.5 else 'permuted'
        else:
            post = {h: v * (1 - p_moved[j]) for h, v in q.items()}
            post['permuted'] = float(p_moved[j])
            best_h = max(q, key=q.get)          # the best assignment keeps this channel on its slot
        s0, t0 = st(j, A[:, k], ref[j])
        gh = t0 / s0 if s0 > 0 else float('nan')
        gsd = 1.0 / np.sqrt(s0) if s0 > 0 else float('inf')
        ang = pas['best_rot'][j][1]
        # direction test: a misorientation is claimed only when the channel's own column, on the rows a rotation
        # moves, prefers a rotated axis by ROT_LR_CONF when the joint test also reads misoriented, by ROT_LR to
        # overrule its ok / derated (and by ROT_REL x the common misfit of the other channels), and those rows were
        # excited (ROT_POWER); it also finds rotations the joint test's floor hides
        rj = rot[j]
        rnote = ''
        if rj is not None and best_h in ('ok', 'derated', 'misoriented'):
            others = [rot[i]['lam'] for i in range(n) if i != j and rot[i] is not None]
            null = max(float(np.median(others)), 1.0) if others else 1.0
            strong = bool(rj.get('found')) and rj['lam'] >= ROT_REL * null
            testable = rj['power'] >= ROT_POWER
            rot_meta.append(dict(j=j, lam=round(rj['lam'], 2), null=round(null, 2), angle=rj['angle'],
                                 power=round(rj['power'], 2), gain=round(rj['gain'], 3), strong=bool(strong),
                                 raw=best_h,
                                 chi_ok=round(rj['chi_ok'], 2), chi_rot=round(rj['chi_rot'], 2), nrow=rj['nrow'],
                                 found=bool(rj.get('found')), leans=False))
            gof = ROT_GOF * rj['nrow']
            if best_h == 'misoriented' and not (strong and testable):
                if not testable:
                    best_h = 'inconclusive_rot'
                elif rj['chi_ok'] > gof and rj['chi_rot'] > gof:
                    best_h = 'inconclusive_unexpl'
                else:
                    # the joint test's misfit is not a rotation: only an 'ok' reading survives; a gain verdict drawn
                    # from a column that fits no hypothesis is not evidence (twin thrusters with an undescribed
                    # propeller torque read "derated")
                    alt = {h: v for h, v in q.items() if h not in ('misoriented',)}
                    best_h = max(alt, key=alt.get)
                    if best_h != 'ok':
                        best_h = 'inconclusive_unexpl'
                rnote = (f'direction test: best rotation {rj["angle"]:.0f} deg buys chi2 {rj["lam"]:.1f} '
                         f'(needs {ROT_LR_CONF:g} and {ROT_REL:g} x the others\' {null:.1f}; power {rj["power"]:.1f})')
            elif best_h in ('ok', 'derated') and strong and testable:
                best_h = 'misoriented'
                ang = rj['angle']
                pm = float(np.clip(1.0 / (1.0 + np.exp(-(rj['lam'] - ROT_LR) / 2.0)), 0.5, 0.999))
                post = {h: v * (1.0 - pm) / max(1.0 - post.get('misoriented', 0.0), 1e-12) for h, v in post.items()}
                post['misoriented'] = pm
                rnote = (f'direction test: axis rotated ~{rj["angle"]:.0f} deg explains the column better by chi2 '
                         f'{rj["lam"]:.1f} (others {null:.1f}; power {rj["power"]:.1f})')
            elif best_h == 'misoriented':
                ang = rj['angle']
            elif (best_h in ('ok', 'derated') and rj['lam'] >= ROT_LR_CONF and rj['angle'] >= ROT_MIN_DEG
                  and rj['power'] >= ROT_POWER and rj['chi_rot'] <= gof):
                # evidence leaning to a rotation, short of a claim: said, not judged (a healthy thruster next to a
                # current or jet leans the same way, ~20 deg at chi2 20-30 in the loop's dock runs)
                rot_meta[-1]['leans'] = True
                rnote = (f'may be rotated ~{rj["angle"]:.0f} deg: the direction test leans that way (chi2 '
                         f'{rj["lam"]:.1f}, a claim needs {ROT_LR:g}); a current, jet or tether leans the same way, '
                         f'pulse it alone in still water to settle')
        verdict = best_h
        weak = ''
        reason = ''
        if best_h == 'inconclusive_rot':
            best_h = 'misoriented'
            verdict, reason, weak = 'inconclusive', 'weak_excitation', (
                f'{REASONS["weak_excitation"]}: the directions a rotation of this thruster would move were barely '
                f'excited by its own commands (power {rj["power"]:.1f} < {ROT_POWER:g})')
        elif best_h == 'inconclusive_unexpl':
            best_h = 'misoriented'
            verdict, reason, weak = 'inconclusive', 'unexplained', (
                f'{REASONS["unexplained"]}: neither the described axis nor any rotation of it fits the column '
                f'(chi2 {rj["chi_ok"]:.0f} / {rj["chi_rot"]:.0f} over {rj["nrow"]} rows): an external force (tether, '
                f'wall, current) or a description error (position, CG), not a thruster verdict')
        elif gsd > MAX_GAIN_SD and best_h in ('ok', 'derated', 'misoriented', 'dead'):
            verdict, reason, weak = 'inconclusive', 'weak_excitation', \
                f'{REASONS["weak_excitation"]}: gain sd {gsd:.2f} > {MAX_GAIN_SD}'
        elif best_h in ('derated', 'misoriented') and gsd_m[j] > MAX_GAIN_SD_M:
            # (not 'dead': a dead unit's zero column is not a gauge choice; gating it cost a detection on dev)
            verdict, reason, weak = 'inconclusive', 'weak_excitation', (
                f'{REASONS["weak_excitation"]}: its gain is not separable from the other gains and the inertia of '
                f'the rows they drive (sd {gsd_m[j]:.2f} > {MAX_GAIN_SD_M:g}; the commands moved it with others)')
        elif best_h in ('dead', 'derated'):
            ok_, why = excitation_ok(fit, j, float(getattr(spec.thrusters[j], 'deadband', 0.0) or 0.0))
            if not ok_:
                verdict, reason, weak = 'inconclusive', 'weak_excitation', f'{REASONS["weak_excitation"]}: {why}'
        if rnote:
            weak = rnote + (f'; {weak}' if weak else '')
        p0 = ref[j] * (D @ A[:, k])
        pred = np.full(6, np.nan)
        pred[rows] = p0[rows]
        meas = np.full(6, np.nan)
        meas[rows] = cx.Bm[rows, j]
        v = Verdict(j, spec.thrusters[j].name, verdict, post, gh, gsd,
                    angle_deg=ang if verdict == 'misoriented' else float('nan'),
                    slot=k if verdict == 'permuted' else None, measured=meas, predicted=pred)
        v.reason = reason
        v.evidence = _evidence(v, rows, spec) + (f'; {weak}' if weak else '')
        if verdict == 'inconclusive':
            v.evidence += f' (would read {best_h})'
        verdicts.append(v)
    # session model columns (hypothesised direction x conditional gain along it): the reference for segment health,
    # free of the unexcited combinations that contaminate the raw column estimates under mixed driving
    model = np.zeros((6, n))
    for j in range(n):
        if cls[j] == 'dead':
            continue
        sj, tj = st(j, cols[:, j], ref[j])
        gj = tj / sj if sj > 0 else 0.0
        model[rows, j] = gj * ref[j] * (D[rows] @ cols[:, j])
    gate = _perm_gate(verdicts, perm, float(scores[best] - S_id), pas, cx, spec)
    if gate['demoted']:
        perm = [k if verdicts[j].verdict == 'dead' else j for j, k in enumerate(perm)]
    Dout = np.full(6, np.nan)
    Dout[rows] = np.diag(D)[rows]
    grp_of = {j: gr for gr in pas['groups'] for j in gr}
    return TestResult(verdicts, Dout, pas['groups'], perm, float(scores[best] - S_id),
                      meta={'delay': fit.delay, 'lag': fit.lag, 'ref': ref.tolist(), 'grp_of': grp_of, 'Minv': D,
                            'assignments': {str(list(k_)): round(float(s_ - S_id), 2) for k_, s_ in
                                            sorted(scores.items(), key=lambda x: -x[1])[:5]},
                            'perm_gate': gate, 'rot': rot_meta,
                            'gain_sd_marg': [round(float(x), 3) for x in gsd_m]},
                      model=model)



def _perm_gate(verdicts, perm, margin, pas, cx, spec):
    """Demote 'permuted' to inconclusive ("possible swap ...: pulse each on its own to confirm") unless (a) the best
    assignment beats the described wiring by PERM_MARGIN x the residual dispersion (chi2 / dof of the best
    configuration, >= 1: a misfit the noise model does not cover inflates every margin) and (b) at most
    PERM_BAD_FRAC of the channels it keeps in place are faulty or abstaining (a run the model fails on everywhere
    buys a rewiring cheaply). Mutates ``verdicts``; returns the gate's inputs and decision (verdicts before it)."""
    n, rows = cx.n, cx.rows
    dof = max(len(rows) * n - n - len(rows), 1)
    phi = max(1.0, pas.get('chi2', 0.0) / dof)
    kept = [j for j in range(n) if perm[j] == j]
    bad = sum(verdicts[j].verdict != 'ok' for j in kept) / max(len(kept), 1)
    pj = [j for j in range(n) if verdicts[j].verdict == 'permuted']
    why = []
    if margin < PERM_MARGIN * phi:
        why.append(f'margin {margin:.1f} < {PERM_MARGIN:g} x dispersion {phi:.2f}')
    if bad > PERM_BAD_FRAC:
        why.append(f'{bad:.0%} of the other channels faulty or abstaining')
    out = {'margin': round(margin, 2), 'phi': round(phi, 3), 'bad': round(bad, 3), 'permuted': pj,
           'slots': [perm[j] for j in pj], 'raw': [v.verdict for v in verdicts], 'demoted': bool(pj and why)}
    if not out['demoted']:
        return out
    for j in pj:
        v = verdicts[j]
        k = perm[j]
        partner = [i for i in range(n) if perm[i] == j]
        swap = f'{v.name}<->{spec.thrusters[k].name}' if partner == [k] else \
            f'{v.name} driving {spec.thrusters[k].name}'
        v.verdict, v.slot, v.reason = 'inconclusive', None, 'possible_swap'
        v.evidence += (f'; possible swap of {swap}: pulse each on its own to confirm ({"; ".join(why)})')
    return out


AX = 'XYZKMN'


def _evidence(v, rows, spec):
    m = ' '.join(f'{AX[i]}{v.measured[i]:+.3g}' for i in rows)
    p = ' '.join(f'{AX[i]}{v.predicted[i]:+.3g}' for i in rows)
    s = (f'measured [{m}] vs described [{p}] (per N); gain {v.gain:+.2f} +- {v.gain_sd:.2f}; '
         f'P(ok) {v.posterior.get("ok", 0):.2f}')
    if v.verdict == 'permuted' and v.slot is not None:
        s += f'; looks like thruster {spec.thrusters[v.slot].name}'
    if v.verdict == 'misoriented':
        s += f'; axis off by ~{v.angle_deg:.0f} deg'
    return s
