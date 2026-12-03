"""Vehicle card, prior over the identifiable parameters, truth draws, Bayesian linear posterior, information and H_R.

Parameterisation. phi = the free columns of ``fit.regressor(v, ..., anchor="bollard")``: added mass, masked Theta
entries, reverse thrust gains (thr) / reverse prop gain and rudder gains (fin). With the bollard anchor these are the
identifiable combinations of the identifier class (theory.md §3; fit.py docstring), so parameter error is reported in
this parameterisation, against the pseudo-true phi* = ``fit.fit_oracle(truth)`` (the best identifier-class model on
unlimited noise-free truth data; the truth has terms outside the class).

Prior (the "vehicle card" the designer knows): mean = nominal coefficients restricted to the identifier class; diagonal
covariance with relative standard deviations by parameter class (REL_SD). The truth of each seed is a log-normal draw
around the nominal values with the same relative spreads (clipped at 2 sd), plus truth-only Theta entries, a perturbed
actuator lag and a perturbed (but bollard-calibrated, i.e. known) forward gain. NOTE: prior and truth come from the
same nominal card here (exploratory; goal.md §6 independence is not met by this pilot; truth tier F1-planar).

Control relevance (theory.md §1, §4): R(phi_hat) ~ 1/2 (phi_hat - phi*)^T H_R (phi_hat - phi*). H_R is the Gauss-Newton
Hessian of the closed-loop task cost with respect to the model the controller recipe is synthesised from, evaluated
on the prior-mean card (no truth knowledge; the same H_R is given to every arm).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from .. import control as C
from .. import fit as F
from .. import planar as P
from .. import tasks as T

REL_SD = dict(MA=0.30, TH=0.50, COR=0.30, KR=0.20, GD=0.30, LAG=0.30, KF=0.10, TRUTH_ONLY=0.50)
SIG_A = np.array([0.02, 0.02, 0.03])        # accelerometer / differentiated-gyro noise (m/s^2, rad/s^2)
SIG_V = np.array([0.01, 0.01, 0.005])       # velocity noise (m/s, rad/s): Case P (position fixes + IMU)
HALF_LEN = {"rov": 0.23, "cat": 0.70, "torpedo": 0.80}
COR_KEYS = {(0, P.IDX["vr"]), (1, P.IDX["ur"]), (2, P.IDX["uv"])}


@dataclass
class Card:
    """What the designer knows: the nominal vehicle (identifier class), the prior over phi, sensors and H_R."""
    v: P.Vehicle                     # nominal vehicle restricted to the identifier class
    names: list                      # all regressor names (fit.regressor order)
    free: list                       # indices of free (estimated) names
    known: list                      # anchored names
    mu0: np.ndarray                  # prior mean over free names
    sd0: np.ndarray                  # prior sd over free names
    sig_eq: np.ndarray               # (3,) equation-noise std per DOF (force units)
    half_len: float
    H_R: np.ndarray = None           # (p, p), set by compute_HR
    hr_info: dict = field(default_factory=dict)
    extras: list = field(default_factory=list)       # structure ensemble: out-of-mask Theta terms (d, k)
    extra_sets: list = field(default_factory=list)   # index lists into extras, one per alternative structure
    sdE: np.ndarray = None                           # prior sd of each extra term
    P_task: np.ndarray = None                        # (p, q) projection of extra-term forces on phi over tasks

    @property
    def p(self):
        return len(self.free)

    @property
    def free_names(self):
        return [self.names[j] for j in self.free]


def names_of(v, anchor="bollard"):
    z = np.zeros((1, 3))
    a = np.zeros((1, v.n_act))
    _, _, names, known, free, _ = F.regressor(v, z, a, P.phi_np(z), z, anchor)
    return names, known, free


def value_of(v, params, nm):
    if nm[0] == "MA":
        return (params["M"] - v.mrb)[nm[1], nm[2]]
    if nm[0] == "TH":
        return params["Theta"][nm[1], nm[2]]
    if nm[0] == "KF":
        return params["kf"][nm[1]]
    if nm[0] == "KR":
        return params["kr"][nm[1]]
    if nm[0] == "GD":
        return params["Gd"][nm[1]]
    raise ValueError(nm)


def phi_of(v, params, names, idx):
    return np.array([value_of(v, params, names[j]) for j in idx], float)


def assemble(v, card, phi_free):
    """Full parameter dict from the free vector (anchored entries from ``v``, i.e. their calibrated values)."""
    sol = np.zeros(len(card.names))
    sol[card.free] = phi_free
    for nm in card.known:
        sol[card.names.index(nm)] = F._true_value(v, nm)
    return F._assemble(v, card.names, sol)


def in_class(v):
    v = copy.deepcopy(v)
    th = v.params["Theta"].copy()
    th[~v.mask] = 0.0
    v.params["Theta"] = th
    return v


def _sd_of(v, nm, nominal):
    MA = np.diag(v.params["M"] - v.mrb)
    if nm[0] == "MA":
        return REL_SD["MA"] * max(abs(nominal), 0.05 * v.mrb[nm[1], nm[1]] if nm[1] == nm[2] else 0.05)
    if nm[0] == "TH":
        d, k = nm[1], nm[2]
        if v.kind == "thr" and (d, k) in COR_KEYS:      # Coriolis entries follow the (uncertain) added mass
            sm = REL_SD["MA"] * np.abs(MA)
            return {P.IDX["vr"]: sm[1], P.IDX["ur"]: sm[0], P.IDX["uv"]: np.hypot(sm[0], sm[1])}[k] + 1e-3
        return REL_SD["TH"] * max(abs(nominal), 0.05)
    if nm[0] == "KR":
        return REL_SD["KR"] * abs(nominal)
    if nm[0] == "GD":
        return REL_SD["GD"] * max(abs(nominal), 0.1)
    raise ValueError(nm)


def make_card(family):
    v = in_class(P.FAMILIES[family]())
    names, known, free = names_of(v)
    mu0 = phi_of(v, v.params, names, free)
    sd0 = np.array([_sd_of(v, names[j], mu0[i]) for i, j in enumerate(free)])
    sig_eq = SIG_A * np.abs(np.diag(v.params["M"]))
    card = Card(v=v, names=names, free=free, known=known, mu0=mu0, sd0=sd0, sig_eq=sig_eq,
                half_len=HALF_LEN[v.name])
    card.fam = family
    return card


def draw_truth(family, rng):
    """A truth vehicle around the nominal card: log-normal factors (clipped at 2 sd) on the identifier-class
    coefficients, truth-only Theta entries, lags and the (bollard-calibrated) forward gains."""
    v = P.FAMILIES[family]()
    p = {k: np.array(val, float, copy=True) for k, val in v.params.items()}
    f = lambda s: float(np.exp(s * np.clip(rng.normal(), -2, 2)))
    MA = p["M"] - v.mrb
    for i in range(3):
        MA[i, i] *= f(REL_SD["MA"])
    if v.kind == "fin":
        s = f(REL_SD["MA"])
        MA[1, 2] *= s
        MA[2, 1] *= s
    p["M"] = v.mrb + MA
    for d in range(3):
        for k in range(P.K):
            if p["Theta"][d, k] == 0:
                continue
            if v.kind == "thr" and (d, k) in COR_KEYS:
                continue
            p["Theta"][d, k] *= f(REL_SD["TH"] if v.mask[d, k] else REL_SD["TRUTH_ONLY"])
    p["kf"] = p["kf"] * np.array([f(REL_SD["KF"]) for _ in p["kf"]])
    p["kr"] = p["kr"] * np.array([f(REL_SD["KR"]) for _ in p["kr"]])
    if "Gd" in p:
        p["Gd"] = p["Gd"] * np.array([f(REL_SD["GD"]) for _ in p["Gd"]])
    p["lag"] = p["lag"] * np.array([f(REL_SD["LAG"]) for _ in p["lag"]])
    if v.kind == "thr":
        p = F.coriolis_consistent(v, p)
    v.params = p
    return v


CORNER, ZCLIP = 2.0, 2.0     # robust-set corner level and random-draw clip (sd); gen priors use (1.0, 1.5)


def robust_set(card, n=40, seed=0):
    """Prior parameter samples used for footprints: corners (low damping + high gain + low added mass, and the
    opposite) plus random 2-sd-clipped draws. Returns a list of param dicts (lag included)."""
    rng = np.random.default_rng(seed)
    v = card.v
    out = []
    for i in range(n):
        if i == 0:
            z = np.zeros(card.p)
            zl = 0.0
        elif i in (1, 2):
            sgn = CORNER / 2 if i == 1 else -CORNER / 2   # joint corners at CORNER sd on every parameter at once
            z = np.zeros(card.p)
            for k, nm in enumerate(card.free_names):
                if nm[0] == "MA":
                    z[k] = -2 * sgn
                elif nm[0] == "TH":
                    z[k] = -2 * sgn if card.mu0[k] < 0 else 2 * sgn     # shrink damping magnitude
                else:
                    z[k] = 2 * sgn
            zl = 2 * sgn
        else:
            z = np.clip(rng.normal(size=card.p), -ZCLIP, ZCLIP)
            zl = float(np.clip(rng.normal(), -ZCLIP, ZCLIP))
        rel = card.sd0 / np.maximum(np.abs(card.mu0), 1e-9)
        # log-normal around the prior mean: for gains a positive z is larger, for damping (negative mean) a
        # negative z is a smaller magnitude
        corner, zclip = (1.0, 1.5) if getattr(card, "source", "nominal") == "gen" else (CORNER, ZCLIP)
        if i in (1, 2):
            z = z * corner / 2.0
        z = np.clip(z, -zclip, zclip)
        phi = card.mu0 * np.exp(np.clip(rel, 0, 1.0) * z)
        p = assemble(v, card, phi)
        p["lag"] = v.params["lag"] * np.exp(REL_SD["LAG"] * zl)
        out.append(sanitize(card, p))
    return out


def sanitize(card, p):
    """Keep a planning model physical: added mass >= -0.5 M_RB, diagonal damping dissipative."""
    v = card.v
    p = {k: np.array(val, float, copy=True) for k, val in p.items()}
    M = p["M"]
    for i in range(3):
        M[i, i] = max(M[i, i], 0.5 * v.mrb[i, i])
    if v.kind == "fin":
        lim = 0.9 * np.sqrt(M[1, 1] * M[2, 2])
        M[1, 2] = M[2, 1] = np.clip(M[1, 2], -lim, lim)
    p["M"] = M
    for d, bs in [(0, ["u", "u|u|"]), (1, ["v", "v|v|"]), (2, ["r", "r|r|"])]:
        for b in bs:
            k = P.IDX[b]
            nom = v.params["Theta"][d, k]
            if nom < 0:
                p["Theta"][d, k] = min(p["Theta"][d, k], 0.1 * nom)
    if "kr" in p:
        p["kr"] = np.maximum(p["kr"], 0.2 * v.params["kr"])
    return p


# ------------------------------------------------------------------------------------------------- posterior
def _psd(F):
    w, V = np.linalg.eigh(0.5 * (F + F.T))
    return (V * np.maximum(w, 0.0)) @ V.T


class Posterior:
    """Gaussian linear posterior over phi (free names). Information is accumulated in prior-sd-normalised
    coordinates psi = (phi - mu0) / sd0, so log det and the ridge are scale-free. ``prior`` False gives the
    classical data-only information (with a small ridge) used by the classical D-opt baselines for *planning*;
    the estimate reported for every arm always uses the prior (shared estimator)."""

    def __init__(self, card):
        self.card = card
        p = card.p
        self.F_raw = np.zeros((p, p))   # data information in psi coordinates (EIV-corrected, may be indefinite)
        self.F = np.zeros((p, p))       # its PSD projection (used for the posterior)
        self.g = np.zeros(p)            # data score A^T W (b - A mu0), psi coordinates
        self.n_rows = 0
        q = len(card.extras)
        self.FAE, self.FEE, self.gE = np.zeros((p, q)), np.zeros((q, q)), np.zeros(q)
        self.rWr = 0.0
        self.lag_scale = 1.0

    def add_rows(self, A, b, w, corr=None, E=None):
        """Add weighted rows. ``corr`` (from sim.rows) subtracts the errors-in-variables terms of the normal
        equations (bias-compensated LS); the data information is kept positive semi-definite."""
        s = self.card.sd0
        As = A * s[None, :]
        r = b - A @ self.card.mu0
        Fd = (As * w[:, None]).T @ As
        gd = (As * w[:, None]).T @ r
        if corr is not None:
            S = np.outer(s, s)
            Fd = Fd - corr["C_AA"] * S
            # score correction: E[E^T W (e - E mu0)] = C_Ab - C_AA mu0, in psi coordinates
            gd = gd - s * (corr["C_Ab"] - corr["C_AA"] @ self.card.mu0)
        self.F_raw = self.F_raw + Fd
        self.F = _psd(self.F_raw)
        self.g += gd
        self.n_rows += len(b)
        self.rWr += float(r @ (w * r))
        if E is not None and E.shape[1]:
            self.FAE += (As * w[:, None]).T @ E
            self.FEE += (E * w[:, None]).T @ E
            self.gE += (E * w[:, None]).T @ r

    def add_direct(self, idx, values, sds):
        """Direct pseudo-observations phi[idx] = values +- sds (bollard / bench measurements)."""
        for j, val, sd in zip(idx, values, sds):
            e = np.zeros(self.card.p)
            e[j] = self.card.sd0[j]
            self.F_raw = self.F_raw + np.outer(e, e) / sd ** 2
            self.g += e * (val - self.card.mu0[j]) / sd ** 2
        self.F = _psd(self.F_raw)

    def precision(self, prior=True, F_extra=None, ridge=1e-3):
        L = self.F + (np.eye(self.card.p) if prior else ridge * np.eye(self.card.p))
        return L if F_extra is None else L + F_extra

    def mean(self):
        L = self.precision(True)
        return self.card.mu0 + self.card.sd0 * np.linalg.solve(L, self.g)

    def cov_psi(self, prior=True):
        return np.linalg.inv(self.precision(prior))

    def cov(self):
        s = self.card.sd0
        return self.cov_psi(True) * np.outer(s, s)

    def logdet(self, prior=True):
        return float(np.linalg.slogdet(self.precision(prior))[1])

    def a_hr(self, prior=True):
        return a_hr(self.card, self.precision(prior))

    def structures(self):
        """Posterior of each alternative structure (identifier mask + extra terms set k), fitted jointly with phi on
        the data so far: list of (idx, mean_E, S_E = cov_E + mean mean^T)."""
        out = []
        L0 = np.eye(self.card.p) + self.F
        for idx in self.card.extra_sets:
            idx = list(idx)
            q = len(idx)
            Lj = np.block([[L0, self.FAE[:, idx]],
                           [self.FAE[:, idx].T, self.FEE[np.ix_(idx, idx)] + np.diag(1 / self.card.sdE[idx] ** 2)]])
            gj = np.concatenate([self.g, self.gE[idx]])
            Cj = np.linalg.inv(Lj)
            m = Cj @ gj
            mE, cE = m[-q:], Cj[-q:, -q:]
            out.append((idx, mE, cE + np.outer(mE, mE)))
        return out

    def copy(self):
        q = Posterior(self.card)
        q.F, q.F_raw, q.g, q.n_rows = self.F.copy(), self.F_raw.copy(), self.g.copy(), self.n_rows
        q.FAE, q.FEE, q.gE = self.FAE.copy(), self.FEE.copy(), self.gE.copy()
        q.rWr, q.lag_scale = self.rWr, self.lag_scale
        return q


EXTRA_SETS = {
    "thr": [[(1, "r"), (2, "v")], [(1, "|v|r"), (2, "|r|v")], [(1, "|r|v"), (2, "|v|r")], [(0, "uu")],
            [(1, "uv"), (2, "ur")]],
    "fin": [[(1, "v"), (2, "r")], [(1, "|r|v"), (2, "|v|r")], [(1, "|v|r"), (2, "|r|v")],
            [(0, "rr"), (1, "r|r|"), (2, "v|v|")], [(1, "r"), (2, "v")]],
}


def setup_structures(card, sdE_fn=None):
    """Define the structure ensemble on the card: alternative structures = identifier mask + each extra set."""
    v = card.v
    terms, sets = [], []
    for st in EXTRA_SETS[v.kind]:
        idx = []
        for d, b in st:
            k = P.IDX[b]
            if v.mask[d, k]:
                continue
            if (d, k) not in terms:
                terms.append((d, k))
            idx.append(terms.index((d, k)))
        if idx:
            sets.append(idx)
    card.extras, card.extra_sets = terms, sets
    if sdE_fn is not None:
        card.sdE = np.asarray(sdE_fn(card, terms), float)
    else:      # nominal cards: 0.5 x the largest in-class damping magnitude of the row, per unit
        th = np.abs(v.params["Theta"])
        card.sdE = np.array([0.25 * max(th[d].max(), 1e-3) for d, k in terms])
    return card


def extra_cols(card, nu):
    """Regressor columns of the extra terms (sample-major rows, force sign as fit.regressor: -phi_k at dof d)."""
    ph = P.phi_np(nu)
    N = len(nu)
    E = np.zeros((N, 3, len(card.extras)))
    for j, (d, k) in enumerate(card.extras):
        E[:, d, j] = -ph[:, k]
    return E.reshape(N * 3, -1)


def bias_cost(card, L, C, structs):
    """Expected model-form term mean_k tr(H_R G_k S_k G_k^T), G_k = L^-1 C[:, k] - P_task[:, k] (psi coordinates):
    the MAP estimate of the identifier class absorbs extra-term forces as weighted by the design (L^-1 C) while the
    control-relevant target absorbs them as weighted by the task envelope (P_task). L (..., p, p), C (..., p, q)."""
    H = H_psi(card)
    X = np.linalg.solve(L, C)
    tot = 0.0
    for idx, mE, S in structs:
        G = X[..., :, idx] - card.P_task[:, idx]
        tot = tot + np.einsum("...ij,jk,...lk,li->...", G, S, G, H)
    return tot / max(len(structs), 1)


def task_projection(card, recipe="lqr"):
    """P_task from the nominal closed-loop task trajectories (prior-mean card controlling itself)."""
    from . import sim as S_
    v = card.v
    tasks = design_tasks(card)
    ep = C.make_episode(v, recipe, traj=True)
    p = sanitize(card, assemble(v, card, card.mu0))
    tp, mp0 = P.to_jax(p), C.prep_model(v, p)
    AA = np.zeros((card.p, card.p))
    AE = np.zeros((card.p, len(card.extras)))
    for tn, task in tasks.items():
        mp, g = _gains(card, mp0, task, tn, recipe)
        _, _, xs, cm = ep(tp, mp, g, jnp.asarray(task["ref"]), jnp.asarray(task["cur"]), jnp.asarray(task["x0"]))
        xs, cm = np.asarray(xs, float), np.asarray(cm, float)
        a, _ = S_.reconstruct_actuator(v, p["lag"], cm)
        nu = xs[:, 3:6]
        nd = np.linalg.solve(p["M"], (P.phi_np(nu) @ p["Theta"].T + F._tau_np(v, nu, a)).T).T
        Af, *_ = F.regressor(v, nu, a, P.phi_np(nu), nd, "bollard")
        E = extra_cols(card, nu)
        w = row_weights(card, len(nu), base_var=eff_var(card, p, nu, a)) / (len(nu) * len(tasks))
        As = Af * card.sd0[None, :]
        AA += (As * w[:, None]).T @ As
        AE += (As * w[:, None]).T @ E
    ridge = 1e-3 * np.trace(AA) / card.p
    card.P_task = np.linalg.solve(AA + ridge * np.eye(card.p), AE)
    return card.P_task


class PlainLSPosterior(Posterior):
    """Plain least squares (practitioner arm): no prior (a 1e-6 ridge in prior-sd units only fixes directions the data
    never excite at the prior value), per-axis constant weights, no EIV correction, nominal lag."""

    def precision(self, prior=True, F_extra=None, ridge=1e-6):
        L = self.F + 1e-6 * np.eye(self.card.p)
        return L if F_extra is None else L + F_extra


LAG_SCALES = (0.6, 0.8, 1.0, 1.25, 1.55, 1.9)


class LagProfilePosterior(Posterior):
    """Shared estimator with the actuator lag profiled out: one Gaussian posterior per lag scale (actuator states
    reconstructed with scale x card lag), the active one minimising the profile objective
    r^T W r - g^T L^-1 g (+ prior term). Attributes of the active member are mirrored on self, so planners use
    the estimated lag transparently (``lag_scale``)."""

    def __init__(self, card, scales=LAG_SCALES):
        super().__init__(card)
        self.members = {s: Posterior(card) for s in scales}
        for s, m in self.members.items():
            m.lag_scale = s
        self._sync()

    def objective(self, m):
        L = m.precision(True)
        return m.rWr - float(m.g @ np.linalg.solve(L, m.g))

    def _sync(self):
        best = min(self.members.values(), key=self.objective) if any(m.n_rows for m in self.members.values()) \
            else self.members[1.0] if 1.0 in self.members else next(iter(self.members.values()))
        for k in ("F", "F_raw", "g", "n_rows", "FAE", "FEE", "gE", "rWr", "lag_scale"):
            setattr(self, k, getattr(best, k))

    def add_rows_member(self, s, *args, **kw):
        self.members[s].add_rows(*args, **kw)

    def add_direct(self, idx, values, sds):
        for m in self.members.values():
            m.add_direct(idx, values, sds)
        self._sync()

    def copy(self):
        q = LagProfilePosterior.__new__(LagProfilePosterior)
        q.card = self.card
        q.members = {s: m.copy() for s, m in self.members.items()}
        q._sync()
        return q


def H_psi(card):
    s = card.sd0
    return card.H_R * np.outer(s, s)


def a_hr(card, L):
    """tr(H_R Sigma) for precision L in psi coordinates."""
    return float(np.trace(np.linalg.solve(L, H_psi(card))))


def dphi_np(nu):
    """d phi / d nu for planar.BASIS: (N, K, 3)."""
    nu = np.asarray(nu, float)
    u, v, r = nu[:, 0], nu[:, 1], nu[:, 2]
    z, o = np.zeros_like(u), np.ones_like(u)
    du = [o, z, z, 2 * np.abs(u), z, z, z, r, v, z, z, z, 2 * u]
    dv = [z, o, z, z, 2 * np.abs(v), z, r, z, u, z, np.sign(v) * r, np.abs(r), z]
    dr = [z, z, o, z, z, 2 * np.abs(r), v, u, z, 2 * r, np.abs(v), np.sign(r) * v, z]
    return np.stack([np.stack(du, 1), np.stack(dv, 1), np.stack(dr, 1)], 2)


def eff_var(card, p, nu, a):
    """Effective equation-noise variance per row (N, 3) at model p: accelerometer noise through the mass matrix
    plus velocity noise through the velocity-dependent forces (effective-variance weighting; shared by the
    estimator and every model-based planner)."""
    v = card.v
    G = np.einsum("dk,nkj->ndj", np.asarray(p["Theta"]), dphi_np(nu))          # (N, 3 dof, 3 vel)
    if v.kind == "fin":
        G[:, :, 0] += np.asarray(p["Gd"])[None, :] * (2 * np.abs(nu[:, 0]) * a[:, 1])[:, None]
    return card.sig_eq[None, :] ** 2 + np.einsum("ndj,j->nd", G ** 2, SIG_V ** 2)


def row_weights(card, N, extra_var=None, base_var=None):
    """Weights for regressor rows (sample-major, 3 per sample). ``base_var`` (N, 3) replaces the constant
    accelerometer-only variance (e.g. eff_var)."""
    var = np.tile(card.sig_eq ** 2, N) if base_var is None else np.asarray(base_var).reshape(-1)
    if extra_var is not None:
        var = var + extra_var.reshape(-1)
    return 1.0 / var


def info_psi(card, A, w):
    As = A * card.sd0[None, :]
    return (As * w[:, None]).T @ As


# ------------------------------------------------------------------------------------------------- H_R
def _residuals(kind, g, xs, ref, cmds, n):
    """Residual vector whose squared norm is the episode's summed stage cost (control.stage_residual, the harness's
    public form) plus the effort term."""
    import jax
    refn = jnp.concatenate([ref[1:], ref[-1:]], 0)
    r = jax.vmap(lambda x, rr: C.stage_residual(kind, g, x, rr))(xs, refn)
    return jnp.concatenate([r, np.sqrt(C.LAM_U / n) * cmds], 1).reshape(-1)


def design_tasks(card):
    """Task suite the design aims at: the MVE-Q1 frozen in-envelope suite of the family when known, else the
    tasks.tasks_for in-envelope tasks."""
    v = card.v
    allt = T.tasks_for(v)
    fam = getattr(card, "fam", None)
    if fam is not None:
        from . import q1regret as Q
        try:
            return {k: allt[k] for k in Q.suite(fam)}
        except Exception:
            pass
    return {k: t for k, t in allt.items() if t["env"] == "in"}


def _gains(card, mp, task, tn, recipe):
    from . import q1regret as Q
    v = card.v
    fam = getattr(card, "fam", None)
    h = tuple(Q.load_hyper().get(fam, {}).get(tn, {}).get(recipe, (1.0, 1.0)))
    if recipe in ("lqr", "mpc", "ctpid") and fam is not None:
        return C.recipe_setup(v, mp, task, tn, recipe, h)
    g = C.base_gains(v, task)
    if recipe == "lqr":
        g.update(C.lqr_gain(v, mp, task, tn))
    return mp, g


def compute_HR(card, recipe="lqr", rel_h=0.05):
    """Gauss-Newton H_R of the MVE-Q1 relative regret: tasks = design_tasks (frozen suite), weights
    w_tau = 1 / (|T| J_tau) with J_tau the prior card controlling itself (the designer cannot know J*), recipe gains
    from the frozen-rule hyperparameters. Plant = controller design model = prior-mean card. Central differences with
    step rel_h * sd0. Default recipe: LQR (primary and cheap; MPC's H_R would need ~2 p MPC episodes per task)."""
    v = card.v
    tasks = design_tasks(card)
    ep = C.make_episode(v, recipe, traj=True)
    tp = P.to_jax(v.params)
    H = np.zeros((card.p, card.p))
    per, Jn = {}, {}
    for tn, task in tasks.items():
        ref, cur, x0 = jnp.asarray(task["ref"]), jnp.asarray(task["cur"]), jnp.asarray(task["x0"])
        Tn = ref.shape[0]

        def resid(phi):
            p = sanitize(card, assemble(v, card, phi))
            mp, g = _gains(card, C.prep_model(v, p), task, tn, recipe)
            _, _, xs, cm = ep(tp, mp, g, ref, cur, x0)
            return np.asarray(_residuals(v.kind, g, xs, ref, cm, v.n_act), float)
        r0 = resid(card.mu0)
        Jn[tn] = float(r0 @ r0 / Tn)
        J = np.zeros((len(r0), card.p))
        for j in range(card.p):
            h = rel_h * card.sd0[j]
            e = np.zeros(card.p)
            e[j] = h
            J[:, j] = (resid(card.mu0 + e) - resid(card.mu0 - e)) / (2 * h)
        Ht = 2.0 / Tn * J.T @ J / (len(tasks) * max(Jn[tn], 1e-9))
        per[tn] = float(np.trace(Ht * np.outer(card.sd0, card.sd0)))
        H += Ht
    card.H_R = 0.5 * (H + H.T)
    card.hr_info = dict(recipe=recipe, tasks=list(tasks), J_prior=Jn, tr_HR_prior_per_task=per,
                        note="Gauss-Newton Hessian of the relative task-cost increase wrt the design model, "
                             "at the prior mean (Q1 weights with J at the prior card)")
    return card.H_R
