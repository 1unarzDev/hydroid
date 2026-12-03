"""EST-CORE: the single estimation core for every data pathway (autonomous design runs, manual driving, existing logs).

    res = estimate(data, structure, prior=None, method="oe" | "ee", anchors=None, qualify=True, **opts)

data
    * a ``hydroid_research.data.schema.VehicleLog`` (log / manual / autonomous mission pathway): qualification
      (est.qualify), equation-error initialisation on velocities (ground-truth or pose-derived, never a DVL is
      required), then the output-error / disturbance-state MAP smoother (est.oe; default method) or the row-wise
      scale-free equation-error fit (method="ee");
    * a list of design-executed segments (the design pathway; dicts with measured ``nu``, ``nudot`` and the executed
      ``cmds``, or direct pseudo-observations ``{"direct": {"idx", "values", "sds"}}`` e.g. bollard pulls): the
      equation-error MAP estimator of hydroid_research.design (Gaussian prior, Soederstroem EIV bias compensation,
      effective-variance weights, actuator-lag profiling, structure ensemble), ported here (method="ee"; OE needs
      position/heading measurements, which design segments do not carry).

structure (``CoreStructure``)
    basis mask per DOF (rows, in hydroid_research.core.card feature names), thruster model (``thr_shared`` = identical
    thrusters, ``thr_per`` = per-thruster gains, ``fin``, ``wrench``), optional deadband and voltage law (``deadband``
    = 0 and ``gamma`` = 0 switch them off), actuator lag / command delay "free" (estimated: OE input model; EE lag scan),
    "fixed", or "profile" (EE: profiled over scale factors, the design estimator). ``coords`` = "scale_free"
    (C = M^-1 [Theta | actuator gains], D0021; no anchor needed) or "anchored" (the force-unit coordinates of
    fit.regressor with bollard anchors, the design pathway; results are mapped to scale-free coordinates by the
    delta method).

prior (``GaussianPrior``)   Gaussian prior on the estimated coordinates -> MAP (OE: prior rows in the LM problem;
    EE: information-form update). None = data only.

Result (``EstimateResult``): posterior mean / covariance in scale-free coordinates with three covariance options
(``covs["fim"]`` Gauss-Newton / Fisher, ``covs["sandwich"]`` block-robust (HC1-scaled) sandwich A^-1 B A^-1 with
B = sum of outer products of per-block scores, ``covs["bootstrap"]`` block-weighted (Bayesian) bootstrap with warm
refits), the disturbance model, the qualification summary, an identifiability report (est.reparam.identifiability on
the information matrix) and a ModelCard (hydroid_research.core.adapters / hydroid_research.core.card).
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from ..core import adapters as AD
from ..core.card import BASIS, DOFS, DataProvenance, ModelCard, Posterior as CardPosterior, SegmentRecord, Structure
from ..data.quality import gap_mask, sg_filter
from ..data.schema import VehicleLog
from . import oe as OE
from .logsim import GAMMA_V, V_NOM, phi_np

K = len(BASIS)
LAG_SCALES = (0.6, 0.8, 1.0, 1.25, 1.55, 1.9)      # == hydroid_research.design.model.LAG_SCALES
COV_OPTIONS = ("fim", "sandwich", "bootstrap")
DEFAULT_COV = "sandwich"   # EST-CORE coverage study: block sandwich covers best in-class and on F1b (bootstrap with a
                           # frozen noise model is narrower than FIM); docs/experiments/EST-CORE


# ============================================================================= structure
@dataclass
class CoreStructure:
    """Model structure handed to the core (see module docstring)."""
    actuator_model: str                    # thr_shared | thr_per | fin | wrench
    rows: list                             # per DOF: free feature names (hydroid_research.core.card names)
    kind: str = "thr"                      # thr | fin | wrench
    n_act: int = 0
    B: np.ndarray = None                   # (3, n) thruster geometry (thr)
    deadband: float = 0.0
    gamma: float = 0.0                     # voltage exponent (0 = no voltage model)
    v_nom: float = V_NOM
    bias: bool = False
    lag: str = "free"                      # free | fixed | profile
    lag_value: object = None               # (n,) or scalar time constant(s) [s] (fixed / profile centre / OE start)
    lag_scales: tuple = LAG_SCALES
    delay: str = "free"                    # free | fixed
    delay_s: float = 0.0
    coords: str = "scale_free"             # scale_free | anchored
    vehicle: object = None                 # planar.Vehicle template (geometry, mask, M_RB, bounds) if known
    thrust_map: object = None              # hydroid_research.data.t200-like map (qualification / wrench inputs)
    extras: list = field(default_factory=list)       # anchored: out-of-mask Theta terms (d, k) of the ensemble
    extra_sets: list = field(default_factory=list)
    extra_sd: np.ndarray = None
    label: str = "mask"

    # ---- constructors
    @classmethod
    def from_vehicle(cls, v, actuator_model="auto", deadband=0.0, gamma=0.0, cls_="mask", **kw):
        """Identifier class of a planar.Vehicle in scale-free coordinates (adapters.scale_free rows)."""
        rows, _, am = AD.scale_free(v, None, actuator_model, cls_)
        kind = "thr" if am.startswith("thr") else am
        return cls(am, rows, kind=kind, n_act=v.n_act, B=np.asarray(v.params["B"], float) if v.kind == "thr" else None,
                   deadband=deadband, gamma=gamma, vehicle=v, lag_value=np.asarray(v.params["lag"], float),
                   delay_s=float(v.delay_s), **kw)

    @classmethod
    def from_mine_spec(cls, spec, v=None, **kw):
        """Exactly the coordinates of an est.mine.Spec (identical thrusters, bench deadband + voltage law)."""
        ren = {"kf_prop": "prop+", "kr_prop": "prop-", "rud": "rud"}
        rows = []
        for d in range(3):
            r = []
            for n in spec.names[d]:
                if spec.kind == "thr" and n in ("kf", "kr"):
                    r.append(f"thr{'+' if n == 'kf' else '-'}[{DOFS[d]}]")
                else:
                    r.append(ren.get(n, n))
            rows.append(r)
        am = "thr_shared" if spec.kind == "thr" else "fin"
        kw.setdefault("lag_value", None if v is None else np.asarray(v.params["lag"], float))
        kw.setdefault("delay_s", 0.0 if v is None else float(v.delay_s))
        return cls(am, rows, kind=spec.kind, n_act=spec.n_act, B=None if spec.B is None else np.asarray(spec.B, float),
                   deadband=float(spec.db), gamma=float(spec.gamma), vehicle=v, **kw)

    @classmethod
    def anchored(cls, v, lag="profile", lag_value=None, extras=None, extra_sets=None, extra_sd=None, **kw):
        """Design-pathway structure: fit.regressor coordinates of ``v`` (identifier mask, bollard anchors), raw
        quadratic thrust law (no deadband, no voltage law), per-thruster gains, command delay fixed at v.delay_s."""
        am = "thr_per" if v.kind == "thr" else "fin"
        return cls(am, [[], [], []], kind=v.kind, n_act=v.n_act,
                   B=np.asarray(v.params["B"], float) if v.kind == "thr" else None, coords="anchored", lag=lag,
                   lag_value=np.asarray(v.params["lag"] if lag_value is None else lag_value, float), delay="fixed",
                   delay_s=float(v.delay_s), vehicle=v, extras=list(extras or []), extra_sets=list(extra_sets or []),
                   extra_sd=None if extra_sd is None else np.asarray(extra_sd, float), **kw)

    # ---- card view
    def card_structure(self):
        return Structure(self.actuator_model, [list(r) for r in self.rows], bias=self.bias, deadband=self.deadband,
                         gamma=self.gamma, v_nom=self.v_nom, notes=f"est.core structure ({self.label})")

    def vehicle_description(self):
        if self.vehicle is not None:
            vd = AD._vehicle_desc(self.vehicle)
            if self.actuator_model == "wrench":
                vd.kind, vd.actuator_names = "wrench", ["fX", "fY", "fN"]
            return vd
        from ..core.card import VehicleDescription
        names = ["fX", "fY", "fN"] if self.actuator_model == "wrench" else (
            [f"t{i}" for i in range(self.n_act)] if self.kind == "thr" else ["prop", "rudder"])
        n = len(names)
        return VehicleDescription("vehicle", self.kind, names, B=self.B, cmd_lo=-np.ones(n), cmd_hi=np.ones(n),
                                  lag=None if self.lag_value is None else np.atleast_1d(np.asarray(self.lag_value, float)),
                                  delay_s=float(self.delay_s))

    def _card(self, mean=None, cov=None):
        st = self.card_structure()
        names = st.coord_names
        post = CardPosterior(names, np.zeros(len(names)) if mean is None else np.asarray(mean, float),
                             None if cov is None else np.asarray(cov, float))
        return ModelCard(self.vehicle_description(), st, post)

    @property
    def feature_names(self):
        return self.card_structure().features(len(self.vehicle_description().actuator_names))

    @property
    def coord_names(self):
        return self.card_structure().coord_names

    def row_index(self):
        f = self.feature_names
        return [[f.index(n) for n in self.rows[d]] for d in range(3)]

    def features(self, nu, a, volt=None):
        """Feature matrix (N, F) = hydroid_research.core.card features (BASIS | 1 | actuator features)."""
        if not hasattr(self, "_cardcache"):
            self._cardcache = self._card()
        return self._cardcache.features_np(nu, a, volt)

    # ---- OE view
    def oe_spec(self):
        """OESpec with F = [BASIS | exo (state-independent features) | exo_uu (rudder: a_1, times u|u|)]."""
        feats = self.feature_names
        exo = [f for f in feats[K:] if f != "rud"]
        exu = ["rud"] if "rud" in feats else []
        idx = {f: i for i, f in enumerate(feats[:K])}
        idx.update({f: K + j for j, f in enumerate(exo)})
        idx.update({f: K + len(exo) + j for j, f in enumerate(exu)})
        rows = [[idx[f] for f in self.rows[d]] for d in range(3)]
        names = [list(self.rows[d]) for d in range(3)]
        gains = {}
        for d in range(3):
            g = set()
            for f in self.rows[d]:
                if self.actuator_model == "thr_shared" and f in (f"thr+[{DOFS[d]}]", f"thr-[{DOFS[d]}]"):
                    g.add(idx[f])
                elif self.actuator_model == "fin" and d == 0 and f in ("prop+", "prop-"):
                    g.add(idx[f])
                elif self.actuator_model == "wrench" and f == ["fX", "fY", "fN"][d]:
                    g.add(idx[f])
            gains[d] = g
        o = OE.OESpec(rows, names, n_exo=len(exo), n_exo_uu=len(exu), label=self.label)
        o.sign = OE.default_signs(rows, gains)
        gl = {"thr_shared": lambda d: f"thr+[{DOFS[d]}]", "wrench": lambda d: ["fX", "fY", "fN"][d]}.get(self.actuator_model)
        if gl is not None and all(gl(d) in self.rows[d] for d in range(3)):
            o.gain_local = [self.rows[d].index(gl(d)) for d in range(3)]
            if all({0, 1, 2} <= set(r) for r in rows):
                o.lin_full = True
        o._exo_names, o._exu_names = exo, exu
        return o

    def oe_features(self, af, vf):
        """(exo, exo_uu) of the OE input model at actuator states af (N, n) and voltage vf."""
        X = self.features(np.zeros((len(af), 3)), af, vf)
        feats = self.feature_names
        exo = [feats.index(f) for f in feats[K:] if f != "rud"]
        exu = af[:, 1:2].copy() if "rud" in feats else np.zeros((len(af), 0))
        return X[:, exo], exu

    def tmap(self):
        if self.thrust_map is not None:
            return self.thrust_map
        from .logsim import QuadMap
        return QuadMap(self.deadband, self.gamma)


# ============================================================================= prior / anchors
@dataclass
class GaussianPrior:
    """Gaussian prior over the estimated coordinates (order = ``names``). ``sd`` (diagonal) or ``cov``.
    ``informative`` False keeps only the coordinate scaling (psi = (phi - mean) / sd) with a fixed ``ridge`` (the
    plain-LS practitioner arm of the design study)."""
    names: list
    mean: np.ndarray
    sd: np.ndarray = None
    cov: np.ndarray = None
    informative: bool = True
    ridge: float = 1e-6

    def __post_init__(self):
        self.mean = np.asarray(self.mean, float)
        if self.sd is None and self.cov is None:
            raise ValueError("GaussianPrior needs sd or cov")
        if self.cov is not None:
            self.cov = np.asarray(self.cov, float)
            self.Lw = np.linalg.cholesky(0.5 * (self.cov + self.cov.T))
            self.diag = False
        else:
            self.sd = np.asarray(self.sd, float)
            self.Lw = np.diag(self.sd)
            self.diag = True

    @property
    def p(self):
        return len(self.mean)

    def whiten_cols(self, A):
        """A Lw (columns in psi coordinates)."""
        return A * self.sd[None, :] if self.diag else A @ self.Lw

    def unwhiten(self, z):
        return self.sd * z if self.diag else self.Lw @ z

    def oe_rows(self):
        """(mu, U) with U^T U = prior precision (OE MAP rows)."""
        U = np.diag(1.0 / self.sd) if self.diag else np.linalg.inv(self.Lw)
        return self.mean, U


@dataclass
class AnchorSet:
    """Explicit scale anchors (D0021). ``vehicle`` carries the calibrated values the anchored regressor needs
    (per-thruster forward gains from bollard pulls; fin: sway added mass) plus known geometry / weighed M_RB;
    ``items`` the card.Anchor records written to the ModelCard."""
    vehicle: object = None
    items: list = field(default_factory=list)

    @classmethod
    def bollard(cls, v):
        return cls(v, AD._anchors_bollard(v, v.params))


# ============================================================================= linear-Gaussian MAP engine (EE)
def _psd(F):
    w, V = np.linalg.eigh(0.5 * (F + F.T))
    return (V * np.maximum(w, 0.0)) @ V.T


class GaussianLinear:
    """Information-form linear-Gaussian MAP over coordinates phi with prior N(mean, Lw Lw^T), accumulated in
    whitened coordinates psi = Lw^-1 (phi - mean) (port of hydroid_research.design.model.Posterior, generic in the prior;
    identical arithmetic for a diagonal prior). Keeps per-block sufficient statistics for the sandwich covariance."""

    def __init__(self, prior: GaussianPrior, extra_sd=None, extra_sets=None, keep_blocks=True):
        self.prior = prior
        p = prior.p
        self.F_raw = np.zeros((p, p))
        self.F = np.zeros((p, p))
        self.g = np.zeros(p)
        self.n_rows = 0
        self.extra_sd = np.zeros(0) if extra_sd is None else np.asarray(extra_sd, float)
        self.extra_sets = list(extra_sets or [])
        q = len(self.extra_sd)
        self.FAE, self.FEE, self.gE = np.zeros((p, q)), np.zeros((q, q)), np.zeros(q)
        self.rWr = 0.0
        self.lag_scale = 1.0
        self.keep_blocks = keep_blocks
        self.blocks = []                 # [(Fd, gd)] per add_rows call / block id (EIV-corrected)

    @property
    def p(self):
        return self.prior.p

    def add_rows(self, A, b, w, corr=None, E=None, block=None):
        pr = self.prior
        As = pr.whiten_cols(A)
        r = b - A @ pr.mean
        Fd = (As * w[:, None]).T @ As
        gd = (As * w[:, None]).T @ r
        if corr is not None:
            if pr.diag:
                s = pr.sd
                Fd = Fd - corr["C_AA"] * np.outer(s, s)
                gd = gd - s * (corr["C_Ab"] - corr["C_AA"] @ pr.mean)
            else:
                Lw = pr.Lw
                Fd = Fd - Lw.T @ corr["C_AA"] @ Lw
                gd = gd - Lw.T @ (corr["C_Ab"] - corr["C_AA"] @ pr.mean)
        self.F_raw = self.F_raw + Fd
        self.F = _psd(self.F_raw)
        self.g = self.g + gd
        self.n_rows += len(b)
        self.rWr += float(r @ (w * r))
        if E is not None and E.shape[1]:
            self.FAE = self.FAE + (As * w[:, None]).T @ E
            self.FEE = self.FEE + (E * w[:, None]).T @ E
            self.gE = self.gE + (E * w[:, None]).T @ r
        if self.keep_blocks:
            if block is not None and self.blocks and self.blocks[-1][2] == block:
                F0, g0, _ = self.blocks[-1]
                self.blocks[-1] = (F0 + Fd, g0 + gd, block)
            else:
                self.blocks.append((Fd, gd, block))

    def add_direct(self, idx, values, sds):
        """Direct pseudo-observations phi[idx] = values +- sds (bollard / bench measurements)."""
        pr = self.prior
        for j, val, sd in zip(idx, values, sds):
            e = pr.Lw[j].copy()                      # row j of Lw: d phi_j / d psi
            self.F_raw = self.F_raw + np.outer(e, e) / sd ** 2
            self.g = self.g + e * (val - pr.mean[j]) / sd ** 2
        self.F = _psd(self.F_raw)

    def precision(self, prior=True, F_extra=None, ridge=1e-3):
        if not self.prior.informative:
            L = self.F + self.prior.ridge * np.eye(self.p)
        else:
            L = self.F + (np.eye(self.p) if prior else ridge * np.eye(self.p))
        return L if F_extra is None else L + F_extra

    def psi(self):
        return np.linalg.solve(self.precision(True), self.g)

    def mean(self):
        return self.prior.mean + self.prior.unwhiten(self.psi())

    def cov_psi(self, prior=True):
        return np.linalg.inv(self.precision(prior))

    def _from_psi(self, C):
        Lw = self.prior.Lw
        return C * np.outer(self.prior.sd, self.prior.sd) if self.prior.diag else Lw @ C @ Lw.T

    def cov(self):
        return self._from_psi(self.cov_psi(True))

    def cov_sandwich(self, hc=True):
        """L^-1 (sum_b s_b s_b^T + P0) L^-1 with s_b = g_b - F_b psi_hat the per-block score (EIV-corrected
        estimating equations) and P0 the prior precision (identity in psi; ridge if non-informative). HC1 factor
        nb / (nb - 1)."""
        L = self.precision(True)
        z = np.linalg.solve(L, self.g)
        S = [gd - Fd @ z for Fd, gd, _ in self.blocks]
        nb = len(S)
        B = sum(np.outer(s, s) for s in S) if nb else np.zeros_like(L)
        if hc and nb > 1:
            B = B * nb / (nb - 1)
        P0 = np.eye(self.p) if self.prior.informative else self.prior.ridge * np.eye(self.p)
        Li = np.linalg.inv(L)
        return self._from_psi(Li @ (B + P0) @ Li)

    def logdet(self, prior=True):
        return float(np.linalg.slogdet(self.precision(prior))[1])

    def objective(self):
        """Profile objective r^T W r - g^T L^-1 g (lag profiling)."""
        L = self.precision(True)
        return self.rWr - float(self.g @ np.linalg.solve(L, self.g))

    def structures(self):
        """Posterior of each alternative structure (mask + extra set): list of (idx, mean_E, S_E)."""
        out = []
        L0 = np.eye(self.p) + self.F
        for idx in self.extra_sets:
            idx = list(idx)
            q = len(idx)
            Lj = np.block([[L0, self.FAE[:, idx]],
                           [self.FAE[:, idx].T, self.FEE[np.ix_(idx, idx)] + np.diag(1 / self.extra_sd[idx] ** 2)]])
            gj = np.concatenate([self.g, self.gE[idx]])
            Cj = np.linalg.inv(Lj)
            m = Cj @ gj
            mE, cE = m[-q:], Cj[-q:, -q:]
            out.append((idx, mE, cE + np.outer(mE, mE)))
        return out

    def copy(self):
        q = copy.copy(self)
        for k in ("F", "F_raw", "g", "FAE", "FEE", "gE"):
            setattr(q, k, getattr(self, k).copy())
        q.blocks = list(self.blocks)
        return q


class LagProfiled:
    """One GaussianLinear per actuator-lag scale; the active member minimises the profile objective (port of
    hydroid_research.design.model.LagProfilePosterior). Attribute access falls through to the active member."""

    def __init__(self, make, scales=LAG_SCALES):
        self.members = {s: make() for s in scales}
        for s, m in self.members.items():
            m.lag_scale = s
        self._sync()

    def _sync(self):
        if any(m.n_rows for m in self.members.values()):
            self.active = min(self.members.values(), key=lambda m: m.objective())
        else:
            self.active = self.members[1.0] if 1.0 in self.members else next(iter(self.members.values()))

    def __getattr__(self, k):
        if k in ("members", "active"):
            raise AttributeError(k)
        return getattr(self.active, k)

    def add_direct(self, idx, values, sds):
        for m in self.members.values():
            m.add_direct(idx, values, sds)
        self._sync()

    def copy(self):
        q = LagProfiled.__new__(LagProfiled)
        q.members = {s: m.copy() for s, m in self.members.items()}
        q._sync()
        return q


# ============================================================================= design-segment (anchored EE) pathway
def reconstruct_actuator(delay_s, lag, cmds, sub=None, dt_c=None):
    """Actuator state at the control samples from the commands (zero-order hold at the substep rate, exact first-order
    lag, pure delay); == hydroid_research.design.sim.reconstruct_actuator."""
    from scipy.signal import lfilter
    from ..tasks import DT_C, SUB
    sub = SUB if sub is None else sub
    dt_c = DT_C if dt_c is None else dt_c
    L, n = cmds.shape
    D = int(round(delay_s / (dt_c / sub)))
    cs = np.repeat(cmds, sub, axis=0)
    cs = np.concatenate([np.zeros((D, n)), cs], 0)[:L * sub]
    alpha = np.exp(-(dt_c / sub) / np.broadcast_to(np.asarray(lag, float), (n,)))
    full = np.zeros((L * sub, n))
    for i in range(n):
        full[:, i] = lfilter([1 - alpha[i]], [1, -alpha[i]], cs[:, i])
    return full[sub - 1::sub], cs.reshape(L, sub, n)[:, -1]


def dphi_np(nu):
    """d phi / d nu for BASIS: (N, K, 3)."""
    nu = np.asarray(nu, float)
    u, v, r = nu[:, 0], nu[:, 1], nu[:, 2]
    z, o = np.zeros_like(u), np.ones_like(u)
    du = [o, z, z, 2 * np.abs(u), z, z, z, r, v, z, z, z, 2 * u]
    dv = [z, o, z, z, 2 * np.abs(v), z, r, z, u, z, np.sign(v) * r, np.abs(r), z]
    dr = [z, z, o, z, z, 2 * np.abs(r), v, u, z, 2 * r, np.abs(v), np.sign(r) * v, z]
    return np.stack([np.stack(du, 1), np.stack(dv, 1), np.stack(dr, 1)], 2)


def effective_variance(kind, p, nu, a, eq_sd, sig_v):
    """Per-row equation-noise variance (N, 3): accelerometer noise through M (eq_sd) plus velocity noise through the
    velocity-dependent forces of model p (effective-variance weighting); == design.model.eff_var."""
    G = np.einsum("dk,nkj->ndj", np.asarray(p["Theta"]), dphi_np(nu))
    if kind == "fin":
        G[:, :, 0] += np.asarray(p["Gd"])[None, :] * (2 * np.abs(nu[:, 0]) * a[:, 1])[:, None]
    return np.asarray(eq_sd)[None, :] ** 2 + np.einsum("ndj,j->nd", G ** 2, np.asarray(sig_v) ** 2)


def lag_extra_variance(kind, p, nu, a, applied, rel):
    """Per-row force variance from actuator-lag uncertainty (N, 3); == design.sim.lag_extra_var."""
    da = rel * (applied - a)
    if kind == "thr":
        k = np.where(a >= 0, p["kf"], p["kr"])
        contrib = ((2 * k * np.abs(a)) * da)[:, None, :] * np.asarray(p["B"])[None, :, :]
    else:
        k0 = np.where(a[:, 0] >= 0, p["kf"][0], p["kr"][0])
        u = nu[:, 0]
        contrib = np.zeros((len(a), 3, 2))
        contrib[:, 0, 0] = 2 * k0 * np.abs(a[:, 0]) * da[:, 0]
        contrib[:, :, 1] = np.asarray(p["Gd"])[None, :] * (u * np.abs(u) * da[:, 1])[:, None]
    return np.sum(contrib ** 2, axis=2)


def anchored_rows(v_anchor, nu, nudot, a):
    from .. import fit as FIT
    from .. import planar as P
    Af, bf, *_ = FIT.regressor(v_anchor, nu, a, P.phi_np(nu), nudot, "bollard")
    return Af, bf


def eiv_corrections(v_anchor, nu, nudot, a, w, sig_v, sig_a, h=1e-4):
    """Soederstroem bias-compensation terms of the weighted normal equations (known sensor noise variances):
    C_AA = sum_j s_j^2 dA_j^T W dA_j, C_Ab = sum_j s_j^2 dA_j^T W db_j (central differences per measured channel);
    == design.sim.eiv_corr."""
    sig = np.concatenate([np.asarray(sig_v, float), np.asarray(sig_a, float)])
    C_AA = C_Ab = None
    for j in range(6):
        e = np.zeros(3)
        e[j % 3] = h
        if j < 3:
            (Ap, bp), (Am, bm) = anchored_rows(v_anchor, nu + e, nudot, a), anchored_rows(v_anchor, nu - e, nudot, a)
        else:
            (Ap, bp), (Am, bm) = anchored_rows(v_anchor, nu, nudot + e, a), anchored_rows(v_anchor, nu, nudot - e, a)
        dA, db = (Ap - Am) / (2 * h), (bp - bm) / (2 * h)
        if C_AA is None:
            C_AA, C_Ab = np.zeros((dA.shape[1], dA.shape[1])), np.zeros(dA.shape[1])
        C_AA += sig[j] ** 2 * (dA * w[:, None]).T @ dA
        C_Ab += sig[j] ** 2 * (dA * w[:, None]).T @ db
    return dict(C_AA=C_AA, C_Ab=C_Ab)


def extra_columns(extras, nu):
    """Regressor columns of out-of-mask Theta terms (force sign as fit.regressor)."""
    ph = phi_np(np.asarray(nu, float))
    N = len(nu)
    E = np.zeros((N, 3, len(extras)))
    for j, (d, k) in enumerate(extras):
        E[:, d, j] = -ph[:, k]
    return E.reshape(N * 3, -1)


@dataclass
class SegmentOptions:
    """Options of the design-segment EE pathway (defaults = the design study's shared estimator)."""
    eiv: bool = True
    weighting: str = "effvar"          # effvar | plain
    lag_weight: bool = True            # add lag-uncertainty force variance to the row variance
    lag_rel_sd: float = 0.30           # == design REL_SD["LAG"]
    sig_v: tuple = (0.01, 0.01, 0.005)  # velocity noise (Case P)
    sig_a: tuple = (0.02, 0.02, 0.03)   # acceleration noise
    eq_sd: np.ndarray = None           # (3,) equation-noise sd in force units (default sig_a * |diag M_template|)
    weight_params: dict = None         # linearisation model of the weights (default: prior mean assembled)
    structure_ensemble: bool = True


class SegmentEstimator:
    """Stateful EE/MAP estimator over design-executed segments in anchored coordinates (the design pathway).
    ``add_segment`` = the posterior update; ``result()`` = EstimateResult."""

    def __init__(self, structure: CoreStructure, prior: GaussianPrior, anchors: AnchorSet, opts: SegmentOptions = None):
        if structure.coords != "anchored":
            raise ValueError("SegmentEstimator works in anchored coordinates (CoreStructure.anchored)")
        self.st, self.prior, self.anchors = structure, prior, anchors
        self.opts = opts or SegmentOptions()
        self.v0 = structure.vehicle
        o = self.opts
        if o.eq_sd is None:
            o.eq_sd = np.asarray(o.sig_a) * np.abs(np.diag(self.v0.params["M"]))
        es = structure.extra_sd if structure.extras else None
        mk = lambda: GaussianLinear(prior, es, structure.extra_sets if es is not None else None)
        self.post = LagProfiled(mk, structure.lag_scales) if structure.lag == "profile" else mk()
        self.n_seg = 0
        self.segments = []

    def _wparams(self):
        if self.opts.weight_params is not None:
            return self.opts.weight_params
        return assemble_anchored(self.anchors.vehicle, self.prior.mean)

    def add_segment(self, seg):
        """Posterior update from one executed segment (dict nu, nudot, cmds) or direct observations."""
        if self.anchors is None and "direct" not in seg:
            raise ValueError("anchors (AnchorSet with the calibrated vehicle) are required for executed segments")
        if "direct" in seg:
            d = seg["direct"]
            self.post.add_direct(d["idx"], d["values"], d["sds"])
            self.segments.append(dict(kind="direct", n=len(d["idx"])))
            return
        st, o, va = self.st, self.opts, self.anchors.vehicle
        nu, nudot, cmds = (np.asarray(seg[k], float) for k in ("nu", "nudot", "cmds"))
        lag0 = np.asarray(st.lag_value, float)
        a_est, applied = reconstruct_actuator(st.delay_s, lag0, cmds)
        Af, bf = anchored_rows(va, nu, nudot, a_est)
        N = len(nu)
        if o.weighting == "plain":
            w = 1.0 / np.tile(np.asarray(o.eq_sd) ** 2, N)
            corr, E = None, None
        else:
            wp = self._wparams()
            var = effective_variance(st.kind, wp, nu, a_est, o.eq_sd, o.sig_v).reshape(-1)
            if o.lag_weight:
                var = var + lag_extra_variance(st.kind, wp, nu, a_est, applied, o.lag_rel_sd).reshape(-1)
            w = 1.0 / var
            corr = eiv_corrections(va, nu, nudot, a_est, w, o.sig_v, o.sig_a) if o.eiv else None
            E = extra_columns(st.extras, nu) if (st.extras and o.structure_ensemble) else None
        blk = self.n_seg
        if isinstance(self.post, LagProfiled):
            for s_, m_ in self.post.members.items():
                if s_ == 1.0:
                    A_s, b_s = Af, bf
                else:
                    a_s, _ = reconstruct_actuator(st.delay_s, s_ * lag0, cmds)
                    A_s, b_s = anchored_rows(va, nu, nudot, a_s)
                m_.add_rows(A_s, b_s, w, corr, E, block=blk)
            self.post._sync()
        else:
            self.post.add_rows(Af, bf, w, corr, E, block=blk)
        self.n_seg += 1
        self.segments.append(dict(kind="executed", n=N))

    def result(self, cov="fim", n_boot=0, rng=None):
        post = self.post.active if isinstance(self.post, LagProfiled) else self.post
        names = anchored_names(self.anchors.vehicle)
        mean_a = post.mean()
        covs_a = {"fim": post.cov(), "sandwich": post.cov_sandwich()}
        if n_boot:
            covs_a["bootstrap"] = _bootstrap_linear(post, n_boot, rng)
        va = self.anchors.vehicle
        sf_names, mean_sf, Jsf, am = anchored_to_scale_free(va, mean_a)
        covs = {k: Jsf @ c @ Jsf.T for k, c in covs_a.items()}
        ident = _identifiability_from_info(post.F, names)          # whitened (prior-sd) coordinates
        params = assemble_anchored(va, mean_a)
        card = AD.from_vehicle(va, params, actuator_model=am, cov=covs[cov] if cov in covs else covs["fim"],
                               estimator="est.core EE/MAP (design segments; prior, EIV, lag profile) -> scale-free "
                                         "by the delta method")
        card.anchors = list(self.anchors.items) or card.anchors
        card.provenance = DataProvenance(segments=[SegmentRecord(f"design segment {i}", pathway="autonomous")
                                                   for i, s in enumerate(self.segments) if s["kind"] == "executed"],
                                         qualification={"status": "design segments (planned, executed open loop)"},
                                         pathways=["autonomous"])
        lag = float(getattr(post, "lag_scale", 1.0))
        return EstimateResult(
            names=sf_names, mean=mean_sf, cov=covs.get(cov, covs["fim"]), cov_kind=cov if cov in covs else "fim",
            covs=covs, disturbance=dict(model="white equation error (effective variance)",
                                        rWr=float(post.rWr), n_rows=int(post.n_rows)),
            qualification={"status": "design segments", "n_segments": self.n_seg},
            identifiability=ident, card=card, method="ee", pathway="design_segments",
            anchored=dict(names=names, mean=mean_a, covs=covs_a, cov=covs_a.get(cov, covs_a["fim"])),
            input=dict(lag_scale=lag, lag_s=(lag * np.asarray(self.st.lag_value, float)).tolist(),
                       delay_s=self.st.delay_s, lag_mode=self.st.lag),
            raw=dict(post=self.post))


def anchored_names(v):
    from .. import fit as FIT
    from .. import planar as P
    z = np.zeros((1, 3))
    a = np.zeros((1, v.n_act))
    _, _, names, known, free, _ = FIT.regressor(v, z, a, P.phi_np(z), z, "bollard")
    return [names[j] for j in free]


def assemble_anchored(v_anchor, phi):
    """Parameter dict from anchored free coordinates (anchored entries from v_anchor)."""
    from .. import fit as FIT
    from .. import planar as P
    z = np.zeros((1, 3))
    a = np.zeros((1, v_anchor.n_act))
    _, _, names, known, free, kv = FIT.regressor(v_anchor, z, a, P.phi_np(z), z, "bollard")
    sol = np.zeros(len(names))
    sol[free] = phi
    for nm, val in zip(known, kv):
        sol[names.index(nm)] = val
    return FIT._assemble(v_anchor, names, sol)


def anchored_to_scale_free(v_anchor, phi, rel_h=1e-6):
    """Scale-free coordinates (adapters.scale_free, per-thruster actuator model when gains differ) of an anchored
    estimate and the Jacobian d phi_sf / d phi_anchored (central differences)."""
    p0 = assemble_anchored(v_anchor, phi)
    rows, f0, am = AD.scale_free(v_anchor, p0, "auto")
    if am == "thr_shared":                            # anchored coordinates carry per-thruster reverse gains
        am = "thr_per"
        rows, f0, _ = AD.scale_free(v_anchor, p0, am)
    names = [f"{DOFS[d]}:{f}" for d in range(3) for f in rows[d]]
    J = np.zeros((len(f0), len(phi)))
    for j in range(len(phi)):
        h = rel_h * max(abs(phi[j]), 1.0)
        e = np.zeros(len(phi))
        e[j] = h
        fp = AD.scale_free(v_anchor, assemble_anchored(v_anchor, phi + e), am)[1]
        fm = AD.scale_free(v_anchor, assemble_anchored(v_anchor, phi - e), am)[1]
        J[:, j] = (fp - fm) / (2 * h)
    return names, f0, J, am


def _bootstrap_linear(post, n_boot, rng=None):
    """Block bootstrap (multinomial resampling of the per-block sufficient statistics) of the linear MAP."""
    rng = np.random.default_rng(0) if rng is None else rng
    nb = len(post.blocks)
    if nb < 2:
        return np.full((post.p, post.p), np.nan)
    P0 = np.eye(post.p) if post.prior.informative else post.prior.ridge * np.eye(post.p)
    Fdir = post.F_raw - sum(b[0] for b in post.blocks)          # direct observations (not resampled)
    zs = []
    for _ in range(n_boot):
        c = rng.multinomial(nb, np.full(nb, 1.0 / nb))
        Fb = Fdir + sum(ci * b[0] for ci, b in zip(c, post.blocks) if ci)
        gb = (post.g - sum(b[1] for b in post.blocks)) + sum(ci * b[1] for ci, b in zip(c, post.blocks) if ci)
        zs.append(np.linalg.solve(_psd(Fb) + P0, gb))
    return post._from_psi(np.cov(np.array(zs).T))


# ============================================================================= log pathway: features, EE, OE
class _NullRep:
    """Qualification bypass (qualify=False): every sample usable, no log-level correction."""

    def __init__(self):
        self.summary, self.segments = {"status": "qualification not run"}, []

    def sample_weights(self, t):
        return np.ones(len(t))


def _cmd_norm(lc):
    a = lc["cmd"]["u"]
    return (a - 1500.0) / 400.0 if lc.meta.get("cmd_kind") == "pwm_us" else np.nan_to_num(a)


def _inputs_fn(struct, lc, log):
    """Function (a (N, n) normalised commands, volt (N,)) -> card input columns (actuator states or body wrench)."""
    if struct.actuator_model != "wrench":
        return lambda a, volt: a
    from ..data.t200 import allocation_matrix
    tm = struct.tmap()
    Bm = allocation_matrix(log.meta["thrusters"])[[0, 1, 5]]
    return lambda a, volt: tm.thrust_n(1500.0 + 400.0 * a, (np.full(len(a), V_NOM) if volt is None else volt)[:, None]) @ Bm.T


def log_features(log, struct, t, rep, sg_win=25, lag="scan"):
    """nu, nu_dot (SG of the log's velocity stream: ground truth or pose-derived), card features of the
    offset-corrected command shifted by the input lag (scan on the identifier regression, as est.mine)."""
    from .qualify import corrected_log
    dt = t[1] - t[0]
    ok = ~gap_mask(log["gt_vel"].t, t, 0.1)
    h = sg_win // 2 + 1
    ok &= ~(np.convolve((~ok).astype(float), np.ones(2 * h + 1), mode="same") > 0)
    raw = np.column_stack([log.interp("gt_vel", "lin_body", t)[:, :2], log.interp("gt_vel", "ang_body", t)[:, 2]])
    nu = sg_filter(raw, sg_win, 2, 0, dt)
    nudot = sg_filter(raw, sg_win, 2, 1, dt)
    lc = corrected_log(log, rep.summary)
    c = lc["cmd"]
    a = _cmd_norm(lc)
    volt = lc.interp("battery", "voltage", t) if "battery" in lc else None
    inp = _inputs_fn(struct, lc, log)
    if struct.actuator_model == "wrench":
        volt_f = None                                  # the thrust map already applied the voltage law
    else:
        volt_f = volt
    ridx = struct.row_index()

    def build(L):
        k = np.clip(np.searchsorted(c.t, t - L, side="right") - 1, 0, len(c.t) - 1)
        Pl = struct.features(nu, inp(a[k], volt), volt_f)
        Pl[:, K:] = sg_filter(Pl[:, K:], sg_win, 2, 0, dt)
        return Pl
    if lag is None or lag == "scan":
        w0 = rep.sample_weights(t) * ok
        best = (np.inf, 0.0)
        for L in np.arange(-0.3, 0.6 + 1e-9, 0.02):
            Pl = build(L)
            cost = 0.0
            m = w0 > 0
            for d in range(3):
                if not ridx[d]:
                    continue
                X, y = Pl[m][:, ridx[d]], nudot[m, d]
                b_, *_ = np.linalg.lstsq(X, y, rcond=None)
                cost += np.mean((y - X @ b_) ** 2) / (np.var(y) + 1e-12)
            if cost < best[0]:
                best = (cost, float(L))
        L = best[1]
    else:
        L = float(lag)
    return dict(t=t, nu=nu, nudot=nudot, psi=build(L), ok=ok, lag=L)


def fit_rows_sf(struct, feats, w):
    """Row-wise weighted LS in scale-free coordinates (== est.mine.fit_rows for mine structures):
    phi, AR(1)-inflated FIM cov, sigma per row, residual lag-1 correlation."""
    ridx = struct.row_index()
    phis, covs, sig, rhos = [], [], [], []
    for d in range(3):
        if not ridx[d]:
            sig.append(np.nan)
            rhos.append(np.nan)
            continue
        m = w > 0
        X = feats["psi"][m][:, ridx[d]]
        y = feats["nudot"][m, d]
        ww = w[m]
        sw = np.sqrt(ww)
        b, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        res = y - X @ b
        s2 = float(np.sum(ww * res ** 2) / max(np.sum(ww) - X.shape[1], 1.0))
        r = res * sw
        rho = float(np.clip(np.corrcoef(r[:-1], r[1:])[0, 1], 0, 0.999)) if len(r) > 10 else 0.0
        covs.append(s2 * (1 + rho) / (1 - rho) * np.linalg.pinv((X * ww[:, None]).T @ X))
        phis.append(b)
        sig.append(np.sqrt(s2))
        rhos.append(rho)
    p = sum(len(r) for r in ridx)
    C = np.zeros((p, p))
    o = 0
    for c in covs:
        C[o:o + len(c), o:o + len(c)] = c
        o += len(c)
    return dict(phi=np.concatenate(phis) if phis else np.zeros(0), cov=C, sigma=np.array(sig), rho=np.array(rhos),
                names=struct.coord_names, n=int((w > 0).sum()))


def _ee_log_linear(struct, feats, w, sigma, prior, block_s=10.0):
    """Scale-free EE as one linear-Gaussian system (sample-major rows, per-row weights w / sigma_d^2) so the prior
    (MAP), the sandwich (blocks of block_s seconds) and the block bootstrap apply. Returns the engine."""
    ridx = struct.row_index()
    p = sum(len(r) for r in ridx)
    off = np.cumsum([0] + [len(r) for r in ridx])
    if prior is None:
        prior = GaussianPrior(struct.coord_names, np.zeros(p), sd=np.ones(p), informative=False, ridge=1e-9)
    eng = GaussianLinear(prior)
    t = feats["t"]
    m = w > 0
    blk = np.floor((t - t[0]) / block_s).astype(int)
    for b in np.unique(blk[m]):
        sel = m & (blk == b)
        n = int(sel.sum())
        A = np.zeros((n, 3, p))
        for d in range(3):
            if ridx[d]:
                A[:, d, off[d]:off[d + 1]] = feats["psi"][sel][:, ridx[d]]
        y = feats["nudot"][sel]
        sg = np.where(np.isfinite(sigma), sigma, 1.0)
        ww = (w[sel][:, None] / sg[None, :] ** 2) * np.array([1.0 if ridx[d] else 0.0 for d in range(3)])[None, :]
        eng.add_rows(A.reshape(3 * n, p), y.reshape(-1), ww.reshape(-1), block=int(b))
    return eng


def oe_data(log, struct, rep, lag, dt=0.025, weights=None, tau0=0.05):
    """OEData from a (no-DVL) log for any CoreStructure (== est.oe.oe_data_logsim for mine structures): offset-
    corrected onboard streams, command through the input model (delay + first-order lag), card actuator features,
    pose from gt_pose, gyro from the IMU."""
    from .qualify import corrected_log
    t0, t1 = log.t_span
    t = np.arange(t0 + 2.0, t1 - 2.0, dt)
    lc = corrected_log(log, rep.summary)
    c = lc["cmd"]
    a = _cmd_norm(lc)
    volt = lc.interp("battery", "voltage", t) if "battery" in lc else None
    groups = np.zeros(a.shape[1], int) if struct.kind in ("thr", "wrench") else np.arange(a.shape[1])
    if struct.actuator_model == "wrench":
        inp_fn = _inputs_fn(struct, lc, log)
        feat = lambda af, vf: struct.oe_features(inp_fn(af, vf), None)
    else:
        feat = lambda af, vf: struct.oe_features(af, vf)
    inp = OE.InputModel(t, dt, c.t, a, volt, feat, groups)
    iota0 = inp.init(lag, tau0)
    exo, exu = inp(iota0)
    d = OE._pose_part(log, lc, t, exo, exu, rep, weights, dict(lag=float(lag)))
    d.inp, d.iota0 = inp, iota0
    return d


# ---- OE covariance options
def _row_segments(prob, m):
    """Segment index of every residual row of an OE problem (-1 = global rows: input / phi priors)."""
    S, nJ, nk = prob.S, len(prob.J), prob.nk
    seg = -np.ones(m, int)
    n0 = S * nJ * 4
    seg[:n0] = np.repeat(np.arange(S), nJ * 4)
    npair = len(prob.pairs)
    seg[n0:n0 + 6 * npair] = np.repeat(prob.pairs[:, 0], 6)
    n1 = n0 + 6 * npair
    nkp = len(prob.kpairs)
    seg[n1:n1 + 3 * nkp] = np.repeat(prob.kpairs[:, 1] // nk, 3)
    n2 = n1 + 3 * nkp
    nf = len(prob.kfirst)
    seg[n2:n2 + 3 * nf] = np.repeat(prob.kfirst // nk, 3)
    return seg


def _seg_blocks(prob, block_s):
    """Block id per segment: runs of chained consecutive segments cut every ~block_s seconds."""
    L_s = prob.L * prob.d.dt
    nper = max(int(round(block_s / L_s)), 1)
    S = prob.S
    blk = np.zeros(S, int)
    b, cnt = 0, 0
    for k in range(S):
        if k > 0 and (prob.sg.first[k] or cnt >= nper):
            b += 1
            cnt = 0
        blk[k] = b
        cnt += 1
    return blk


def oe_sandwich(res, block_s=10.0, hc=True, center=True, condition_input=True, variants=False):
    """Block-robust sandwich covariance of an OE fit: A^-1 (sum_b g_b g_b^T + J_g^T J_g) A^-1, g_b = J_b^T r_b over
    the residual rows of block b (segments chained, ~block_s s), global rows (priors) entering as information.
    HC1 factor m / (m - n). ``center``: scores centred over blocks (the LM stops at a kink of the delay objective --
    box-averaged zero-order-hold commands -- so the total score is not zero there; centring removes that common part).
    ``condition_input``: the input-model parameters (delay, actuator lags) are held at their estimates (conditional
    sandwich; their non-smooth score would otherwise leak into the phi block through A^-1). Returns (cov_phi,
    cov_theta, info); with ``variants`` info["variants"] holds the phi covariance of every (condition, center) pair."""
    prob, x = res["prob"], res["x"]
    r, J = prob.jac(x)
    m, n = J.shape
    A = (J.T @ J).tocsc()
    Pt = prob.Pt
    npm = prob.pm.n
    seg = _row_segments(prob, m)
    sblk = _seg_blocks(prob, block_s)
    rb = np.where(seg >= 0, sblk[np.maximum(seg, 0)], -1)
    nb = int(sblk.max()) + 1
    dat = rb >= 0
    glob = ~dat
    G = prob.pm.jac(res["theta"][:npm])
    fac = m / max(m - n, 1) if hc else 1.0
    out = {}
    for cond in ((False, True) if variants else (condition_input,)):
        dg = 1e-12 * (A.diagonal() + 1e-12)
        if cond and prob.nio:
            dg[npm:npm + prob.nio] += 1e12 * (A.diagonal()[npm:npm + prob.nio] + 1.0)
        lu = OE._Solver((A + sp.diags(dg)).tocsr(), OE._band_perm(prob))
        E = np.zeros((n, Pt))
        E[np.arange(Pt), np.arange(Pt)] = 1.0
        Z = lu.solve(E)                                       # A^-1 [:, :Pt]
        JZ = np.asarray(J @ Z)                                # (m, Pt)
        U = np.zeros((nb, Pt))
        np.add.at(U, rb[dat], JZ[dat] * r[dat, None])
        Jg = JZ[glob].T @ JZ[glob] if glob.any() else 0.0
        for cen in ((False, True) if variants else (center,)):
            Uc = U - U.mean(0) if cen else U
            Bm = (Uc.T @ Uc * (nb / max(nb - 1, 1) if cen else 1.0) + Jg) * fac
            ct = 0.5 * (Bm + Bm.T)
            out[(cond, cen)] = (G @ ct[:npm, :npm] @ G.T, ct)
    key = (condition_input, center)
    info = dict(n_blocks=nb, block_s=block_s, m=m, n=n, hc1=fac, center=center, condition_input=condition_input,
                score_total_theta=np.asarray((J.T @ r)[:Pt]).tolist())
    if variants:
        info["variants"] = {f"{'cond' if c else 'full'}_{'centered' if e else 'raw'}": v[0] for (c, e), v in out.items()}
    return out[key][0], out[key][1], info


class _WeightedProblem(OE.Problem):
    """OE problem with per-row weights (block bootstrap); rows scaled by sqrt(weight)."""
    rw = None

    def resid(self, x):
        return super().resid(x) * self.rw

    def jac(self, x, h=1e-6):
        r, J = super().jac(x, h)
        return r * self.rw, sp.diags(self.rw) @ J


def oe_bootstrap(res, n_boot=40, block_s=10.0, maxit=8, rng=None, kind="bayes"):
    """Block bootstrap of an OE fit: per-block weights (kind "bayes": Exp(1), the Bayesian / weighted bootstrap;
    "multinomial": counts, blocks with zero count keep weight 1e-3 so their latent states stay determined), warm
    refit from the solution with the noise model frozen (LM, ``maxit`` iterations). Returns (cov_phi, draws (B, p),
    info)."""
    rng = np.random.default_rng(0) if rng is None else rng
    prob, x0 = res["prob"], res["x"]
    r0 = prob.resid(x0)
    m = len(r0)
    seg = _row_segments(prob, m)
    sblk = _seg_blocks(prob, block_s)
    rb = np.where(seg >= 0, sblk[np.maximum(seg, 0)], -1)
    nb = int(sblk.max()) + 1
    wp = copy.copy(prob)
    wp.__class__ = _WeightedProblem
    npm = prob.pm.n
    draws, its, t0 = [], [], time.time()
    for _ in range(n_boot):
        if kind == "bayes":
            wb = rng.exponential(1.0, nb)
            wb = wb / wb.mean()
        else:
            wb = np.maximum(rng.multinomial(nb, np.full(nb, 1.0 / nb)).astype(float), 1e-3)
        wp.rw = np.sqrt(np.where(rb >= 0, wb[np.maximum(rb, 0)], 1.0))
        x, r, J, cost, it, hist = OE._lm(wp, x0.copy(), maxit=maxit)
        draws.append(prob.pm.phi(x[:npm]))
        its.append(it)
    D = np.array(draws)
    return np.cov(D.T), D, dict(n_boot=n_boot, n_blocks=nb, block_s=block_s, kind=kind, maxit=maxit,
                                mean_iters=float(np.mean(its)), wall_s=time.time() - t0)


def oe_nll(res):
    """-2 log-likelihood (up to a constant) of an OE fit with its own re-estimated noise model: r^T r + 2 sum over
    residual rows of log sigma_row. Comparable across starts (the plain cost r^T r is not: a fit in a wrong basin
    inflates its noise model and lowers r^T r)."""
    prob = res["prob"]
    nz = prob.nz
    nm = prob.M.reshape(-1, 4).sum(0)
    npair, nkp, nf = len(prob.pairs), len(prob.kpairs), len(prob.kfirst)
    ld = (nm * np.log(nz.meas)).sum() + npair * np.log(nz.cont).sum() + nkp * np.log(nz.sw).sum() \
        + nf * np.log(nz.sstat).sum()
    return float(res["cost"] + 2.0 * ld)


def fit_quality(res, nominal=None):
    """Red flags of an OE fit: signed coordinates at their boundary (phi = 0) and measurement-noise inflation over
    the nominal sensor noise (a wrong basin shows both)."""
    pm = res["prob"].pm
    phi = res["phi"]
    sg = pm.sg
    scale = np.maximum(np.abs(phi).max(), 1e-9)
    at_b = [res["names"][i] for i in range(len(phi)) if sg[i] != 0 and abs(phi[i]) < 1e-4 * scale]
    nom = (nominal or OE.Noise()).meas
    infl = (np.asarray(res["noise"].meas) / nom).tolist()
    return dict(at_sign_boundary=at_b, meas_noise_inflation=infl, flag=bool(at_b) or max(infl[:3]) > 3.0)


def _identifiability_from_info(F, names):
    """est.reparam.identifiability on R with R^T R = F (same normalised singular values as the full regressor)."""
    from .reparam import identifiability
    w, V = np.linalg.eigh(0.5 * (F + F.T))
    R = (V * np.sqrt(np.maximum(w, 0))) @ V.T
    try:
        return identifiability(R, list(names))
    except Exception as ex:                                   # noqa: BLE001
        return {"error": repr(ex)}


# ============================================================================= result
@dataclass
class EstimateResult:
    names: list                          # scale-free coordinate names ("dof:feature")
    mean: np.ndarray
    cov: np.ndarray                      # default covariance (cov_kind)
    cov_kind: str
    covs: dict                           # fim / sandwich / bootstrap (scale-free)
    disturbance: dict
    qualification: dict
    identifiability: dict
    card: ModelCard
    method: str
    pathway: str
    anchored: dict = None                # anchored (design) coordinates: names, mean, covs
    quality: dict = field(default_factory=dict)      # OE red flags (fit_quality)
    starts: dict = field(default_factory=dict)       # OE multi-start record
    input: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    def sd(self, kind=None):
        C = self.covs.get(kind or self.cov_kind, self.cov)
        return np.sqrt(np.maximum(np.diag(C), 0))

    def summary(self):
        return dict(method=self.method, pathway=self.pathway, cov_kind=self.cov_kind, names=self.names,
                    mean=np.asarray(self.mean).tolist(), sd={k: np.sqrt(np.maximum(np.diag(c), 0)).tolist()
                                                              for k, c in self.covs.items()},
                    disturbance=_jsonable(self.disturbance), input=_jsonable(self.input),
                    identifiability={k: self.identifiability.get(k) for k in ("rank", "n_params", "cond_identifiable",
                                                                              "null_directions")})


def _jsonable(d):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        elif isinstance(v, dict):
            out[k] = _jsonable(v)
        else:
            out[k] = v
    return out


def _nominal_phi(struct):
    """Template vehicle's nominal coefficients in the structure's scale-free coordinates (None if unavailable)."""
    v = struct.vehicle
    if v is None or struct.actuator_model == "wrench":
        return None
    try:
        rows, phi, _ = AD.scale_free(v, None, struct.actuator_model)
        m = dict(zip([f"{DOFS[d]}:{f}" for d in range(3) for f in rows[d]], phi))
        return np.array([m.get(n, 0.0) for n in struct.coord_names])
    except Exception:                                         # noqa: BLE001
        return None


def _card_from_sf(struct, names, mean, cov, estimator, anchors, rep_summary, pathway, sigma=None, n=0):
    card = struct._card(mean, cov)
    card.posterior.estimator = estimator
    card.posterior.sigma = None if sigma is None else np.asarray(sigma, float)
    card.posterior.n_data = int(n)
    if anchors is not None:
        card.anchors = list(anchors.items)
    card.provenance = DataProvenance(segments=[], qualification=_jsonable(rep_summary) if rep_summary else {},
                                     pathways=[pathway])
    return card


# ============================================================================= the unified entry point
def estimate(data, structure: CoreStructure, prior: GaussianPrior = None, method="oe", anchors: AnchorSet = None,
             qualify=True, **opts) -> EstimateResult:
    """One estimation core for every pathway (module docstring). Options:
      log pathway: dt_ee (0.02), sg_win (11), weights ("qualified" | "all" | array on the OE grid), mask (callable
        t -> bool or bool array on the OE grid: the samples used), seg_s (1.0), dt_oe (0.025), block_s (10.0),
        n_boot (0 = no bootstrap), boot_maxit (8), boot_kind ("bayes"), cov (default covariance, DEFAULT_COV if
        available else "sandwich"), rng, pathway ("log"), oe_kw (extra fit_oe kwargs), noise (OE.Noise),
        mask_init (True: the EE initialisation also uses only the masked samples; False = EST-OE protocol).
      design segments: segment_options (SegmentOptions), cov ("fim"), n_boot.
    """
    if isinstance(data, VehicleLog):
        return _estimate_log(data, structure, prior, method, anchors, qualify, **opts)
    if isinstance(data, (list, tuple)):
        if method == "oe":
            raise NotImplementedError("design segments carry velocity + acceleration measurements only; the OE "
                                      "smoother needs pose / heading channels -> use method='ee'")
        if anchors is None:
            raise ValueError("design segments are estimated in anchored coordinates: pass anchors=AnchorSet(...)")
        est = SegmentEstimator(structure, prior, anchors, opts.get("segment_options"))
        for s in data:
            est.add_segment(s)
        return est.result(cov=opts.get("cov", "fim"), n_boot=int(opts.get("n_boot", 0)), rng=opts.get("rng"))
    raise TypeError(type(data))


def _estimate_log(log, struct, prior, method, anchors, qualify, dt_ee=0.02, sg_win=11, weights="qualified",
                  mask=None, seg_s=1.0, dt_oe=0.025, block_s=10.0, n_boot=0, boot_maxit=8, boot_kind="bayes",
                  cov=None, rng=None, pathway="log", oe_kw=None, noise=None, mask_init=True, starts="auto"):
    from .qualify import qualify as qualify_fn
    t_start = time.time()
    if struct.coords != "scale_free":
        raise ValueError("logs are estimated in scale-free coordinates (anchors are recorded on the card)")
    rep = qualify_fn(log, struct.tmap()) if qualify else _NullRep()
    t0, t1 = log.t_span
    t = np.arange(t0 + 2, t1 - 2, dt_ee)
    lag_mode = "scan" if struct.delay == "free" else float(struct.delay_s)
    feats = log_features(log, struct, t, rep, sg_win=sg_win, lag=lag_mode)
    w_ee = rep.sample_weights(t) * feats["ok"]
    if mask is None or not mask_init:
        mask_ee = None                                        # EE initialisation on all usable samples
    elif callable(mask):
        mask_ee = mask(t)
    else:                                                     # boolean mask on the OE grid -> nearest EE sample
        tg_ = np.arange(t0 + 2.0, t1 - 2.0, dt_oe)
        mask_ee = np.asarray(mask, bool)[np.clip(np.searchsorted(tg_, t), 0, len(tg_) - 1)]
    w_fit = w_ee * (1.0 if mask_ee is None else mask_ee)
    ee = fit_rows_sf(struct, feats, w_fit)
    names = struct.coord_names
    qsum = dict(rep.summary)
    qsum["usable_frac_samples"] = float(np.mean(w_ee > 0))
    rng = np.random.default_rng(0) if rng is None else rng
    if method == "ee":
        eng = _ee_log_linear(struct, feats, w_fit, ee["sigma"], prior, block_s)
        mean = eng.mean()
        covs = {"fim": eng.cov(), "fim_ar1": ee["cov"] if prior is None else eng.cov(), "sandwich": eng.cov_sandwich()}
        if n_boot:
            covs["bootstrap"] = _bootstrap_linear(eng, n_boot, rng)
        ck = cov or DEFAULT_COV
        card = _card_from_sf(struct, names, mean, covs[ck], f"est.core EE (scale-free, {'MAP' if prior else 'LS'}; "
                             f"cov={ck})", anchors, qsum, pathway, ee["sigma"], ee["n"])
        return EstimateResult(names, mean, covs[ck], ck, covs,
                              disturbance=dict(model="white equation error per row, AR(1) residual correlation",
                                               sigma=ee["sigma"].tolist(), rho=ee["rho"].tolist()),
                              qualification=qsum, identifiability=_identifiability_from_info(eng.F, names), card=card,
                              method="ee", pathway=pathway, input=dict(delay_s=feats["lag"]),
                              raw=dict(engine=eng, feats=feats, rep=rep, ee=ee, wall_s=time.time() - t_start))
    if method != "oe":
        raise ValueError(method)
    tg = np.arange(t0 + 2.0, t1 - 2.0, dt_oe)
    if isinstance(weights, str):
        wgt = rep.sample_weights(tg) if weights == "qualified" else np.ones(len(tg))
    else:
        wgt = np.asarray(weights, float)
    d = oe_data(log, struct, rep, feats["lag"] if struct.delay == "free" else struct.delay_s, dt=dt_oe, weights=wgt,
                tau0=0.05 if (struct.lag == "free" or struct.lag_value is None)
                else float(np.mean(np.atleast_1d(struct.lag_value))))
    o = struct.oe_spec()
    m_oe = None if mask is None else (mask(d.t) if callable(mask) else np.asarray(mask, bool))
    nz = noise or OE.Noise(sw=np.maximum(np.nan_to_num(ee["sigma"], nan=0.0) * 0.5, 1e-3))
    est_input = not (struct.lag == "fixed" and struct.delay == "fixed")
    kw = dict(oe_kw or {})
    pri = None
    if prior is not None:
        if list(prior.names) != list(names):
            raise ValueError("prior names must equal structure.coord_names")
        pri = prior.oe_rows()
    # multi-start (the OE criterion has wrong basins, e.g. rov quadratic surge damping -> 0 with inflated noise):
    # EE initialisation, the prior mean, the template vehicle's nominal coefficients (the card the user knows) and
    # any user starts; selection by the noise-aware -2 log-likelihood (oe_nll)
    cand = [("ee", ee["phi"])]
    if starts == "auto" or (isinstance(starts, (list, tuple)) and "prior" in starts):
        if prior is not None:
            cand.append(("prior", prior.mean))
    if starts == "auto" or (isinstance(starts, (list, tuple)) and "nominal" in starts):
        ph_nom = _nominal_phi(struct)
        if ph_nom is not None:
            cand.append(("nominal", ph_nom))
    if isinstance(starts, (list, tuple)):
        cand += [(f"user{i}", np.asarray(s_, float)) for i, s_ in enumerate(starts) if not isinstance(s_, str)]
    if starts in ("ee", None):
        cand = cand[:1]
    fits = []
    for lab, ph0 in cand:
        nz_ = OE.Noise(nz.meas.copy(), nz.cont.copy(), nz.rho.copy(), nz.sw.copy())
        try:
            r_ = OE.fit_oe(d, o, ph0, seg_s=seg_s, noise=nz_, mask=m_oe, est_input=est_input, prior=pri, **kw)
        except Exception as ex:                               # noqa: BLE001
            if lab == "ee" and len(cand) == 1:
                raise
            fits.append((lab, None, np.inf, repr(ex)))
            continue
        fits.append((lab, r_, oe_nll(r_), None))
    best = min(fits, key=lambda f: f[2])
    res = best[1]
    start_info = dict(chosen=best[0], nll={f[0]: f[2] for f in fits}, errors={f[0]: f[3] for f in fits if f[3]})
    covs = {"fim": res["cov"]}
    cs, _, sinfo = oe_sandwich(res, block_s, variants=True)
    covs["sandwich"] = cs
    for k_, c_ in sinfo.pop("variants").items():
        covs[f"sandwich_{k_}"] = c_
    binfo = None
    if n_boot:
        cb, draws, binfo = oe_bootstrap(res, n_boot, block_s, boot_maxit, rng, boot_kind)
        covs["bootstrap"] = cb
    ck = cov or (DEFAULT_COV if DEFAULT_COV in covs else "sandwich")
    F_phi = np.linalg.pinv(res["cov"])
    card = _card_from_sf(struct, names, res["phi"], covs[ck], f"est.core OE / disturbance-state MAP smoother "
                         f"({'MAP' if prior else 'ML'}; cov={ck})", anchors, qsum, pathway, ee["sigma"], ee["n"])
    card.vehicle.delay_s = float(res["input"].get("delay_s", struct.delay_s) or 0.0)
    if res["input"].get("tau_s"):
        card.vehicle.lag = np.full(card.vehicle.n_act, float(np.mean(res["input"]["tau_s"])))
    return EstimateResult(names, res["phi"], covs[ck], ck, covs,
                          disturbance=dict(model="AR(1) body-acceleration disturbance knots (0.25 s) + measurement / "
                                                 "continuity noise", **res["noise"].as_dict()),
                          qualification=qsum, identifiability=_identifiability_from_info(F_phi, names), card=card,
                          method="oe", pathway=pathway, input=dict(res["input"], ee_lag_scan_s=feats["lag"]),
                          quality=fit_quality(res), starts=start_info,
                          raw=dict(res=res, data=d, ee=ee, feats=feats, rep=rep, sandwich=sinfo, bootstrap=binfo,
                                   draws=None if not n_boot else draws, wall_s=time.time() - t_start))
