"""ModelCard: the output of a hydroid characterization, in a form any controller can load (goal.md §2 "Output", §5.5;
design/sim_architecture.md §1; decisions D0021, D0026).

Model form (planar 3-DOF, the identifier class of hydroid_research.planar / fit / est):

    nu_dot = C(phi) @ psi(nu, a, V)          C = C_fixed + reshape(S @ phi, (3, F))
    eta_dot = R(psi) nu                       x = [x, y, psi, u, v, r]

* psi: F features = the planar BASIS (13 functions of nu), an optional constant "1" (bias), and actuator features
  whose form is ``Structure.actuator_model``:
    "thr_shared"  thr+[d], thr-[d] = sum_i B_di s_i^{+/-}  (identical thrusters; coefficient kf/m_dd, kr/m_dd)
    "thr_per"     thr+i, thr-i per thruster (coefficient column M^-1 B_i k_i; asymmetric / failed thrusters)
    "fin"         prop+, prop-, rud = u|u| delta  (torpedo: propeller + rudder)
    "wrench"      fX, fY, fN: the nominal body wrench from a thrust map at gain 1 (est.reparam blocks)
  s = shape(a) (V / v_nom)^gamma, shape = deadband + a|a| (est.logsim.thrust_shape).
* phi: the identifiable coordinates (scale-free, D0021): entries of C = M^-1 [Theta | actuator gains]. They are
  invariant to the force-scale direction (M, Theta, k) -> c (M, Theta, k), so they need no anchor and are what a
  controller needs (M^-1 D, M^-1 B T). Absolute values (M, Theta, gains) are derived only through explicit
  ``Anchor`` records (bollard/bench gain, weighed mass + added-mass prior) that carry their provenance.
* The validity envelope (D0026) is part of the card; ``envelope_check`` flags extrapolation.

Exports: JSON/YAML round trip (schema SCHEMA), nominal dynamics as a pure JAX function and as numpy, linearizations
at trim points, uncertainty sets for robust/tube MPC (parameter ellipsoid -> additive disturbance bound over the
envelope), the allocation matrix, a ROS 2 parameter YAML. Adapters from fit/est/planar outputs: hydroid_research.core.adapters.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = "hydroid_research.modelcard/1"
DOFS = ("u", "v", "r")
STATE_NAMES = ("x", "y", "psi", "u", "v", "r")
BASIS = ["u", "v", "r", "u|u|", "v|v|", "r|r|", "vr", "ur", "uv", "rr", "|v|r", "|r|v", "uu"]   # == planar.BASIS
ACTUATOR_MODELS = ("thr_shared", "thr_per", "fin", "wrench")
VERDICTS = ("unknown", "ready", "not_ready", "infeasible_envelope", "infeasible_information")


# ============================================================================== small typed records
def _arr(x, shape=None):
    if x is None:
        return None
    a = np.asarray(x, dtype=float)
    return a.reshape(shape) if shape is not None else a


@dataclass
class VehicleDescription:
    """Static description the card was built for (geometry is known; gains/hydrodynamics are not)."""
    name: str
    kind: str                              # "thr" | "fin" | "wrench"
    actuator_names: list
    B: np.ndarray = None                   # (3, n) allocation geometry [dx, dy, x dy - y dx] (thr); None otherwise
    cmd_lo: np.ndarray = None              # (n_in,) input bounds
    cmd_hi: np.ndarray = None
    lag: np.ndarray = None                 # (n,) first-order actuator time constants (s)
    delay_s: float = 0.0                   # pure command delay (s); NOT inside the ODE, the controller must handle it
    mrb: np.ndarray = None                 # (3, 3) rigid-body mass matrix (weighed) if known
    notes: str = ""
    tags: dict = field(default_factory=dict)   # family tags: evaluation only, the core never reads them
    _arrays = ("B", "cmd_lo", "cmd_hi", "lag", "mrb")

    @property
    def n_act(self):
        return len(self.actuator_names)


@dataclass
class Structure:
    """Model structure: features and which C entries are free (the identifier mask in identifiable coordinates)."""
    actuator_model: str
    rows: list                             # per DOF (u, v, r): list of feature names whose coefficient is free
    bias: bool = False                     # constant feature "1"
    deadband: float = 0.0                  # normalised-command deadband of the thrust law
    gamma: float = 0.0                     # voltage exponent; 0 = no voltage dependence
    v_nom: float = 16.0
    C_fixed: np.ndarray = None             # (3, F) known (not estimated) coefficients; default zeros
    notes: str = ""
    _arrays = ("C_fixed",)

    def actuator_features(self, n_act):
        am = self.actuator_model
        if am == "thr_shared":
            return [f"thr{s}[{d}]" for d in DOFS for s in "+-"]
        if am == "thr_per":
            return [f"thr{s}{i}" for i in range(n_act) for s in "+-"]
        if am == "fin":
            return ["prop+", "prop-", "rud"]
        if am == "wrench":
            return ["fX", "fY", "fN"]
        raise ValueError(am)

    def features(self, n_act):
        return BASIS + (["1"] if self.bias else []) + self.actuator_features(n_act)

    def input_names(self, vehicle):
        return ["fX", "fY", "fN"] if self.actuator_model == "wrench" else list(vehicle.actuator_names)

    @property
    def coord_names(self):
        return [f"{DOFS[d]}:{f}" for d in range(3) for f in self.rows[d]]

    @property
    def identified_dofs(self):
        return [DOFS[d] for d in range(3) if self.rows[d]]


@dataclass
class Posterior:
    """Posterior over the identifiable coordinates (Gaussian; optional samples). Order = Structure.coord_names."""
    names: list
    mean: np.ndarray
    cov: np.ndarray = None                 # (p, p); None = point estimate (no uncertainty claim)
    samples: np.ndarray = None             # (S, p) optional
    form: str = "scale_free"
    estimator: str = ""
    sigma: np.ndarray = None               # (3,) equation-error residual sd per DOF (accel units)
    n_data: int = 0
    _arrays = ("mean", "cov", "samples", "sigma")


@dataclass
class Anchor:
    """Explicit scale anchor (D0021). role="scale": used to derive absolute values; role="info": recorded only
    (e.g. weighed M_RB, which is NOT a scale anchor while M_A and the gains are free; fit.py docstring)."""
    name: str                              # "kf" | "kf_<i>" | "kr" | "k" (wrench gain) | "M[i,j]" (total mass entry)
    value: float
    sd: float = 0.0
    kind: str = "gain"                     # "gain" | "mass"
    unit: str = ""
    role: str = "scale"
    source: str = ""                       # where the number came from (bollard pull, scale, prior, card)
    fidelity: str = "unknown"              # measured | prior | assumed | fitted | oracle
    notes: str = ""


@dataclass
class Discrepancy:
    """Model-form discrepancy slot: bound on |nu_dot_true - nu_dot_model| per DOF (accel units) not explained by
    parameter uncertainty, with its method (e.g. split-conformal on held-out one-step residuals)."""
    method: str = "not assessed"
    bound: np.ndarray = None               # (3,)
    level: float = None
    horizon_s: float = None
    n_cal: int = 0
    notes: str = ""
    _arrays = ("bound",)

    @classmethod
    def from_residuals(cls, residuals, level=0.95, method="split-conformal |one-step accel residual|", notes=""):
        """Split-conformal bound from held-out residuals (N, 3): the ceil((N+1) level)/N empirical quantile."""
        r = np.abs(np.asarray(residuals, float))
        n = len(r)
        q = min(np.ceil((n + 1) * level) / n, 1.0)
        b = np.array([np.quantile(r[:, d][np.isfinite(r[:, d])], q) if np.isfinite(r[:, d]).any() else np.nan
                      for d in range(3)])
        return cls(method=method, bound=b, level=level, n_cal=n, notes=notes)


@dataclass
class Envelope:
    """Validity envelope: box over named variables (subset of DOFS + input names), optional convex hull of the
    supporting data in normalised coordinates over ``hull_dims``, and a voltage range. Variables not in ``names``
    are unconstrained by data and reported as such."""
    names: list
    lo: np.ndarray
    hi: np.ndarray
    hull_dims: list = field(default_factory=list)
    hull_A: np.ndarray = None              # (m, k) in normalised coords z' = (z - lo) / (hi - lo); inside: A z' + b <= 0
    hull_b: np.ndarray = None
    volt_range: list = None                # [lo, hi] V
    source: str = ""
    n_support: int = 0
    _arrays = ("lo", "hi", "hull_A", "hull_b")

    @classmethod
    def from_samples(cls, names, Z, volt=None, hull_dims="auto", margin=0.0, source="data", max_hull_points=20000,
                     seed=0):
        """Box (inflated by ``margin`` x range) and convex hull of samples Z (N, len(names)). hull_dims="auto":
        DOF variables (u, v, r) with nonzero spread. Degenerate dims (zero spread) are pinned by the box."""
        Z = np.asarray(Z, float)
        Z = Z[np.all(np.isfinite(Z), axis=1)]
        lo, hi = Z.min(0), Z.max(0)
        rng_ = hi - lo
        lo, hi = lo - margin * rng_, hi + margin * rng_
        env = cls(list(names), lo, hi, source=source, n_support=len(Z))
        if volt is not None:
            vv = np.asarray(volt, float)
            vv = vv[np.isfinite(vv)]
            if vv.size:
                env.volt_range = [float(vv.min()), float(vv.max())]
        if hull_dims == "auto":
            hull_dims = [n for n in names if n in DOFS]
        hull_dims = [n for n in (hull_dims or []) if (hi - lo)[names.index(n)] > 1e-12]
        if len(hull_dims) >= 2 and len(Z) > len(hull_dims) + 1:
            try:
                from scipy.spatial import ConvexHull
                idx = [names.index(n) for n in hull_dims]
                Zn = env._norm(Z)[:, idx]
                if len(Zn) > max_hull_points:
                    Zn = Zn[np.random.default_rng(seed).choice(len(Zn), max_hull_points, replace=False)]
                h = ConvexHull(Zn)
                eq = h.equations
                # inflate the hull by the same margin (normalised units)
                env.hull_dims, env.hull_A, env.hull_b = hull_dims, eq[:, :-1], eq[:, -1] - margin
            except Exception as e:                       # degenerate (coplanar) data: box only, say so
                env.source += f" (hull skipped: {type(e).__name__})"
        return env

    def _norm(self, Z):
        rng_ = np.where(self.hi - self.lo > 1e-12, self.hi - self.lo, 1.0)
        return (np.asarray(Z, float) - self.lo) / rng_

    def check(self, Z, volt=None, tol=1e-9, margin=0.0):
        """Z (N, len(names)). Returns dict(inside (N,), box_excess (N, d) normalised by range (0 inside),
        hull_excess (N,), volt_excess (N,) in V)."""
        Z = np.atleast_2d(np.asarray(Z, float))
        width = self.hi - self.lo
        scale = np.where(width > 1e-12, width, np.maximum(np.abs(self.hi), 1.0))
        exc = np.maximum(self.lo - Z, 0) + np.maximum(Z - self.hi, 0)
        box = exc / scale
        inside = np.all(box <= tol + margin, axis=1) & np.all(np.isfinite(Z), axis=1)
        hull = np.zeros(len(Z))
        if self.hull_A is not None:
            idx = [self.names.index(n) for n in self.hull_dims]
            hull = np.max(self._norm(Z)[:, idx] @ self.hull_A.T + self.hull_b, axis=1)
            hull = np.maximum(hull, 0)
            inside &= hull <= tol + margin
        vex = np.zeros(len(Z))
        if self.volt_range is not None and volt is not None:
            v = np.broadcast_to(np.asarray(volt, float), (len(Z),))
            vex = np.maximum(self.volt_range[0] - v, 0) + np.maximum(v - self.volt_range[1], 0)
            inside &= vex <= tol
        return dict(inside=inside, box_excess=box, hull_excess=hull, volt_excess=vex)


@dataclass
class SegmentRecord:
    source: str                            # dataset / file / log id
    run: str = ""
    t0: float = None
    t1: float = None
    pathway: str = ""                      # autonomous | manual | log | sim
    weight: float = 1.0
    used: bool = True
    flags: list = field(default_factory=list)


@dataclass
class DataProvenance:
    segments: list = field(default_factory=list)       # [SegmentRecord]
    qualification: dict = field(default_factory=dict)  # summary of hydroid_research.est.qualify (or "none")
    pathways: list = field(default_factory=list)
    notes: str = ""


@dataclass
class Verdict:
    """Readiness verdict for one control task (slot; filled by the readiness/stopping layer, C4)."""
    task: str
    status: str = "unknown"                # one of VERDICTS
    epsilon: float = None
    delta: float = None
    value: float = None                    # e.g. estimated regret
    kind: str = "in_envelope"              # in_envelope | extrapolation
    method: str = ""
    notes: str = ""

    def __post_init__(self):
        if self.status not in VERDICTS:
            raise ValueError(f"verdict status {self.status!r} not in {VERDICTS}")


# ============================================================================== serialisation helpers
def _enc(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (list, tuple)):
        return [_enc(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _enc(v) for k, v in x.items()}
    if hasattr(x, "__dataclass_fields__"):
        return {f.name: _enc(getattr(x, f.name)) for f in fields(x)}
    return x


def _dec(cls, d):
    if d is None:
        return None
    kw = {}
    names = {f.name for f in fields(cls)}
    for k, v in d.items():
        if k not in names:
            continue
        kw[k] = _arr(v) if k in getattr(cls, "_arrays", ()) else v
    return cls(**kw)


# ============================================================================== uncertainty set
@dataclass
class UncertaintySet:
    """Parameter ellipsoid E = {phi : (phi - center)^T shape^-1 (phi - center) <= radius2} and the induced additive
    disturbance bound on nu_dot over the envelope: |w_d| <= w_total[d] for every phi in E and every (nu, a) in the
    envelope box (method "interval": rigorous over the box) or at the sampled envelope points ("sampled")."""
    level: float
    radius2: float
    center: np.ndarray
    shape: np.ndarray
    w_param: np.ndarray                    # (3,) accel units
    w_model_form: np.ndarray               # (3,)
    w_total: np.ndarray
    method: str
    names: list
    notes: str = ""
    _arrays = ("center", "shape", "w_param", "w_model_form", "w_total")

    def contains(self, phi, tol=1e-9):
        d = np.atleast_2d(np.asarray(phi, float)) - self.center
        q = np.einsum("ij,jk,ik->i", d, np.linalg.pinv(self.shape), d)
        return q <= self.radius2 * (1 + tol)

    def to_dict(self):
        return _enc(self)


# ============================================================================== the card
@dataclass
class ModelCard:
    vehicle: VehicleDescription
    structure: Structure
    posterior: Posterior
    anchors: list = field(default_factory=list)            # [Anchor]
    discrepancy: Discrepancy = field(default_factory=Discrepancy)
    envelope: Envelope = None
    provenance: DataProvenance = field(default_factory=DataProvenance)
    readiness: dict = field(default_factory=dict)          # task -> Verdict
    schema: str = SCHEMA
    created: str = ""
    notes: str = ""
    extras: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.structure.actuator_model not in ACTUATOR_MODELS:
            raise ValueError(self.structure.actuator_model)
        if not self.created:
            self.created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        F = len(self.features)
        if self.structure.C_fixed is None:
            self.structure.C_fixed = np.zeros((3, F))
        if self.structure.C_fixed.shape != (3, F):
            raise ValueError(f"C_fixed shape {self.structure.C_fixed.shape} != (3, {F})")
        if list(self.posterior.names) != self.structure.coord_names:
            raise ValueError("posterior.names must equal structure.coord_names")
        for f_ in sum(self.structure.rows, []):
            if f_ not in self.features:
                raise ValueError(f"row feature {f_!r} not in features")

    # ------------------------------------------------------------------ structure helpers
    @property
    def features(self):
        return self.structure.features(self.vehicle.n_act)

    @property
    def input_names(self):
        return self.structure.input_names(self.vehicle)

    @property
    def n_in(self):
        return len(self.input_names)

    @property
    def p(self):
        return len(self.posterior.names)

    def selector(self):
        """S (3F, p): vec(C) = vec(C_fixed) + S phi (row-major vec)."""
        feats = self.features
        F = len(feats)
        S = np.zeros((3 * F, self.p))
        k = 0
        for d in range(3):
            for f_ in self.structure.rows[d]:
                S[d * F + feats.index(f_), k] = 1.0
                k += 1
        return S

    def C(self, phi=None):
        """(3, F) coefficient matrix at phi (default posterior mean)."""
        phi = self.posterior.mean if phi is None else np.asarray(phi, float)
        F = len(self.features)
        return self.structure.C_fixed + (self.selector() @ phi).reshape(3, F)

    def _consts(self):
        v, s = self.vehicle, self.structure
        return dict(am=s.actuator_model, bias=s.bias, db=float(s.deadband), gamma=float(s.gamma), v_nom=float(s.v_nom),
                    B=None if v.B is None else np.asarray(v.B, float), n=v.n_act,
                    lag=None if v.lag is None else np.asarray(v.lag, float))

    # ------------------------------------------------------------------ features / dynamics (numpy and jax)
    @staticmethod
    def _features(xp, k, nu, a, volt):
        u, v, r = nu[..., 0], nu[..., 1], nu[..., 2]
        cols = [u, v, r, u * xp.abs(u), v * xp.abs(v), r * xp.abs(r), v * r, u * r, u * v, r * r,
                xp.abs(v) * r, xp.abs(r) * v, u * u]
        if k["bias"]:
            cols.append(xp.ones_like(u))
        vs = 1.0 if (k["gamma"] == 0.0 or volt is None) else (volt / k["v_nom"]) ** k["gamma"]
        am = k["am"]

        def shape(x):
            if k["db"] > 0:
                x = xp.sign(x) * xp.maximum(xp.abs(x) - k["db"], 0.0) / (1.0 - k["db"])
            return x * xp.abs(x)
        if am == "wrench":
            cols += [a[..., 0], a[..., 1], a[..., 2]]
        elif am == "fin":
            s0 = shape(a[..., 0]) * vs
            cols += [xp.where(a[..., 0] >= 0, s0, 0.0), xp.where(a[..., 0] < 0, s0, 0.0), u * xp.abs(u) * a[..., 1]]
        else:
            s = shape(a) * (vs if np.ndim(vs) == 0 else vs[..., None])
            sp, sm = xp.where(a >= 0, s, 0.0), xp.where(a < 0, s, 0.0)
            if am == "thr_shared":
                B = k["B"]
                for d in range(3):
                    cols += [sp @ B[d], sm @ B[d]]
            else:
                for i in range(k["n"]):
                    cols += [sp[..., i], sm[..., i]]
        return xp.stack(cols, axis=-1)

    def features_np(self, nu, a, volt=None):
        """Feature matrix psi (N, F) for body velocities nu (N, 3) and inputs a (N, n_in)."""
        return self._features(np, self._consts(), np.asarray(nu, float), np.asarray(a, float),
                              None if volt is None else np.asarray(volt, float))

    def _make_dynamics(self, xp, include_actuator, volt, with_params):
        k = self._consts()
        if include_actuator and k["lag"] is None:
            raise ValueError("include_actuator needs vehicle.lag")
        F = len(self.features)
        S = xp.asarray(self.selector())
        Cfix = xp.asarray(self.structure.C_fixed)
        phi0 = xp.asarray(self.posterior.mean)
        lag = None if k["lag"] is None else xp.asarray(np.maximum(k["lag"], 1e-6))
        kk = dict(k)
        if kk["B"] is not None:
            kk["B"] = xp.asarray(kk["B"])

        def f(x, u, phi=None):
            phi_ = phi0 if phi is None else phi
            C = Cfix + (S @ phi_).reshape(3, F)
            psi_, nu = x[..., 2], x[..., 3:6]
            a = x[..., 6:] if include_actuator else u
            ps = ModelCard._features(xp, kk, nu, a, volt)
            nudot = ps @ C.T
            c, s = xp.cos(psi_), xp.sin(psi_)
            eta = xp.stack([c * nu[..., 0] - s * nu[..., 1], s * nu[..., 0] + c * nu[..., 1], nu[..., 2]], axis=-1)
            out = [eta, nudot]
            if include_actuator:
                out.append((u - a) / lag)
            return xp.concatenate(out, axis=-1)
        if with_params:
            return f
        return lambda x, u: f(x, u)

    def dynamics_np(self, include_actuator=False, volt=None, with_params=False):
        """Pure numpy x_dot = f(x, u) (batched over leading dims). x = [x, y, psi, u, v, r] (+ actuator states if
        include_actuator, then u = actuator command and the first-order lag is integrated). with_params: f(x, u, phi).
        Current is not modelled (nu_r = nu); the pure delay vehicle.delay_s is not in the ODE."""
        return self._make_dynamics(np, include_actuator, volt, with_params)

    def dynamics_jax(self, include_actuator=False, volt=None, with_params=False):
        """Pure JAX twin of dynamics_np (jit/grad/vmap-able; dtype follows jax's x64 setting)."""
        import jax.numpy as jnp
        return self._make_dynamics(jnp, include_actuator, volt, with_params)

    def predict(self, x0, U, dt, volt=None, include_actuator=False):
        """Open-loop numpy RK4 rollout under zero-order-hold inputs U (T, n_in). Returns dict(x (T+1, nx),
        in_envelope (T,), flags) - every step outside the envelope is flagged as extrapolation."""
        f = self.dynamics_np(include_actuator=include_actuator, volt=volt)
        x = np.asarray(x0, float)
        U = np.atleast_2d(np.asarray(U, float))
        xs = [x]
        for u in U:
            k1 = f(x, u)
            k2 = f(x + 0.5 * dt * k1, u)
            k3 = f(x + 0.5 * dt * k2, u)
            k4 = f(x + dt * k3, u)
            x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            xs.append(x)
        xs = np.array(xs)
        rep = self.envelope_check(xs[:-1, :6], U, volt=volt)
        return dict(x=xs, in_envelope=np.atleast_1d(rep["inside"]), flags=rep["flags"])

    # ------------------------------------------------------------------ envelope
    def envelope_check(self, x, u, volt=None, margin=0.0):
        """Flag extrapolation. x: (..., 3) body velocity, (..., 6) planar state or (..., 6+n) augmented; u (..., n_in).
        Returns dict(inside: bool or (N,), flags: list of human-readable reasons (aggregated over points),
        unconstrained: variables the data does not constrain (rows not identified / not logged), details)."""
        x = np.asarray(x, float)
        u = np.asarray(u, float)
        single = x.ndim == 1
        x2, u2 = np.atleast_2d(x), np.atleast_2d(u)
        nu = x2[:, :3] if x2.shape[1] == 3 else x2[:, 3:6]
        allv = dict(zip(list(DOFS) + self.input_names, np.hstack([nu, u2]).T))
        env = self.envelope
        unconstrained = [n for n in list(DOFS) + self.input_names if env is None or n not in env.names]
        unid = [d for d in DOFS if d not in self.structure.identified_dofs]
        if env is None:
            ins = np.zeros(len(nu), bool)
            return dict(inside=bool(ins[0]) if single else ins, flags=["no validity envelope on this card"],
                        unconstrained=unconstrained, details=None)
        Z = np.column_stack([allv[n] for n in env.names])
        rep = env.check(Z, volt, margin=margin)
        flags = []
        for j, n in enumerate(env.names):
            e = rep["box_excess"][:, j]
            if np.any(e > 1e-9 + margin):
                i = int(np.argmax(e))
                flags.append(f"{n}={Z[i, j]:.4g} outside supported [{env.lo[j]:.4g}, {env.hi[j]:.4g}] "
                             f"({e[i]:.2f} x range)")
        if np.any(rep["hull_excess"] > 1e-9 + margin):
            flags.append(f"outside convex hull of supporting data in ({', '.join(env.hull_dims)}): "
                         f"max excess {rep['hull_excess'].max():.3f} (normalised)")
        if np.any(rep["volt_excess"] > 1e-9):
            flags.append(f"voltage outside supported [{env.volt_range[0]:.3g}, {env.volt_range[1]:.3g}] V")
        if volt is None and env.volt_range is not None:
            flags.append("voltage not given; supported range "
                         f"[{env.volt_range[0]:.3g}, {env.volt_range[1]:.3g}] V not checked")
        moving = [d for d in unid if np.any(np.abs(allv[d]) > 1e-9)]
        if moving:
            flags.append(f"DOF(s) {moving} not identified on this card (dynamics rows are zero/fixed)")
        ins = rep["inside"]
        if moving:
            ins = ins & np.all(np.column_stack([np.abs(allv[d]) <= 1e-9 for d in moving]), axis=1)
        return dict(inside=bool(ins[0]) if single else ins, flags=flags, unconstrained=unconstrained, details=rep)

    # ------------------------------------------------------------------ linearization / trim
    def linearize(self, x0, u0, include_actuator=False, volt=None):
        """Continuous-time Jacobians A = df/dx, B = df/du at (x0, u0) by JAX forward-mode AD in float64.
        Returns Linearization (with .discrete(dt) for ZOH)."""
        import jax
        import jax.numpy as jnp
        with jax.enable_x64(True):
            f = self.dynamics_jax(include_actuator=include_actuator, volt=volt)
            x0j, u0j = jnp.asarray(x0, jnp.float64), jnp.asarray(u0, jnp.float64)
            A = np.asarray(jax.jacfwd(f, argnums=0)(x0j, u0j))
            B = np.asarray(jax.jacfwd(f, argnums=1)(x0j, u0j))
            f0 = np.asarray(f(x0j, u0j))
        rep = self.envelope_check(np.asarray(x0)[:6], u0, volt=volt)
        return Linearization(np.asarray(x0, float), np.asarray(u0, float), A, B, f0, bool(rep["inside"]), rep["flags"])

    def trim(self, nu_star, psi=0.0, volt=None, n_starts=6, seed=0):
        """Inputs that hold body velocity nu_star (nu_dot = 0) within the input bounds (bounded least squares,
        multi-start because a|a| has zero slope at 0). Returns (x0 (6,), u0 (n_in,), residual_norm)."""
        from scipy.optimize import least_squares
        nu_star = np.asarray(nu_star, float)
        x0 = np.concatenate([[0.0, 0.0, psi], nu_star])
        f = self.dynamics_np(volt=volt)
        lo, hi = self._input_bounds()
        rng = np.random.default_rng(seed)
        best = None
        starts = [np.clip(0.3 * np.ones(self.n_in), lo, hi), np.clip(-0.3 * np.ones(self.n_in), lo, hi)]
        starts += [rng.uniform(lo, hi) for _ in range(max(n_starts - 2, 0))]
        for s0 in starts:
            res = least_squares(lambda u: f(x0, u)[3:6], s0, bounds=(lo, hi), xtol=1e-12, ftol=1e-12, gtol=1e-12)
            if best is None or res.cost < best.cost:
                best = res
        return x0, best.x, float(np.linalg.norm(f(x0, best.x)[3:6]))

    def _input_bounds(self):
        v = self.vehicle
        if v.cmd_lo is not None and len(v.cmd_lo) == self.n_in:
            return np.asarray(v.cmd_lo, float), np.asarray(v.cmd_hi, float)
        if self.envelope is not None:
            lo = np.array([self.envelope.lo[self.envelope.names.index(n)] if n in self.envelope.names else -1e6
                           for n in self.input_names])
            hi = np.array([self.envelope.hi[self.envelope.names.index(n)] if n in self.envelope.names else 1e6
                           for n in self.input_names])
            return lo, hi
        return -np.full(self.n_in, 1e6), np.full(self.n_in, 1e6)

    def linearize_at_trims(self, nu_list, volt=None, include_actuator=False):
        """Linearizations at the trim points holding each requested body velocity. include_actuator: the actuator
        state is set to the trim input (steady state of the lag)."""
        out = []
        for nu in nu_list:
            x0, u0, res = self.trim(nu, volt=volt)
            xa = np.concatenate([x0, u0]) if include_actuator else x0
            L = self.linearize(xa, u0, include_actuator=include_actuator, volt=volt)
            L.trim_residual = res
            out.append(L)
        return out

    # ------------------------------------------------------------------ uncertainty sets
    def uncertainty_set(self, level=0.95, method="interval", n_samples=20000, seed=0, include_model_form=True):
        """Ellipsoid on phi at chi^2_p(level), mapped to an additive disturbance bound on nu_dot over the envelope.
        Since nu_dot is linear in phi, w_d = g_d(nu, a)^T dphi with g_d = S_d^T psi(nu, a), whose maximum over the
        ellipsoid is sqrt(radius2 g_d^T Sigma g_d) (support function). "interval": |psi_f| is maximised over the
        envelope BOX at its corners (every feature is a product/sum of monotone functions of separate variables), then
        g^T Sigma g <= |g|max^T |Sigma| |g|max: rigorous over the box. "sampled": max over box corners, the box
        interior samples inside the hull: tighter, not rigorous between samples."""
        from scipy.stats import chi2
        post = self.posterior
        if post.cov is None:
            raise ValueError("card has no posterior covariance: no uncertainty set")
        if self.envelope is None:
            raise ValueError("card has no validity envelope: the disturbance bound needs one")
        p = self.p
        Sig = np.asarray(post.cov, float)
        r2 = float(chi2.ppf(level, p))
        S = self.selector()
        F = len(self.features)
        Z = self._envelope_points(method, n_samples, seed)
        P = self.features_np(Z["nu"], Z["a"], Z["volt"])           # (N, F)
        w = np.zeros(3)
        for d in range(3):
            Sd = S[d * F:(d + 1) * F]                              # (F, p)
            if not Sd.any():
                continue
            if method == "interval":
                gmax = np.abs(Sd).T @ np.max(np.abs(P), axis=0)
                w[d] = np.sqrt(r2 * max(gmax @ np.abs(Sig) @ gmax, 0.0))
            else:
                G = P @ Sd                                         # (N, p)
                w[d] = np.sqrt(r2 * max(np.max(np.einsum("ij,jk,ik->i", G, Sig, G)), 0.0))
        wm = np.zeros(3)
        if include_model_form and self.discrepancy.bound is not None:
            wm = np.nan_to_num(np.asarray(self.discrepancy.bound, float))
        notes = (f"envelope variables not in the box are held at 0: {Z['held']}" if Z["held"] else "")
        return UncertaintySet(level, r2, np.asarray(post.mean, float).copy(), Sig.copy(), w, wm, w + wm, method,
                              list(post.names), notes)

    def _envelope_points(self, method, n, seed):
        env = self.envelope
        names = list(DOFS) + self.input_names
        held = [m for m in names if m not in env.names]
        vr = env.volt_range
        cols = {m: [0.0] for m in names}
        for j, m in enumerate(env.names):
            if m in cols:
                cols[m] = sorted({float(env.lo[j]), float(env.hi[j])})
        vlist = [None] if vr is None or self.structure.gamma == 0 else sorted(set(vr))
        import itertools
        corners = np.array(list(itertools.product(*[cols[m] for m in names])))
        pts, volts = [corners], [None]
        if vlist != [None]:
            pts = [corners for _ in vlist]
            volts = [np.full(len(corners), v) for v in vlist]
        if method != "interval":
            rng = np.random.default_rng(seed)
            U = np.column_stack([rng.uniform(min(cols[m]), max(cols[m]), n) for m in names])
            Zenv = np.column_stack([U[:, names.index(m)] for m in env.names])
            ok = env.check(Zenv)["inside"]
            U = U[ok]
            if vlist != [None]:
                vv = rng.uniform(vr[0], vr[1], len(U))
                pts.append(U)
                volts.append(vv)
            else:
                pts.append(U)
                volts.append(None)
        allp = np.vstack(pts)
        if any(v is not None for v in volts):
            vol = np.concatenate([v if v is not None else np.full(len(p_), self.structure.v_nom)
                                  for v, p_ in zip(volts, pts)])
        else:
            vol = None
        return dict(nu=allp[:, :3], a=allp[:, 3:], volt=vol, held=held)

    # ------------------------------------------------------------------ allocation / absolute values
    def allocation(self):
        """Allocation matrices. Always: B_geom (3, n) geometry (thr) and the scale-free acceleration allocation
        B_accel_fwd/rev (3, n_in): nu_dot contribution per unit thrust shape s^+ / s^-. With scale anchors also the
        force allocation B_force_fwd/rev (N or N m per unit s)."""
        v, s = self.vehicle, self.structure
        C = self.C()
        feats = self.features
        col = lambda f_: C[:, feats.index(f_)]
        out = {"actuator_model": s.actuator_model, "inputs": self.input_names}
        if s.actuator_model == "thr_shared":
            B = np.asarray(v.B, float)
            out["B_geom"] = B
            out["B_accel_fwd"] = np.array([C[d, feats.index(f"thr+[{DOFS[d]}]")] * B[d] for d in range(3)])
            out["B_accel_rev"] = np.array([C[d, feats.index(f"thr-[{DOFS[d]}]")] * B[d] for d in range(3)])
        elif s.actuator_model == "thr_per":
            out["B_geom"] = None if v.B is None else np.asarray(v.B, float)
            out["B_accel_fwd"] = np.column_stack([col(f"thr+{i}") for i in range(v.n_act)])
            out["B_accel_rev"] = np.column_stack([col(f"thr-{i}") for i in range(v.n_act)])
        elif s.actuator_model == "fin":
            out["B_accel_fwd"] = np.column_stack([col("prop+"), col("rud")])
            out["B_accel_rev"] = np.column_stack([col("prop-"), col("rud")])
            out["note"] = "fin: column 0 per unit prop thrust shape, column 1 per unit u|u| * rudder angle"
        else:
            out["B_accel_fwd"] = out["B_accel_rev"] = np.column_stack([col("fX"), col("fY"), col("fN")])
            out["note"] = "wrench: nu_dot per unit nominal wrench (thrust map at gain 1)"
        ab = self.absolute(strict=False)
        if ab is not None:
            M = ab["M"]
            out["B_force_fwd"] = M @ out["B_accel_fwd"]
            out["B_force_rev"] = M @ out["B_accel_rev"]
        return out

    def absolute(self, strict=True):
        """Absolute parameters through the scale anchors: dict(M (3,3), G (3,F) = M C (force coefficients incl.
        Theta = G[:, :13] and actuator gains), kf, kr where defined, anchors used). None (strict=False) or
        ValueError when the anchors do not fix every identified row's scale."""
        s, v = self.structure, self.vehicle
        feats = self.features
        C = self.C()
        M = np.full((3, 3), np.nan)
        M[~np.eye(3, dtype=bool)] = 0.0
        used = []
        gains = {}
        for an in self.anchors:
            if an.role != "scale":
                continue
            if an.kind == "mass":
                i, j = [int(t) for t in an.name.strip("M[]").split(",")]
                M[i, j] = M[j, i] = an.value
                used.append(an.name)
            else:
                gains[an.name] = an.value
        rows_id = [d for d in range(3) if s.rows[d]]
        for d in rows_id:
            if np.isfinite(M[d, d]):
                continue
            est = []
            if s.actuator_model == "thr_shared" and "kf" in gains:
                c = C[d, feats.index(f"thr+[{DOFS[d]}]")]
                if abs(c) > 1e-12:
                    est.append(gains["kf"] / c)
            elif s.actuator_model == "thr_per":
                B = None if v.B is None else np.asarray(v.B, float)
                for i in range(v.n_act):
                    kfi = gains.get(f"kf_{i}", gains.get("kf"))
                    c = C[d, feats.index(f"thr+{i}")]
                    if kfi is not None and B is not None and abs(B[d, i]) > 1e-9 and abs(c) > 1e-12:
                        est.append(B[d, i] * kfi / c)
            elif s.actuator_model == "fin" and d == 0 and "kf" in gains:
                c = C[0, feats.index("prop+")]
                if abs(c) > 1e-12:
                    est.append(gains["kf"] / c)
            elif s.actuator_model == "wrench" and "k" in gains:
                c = C[d, feats.index(["fX", "fY", "fN"][d])]
                if abs(c) > 1e-12:
                    est.append(gains["k"] / c)
            if est:
                M[d, d] = float(np.mean(est))
                used.append(f"M[{d},{d}] from gain anchor")
        if any(not np.isfinite(M[d, d]) for d in rows_id):
            if strict:
                raise ValueError("anchors do not fix the scale of every identified row")
            return None
        M = np.where(np.isfinite(M), M, 0.0)
        G = M @ C
        out = dict(M=M, G=G, features=feats, Theta=G[:, :len(BASIS)], anchors_used=used)
        if s.actuator_model == "thr_shared":
            kf = [G[d, feats.index(f"thr+[{DOFS[d]}]")] for d in rows_id if s.rows[d]]
            kr = [G[d, feats.index(f"thr-[{DOFS[d]}]")] for d in rows_id if s.rows[d]]
            out["kf"], out["kr"] = float(np.mean(kf)), float(np.mean(kr))
        return out

    # ------------------------------------------------------------------ readiness slot
    def set_verdict(self, verdict):
        self.readiness[verdict.task] = verdict

    # ------------------------------------------------------------------ serialisation
    def to_dict(self):
        d = _enc(self)
        d["card_id"] = self.card_id()
        d["feature_names"] = self.features
        return d

    def card_id(self):
        d = _enc(self)
        d.pop("created", None)
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def from_dict(cls, d):
        sch = d.get("schema", "")
        if not sch.startswith("hydroid_research.modelcard/"):
            raise ValueError(f"not a hydroid model card: schema {sch!r}")
        if sch.split("/")[-1].split(".")[0] != SCHEMA.split("/")[-1]:
            raise ValueError(f"unsupported card schema {sch!r} (this code reads {SCHEMA})")
        prov = d.get("provenance") or {}
        prov = DataProvenance(segments=[SegmentRecord(**s_) for s_ in prov.get("segments", [])],
                              qualification=prov.get("qualification", {}), pathways=prov.get("pathways", []),
                              notes=prov.get("notes", ""))
        card = cls(vehicle=_dec(VehicleDescription, d["vehicle"]), structure=_dec(Structure, d["structure"]),
                   posterior=_dec(Posterior, d["posterior"]), anchors=[Anchor(**a) for a in d.get("anchors", [])],
                   discrepancy=_dec(Discrepancy, d.get("discrepancy")) or Discrepancy(),
                   envelope=_dec(Envelope, d.get("envelope")), provenance=prov,
                   readiness={k: Verdict(**v) for k, v in (d.get("readiness") or {}).items()},
                   schema=sch, created=d.get("created", ""), notes=d.get("notes", ""), extras=d.get("extras", {}))
        if "card_id" in d and d["card_id"] != card.card_id():
            raise ValueError("card_id mismatch: content changed after export")
        return card

    def to_json(self, path=None, indent=1):
        s = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            Path(path).write_text(s)
        return s

    @classmethod
    def from_json(cls, s_or_path):
        s = s_or_path
        if isinstance(s, Path) or (isinstance(s, str) and not s.lstrip().startswith("{")):
            s = Path(s).read_text()
        return cls.from_dict(json.loads(s))

    def to_yaml(self, path=None):
        import yaml
        s = yaml.safe_dump(self.to_dict(), sort_keys=False, default_flow_style=None, width=120)
        if path is not None:
            Path(path).write_text(s)
        return s

    @classmethod
    def from_yaml(cls, s_or_path):
        import yaml
        s = s_or_path
        if isinstance(s, Path) or (isinstance(s, str) and "\n" not in s and Path(s).exists()):
            s = Path(s).read_text()
        return cls.from_dict(yaml.safe_load(s))

    @classmethod
    def load(cls, path):
        path = Path(path)
        return cls.from_json(path) if path.suffix == ".json" else cls.from_yaml(path)

    def copy(self):
        return copy.deepcopy(self)

    # ------------------------------------------------------------------ ROS 2 parameter file
    def ros_params(self, level=0.95):
        """Flat-ish dict of ROS 2 parameters (scalars and homogeneous 1-D arrays only; matrices row-major with their
        shape; empty arrays dropped because ROS 2 cannot infer their type)."""
        v, s, post = self.vehicle, self.structure, self.posterior
        flt = lambda a: [float(x) for x in np.ravel(a)]
        P = {"schema": self.schema, "card_id": self.card_id(), "created": self.created}
        P["vehicle"] = {"name": v.name, "kind": v.kind, "n_act": int(v.n_act), "actuator_names": list(v.actuator_names),
                        "delay_s": float(v.delay_s)}
        for nm in ("cmd_lo", "cmd_hi", "lag"):
            if getattr(v, nm) is not None:
                P["vehicle"][nm] = flt(getattr(v, nm))
        if v.B is not None:
            P["vehicle"]["allocation_geom"] = flt(v.B)
            P["vehicle"]["allocation_geom_shape"] = [3, int(np.shape(v.B)[1])]
        C = self.C()
        P["model"] = {"actuator_model": s.actuator_model, "features": self.features, "inputs": self.input_names,
                      "states": list(STATE_NAMES), "coord_names": list(post.names), "phi_mean": flt(post.mean),
                      "C_nominal": flt(C), "C_shape": [3, int(C.shape[1])], "deadband": float(s.deadband),
                      "gamma": float(s.gamma), "v_nom": float(s.v_nom), "identified_dofs": s.identified_dofs,
                      "bias": bool(s.bias)}
        if post.cov is not None:
            P["model"]["phi_cov"] = flt(post.cov)
        al = self.allocation()
        P["allocation"] = {k: flt(val) for k, val in al.items() if isinstance(val, np.ndarray)}
        P["allocation"]["shape"] = [3, int(al["B_accel_fwd"].shape[1])]
        sc = [a for a in self.anchors]
        if sc:
            P["anchors"] = {"names": [a.name for a in sc], "values": flt([a.value for a in sc]),
                            "sds": flt([a.sd for a in sc]), "roles": [a.role for a in sc],
                            "sources": [a.source or "-" for a in sc], "fidelity": [a.fidelity for a in sc]}
        ab = self.absolute(strict=False)
        if ab is not None:
            P["absolute"] = {"M": flt(ab["M"]), "G": flt(ab["G"]), "G_shape": [3, int(ab["G"].shape[1])]}
        if self.envelope is not None:
            e = self.envelope
            P["envelope"] = {"names": list(e.names), "lo": flt(e.lo), "hi": flt(e.hi), "source": e.source or "-"}
            if e.volt_range is not None:
                P["envelope"]["volt_range"] = flt(e.volt_range)
            if e.hull_A is not None:
                P["envelope"]["hull_dims"] = list(e.hull_dims)
                P["envelope"]["hull_A"] = flt(e.hull_A)
                P["envelope"]["hull_b"] = flt(e.hull_b)
        P["discrepancy"] = {"method": self.discrepancy.method}
        if self.discrepancy.bound is not None:
            P["discrepancy"]["bound"] = flt(self.discrepancy.bound)
        if post.cov is not None and self.envelope is not None:
            try:
                us = self.uncertainty_set(level=level)
                P["uncertainty"] = {"level": float(level), "method": us.method, "w_total": flt(us.w_total),
                                    "w_param": flt(us.w_param), "radius2": float(us.radius2)}
            except Exception:                                # noqa: BLE001 - export must not fail on a bad set
                pass
        if self.readiness:
            P["readiness"] = {"tasks": list(self.readiness), "status": [r.status for r in self.readiness.values()]}

        def prune(d):
            out = {}
            for k_, val in d.items():
                if isinstance(val, dict):
                    val = prune(val)
                    if val:
                        out[k_] = val
                elif isinstance(val, list) and len(val) == 0:
                    continue
                else:
                    out[k_] = val
            return out
        return prune(P)

    def to_ros_params_yaml(self, path=None, node="hydroid_card", level=0.95):
        """ROS 2 parameter file: {node: {ros__parameters: {...}}} (nested keys become dotted parameter names)."""
        import yaml

        class _Q(yaml.SafeDumper):
            pass
        # quote every string VALUE: the ROS 2 (libyaml, YAML 1.1) parser reads bare y/n/on/off as bool, which broke
        # e.g. states [x, y, psi] (found in the jazzy container test); keys stay plain
        _Q.add_representer(str, lambda d, s_: d.represent_scalar("tag:yaml.org,2002:str", s_, style="'"))

        def keys_plain(d):
            return {_PlainKey(k): (keys_plain(v) if isinstance(v, dict) else v) for k, v in d.items()}
        _Q.add_representer(_PlainKey, lambda d, s_: d.represent_scalar("tag:yaml.org,2002:str", str(s_)))
        s = yaml.dump(keys_plain({node: {"ros__parameters": self.ros_params(level)}}), Dumper=_Q, sort_keys=False,
                      width=120, default_flow_style=None)
        if path is not None:
            Path(path).write_text(s)
        return s


class _PlainKey(str):
    """Mapping key emitted unquoted in the ROS parameter YAML."""


@dataclass
class Linearization:
    x0: np.ndarray
    u0: np.ndarray
    A: np.ndarray
    B: np.ndarray
    f0: np.ndarray                         # f(x0, u0): ~0 at a trim point (position rates excepted)
    in_envelope: bool
    flags: list
    trim_residual: float = None

    def discrete(self, dt):
        """Zero-order-hold discretisation (Ad, Bd) via the augmented matrix exponential."""
        from scipy.linalg import expm
        n, m = self.B.shape
        Mx = np.zeros((n + m, n + m))
        Mx[:n, :n], Mx[:n, n:] = self.A, self.B
        E = expm(Mx * dt)
        return E[:n, :n], E[:n, n:]
