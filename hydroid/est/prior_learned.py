"""Learned, context-conditioned prior over the 6-DOF card's coordinates (docs/SYSTEM.md §9, G1).

Context = what a team knows before any data: the vehicle description (hydroid.describe.spec.VehicleSpec: mass,
inertia, hull box, thruster positions/directions/datasheet gains, control surfaces, submerged or surface). Output =
a per-coordinate mean and sd of the card prior (hydroid.model.six.layout) for the coordinates it covers: logM,
logD1, logD2 (per active DOF), the mass couplings Mc, the speed terms Dx, the restoring coefficients, rg, logdelay,
loglag and the per-thruster logkf / logkr. Everything else keeps the hand-coded default.

How it extrapolates across sizes: the network never predicts a raw parameter. It predicts the RESIDUAL of the true
card coordinate from the hand-coded default prior mean (itself built from the description's mass, inertia, thrust
and top-speed rules), in the default's own whitened units where the coordinate is not a log (Mc, Dx, rest are divided
by the default sd). The inputs are dimensionless (radii of gyration / L, thrust-to-weight, B/L, m/L^3, ...).

Model: a deep ensemble (Lakshminarayanan et al. 2017) of small heteroscedastic MLPs (mean and log-sd per target,
Gaussian NLL); the ensemble's disagreement is added to the predicted sd, so a description unlike the training
vehicles gets a wider prior. One ensemble for the vehicle-level coordinates, one for per-thruster gains (rows =
thrusters, inputs = the thruster's geometry + the vehicle's context). Weights are plain numpy arrays (npz, no
sklearn/torch at run time); training lives in bench/prior_learned.py (jax).

Trained on generated vehicles (world/generate.py, Fossen tier: the truth is in card form; configs 20000+), never on
the evaluation configurations; see bench/prior_learned.py for the leave-one-family-out and short-budget evaluation.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..model import six as SX

G = 9.80665
DEFAULT_PATH = Path(__file__).resolve().parent / 'data' / 'prior_learned.npz'
SD_MIN, SD_MAX = 0.03, 2.5          # bounds of a learned sd in the coordinate's own units (log or whitened)

AX = 'XYZKMN'
# vehicle-level targets: (name, layout key, index within the key's DOF/coupling order resolved per layout, kind)
# kind 'log': residual theta_true - mu_default; 'white': (theta_true - mu_default) / sd_default; 'raw': theta_true
VEH_TARGETS = ([f'logM_{a}' for a in AX] + [f'logD1_{a}' for a in AX] + [f'logD2_{a}' for a in AX]
               + [f'M_{AX[i]}{AX[j]}' for i, j in SX.COUPLINGS]
               + ['Dx_Yuv', 'Dx_Yur', 'Dx_Nuv', 'Dx_Nur', 'W-B', 'xgW-xbB', 'ygW-ybB', 'zgW-zbB', 'rg_x', 'rg_y',
                  'logdelay', 'loglag'])
THR_TARGETS = ('logkf', 'logkr')


# Learned sd floors as a fraction of the default sd (target units: whitened coordinates have default sd 1). Why Dx: the
# generator's card-form truth is 0 for every vehicle without explicit u*v / u*r terms, yet the best card value on
# world data is not 0 (the speed terms absorb cross-flow strip coupling: world catamaran 10 s 1.10 -> 0.81 m), so a
# prior pinned at 0 would forbid what the fit needs; the learned mean is kept, the sd never below the default.
SD_FLOOR = {'Dx_': 1.0}
# Sim-to-real floors (log units) on the learned sd: the generator's spread is not the spread between the generator and
# real vehicles. Sources: added mass stated error 10-20 % translational / 30-100 % rotational (von Benzon 2022 §4.3;
# added mass ~ half the total) -> total mass 0.15 / 0.25; published damping sets of the same vehicle disagree ~2x
# (BlueROV2 surge 3.7x, Li 2020 vs von Benzon 2022; CFD vs captive 5-20 %, Zheku 2023) -> quadratic 0.5, linear (less
# consistent, often a fit artefact) 0.8; installed thrust 0.5-1.0 x bench (SOURCES §1) -> gains 0.15.
SD_REAL = {'logM_X': 0.15, 'logM_Y': 0.15, 'logM_Z': 0.15, 'logM_K': 0.25, 'logM_M': 0.25, 'logM_N': 0.25,
           'logD1_': 0.8, 'logD2_': 0.5, 'logkf': 0.15, 'logkr': 0.15}
USE_SD_REAL = True


def bounded_sd(name, s):
    """A learned sd in target units, clipped to [SD_MIN, SD_MAX] and the per-name floors (not for 'raw')."""
    if kind_of(name) == 'raw':
        return np.maximum(s, 1e-3)
    s = np.clip(s, SD_MIN, SD_MAX)
    for pre, fl in SD_FLOOR.items():
        if name.startswith(pre):
            s = np.maximum(s, fl)
    if USE_SD_REAL:
        for pre, fl in SD_REAL.items():
            if name.startswith(pre):
                s = np.maximum(s, fl)
    return s


def kind_of(name):
    if name.startswith('log'):
        return 'log'
    if name.startswith('rg_'):
        return 'raw'
    return 'white'


# ------------------------------------------------------------------------------------------------ context
def _dims(spec):
    """(L, B, H) m: hull box length/beam when described, else from the thruster spread and the radii of gyration
    (a box of uniform density: I_zz = m (L^2 + B^2) / 12, I_xx = m (B^2 + H^2) / 12)."""
    m = float(spec.mass)
    I = np.diag(np.asarray(spec.inertia, float))
    pos = np.array([t.pos for t in spec.thrusters], float).reshape(-1, 3)
    hb = getattr(spec, 'hull_box', None)
    if hb is not None and hb[1] - hb[0] > 0:
        L, B = float(hb[1] - hb[0]), float(max(hb[2], 1e-3))
    else:
        L = float(max(np.ptp(pos[:, 0]) * 1.3 if len(pos) else 0.0, np.sqrt(12 * I[2] / m / 1.5), 0.2))
        B = float(max(np.ptp(pos[:, 1]) * 1.3 if len(pos) else 0.0, 0.3 * L))
    # height from I_xx (and I_yy), clipped to a sane box
    h2 = max(12 * I[0] / m - B ** 2, 12 * I[1] / m - L ** 2, (0.05 * L) ** 2)
    H = float(np.clip(np.sqrt(h2), 0.05 * L, 2.0 * L))
    return L, B, H


def context(spec):
    """(names, vector) of the description's dimensionless context features."""
    m = float(spec.mass)
    I = np.diag(np.asarray(spec.inertia, float))
    L, B, H = _dims(spec)
    sub = float(spec.submerged)
    thr = list(spec.thrusters)
    n = len(thr)
    kf = np.array([t.kf for t in thr], float)
    kr = np.array([t.kr for t in thr], float)
    db = np.array([t.deadband for t in thr], float)
    lag = np.array([getattr(t, 'lag', 0.1) or 0.1 for t in thr], float)
    dirs = np.array([t.dir for t in thr], float).reshape(-1, 3)
    pos = np.array([t.pos for t in thr], float).reshape(-1, 3)
    A = spec.allocation()
    k = (kf + kr) / 2
    W = np.abs(A) @ k                                    # per axis, every thruster helping
    mg = m * G
    Wn = np.array([W[0] / mg, W[1] / mg, W[2] / mg, W[3] / (mg * L), W[4] / (mg * L), W[5] / (mg * L)])
    # singular values of the allocation with moments over L, normalised by the largest
    An = A.copy()
    An[3:] /= L
    sv = np.linalg.svd(An, compute_uv=False) if n else np.zeros(1)
    sv = np.concatenate([sv, np.zeros(6)])[:6] / max(sv[0] if len(sv) else 1.0, 1e-9)
    surf = list(getattr(spec, 'surfaces', []) or [])
    fin_area = float(sum(getattr(s, 'area', 0.0) for s in surf))
    hz = np.abs(dirs[:, 2]) < 0.3 if n else np.zeros(0, bool)
    f = dict(
        sub=sub, slender=float(bool(getattr(spec, 'slender', False))), log_n=np.log(max(n, 1)),
        log_m=np.log(m), log_L=np.log(L), log_BL=np.log(B / L), log_HL=np.log(H / L),
        log_rho=np.log(m / (L * B * H)),
        log_kx=0.5 * np.log(I[0] / m) - np.log(L), log_ky=0.5 * np.log(I[1] / m) - np.log(L),
        log_kz=0.5 * np.log(I[2] / m) - np.log(L),
        **{f'logW_{a}': np.log(max(w, 1e-3)) for a, w in zip(AX, Wn)},
        **{f'act_{a}': float(w > 1e-3) for a, w in zip(AX, Wn)},
        **{f'sv{i}': float(s) for i, s in enumerate(sv)},
        frac_horiz=float(np.mean(hz)) if n else 0.0,
        log_kf=np.log(max(np.mean(kf), 1e-3) / mg), kr_kf=float(np.mean(kr / np.maximum(kf, 1e-9))) if n else 0.0,
        db=float(np.mean(db)) if n else 0.0, lag=float(np.mean(lag)) if n else 0.1,
        spread_x=float(np.ptp(pos[:, 0]) / L) if n else 0.0, spread_y=float(np.ptp(pos[:, 1]) / B) if n else 0.0,
        spread_z=float(np.ptp(pos[:, 2]) / max(H, 1e-3)) if n else 0.0,
        n_surf=float(len(surf)), fin=float(fin_area / L ** 2),
        log_top=np.log(spec.top_speed() / np.sqrt(G * L)),
    )
    names = sorted(f)
    return names, np.array([float(f[k]) for k in names], float)


def thruster_context(spec, j, veh=None):
    """(names, vector) for thruster j: its own geometry and datasheet, then the vehicle's context."""
    m = float(spec.mass)
    L, B, H = _dims(spec)
    t = spec.thrusters[j]
    d = np.asarray(t.dir, float)
    p = np.asarray(t.pos, float)
    dirs = np.array([u.dir for u in spec.thrusters], float)
    same = int(np.sum(np.abs(dirs @ d) > 0.9))
    kf_all = np.array([u.kf for u in spec.thrusters], float)
    f = dict(t_dx=abs(d[0]), t_dy=abs(d[1]), t_dz=abs(d[2]), t_px=p[0] / L, t_py=abs(p[1]) / B, t_pz=p[2] / H,
             t_r=float(np.linalg.norm(p[:2]) / L), t_kf=np.log(max(t.kf, 1e-3) / (m * G)),
             t_kfrel=np.log(max(t.kf, 1e-3) / max(np.mean(kf_all), 1e-3)), t_krkf=t.kr / max(t.kf, 1e-9),
             t_db=float(t.deadband), t_same=np.log(same))
    names = sorted(f)
    vn, vv = veh if veh is not None else context(spec)
    return names + list(vn), np.concatenate([[float(f[k]) for k in names], vv])


# ------------------------------------------------------------------------------------------------ network
def _act(x):
    return np.tanh(x)


class Ensemble:
    """Deep ensemble of heteroscedastic MLPs: x -> (mean, log sd) per output, numpy forward pass."""

    def __init__(self, params, x_mu, x_sd, y_mu, y_sd, in_names, out_names):
        self.params = params                   # list over members of list of (W, b)
        self.x_mu, self.x_sd = np.asarray(x_mu, float), np.asarray(x_sd, float)
        self.y_mu, self.y_sd = np.asarray(y_mu, float), np.asarray(y_sd, float)
        self.in_names, self.out_names = list(in_names), list(out_names)
        self.scale = np.ones(len(out_names))  # post-hoc sd calibration per output (set on validation data)

    def predict(self, X):
        """(mean, sd) arrays (N, n_out) in the target units: mixture of the members (law of total variance)."""
        X = np.atleast_2d(np.asarray(X, float))
        Z = (X - self.x_mu) / self.x_sd
        mus, vs = [], []
        for layers in self.params:
            h = Z
            for W, b in layers[:-1]:
                h = _act(h @ W + b)
            W, b = layers[-1]
            o = h @ W + b
            k = o.shape[1] // 2
            mus.append(o[:, :k])
            vs.append(np.exp(2 * np.clip(o[:, k:], -7, 3)))
        mus, vs = np.array(mus), np.array(vs)
        mu = mus.mean(0)
        var = vs.mean(0) + mus.var(0)
        sd = np.sqrt(var) * self.scale
        return mu * self.y_sd + self.y_mu, sd * self.y_sd

    def to_dict(self, prefix):
        d = {f'{prefix}x_mu': self.x_mu, f'{prefix}x_sd': self.x_sd, f'{prefix}y_mu': self.y_mu,
             f'{prefix}y_sd': self.y_sd, f'{prefix}scale': self.scale,
             f'{prefix}in': np.array(self.in_names), f'{prefix}out': np.array(self.out_names),
             f'{prefix}shape': np.array([len(self.params), len(self.params[0])])}
        for e, layers in enumerate(self.params):
            for i, (W, b) in enumerate(layers):
                d[f'{prefix}W{e}_{i}'] = W
                d[f'{prefix}b{e}_{i}'] = b
        return d

    @classmethod
    def from_dict(cls, d, prefix):
        ne, nl = (int(x) for x in d[f'{prefix}shape'])
        params = [[(d[f'{prefix}W{e}_{i}'], d[f'{prefix}b{e}_{i}']) for i in range(nl)] for e in range(ne)]
        ens = cls(params, d[f'{prefix}x_mu'], d[f'{prefix}x_sd'], d[f'{prefix}y_mu'], d[f'{prefix}y_sd'],
                  [str(x) for x in d[f'{prefix}in']], [str(x) for x in d[f'{prefix}out']])
        ens.scale = np.asarray(d[f'{prefix}scale'], float)
        return ens


GROUP_OF = {'logM': 'logM', 'logD1': 'logD1', 'logD2': 'logD2', 'M_': 'Mc', 'Dx_': 'Dx', 'W-B': 'rest',
            'xgW': 'rest', 'ygW': 'rest', 'zgW': 'rest', 'rg_': 'rg', 'logdelay': 'delay', 'loglag': 'delay',
            'logkf': 'gains', 'logkr': 'gains'}
K_NOV = 10


def group_of(name):
    for pre, g in GROUP_OF.items():
        if name.startswith(pre):
            return g
    return 'other'


def mix_moments(pi, mu_l, sd_l, sd_d):
    """Moment-matched Gaussian of pi N(mu_l, sd_l^2) + (1 - pi) N(0, sd_d^2) (residual units: the default mean is 0)."""
    mu = pi * mu_l
    var = pi * sd_l ** 2 + (1 - pi) * sd_d ** 2 + pi * (1 - pi) * mu_l ** 2
    return mu, np.sqrt(var)


class LearnedPrior:
    """Vehicle-level and per-thruster ensembles + a novelty gate. ``predict(spec, layout)`` -> (mu, sd).

    Novelty gate (why: leave-one-family-out showed the ensemble alone is over-confident on a family it never saw,
    e.g. torpedo masses 53 % coverage): the description's context is compared with the training contexts (mean
    distance to the K_NOV nearest, standardised, over the median of the same for training vehicles: d = 1 is typical);
    per coordinate group the prior is the moment-matched mixture pi N(learned) + (1 - pi) N(default) with
    pi = sigmoid(a - b log d), (a, b) fitted by nested leave-one-family-out on the training vehicles
    (bench/prior_learned.py), so a description unlike anything seen falls back towards the default prior."""

    def __init__(self, veh: Ensemble, thr: Ensemble, meta=None, ref=None, nov_med=1.0, mix=None):
        self.veh, self.thr, self.meta = veh, thr, dict(meta or {})
        self.ref = None if ref is None else np.asarray(ref, float)     # standardised training contexts
        self.nov_med = float(nov_med)
        self.mix = dict(mix or {})                                      # group -> (a, b); absent = pi 1
        self.exclude = set()                                            # groups left at the default prior

    def save(self, path):
        d = {**self.veh.to_dict('v_'), **self.thr.to_dict('t_')}
        d['meta'] = np.array(repr(self.meta))
        if self.ref is not None:
            d['ref'] = self.ref.astype(np.float32)
        d['nov_med'] = np.array(self.nov_med)
        d['mix_names'] = np.array(sorted(self.mix))
        d['mix_ab'] = np.array([self.mix[k] for k in sorted(self.mix)], float).reshape(-1, 2)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path=None):
        path = Path(path or os.environ.get('HYDROID_PRIOR_LEARNED', DEFAULT_PATH))
        d = dict(np.load(path, allow_pickle=False))
        import ast
        try:
            meta = ast.literal_eval(str(d['meta']))
        except (ValueError, SyntaxError):
            meta = {}
        mix = {str(k): tuple(float(x) for x in v) for k, v in zip(d.get('mix_names', []), d.get('mix_ab', []))}
        return cls(Ensemble.from_dict(d, 'v_'), Ensemble.from_dict(d, 't_'), meta, d.get('ref'),
                   float(d.get('nov_med', 1.0)), mix)

    def set_reference(self, X, n_max=4000, seed=0):
        """Store (a subsample of) the training contexts X (raw features in veh.in_names order) for the gate."""
        Z = (np.asarray(X, float) - self.veh.x_mu) / self.veh.x_sd
        g = np.random.default_rng(seed)
        if len(Z) > n_max:
            Z = Z[g.choice(len(Z), n_max, replace=False)]
        self.ref = Z
        q = Z[g.choice(len(Z), min(500, len(Z)), replace=False)]
        self.nov_med = float(np.median(self._knn(q, skip_self=True)))

    def _knn(self, Zq, skip_self=False):
        d2 = (np.sum(Zq ** 2, 1)[:, None] + np.sum(self.ref ** 2, 1)[None, :] - 2 * Zq @ self.ref.T)
        d = np.sqrt(np.maximum(d2, 0.0))
        d.sort(axis=1)
        a = 1 if skip_self else 0
        return d[:, a:a + K_NOV].mean(1)

    def novelty(self, X):
        """d per row of raw contexts X (veh.in_names order): 1 = as typical as a training vehicle."""
        if self.ref is None:
            return np.ones(len(np.atleast_2d(X)))
        Z = (np.atleast_2d(np.asarray(X, float)) - self.veh.x_mu) / self.veh.x_sd
        return self._knn(Z) / max(self.nov_med, 1e-9)

    def pi(self, group, d):
        if group not in self.mix:
            return np.ones_like(np.asarray(d, float))
        a, b = self.mix[group]
        return 1.0 / (1.0 + np.exp(-np.clip(a - b * np.log(np.maximum(d, 1e-6)), -50.0, 50.0)))

    def residuals(self, spec):
        """Learned residual (mu, sd) per vehicle target name, per-thruster (mu, sd) arrays, and the novelty d."""
        vn, vxr = context(spec)
        vx = _align(vn, vxr, self.veh.in_names)
        mu, sd = self.veh.predict(vx[None])
        out = {n: (float(mu[0, i]), float(sd[0, i])) for i, n in enumerate(self.veh.out_names)}
        rows = [_align(*thruster_context(spec, j, (vn, vxr)), self.thr.in_names) for j in range(spec.n)]
        tmu, tsd = self.thr.predict(np.array(rows)) if rows else (np.zeros((0, 2)), np.zeros((0, 2)))
        return out, (tmu, tsd), float(self.novelty(vx[None])[0])

    def predict(self, L, spec, mass_known=None, info=None):
        """(mu, sd) over the layout ``L`` (a hydroid.model.six.Layout built from ``spec``): learned (gated) where
        covered, the layout's own (default) value elsewhere. ``info`` (a dict) receives the novelty and gates."""
        mu, sd = L.mu.copy(), L.sd.copy()
        res, (tmu, tsd), d = self.residuals(spec)
        if info is not None:
            info['novelty'] = round(d, 3)
            info['pi'] = {g: round(float(self.pi(g, d)), 3) for g in sorted(self.mix)}
        for k, name in enumerate(L.names):
            if name in res and group_of(name) not in self.exclude:
                r, s = res[name]
                kd = kind_of(name)
                s = float(bounded_sd(name, s))
                dsd = 1.0 if kd == 'white' else float(L.sd[k])
                r, s = mix_moments(float(self.pi(group_of(name), d)), r, s, dsd) if kd != 'raw' else (r, s)
                if kd == 'log':
                    mu[k], sd[k] = L.mu[k] + r, s
                elif kd == 'white':
                    mu[k], sd[k] = L.mu[k] + r * L.sd[k], s * L.sd[k]
                else:
                    mu[k], sd[k] = r, s
        for key, c in (('logkf', 0), ('logkr', 1)):
            if key in L.sl and len(tmu) and 'gains' not in self.exclude:
                s = L.sl[key]
                r, q = mix_moments(float(self.pi('gains', d)), tmu[:, c], bounded_sd(key, tsd[:, c]), L.sd[s])
                mu[s], sd[s] = L.mu[s] + r, q
        if mass_known and 'logM' in L.sl:
            # a weighed mass: the default's force-scale sd (0.25) is the tighter, keep it
            s = L.sl['logM']
            sd[s] = np.minimum(sd[s], L.sd[s])
        return mu, sd


def _align(names, x, want):
    ix = {n: i for i, n in enumerate(names)}
    return np.array([x[ix[n]] if n in ix else 0.0 for n in want], float)


_CACHE = {}
# Coordinate groups left at the default prior when the model path carries no '#-...' suffix (prior='learned').
# 'x.npz#-' (empty list) uses every learned group; 'x.npz#-logM,Mc' leaves the masses at the default.
# Masses (logM, Mc) stay at the default: the generator's open-frame added mass (world/generate.py _frame, Lamb
# ellipsoid of the full frame box x U(0.7, 1.6)) is 1.4-1.7x the published BlueROV2 Heavy / Epsilon totals (heave
# up to 2.6x), the learned masses inherit it, and on D2 (real BlueROV2 Heavy) they made EE / PEM worse while the
# no-mass form was at or better than the default everywhere (G1 report 2026-12-07).
DEFAULT_EXCLUDE = ('logM', 'Mc')


def get(model=None):
    """The LearnedPrior: ``model`` an instance, a path, or None (DEFAULT_PATH / env HYDROID_PRIOR_LEARNED). A path
    may end in '#-g1,g2' to leave coordinate groups at the default prior (e.g. 'x.npz#-logM')."""
    if isinstance(model, LearnedPrior):
        return model
    key = str(model or os.environ.get('HYDROID_PRIOR_LEARNED', DEFAULT_PATH))
    if key not in _CACHE:
        path, sep, ex = key.partition('#-')
        lp = LearnedPrior.load(path)
        lp.exclude = {g for g in ex.split(',') if g} if sep else set(DEFAULT_EXCLUDE)
        _CACHE[key] = lp
    return _CACHE[key]


def apply(card, spec, model=None, mass_known=None):
    """Replace the prior mean/sd of ``card.layout`` (a fresh SX.Card.prior(spec, ...)) by the learned prior, in place;
    theta and the diagonal covariance follow the new mean. Returns the card; ``card.info['prior']`` says which."""
    lp = get(model)
    L = card.layout
    info = {}
    mu, sd = lp.predict(L, spec, mass_known=mass_known, info=info)
    L.mu, L.sd = mu, sd
    card.theta = mu.copy()
    card.cov = np.diag(sd ** 2)
    card.info['prior'] = dict(kind='learned', version=lp.meta.get('version', '?'), exclude=sorted(lp.exclude), **info)
    return card


def physical(spec, model=None, mass_known=None, dofs=None):
    """(Physical, overrides) for the equation-error fit (hydroid.est.fit): the learned card mean mapped to the planar
    Physical (masses, damping, vertical channel, thruster gains) and {EE parameter name: (mu, sd)} with the learned
    sd in the EE's linear units (delta method: sd_lin = mean * sd_log)."""
    from ..model.physical import nominal
    card = SX.Card.prior(spec, dofs=dofs, mass_known=mass_known)
    apply(card, spec, model, mass_known)
    L, th = card.layout, card.theta
    ph = nominal(spec)
    ix = {d: k for k, d in enumerate(L.dofs)}

    def val(key, dof):
        return float(np.exp(th[L.sl[key]][ix[dof]]))

    def sdl(key, dof):
        return float(L.sd[L.sl[key]][ix[dof]])
    M = ph.M.copy()
    for r, d in enumerate((0, 1, 5)):
        M[r, r] = val('logM', d)
    ph.M = M
    ph.lin = np.array([val('logD1', d) for d in (0, 1, 5)])
    ph.quad = np.array([val('logD2', d) for d in (0, 1, 5)])
    ov = {}
    for r, d, b1, b2 in ((0, 0, 'th0_u', 'th0_u|u|'), (1, 1, 'th1_v', 'th1_v|v|'), (2, 5, 'th2_r', 'th2_r|r|')):
        ov[b1] = (-ph.lin[r], ph.lin[r] * max(sdl('logD1', d), 0.1))
        ov[b2] = (-ph.quad[r], ph.quad[r] * max(sdl('logD2', d), 0.1))
    masses = {f'M{r}': (M[r, r], M[r, r] * sdl('logM', d)) for r, d in enumerate((0, 1, 5))}
    v = ph.vertical
    if v is not None and spec.submerged:
        from dataclasses import replace
        rest = th[L.sl['rest']] if 'rest' in L.sl else None
        v = replace(v, m_w=val('logM', 2), d1_w=val('logD1', 2), d2_w=val('logD2', 2), I_p=val('logM', 3),
                    d1_p=val('logD1', 3), I_q=val('logM', 4), d1_q=val('logD1', 4),
                    **({} if rest is None else dict(k_p=max(float(rest[3]), 1e-3), k_q=max(float(rest[3]), 1e-3))))
        ph.vertical = v
        ov['dw1'] = (-v.d1_w, v.d1_w * max(sdl('logD1', 2), 0.1))
        ov['dw2'] = (-v.d2_w, v.d2_w * max(sdl('logD2', 2), 0.1))
        ov['dp1'] = (-v.d1_p, v.d1_p * max(sdl('logD1', 3), 0.1))
        ov['dq1'] = (-v.d1_q, v.d1_q * max(sdl('logD1', 4), 0.1))
        masses['Mw'] = (v.m_w, v.m_w * sdl('logM', 2))
        masses['Ip'] = (v.I_p, v.I_p * sdl('logM', 3))
        masses['Iq'] = (v.I_q, v.I_q * sdl('logM', 4))
    kf, kr = np.exp(th[L.sl['logkf']]), np.exp(th[L.sl['logkr']])
    thr = ph.thr
    try:
        thr.kf = np.asarray(kf, float)
        thr.kr = np.asarray(kr, float)
    except AttributeError:
        pass
    ph.delay = float(np.exp(th[L.sl['logdelay']][0]))
    return ph, dict(params=ov, masses=masses, kf_sd=L.sd[L.sl['logkf']].copy(), kr_sd=L.sd[L.sl['logkr']].copy())
