"""Validation-flight refit (CLID): after a least-squares fit, refit the planar model so it reproduces flights it
was not fitted on, the way the study's closed-loop-consistent identification does (its ``FlightLab.refit``).

Off by default (``hydroid run optimized --refit clid``): in the study it helped only on step tasks. Needs jax
(an optional dependency, imported only here, inside the functions that use it).

The refit coordinates are the LS fit's planar parameters in units of their posterior sd, psi = (phi - phi_ls)/sd:
masses (surge, sway, yaw), linear and quadratic damping, the bias, and on the body path a per-row gain factor
(the actuator wrench at the LS gains, scaled per row). The loss, as in the study:

    mean over flights of  mean_t log(1 + ((nu_pred - nu_meas) / SCALE)^2)        (Cauchy, robust)
    + lam_ls * |psi|^2 / p      (stay near the LS card)
    + lam0 * |(phi - prior) / prior_sd|^2 / p      (and near the prior)

nu_pred is the model's open-loop response to the flight's recorded commands (actuator states at the LS delay and
lag, the LS current), from the measured start state, integrated at the log rate. L-BFGS-B with jax gradients,
bounded (masses and damping stay positive); the start is kept if the refit does not lower the loss. The posterior
covariance is the LS one (the refit moves the point, not the uncertainty), and the card says so.
"""
from __future__ import annotations

import copy

import numpy as np

SCALE = np.array([0.1, 0.1, 0.1])       # u, v (m/s), r (rad/s): Cauchy scale (the study's)
MAXITER = 60
LAM_LS, LAM0 = 0.1, 0.01
MAX_T = 400                              # samples per flight window (20 s at 20 Hz)


def need_jax():
    """Import jax, or say plainly how to get it."""
    try:
        import jax  # noqa: F401
        import jax.numpy  # noqa: F401
    except ImportError:
        raise ValueError('--refit clid needs jax (an optional dependency): pip install jax, or run without '
                         '--refit') from None
    return jax


def coords(f):
    """Names of the refit coordinates in the LS fit (planar masses, damping, bias), and the body-path row gains."""
    from .fit import TH_NAMES
    s = f.sol.names
    names = [n for n in ('M0', 'M1', 'M2') if n in s]
    for r, (bl, bq) in enumerate((('u', 'u|u|'), ('v', 'v|v|'), ('r', 'r|r|'))):
        names += [TH_NAMES[(r, b)] for b in (bl, bq) if TH_NAMES[(r, b)] in s]
    names += [n for n in ('b0', 'b1', 'b2') if n in s]
    return names, f.actuator == 'body'


def pack(f, logs, max_t=MAX_T):
    """Flight windows from validation logs: every still and step segment, from its start, up to ``max_t`` samples.
    Returns dict of arrays (n flights, padded to the longest): W (planar actuator wrench at the LS gains), nu
    (measured), psi0, nu0, mask, plus dt and the LS current."""
    from . import dataset as D
    from .fit import actuator_state
    W, NU, P0, N0, MK = [], [], [], [], []
    ph = f.physical()
    bg = f.body_gain() if f.actuator == 'body' else None
    dt = None
    for log in logs:
        ds = D.build(log)
        dt = ds.dt
        cmd = ds.thr if f.actuator == 'thrusters' else ds.body
        if cmd is None:
            continue
        act = actuator_state(np.nan_to_num(cmd), ds.dt, f.delay, f.lag)
        if bg is not None:
            s = act if bg.shape == 'linear' else act * np.abs(act)
            w = np.maximum(s, 0) @ bg.Gp.T + np.minimum(s, 0) @ bg.Gn.T
        else:
            w = ph.thr.thrust(act) @ ph.thr.A.T
        for sg in log.meta.get('segments') or []:
            if sg['kind'] not in ('still', 'step'):
                continue
            idx = np.flatnonzero(ds.seg == sg['id'])[:max_t]
            if len(idx) < 20 or not np.all(ds.valid[idx]):
                continue
            W.append(w[idx][:, [0, 1, 5]])
            NU.append(ds.nu[idx])
            P0.append(ds.psi[idx[0]])
            N0.append(ds.nu[idx[0]])
    if not W:
        return None
    T = max(len(x) for x in W)
    pad = lambda x: np.vstack([x, np.repeat(x[-1:], T - len(x), 0)])
    MK = np.array([np.r_[np.ones(len(x)), np.zeros(T - len(x))] for x in W])
    return dict(W=np.stack([pad(x) for x in W]), nu=np.stack([pad(x) for x in NU]), psi0=np.array(P0),
                nu0=np.array(N0), mask=MK, dt=float(dt), cur=np.asarray(f.current, float))


def phi_of(f):
    """The LS point in refit coordinates (and per-row gain factors 1 on the body path)."""
    names, rows = coords(f)
    return np.r_[[f.sol[n] for n in names], np.ones(3) if rows else []]


def prior_of(f):
    """The prior's point in refit coordinates (nominal masses and damping, no bias, row gains 1)."""
    names, rows = coords(f)
    pr = f.prior
    val = {'M0': pr.M[0, 0], 'M1': pr.M[1, 1], 'M2': pr.M[2, 2], 'th0_u': -pr.lin[0], 'th1_v': -pr.lin[1],
           'th2_r': -pr.lin[2], 'th0_u|u|': -pr.quad[0], 'th1_v|v|': -pr.quad[1], 'th2_r|r|': -pr.quad[2]}
    return np.r_[[val.get(n, 0.0) for n in names], np.ones(3) if rows else []]


def apply(f, phi):
    """A copy of the fit with the refit point written into its posterior mean (covariance unchanged)."""
    names, rows = coords(f)
    g = copy.copy(f)
    g.sol = copy.copy(f.sol)
    g.sol.mean = f.sol.mean.copy()
    for n, v in zip(names, phi[:len(names)]):
        g.sol.mean[f.sol.names.index(n)] = v
    if rows:
        k = phi[len(names):]
        for i, row in enumerate((0, 1, 5)):
            for n in f.sol.names:
                if n[0] == 'G' and n[1] in 'pn' and int(n[2]) == row:
                    g.sol.mean[f.sol.names.index(n)] *= k[i]
    g.diag = dict(f.diag, refit='clid')
    return g


def _simulate(jnp, lax, phi, names, rows, data, th_extra, m26):
    """Planar open-loop prediction (Euler at the log rate) for every flight at once."""
    get = lambda n, default: phi[names.index(n)] if n in names else default
    M = jnp.stack([get('M0', 1.0), get('M1', 1.0), get('M2', 1.0)])
    lin = -jnp.stack([get('th0_u', 0.0), get('th1_v', 0.0), get('th2_r', 0.0)])
    quad = -jnp.stack([get('th0_u|u|', 0.0), get('th1_v|v|', 0.0), get('th2_r|r|', 0.0)])
    b = jnp.stack([get('b0', 0.0), get('b1', 0.0), get('b2', 0.0)])
    k = phi[len(names):] if rows else jnp.ones(3)
    cur = jnp.asarray(data['cur'])
    dt = data['dt']

    def step(carry, w):
        nu, psi = carry
        c, s = jnp.cos(psi), jnp.sin(psi)
        cu, cv = c * cur[0] + s * cur[1], -s * cur[0] + c * cur[1]
        u, v, r = nu[:, 0] - cu, nu[:, 1] - cv, nu[:, 2]
        cor = jnp.stack([M[1] * v * r, -M[0] * u * r, -(M[1] - M[0]) * u * v], axis=1)
        if m26:
            cor = cor + jnp.stack([m26 * r * r, 0.0 * r, -m26 * u * r], axis=1)
        damp = -lin * jnp.stack([u, v, r], 1) - quad * jnp.stack([u * jnp.abs(u), v * jnp.abs(v), r * jnp.abs(r)], 1)
        f = cor + damp + th_extra(u, v, r) + k * w + b
        nurd = f / M
        nud = nurd + jnp.stack([r * cv, -r * cu, 0.0 * r], axis=1)
        nu = nu + dt * nud
        return (nu, psi + dt * nu[:, 2]), nu
    _, out = lax.scan(step, (jnp.asarray(data['nu0']), jnp.asarray(data['psi0'])),
                      jnp.swapaxes(jnp.asarray(data['W']), 0, 1))
    return jnp.swapaxes(out, 0, 1)


def refit(f, logs, lam_ls=LAM_LS, lam0=LAM0, maxiter=MAXITER):
    """CLID point from the LS fit ``f`` and validation-flight logs. Returns (fit, info)."""
    from scipy.optimize import minimize
    need_jax()
    import jax
    import jax.numpy as jnp
    from jax import lax
    from ..model import planar as P
    data = pack(f, logs)
    phi_ls = phi_of(f)
    if data is None:
        return f, dict(n_fl=0, nit=0, f0=None, f1=None)
    names, rows = coords(f)
    sd = np.r_[[f.sol.sd(n) for n in names], np.full(3, 0.1) if rows else []]
    mu0 = prior_of(f)
    sd0 = np.maximum(np.abs(mu0) * 0.5, sd)
    ph = f.physical()
    extra = dict(ph.extra or {})
    m26 = float(ph.M[1, 2])

    def th_extra(u, v, r):
        if not extra:
            return 0.0
        basis = jnp.stack(
            [u, v, r, u * jnp.abs(u), v * jnp.abs(v), r * jnp.abs(r), v * r, u * r, u * v, r * r, jnp.abs(v) * r,
             jnp.abs(r) * v, u * u], 1)
        out = [0.0 * u, 0.0 * u, 0.0 * u]
        for (row, bname), val in extra.items():
            out[row] = out[row] + val * basis[:, P.IDX[bname]]
        return jnp.stack(out, 1)
    nu_m, mask, scale = jnp.asarray(data['nu']), jnp.asarray(data['mask']), jnp.asarray(SCALE)
    p = len(phi_ls)

    def loss(z):
        phi = jnp.asarray(phi_ls) + jnp.asarray(sd) * z
        pred = _simulate(jnp, lax, phi, names, rows, data, th_extra, m26)
        d = (pred - nu_m) / scale
        tr = jnp.sum(mask[..., None] * jnp.log1p(d * d)) / (3 * jnp.maximum(jnp.sum(mask), 1.0))
        z0 = (phi - jnp.asarray(mu0)) / jnp.asarray(sd0)
        return tr + lam_ls * jnp.sum(z * z) / p + lam0 * jnp.sum(z0 * z0) / p
    vg = jax.jit(jax.value_and_grad(loss))

    def fg(z):
        v, g = vg(jnp.asarray(z))
        v, g = float(v), np.asarray(g, float)
        if not np.isfinite(v) or not np.all(np.isfinite(g)):
            return 1e6, np.zeros_like(z)
        return v, g
    lo = np.full(p, -np.inf)
    for i, n in enumerate(names):          # masses and damping keep their sign
        if n[0] == 'M':
            lo[i] = (0.2 * phi_ls[i] - phi_ls[i]) / sd[i]
    hi = np.full(p, np.inf)
    for i, n in enumerate(names):
        if n.startswith('th'):
            hi[i] = (0.0 - phi_ls[i]) / sd[i] if phi_ls[i] < 0 else np.inf
    z0 = np.zeros(p)
    f0 = fg(z0)[0]
    r = minimize(fg, z0, jac=True, method='L-BFGS-B', bounds=list(zip(lo, hi)), options=dict(maxiter=maxiter))
    z = r.x if r.fun <= f0 else z0
    g = apply(f, phi_ls + sd * z)
    return g, dict(n_fl=int(len(data['W'])), nit=int(r.nit), f0=float(f0), f1=float(min(r.fun, f0)),
                   note='CLID refit on validation flights: the point moved, the intervals are the least-squares ones')
