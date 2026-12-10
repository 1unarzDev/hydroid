"""Calibrated prediction bands for a fitted card (docs/SYSTEM.md 3.4).

A band at horizon h = the parameter posterior's ensemble (draws of the dynamics coordinates from ``card.cov``, each
free-run on the logged commands) times a split-conformal SCALE per horizon learnt from held-back windows of the same
session's own log (never truth):

    score_i(h) = |y_i(t0 + h) - mean_ens_i(h)| / r_q,i(h)       r_q = q-quantile of the members' distance to the mean
    scale(h)   = the ceil((n + 1) q)-th smallest score            (finite-sample split conformal, Vovk et al. 2005;
                                                                   Lei et al. 2018 for the split form)
    band(h)    = scale(h) * r_q(h) around the ensemble mean

Why scaled ensemble radii and not the raw posterior: on the boat (11-28 same-plant split, bench/band_coverage.py) the
raw 90 % bands covered 0-0.7 % at 1/3/10 s (20-46x too narrow): model-form error and the disturbance (zero at
prediction time) dominate parameter uncertainty. Why a ratio and not an absolute radius: the ensemble spread still
says WHERE the card is less sure (fast turns, outside the fit envelope), so the band widens there; ``kind='abs'`` (the
radius alone, no ensemble) is kept for comparison.

The scale goes into ``card.info['bands']``; ``predict`` then reports calibrated bands (``calibrated=False`` and the raw
radius when the card has no scale). Coverage holds for windows exchangeable with the calibration ones (same session,
same conditions); across days it is an empirical question (bench/band_coverage.py --transfer).
"""
from __future__ import annotations

import numpy as np

from ..model import six as SX
from . import pem as PEM

HORIZONS = (1.0, 3.0, 10.0)
Q = 0.90
SAMPLES = 48            # ensemble members: the q = 0.9 radius of 48 draws has ~10 % relative sampling error
EVERY = 4.0             # s between anchors (the boat benches' spacing; overlapping 10 s windows are correlated, so
                        # this is about the effective sample size, not more data)
PRE = 2.0               # s of logged commands before t0 warm the delay/lag pipeline (as bench.card_model)
NOISE_KEYS = ('logR_', 'logQ_', 'ba', 'logS_ms')
# calibration anchors needed before a horizon's band counts as calibrated (bench/band_coverage.py nmin, boat 11-28 /
# 11-27, contiguous blocks of held-back driving): 10 s coverage over block positions has a 10th percentile of
# 0.16-0.62 with <= 40 anchors and 0.79-0.89 with 60-80; 1 s and 3 s are stable (p10 >= 0.76-0.88) from ~15-20
MIN_ANCHORS = ((3.0, 20), (10.0, 60))


def min_anchors(h):
    """Calibration anchors needed at horizon ``h`` s (20 up to 3 s, 60 from 10 s, linear between)."""
    (h0, n0), (h1, n1) = MIN_ANCHORS
    return int(np.ceil(np.interp(h, [h0, h1], [n0, n1])))


def dyn_index(L):
    """Dynamics coordinates of a card layout (everything that changes a free run; not the noise/bias coordinates)."""
    return np.array([i for i, n in enumerate(L.names) if not any(n.startswith(k) for k in NOISE_KEYS)], int)


def draws(card, n=SAMPLES, seed=0):
    """(n, p) parameter draws: the card's theta with the dynamics block perturbed by its posterior covariance."""
    L = card.layout
    th = np.asarray(card.theta, float)
    idx = dyn_index(L)
    idx = idx[idx < len(th)]
    C = np.asarray(card.cov, float)[np.ix_(idx, idx)] if card.cov is not None else np.diag(L.sd[idx] ** 2)
    C = 0.5 * (C + C.T)
    w, V = np.linalg.eigh(C)
    Ls = V * np.sqrt(np.clip(w, 0, None))
    rng = np.random.default_rng(seed)
    out = np.repeat(th[None], n, axis=0)
    out[:, idx] += rng.standard_normal((n, len(idx))) @ Ls.T
    return out


# ------------------------------------------------------------------------------------------ batched free runs
_SIMS = {}


def _sim(L, spec, dt, n_steps, nsub, hold):
    """jit(vmap) free run of many parameter sets on one command sequence (pem.simulate semantics: state recorded
    before each step, held for the first ``hold`` samples, Heun with ``nsub`` substeps, velocities clipped)."""
    key = (tuple(L.names), L.dofs, L.couplings, L.restoring, L.xterms, spec.name, len(spec.thrusters), float(dt),
           int(n_steps), int(nsub), int(hold))
    if key in _SIMS:
        return _SIMS[key]
    jax, jnp = PEM._jax()
    pos = jnp.asarray(np.array([t.pos for t in spec.thrusters], float))
    dirs = jnp.asarray(np.array([t.dir for t in spec.thrusters], float))
    db = jnp.asarray(np.array([t.deadband for t in spec.thrusters], float))
    tables = SX.thrust_tables(spec)
    idx = np.array(L.dofs)
    na = len(idx)
    vb = jnp.asarray(PEM.vbound(L.dofs))
    h = dt / nsub

    def one(th, a, eta0, nu0, bpath):
        delay = jnp.exp(th[L.sl['logdelay']][0])
        lag = jnp.exp(th[L.sl['loglag']][0])
        ae = SX.effective_commands(jnp, a, dt, delay, lag)
        A = SX.allocation(jnp, (pos, dirs), th, L)
        tau = SX.thrust(jnp, L, th, ae, db, 1.0, tables=tables) @ A.T
        M = SX.mass_matrix(jnp, L, th)
        Minv = jnp.linalg.inv(M[np.ix_(idx, idx)])
        def f(e, n, t6, bb):
            _, rpy = SX.pose_full(jnp, L, e)
            return SX.eta_dot(jnp, L, e, n), SX.accel(jnp, L, th, rpy, n, t6, bb, Minv_a=Minv, M=M)

        def step(carry, inp):
            e, n = carry
            t6, k, bb = inp

            def sub(c, _):
                e, n = c
                e1, n1 = f(e, n, t6, bb)
                e2, n2 = f(e + h * e1, n + h * n1, t6, bb)
                return (e + 0.5 * h * (e1 + e2), jnp.clip(n + 0.5 * h * (n1 + n2), -vb, vb)), None
            (e2, n2), _ = jax.lax.scan(sub, (e, n), None, length=nsub)
            go = k >= hold
            return (jnp.where(go, e2, e), jnp.where(go, n2, n)), e
        _, E = jax.lax.scan(step, (eta0, nu0), (tau, jnp.arange(n_steps), bpath))
        return E
    fn = jax.jit(jax.vmap(one, in_axes=(0, None, None, None, 0)))
    _SIMS[key] = fn
    return fn


def disturbance_paths(card, n_members, n_steps, hold, dt, rng, scale=1.0):
    """(n_members, n_steps, na) random-walk disturbance accelerations with the card's fitted intensity logQ_b
    (m/s^2/sqrt(s), per DOF), zero until ``hold`` (the start) and zero for member 0 (the nominal run). Why: the fit
    carries this process (current, tether, wakes) and zeroes it at prediction time; propagating it makes the raw band
    grow like the real error instead of only through parameter uncertainty."""
    L = card.layout
    th = np.asarray(card.theta, float)
    na = len(L.dofs)
    if 'logQ_b' not in L.sl or len(th) < L.sl['logQ_b'].stop:
        return np.zeros((n_members, n_steps, na))
    q = scale * np.exp(th[L.sl['logQ_b']])
    w = rng.standard_normal((n_members, n_steps, na)) * q * np.sqrt(dt)
    w[:, :hold] = 0.0
    w[0] = 0.0
    return np.cumsum(w, axis=1)


def run_ensemble(card, spec, thetas, cmd_t, cmd_a, t0, eta0, nu0, t_end, dt=0.02, disturbance=0.0, seed=0):
    """Free runs of ``thetas`` (S, p) from (eta0, nu0) on the active DOFs at t0 to t_end on the logged commands
    (zero-order hold; PRE s of history warm the delay/lag pipeline). Returns (t (N,), eta (S, N, na))."""
    L = card.layout
    t = np.arange(t0 - PRE, t_end + dt / 2, dt)
    k = np.clip(np.searchsorted(cmd_t, t, side='right') - 1, 0, len(cmd_t) - 1)
    a = np.asarray(cmd_a, float)[k]
    k0 = int(round(PRE / dt))
    ns = max(PEM.stiff_nsub(L, th, dt) for th in (np.asarray(card.theta, float), *thetas))
    ns = min(ns, PEM.NSUB_CAP)
    fn = _sim(L, spec, dt, len(t), ns, k0)
    bp = (disturbance_paths(card, len(thetas), len(t), k0, dt, np.random.default_rng(seed), disturbance)
          if disturbance else np.zeros((len(thetas), len(t), len(L.dofs))))
    E = np.asarray(fn(np.asarray(thetas, float), a, np.asarray(eta0, float), np.asarray(nu0, float), bp))
    return t[k0:], E[:, k0:]


# ------------------------------------------------------------------------------------------ anchors and scores
def _wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def state_at(log, t0, dofs, pose_stream='odom'):
    """(eta0, nu0) on the active DOFs at t0 from the log alone: pose from ``pose_stream``, body velocity from its
    twist ('lin'/'ang'), angular rates from the gyro when there is an IMU (what the vehicle knows; no truth)."""
    P = log[pose_stream]
    k = int(np.clip(np.searchsorted(P.t, t0), 0, len(P.t) - 1))
    pos, rpy = np.asarray(P['pos'], float)[k], np.asarray(P['rpy'], float)[k]
    eta6 = np.r_[pos, rpy]
    nu6 = np.zeros(6)
    if 'lin' in P.data:
        nu6[:3] = [np.interp(t0, P.t, np.asarray(P['lin'], float)[:, i]) for i in range(3)]
    if 'ang' in P.data:
        nu6[3:] = [np.interp(t0, P.t, np.asarray(P['ang'], float)[:, i]) for i in range(3)]
    if 'imu' in log:
        im = log['imu']
        j = max(0, int(np.searchsorted(im.t, t0, side='right')) - 1)
        nu6[3:] = np.asarray(im['gyro'], float)[j]
    d = list(dofs)
    return eta6[d], nu6[d]


def anchors(windows, horizon, every=EVERY, lead=1.0):
    """Anchor times inside (a, b) windows such that [t0, t0 + horizon] fits; ``lead`` s after each window start."""
    out = []
    for a, b in windows:
        t = a + lead
        while t + horizon <= b:
            out.append(float(t))
            t += every
    return out


def scores(card, spec, log, windows, horizons=HORIZONS, q=Q, samples=SAMPLES, every=EVERY, pose_stream='odom',
           ref_stream=None, seed=0, thetas=None, disturbance=0.0):
    """Per anchor and horizon: distance of the reference pose to the ensemble mean, the ensemble's q-radius, the
    nominal card's error (position, m; yaw, rad). Start state and reference both from the log (``pose_stream``;
    ``ref_stream`` overrides the reference AND the start pose, for benches with an external reference)."""
    L = card.layout
    dofs = L.dofs
    if 0 not in dofs or 1 not in dofs:
        raise ValueError('bands are horizontal-position bands: the card needs surge and sway')
    ix, iy = dofs.index(0), dofs.index(1)
    iw = dofs.index(5) if 5 in dofs else None
    th = log['thrusters']
    R = log[ref_stream or pose_stream]
    thetas = draws(card, samples, seed) if thetas is None else thetas
    allth = np.vstack([np.asarray(card.theta, float)[None], thetas])
    H = max(horizons)
    rows = []
    for ia, t0 in enumerate(anchors(windows, H, every)):
        eta0, nu0 = state_at(log, t0, dofs, pose_stream)
        if ref_stream:
            e_ref, _ = state_at(log, t0, dofs, ref_stream)
            eta0 = np.where(np.isin(np.arange(len(dofs)), [ix, iy] + ([iw] if iw is not None else [])), e_ref, eta0)
        tt, E = run_ensemble(card, spec, allth, th.t, th['a'], t0, eta0, nu0, t0 + H + 0.25, disturbance=disturbance,
                             seed=seed * 100003 + ia)
        for h in horizons:
            i = min(int(round(h / (tt[1] - tt[0]))), len(tt) - 1)
            k = int(np.searchsorted(R.t, t0 + h))
            if k >= len(R.t) or abs(R.t[k] - (t0 + h)) > 0.25:
                continue
            y = np.asarray(R['pos'], float)[k, :2]
            P = E[:, i, [ix, iy]]
            nom, ens = P[0], P[1:]
            ok = np.all(np.isfinite(ens), axis=1)
            if ok.sum() < max(8, samples // 4) or not np.all(np.isfinite(nom)):
                continue
            m = ens[ok].mean(0)
            r = dict(t0=t0, horizon=h, dist=float(np.linalg.norm(y - m)), err_nominal=float(np.linalg.norm(y - nom)),
                     r_q=float(np.quantile(np.linalg.norm(ens[ok] - m, axis=1), q)))
            if iw is not None:
                yw = float(np.asarray(R['rpy'], float)[k, 2])
                W = E[ok.nonzero()[0] + 1, i, iw]
                mw = float(np.arctan2(np.mean(np.sin(W)), np.mean(np.cos(W))))
                r.update(yaw_dist=float(abs(_wrap(yw - mw))), yaw_r_q=float(np.quantile(np.abs(_wrap(W - mw)), q)),
                         yaw_err_nominal=float(abs(_wrap(yw - E[0, i, iw]))))
            rows.append(r)
    return rows


def conformal_quantile(s, q=Q):
    """Finite-sample split-conformal quantile: the ceil((n + 1) q)-th smallest score (inf when n is too small)."""
    s = np.sort(np.asarray(s, float)[np.isfinite(s)])
    n = len(s)
    k = int(np.ceil((n + 1) * q))
    return float(s[k - 1]) if 1 <= k <= n else np.inf


def scale_from(rows, horizons=HORIZONS, q=Q, kind='ratio', key=''):
    """Per-horizon conformal scale from score rows: ``kind`` 'ratio' (dist / r_q) or 'abs' (dist, metres)."""
    out = {}
    for h in horizons:
        x = [r for r in rows if r['horizon'] == h and (key + 'dist') in r]
        if kind == 'ratio':
            s = [r[key + 'dist'] / max(r[key + 'r_q'], 1e-9) for r in x]
        else:
            s = [r[key + 'dist'] for r in x]
        out[h] = conformal_quantile(s, q)
    return out


def coverage(rows, scale, kind='ratio', key=''):
    """Fraction of rows inside the band, per horizon (scale per horizon as from ``scale_from``)."""
    out = {}
    for h, s in scale.items():
        x = [r for r in rows if r['horizon'] == h and (key + 'dist') in r]
        if not x:
            continue
        rad = np.array([(s * r[key + 'r_q']) if kind == 'ratio' else s for r in x])
        out[h] = float(np.mean(np.array([r[key + 'dist'] for r in x]) <= rad))
    return out


def holdout(segments, frac=0.25, min_s=12.0):
    """Split fit segments into (fit, calibration) by time: the LAST ``frac`` of the total duration is held back for
    calibration (the scale must come from windows the fit did not see). Segments shorter than ``min_s`` stay in the
    fit."""
    segs = sorted((float(a), float(b)) for a, b in segments)
    total = sum(b - a for a, b in segs)
    need = frac * total
    fit, cal = [], []
    for a, b in reversed(segs):
        if need <= 0 or b - a < min_s:
            fit.append((a, b))
            continue
        take = min(b - a, need)
        if b - take - a < min_s:          # do not leave a stub in the fit
            take = b - a
        cal.append((b - take, b))
        if b - take > a:
            fit.append((a, b - take))
        need -= take
    return sorted(fit), sorted(cal)


def calibrate(card, spec, log, windows, horizons=HORIZONS, q=Q, samples=SAMPLES, every=EVERY, pose_stream='odom',
              seed=0, store=True, kind='ratio', disturbance=0.0):
    """Conformal band scale per horizon from held-back ``windows`` of the session's own log (never truth); stored in
    ``card.info['bands']`` when ``store``. Returns that dict (with the rows' raw coverage for the report)."""
    rows = scores(card, spec, log, windows, horizons, q, samples, every, pose_stream, seed=seed,
                  disturbance=disturbance)
    sc = scale_from(rows, horizons, q, kind)
    raw = coverage(rows, {h: 1.0 for h in horizons}) if kind == 'ratio' else {}
    yaw = scale_from(rows, horizons, q, kind, key='yaw_') if rows and 'yaw_dist' in rows[0] else {}
    n = {h: sum(r['horizon'] == h for r in rows) for h in horizons}
    b = dict(q=q, kind=kind, horizons=[float(h) for h in horizons], pos_scale=[float(sc[h]) for h in horizons],
             yaw_scale=[float(yaw[h]) for h in horizons] if yaw else None, n=[int(n[h]) for h in horizons],
             raw_coverage=[round(raw.get(h, np.nan), 3) for h in horizons] if raw else None, samples=int(samples),
             every=float(every), pose_stream=pose_stream, seed=int(seed), disturbance=float(disturbance),
             windows=[(float(a), float(b_)) for a, b_ in windows],
             median_r_q=[float(np.median([r['r_q'] for r in rows if r['horizon'] == h] or [np.nan])) for h in horizons])
    b['ready'] = [bool(n[h] >= min_anchors(h)) for h in horizons]
    if not all(b['ready']):
        b['warning'] = (f'bands not yet calibrated at {[h for h, r in zip(horizons, b["ready"]) if not r]} s: '
                        f'{b["n"]} anchors, need {[min_anchors(h) for h in horizons]} (hold back more driving)')
    if store:
        card.info = dict(card.info or {}, bands=b)
    return b


def _interp_scale(b, h, key='pos_scale'):
    hs, sc = np.asarray(b['horizons'], float), np.asarray(b[key], float)
    if not np.all(np.isfinite(sc)):
        return np.nan
    return float(np.interp(np.log(h), np.log(hs), sc))   # log-horizon interpolation, flat beyond the ends


def predict(card, spec, cmd_t, cmd_a, t0, eta0, nu0, horizons=HORIZONS, samples=None, seed=0):
    """Card prediction with bands: per horizon the nominal pose, the ensemble mean, the raw q-radius and, when the
    card carries a calibration (``calibrate``), the calibrated radius (m; yaw rad). ``calibrated`` says which."""
    L = card.layout
    b = (card.info or {}).get('bands')
    q = b['q'] if b else Q
    S = samples or (b['samples'] if b else SAMPLES)
    th = draws(card, S, b['seed'] if b and samples is None else seed)
    allth = np.vstack([np.asarray(card.theta, float)[None], th])
    tt, E = run_ensemble(card, spec, allth, cmd_t, cmd_a, t0, eta0, nu0, t0 + max(horizons) + 0.25,
                         disturbance=b.get('disturbance', 0.0) if b else 0.0, seed=seed)
    ix, iy = L.dofs.index(0), L.dofs.index(1)
    out = dict(horizons=list(horizons), q=q, calibrated=bool(b), nominal=[], mean=[], r_raw=[], r=[], ready=[])
    for h in horizons:
        i = min(int(round(h / (tt[1] - tt[0]))), len(tt) - 1)
        P = E[:, i, [ix, iy]]
        ens = P[1:][np.all(np.isfinite(P[1:]), axis=1)]
        m = ens.mean(0)
        rq = float(np.quantile(np.linalg.norm(ens - m, axis=1), q))
        s = _interp_scale(b, h) if b else 1.0
        rad = s * rq if not b or b.get('kind', 'ratio') == 'ratio' else s
        out['nominal'].append(P[0].tolist())
        out['mean'].append(m.tolist())
        out['r_raw'].append(rq)
        out['r'].append(float(rad))
        # ready: calibrated with enough anchors around this horizon (else report "bands not yet calibrated")
        if b:
            j = int(np.argmin(np.abs(np.log(np.asarray(b['horizons'])) - np.log(h))))   # nearest calibrated one
            out['ready'].append(bool(b['n'][j] >= min_anchors(h)))
        else:
            out['ready'].append(False)
    return out
