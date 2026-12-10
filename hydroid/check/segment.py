"""Thruster health per segment: the column test in windows, so a fault that is present in some trials and absent in
others (a derate injected in some runs, a connector that fails mid-session) is found per segment instead of being
averaged into one session-wide gain.

Reference model: the session's column fit (hydroid.check.columns) with its delay, lag and nuisance coefficients
fixed. In each window w the measured acceleration minus the session nuisance prediction (and a per-row constant) is
regressed on the session columns, one gain per channel:

    acc_i(t) - nuisance_i(t) - c_iw = sum_j gamma_jw b_ij u_j(t) + e

gamma_jw is channel j's push in window w relative to its session average; multiplied by the session gain on the
description gauge and divided by the median of the other channels of its group in the same window, it becomes a
relative gain g_jw that is free of the battery level and of the common installed-thrust factor. Each (channel,
window) gets the posterior of ok [0.85, 1.6] / derated [0.15, 0.85] / dead [-0.12, 0.12] (as hydroid.check.hypotheses)
or ``unknown`` when the window did not excite the channel.

Pulses that never reached the ESCs: short windows (2 s), one common gain on the whole predicted thrust acceleration;
windows where it collapses to zero while the commands are large are merged into dropout intervals.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

from . import columns as C
from .hypotheses import _log_phi_diff

GAINS = {'ok': (0.85, 1.6), 'derated': (0.15, 0.85), 'dead': (-0.12, 0.12)}
PRIOR = {'ok': 0.90, 'derated': 0.07, 'dead': 0.03}
MAX_SD = 0.25
DROP = {'ok': (0.5, 1.6), 'partial': (0.2, 0.5), 'drop': (-0.2, 0.2)}     # 'partial': not a dropout
DROP_PRIOR = 0.03
DROP_ENERGY = 0.5               # a dropout window's response energy is below this fraction of the predicted energy
DROP_SKIP_N = 2                 # no dropout search when this many channels fail the setup test (model untrustworthy)


@dataclass
class Window:
    t0: float
    t1: float
    label: str                     # segment id / name or 'w<k>'
    gain: np.ndarray               # (n,) relative gain per channel
    sd: np.ndarray                 # (n,)
    verdict: list                  # per channel: ok | derated | dead | unknown
    p_fault: np.ndarray            # (n,) posterior of derated + dead


@dataclass
class DropWindow:
    t0: float
    t1: float
    gamma: float
    p: float


@dataclass
class HealthResult:
    names: tuple
    windows: list
    dropouts: list
    meta: dict = field(default_factory=dict)

    def flagged(self):
        """[(window, channel, verdict)] for every channel window not ok/unknown."""
        return [(w, j, v) for w in self.windows for j, v in enumerate(w.verdict) if v in ('derated', 'dead')]

    def words(self):
        out = [f'health: {len(self.windows)} windows']
        for w, j, v in self.flagged():
            out.append(f'  {w.label} [{w.t0:.0f}-{w.t1:.0f} s]: {self.names[j]} {v} (gain {w.gain[j]:.2f} +- '
                       f'{w.sd[j]:.2f}, p {w.p_fault[j]:.2f})')
        for d in self.dropouts:
            out.append(f'  pulses lost {d.t0:.1f}-{d.t1:.1f} s (response x{d.gamma:.2f}, p {d.p:.2f})')
        if len(self.meta.get('dropouts_skipped', ())) >= DROP_SKIP_N:
            out.append('  dropout search skipped: fix the setup first (' + ', '.join(self.meta['dropouts_skipped'])
                       + ')')
        if len(out) == 1:
            out.append('  every excited channel pushes alike in every window; no dropouts')
        return out


def _post(g, sd, ranges, prior):
    lp = {}
    for h, (lo, hi) in ranges.items():
        lp[h] = (np.log(prior[h]) + _log_phi_diff((lo - g) / sd, (hi - g) / sd) - np.log(hi - lo))
    Z = logsumexp(list(lp.values()))
    return {h: float(np.exp(v - Z)) for h, v in lp.items()}


def _tau_int(r, L):
    """Integrated autocorrelation factor of a residual series (Bartlett, L lags)."""
    r = r - r.mean()
    v = float(r @ r)
    if v <= 0 or len(r) < 3 * L:
        return 1.0
    s = 1.0
    for l in range(1, L + 1):
        s += 2 * (1 - l / (L + 1)) * float(r[l:] @ r[:-l]) / v
    return max(s, 1.0)


def _prep(res, spec):
    fit = res.meta['fit']
    sig = fit.sig
    rows = list(fit.rows)
    U = C.regressors(sig, spec, fit.delay if fit.delays is None else fit.delays,
                     fit.lag if fit.lags is None else fit.lags, p=fit.shape, inflow=fit.inflow)
    Phi, _ = C.nuisance(sig)
    if (fit.meta.get('external') or {}).get('applied'):          # the session fit modelled a pool-fixed force
        Phi = np.column_stack([Phi, C.external_terms(sig)])
    Y = np.nan_to_num(sig.acc[:, rows])
    R = np.zeros_like(Y)                       # residual after the session nuisance prediction
    for k, i in enumerate(rows):
        c, usc = fit.coef[i]
        n = U.shape[1]
        R[:, k] = Y[:, k] - Phi @ c[n:]
    # the nuisance was fitted jointly with the raw columns; refit it against the model columns' prediction so the
    # residual carries no unexcited-combination artefact
    Pm = U @ np.nan_to_num(res.model[rows]).T
    for k in range(len(rows)):
        m = sig.valid
        cc, *_ = np.linalg.lstsq(Phi[m], Y[m, k] - Pm[m, k], rcond=None)
        R[:, k] = Y[:, k] - Phi @ cc
    # session model columns (hypothesised direction x session gain), on the description gauge
    Bm = np.nan_to_num(res.model[rows])        # (r, n)
    g0 = np.array([0.0 if v.verdict == 'dead' else 1.0 for v in res.verdicts])
    ref = np.asarray(res.meta.get('ref', np.ones(fit.n)))
    A = spec.allocation()
    Mi = res.meta.get('Minv')
    DA = (np.nan_to_num(Mi) @ A)[rows] if Mi is not None else np.nan_to_num(res.D[rows])[:, None] * A[rows]
    for v in res.verdicts:                     # session gain along the hypothesised column
        j = v.index
        p = ref[j] * DA[:, j]
        if g0[j] > 0 and np.sum(p ** 2) > 0:
            g0[j] = np.sqrt(np.sum(Bm[:, j] ** 2) / np.sum(p ** 2))
    return fit, sig, rows, U, R, Bm, g0


def window_gains(res, spec, mask, R, U, Bm, sig, fit, rows):
    """gamma (n,), cov (n, n) for one window (relative to the session columns)."""
    m = mask & sig.valid
    n = U.shape[1]
    r = len(rows)
    sd = np.nan_to_num(fit.sd[rows], nan=1.0)
    sd = np.maximum(sd, 1e-9)
    Xs, ys, bias = [], [], []
    for k in range(r):
        X = U[m] * Bm[k][None, :] / sd[k]
        B = np.zeros((m.sum(), r))
        B[:, k] = 1.0 / sd[k]
        Xs.append(np.column_stack([X, B]))
        ys.append(R[m, k] / sd[k])
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    A = X.T @ X
    A[np.diag_indices_from(A)] += 1e-9
    try:
        c = np.linalg.solve(A, X.T @ y)
    except np.linalg.LinAlgError:
        return np.full(n, np.nan), np.full((n, n), np.inf)
    e = y - X @ c
    L = max(1, int(round(1.0 / sig.dt)))
    tau = np.mean([_tau_int(e[k * m.sum():(k + 1) * m.sum()], L) for k in range(r)])
    s2 = float(e @ e) / max(len(y) - X.shape[1], 1)
    cov = np.linalg.pinv(A) * s2 * tau
    return c[:n], cov[:n, :n]


def segment_health(log, spec, res=None, windows=None, win_s=30.0, step_s=15.0, drop_s=2.0, drop_step=0.5):
    """Per-window relative gains and dropout intervals. ``windows``: list of (t0, t1, label); default: the log's
    segments (marks) when there are several, else sliding ``win_s`` windows every ``step_s``."""
    if res is None:
        from . import thrusters
        res = thrusters(log, spec)
    fit, sig, rows, U, R, Bm, g0 = _prep(res, spec)
    n = fit.n
    from .hypotheses import groups_of
    groups = groups_of(spec.allocation(), rows)
    grp_of = {j: g for g in groups for j in g}
    t = sig.t
    if windows is None:
        windows = []
        if sig.seg is not None:
            for sid in np.unique(sig.seg[sig.seg >= 0]):
                tt = t[sig.seg == sid]
                windows.append((float(tt[0]), float(tt[-1]), f'segment {sid}'))
        if len(windows) < 2:
            windows = []
            a = t[0]
            k = 0
            while a < t[-1] - 0.5 * win_s or not windows:
                windows.append((float(a), float(min(a + win_s, t[-1])), f'w{k}'))
                a += step_s
                k += 1
    out = []
    for (a, b, lab) in windows:
        m = (t >= a) & (t <= b)
        if (m & sig.valid).sum() < 20:
            continue
        gam, cov = window_gains(res, spec, m, R, U, Bm, sig, fit, rows)
        mv = m & sig.valid
        excited = np.mean(U[mv] ** 2, axis=0) > 0.05 * np.mean(U[sig.valid] ** 2, axis=0)
        gam = np.where(excited, gam, np.nan)
        gabs = gam * g0
        sdabs = np.sqrt(np.maximum(np.diag(cov), 0)) * np.abs(g0)
        gain = np.full(n, np.nan)
        gsd = np.full(n, np.nan)
        verdict, pf = [], np.zeros(n)
        for j in range(n):
            others = [k for k in grp_of[j] if k != j and np.isfinite(gabs[k]) and sdabs[k] < MAX_SD]
            ref = float(np.median(gabs[others])) if others else 1.0
            ref = ref if ref > 0.2 else 1.0
            gain[j] = gabs[j] / ref
            gsd[j] = sdabs[j] / ref
            if not np.isfinite(gain[j]) or not np.isfinite(gsd[j]) or gsd[j] > MAX_SD or g0[j] == 0:
                verdict.append('unknown')
                continue
            p = _post(gain[j], max(gsd[j], 1e-3), GAINS, PRIOR)
            verdict.append(max(p, key=p.get))
            pf[j] = p['derated'] + p['dead']
        out.append(Window(a, b, lab, gain, gsd, verdict, pf))
    # a dropout is judged against the session model: not meaningful when several channels failed the setup test
    # (a session model that is wrong for a channel makes whole windows look unresponsive)
    # (a swap demoted to "possible" still means the session model may be wrong for that pair: judged on the
    # verdicts before the permutation gate)
    raw = (res.meta.get('perm_gate') or {}).get('raw') or [v.verdict for v in res.verdicts]
    structural = [v.name for v, r in zip(res.verdicts, raw) if r in ('reversed', 'permuted', 'misoriented', 'dead')]
    drops = [] if len(structural) >= DROP_SKIP_N else dropouts(sig, U, R, Bm, rows, fit, drop_s, drop_step)
    return HealthResult(tuple(t_.name for t_ in spec.thrusters), out, drops,
                        meta={'delay': fit.delay, 'lag': fit.lag, 'session_gain': g0.tolist(),
                              'dropouts_skipped': structural})


def dropouts(sig, U, R, Bm, rows, fit, win_s=2.0, step_s=0.5, p_flag=0.9):
    """Intervals where the whole predicted thrust response vanishes while the commands are large."""
    t = sig.t
    sd = np.maximum(np.nan_to_num(fit.sd[rows], nan=1.0), 1e-9)
    P = U @ Bm.T                                # (N, r) predicted thrust acceleration
    flagged = []
    L = max(1, int(round(0.5 / sig.dt)))
    a = t[0]
    while a < t[-1] - win_s:
        m = (t >= a) & (t < a + win_s) & sig.valid
        if m.sum() > 10:
            # within-window variation only: a steady thrust that balances a steady load (a hold against a heel,
            # buoyancy) is not evidence either way, the onsets and changes of the commands are
            Pw, Rw = P[m] / sd, R[m] / sd
            x = (Pw - Pw.mean(axis=0)).ravel()
            y = (Rw - Rw.mean(axis=0)).ravel()
            sxx = float(x @ x)
            if sxx > 0:
                gm = float(x @ y) / sxx
                e = y - gm * x
                s2 = float(e @ e) / max(len(y) - 1, 1)
                tau = _tau_int(e, L)
                gs = np.sqrt(s2 * tau / sxx)
                # a dropout leaves (almost) no response at all; a response in the wrong direction (a session
                # model that is wrong for that channel) is not a dropout
                if gs < 0.2 and float(y @ y) < DROP_ENERGY * sxx:
                    p = _post(gm, gs, DROP, {'ok': 1 - 2 * DROP_PRIOR, 'partial': DROP_PRIOR, 'drop': DROP_PRIOR})['drop']
                    if p > p_flag:
                        flagged.append((a, a + win_s, gm, p))
        a += step_s
    out = []
    for (a, b, gm, p) in flagged:
        if out and a <= out[-1].t1:
            o = out[-1]
            out[-1] = DropWindow(o.t0, b, min(o.gamma, gm), max(o.p, p))
        else:
            out.append(DropWindow(a, b, gm, p))
    return out
