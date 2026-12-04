"""Never export a correction the data cannot show helps.

A derived correction (decoupling C, C-; trim effort) is evaluated on the model before it is exported: its predicted
leakage, the same metric the validation matrix measures on the truth (docs/validation.md G1/G2), is compared with the
uncorrected vehicle's over joint draws of everything uncertain:

  * the fit's posterior (masses, coefficients, gains, bias, CG offset), and
  * the vehicle's mixer, when it was measured from a per-thruster readback: a bootstrap over holds (whole holds are
    resampled within each axis and sign, so one odd hold moves the mixer the way it would on the water).

A correction is kept only if it lowers the predicted leakage in at least 95 % of the draws; otherwise it is withheld
(identity / zero) and the card says why in plain words. A decoupling in body-effort space needs the effort -> wrench
map of the vehicle's own mixer: when neither a body fit nor a readback measured it, it is withheld too.

``hydroid verify`` is the check on the water after a correction is applied; this is the check before it is exported.
"""
from __future__ import annotations

import copy

import numpy as np

from ..model.actuators import BodyGain
from . import derive as X

PLANAR3 = {'surge': 0, 'sway': 1, 'yaw': 5}
KEEP_SHARE = 0.95


def holds(ds, mask):
    """Index arrays of contiguous runs of masked samples with the same main axis and sign."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    e = np.nan_to_num(ds.body)[idx]
    k = np.argmax(np.abs(e), axis=1)
    key = k * 2 + (e[np.arange(len(idx)), k] > 0)
    br = np.flatnonzero((np.diff(idx) > 1) | (np.diff(key) != 0)) + 1
    return [(int(key[p[0]]), idx[p]) for p in np.split(np.arange(len(idx)), br)]


def mixer_ensemble(ds, n=30, seed=0):
    """Mixer fits on hold-bootstrap resamples (stratified by main axis and sign, so no axis drops out)."""
    m = X.mixer_samples(ds)
    if m is None or m.sum() < 30:
        return []
    H = holds(ds, m)
    groups = {}
    for key, ix in H:
        groups.setdefault(key, []).append(ix)
    rng = np.random.default_rng(seed)
    E = np.nan_to_num(ds.body)
    out = []
    for _ in range(n):
        pick = np.concatenate([g[i] for g in groups.values() for i in rng.integers(0, len(g), len(g))])
        mm = X.mixer_fit(E[pick], ds.thr[pick])
        if mm is not None:
            out.append(mm)
    return out


def _apply(mm, v):
    return mm['Mp'] @ np.maximum(v, 0) + mm['Mn'] @ np.minimum(v, 0)


def through_mixer(ph, mm, e, C, Cn, trim):
    """Thruster commands and wrench of body effort e through a measured mixer with a correction applied the way the
    vehicle applies it: effort space decouples each axis alone and adds the parts in thrust (the trim is its own
    part); thrust space decouples the whole effort and allocates thrust."""
    e = np.asarray(e, float)
    if mm['space'] == 'effort':
        T = np.zeros(mm['Mp'].shape[0])
        for j in range(6):
            if e[j] != 0:
                p = _apply(mm, (C if e[j] > 0 else Cn)[:, j] * e[j])
                T += p * np.abs(p)
        if np.any(trim):
            p = _apply(mm, trim)
            T += p * np.abs(p)
    else:
        T = _apply(mm, C @ np.maximum(e, 0) + Cn @ np.minimum(e, 0) + trim)
    a = np.sign(T) * np.sqrt(np.abs(T))
    peak = np.max(np.abs(a)) if a.size else 0.0
    a = a / peak if peak > 1.0 else a
    return ph.thr.wrench(a), a


def through_gain(bg, e, C, Cn, trim):
    e = np.asarray(e, float)
    return bg.wrench(C @ np.maximum(e, 0) + Cn @ np.minimum(e, 0) + trim), None


def leakage(wrench, bias6, full, axes, level=0.6):
    """(cross, still) as in the validation matrix: each actuated planar axis at +-level (halved while the command
    saturates), the largest other-axis wrench over that axis's full-effort gain; and at zero command."""
    rows = [k for k in (0, 1, 5) if full[k] > 1e-6]
    cross = 0.0
    for i in axes:
        for sgn in (1, -1):
            lvl = level
            for _ in range(4):
                e = np.zeros(6)
                e[i] = sgn * lvl
                w, a = wrench(e)
                if a is None or np.max(np.abs(a)) < 0.98:
                    break
                lvl *= 0.5
            w = w + bias6
            cross = max([cross] + [abs(w[k]) / full[k] for k in rows if k != i])
    w0, _ = wrench(np.zeros(6))
    w0 = w0 + bias6
    still = max(abs(w0[k]) / full[k] for k in rows)
    return float(cross), float(still)


def _verdict(diffs, raw):
    diffs = np.asarray(diffs)
    share = float(np.mean(diffs < 0)) if len(diffs) else 0.0
    return dict(kept=bool(len(diffs) and share >= KEEP_SHARE), share_better=share,
                raw_median=float(np.median(raw)) if len(raw) else float('nan'),
                change_median=float(np.median(diffs)) if len(diffs) else float('nan'),
                change_q95=float(np.percentile(diffs, 95)) if len(diffs) else float('nan'), draws=int(len(diffs)))


def gate(fit, ds, d, draws=100, seed=0, level=0.6):
    """Return a copy of derived corrections ``d`` with every correction that cannot be shown to help withheld, plus
    ``d['gate']`` (per correction: kept, share of draws where it helps, predicted leakage change)."""
    d = dict(d)
    d['notes'] = list(d.get('notes', []))
    if fit.actuator == 'none':                     # a command-free fit derives no correction to gate
        d['gate'] = {}
        return d
    spec = fit.spec
    axes = [PLANAR3[a] for a in spec.axes() if a in PLANAR3]
    I6 = np.eye(6)
    C, Cn, trim = d['decoupling'], d['decoupling_negative'], np.asarray(d['trim_effort'], float)
    has_dec = not (np.allclose(C, I6) and np.allclose(Cn, I6))
    has_trim = bool(np.any(trim != 0))
    report = {}
    if not axes or not (has_dec or has_trim):
        d['gate'] = report
        return d
    measured = fit.actuator == 'body' or bool(d.get('mixer'))
    if has_dec and not measured:
        d['decoupling'], d['decoupling_negative'] = I6.copy(), I6.copy()
        report['decoupling'] = dict(kept=False, reason='mixer not measured')
        d['notes'].append('decoupling withheld: the log has no body command beside the per-thruster readback, so '
                          'the vehicle\'s own mixer was not measured; record io.observed or drive with hydroid')
        has_dec = False
    ens = mixer_ensemble(ds, 30, seed) if (ds is not None and fit.actuator == 'thrusters' and d.get('mixer')) else []
    rng = np.random.default_rng(seed)
    Lc = np.linalg.cholesky(fit.sol.cov + 1e-12 * np.eye(len(fit.sol.mean)))
    dec, trm, raw_c, raw_s = [], [], [], []
    zero = np.zeros(6)
    for _ in range(draws):
        f2 = copy.copy(fit)
        f2.sol = copy.copy(fit.sol)
        f2.sol.mean = fit.sol.mean + Lc @ rng.standard_normal(len(fit.sol.mean))
        try:
            ph = f2.physical()
            if fit.actuator == 'thrusters':
                if not ens:
                    break
                mm = ens[rng.integers(len(ens))]
                w = lambda e, c, cn, t: through_mixer(ph, mm, e, c, cn, t)
            else:
                bg = f2.body_gain()
                w = lambda e, c, cn, t: through_gain(bg, e, c, cn, t)
            bias6 = np.zeros(6)
            bias6[[0, 1, 5]] = ph.bias
            full = ph.reach(spec.top_speed())
            raw = leakage(lambda e: w(e, I6, I6, zero), bias6, full, axes, level)
            if has_dec:
                dec.append(leakage(lambda e: w(e, C, Cn, zero), bias6, full, axes, level)[0] - raw[0])
            if has_trim:
                trm.append(leakage(lambda e: w(e, I6, I6, trim), bias6, full, axes, level)[1] - raw[1])
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue
        raw_c.append(raw[0])
        raw_s.append(raw[1])
    if has_dec:
        v = report['decoupling'] = _verdict(dec, raw_c)
        if not v['kept']:
            d['decoupling'], d['decoupling_negative'] = I6.copy(), I6.copy()
            d['notes'].append(f'decoupling withheld: it lowers the predicted cross-axis leakage in only '
                              f'{100 * v["share_better"]:.0f} % of the plausible vehicles (needs 95 %); more steady '
                              f'single-axis holds at 40-70 % effort would show it')
    if has_trim:
        v = report['trim'] = _verdict(trm, raw_s)
        if not v['kept']:
            d['trim_effort'] = np.zeros(6)
            # the bias velocity (a velocity controller's feed-forward) comes from the same bias estimate: if the
            # data cannot show the trim helps, they cannot show the bias is real either
            d['bias_velocity'] = np.zeros(3)
            if 'ci90' in d and 'bias_velocity' in d.get('ci90', {}):
                d['ci90']['bias_velocity'] = (np.zeros(3), np.zeros(3))
            if 'ci90' in d and 'trim_effort' in d['ci90']:
                d['ci90'] = dict(d['ci90'])
                d['ci90']['trim_effort'] = (np.zeros(6), np.zeros(6))
            d['notes'].append(f'trim withheld: it lowers the predicted zero-command drift in only '
                              f'{100 * v["share_better"]:.0f} % of the plausible vehicles (needs 95 %); longer still '
                              f'segments would show it (the bias velocity for a velocity controller is withheld too)')
    d['gate'] = report
    return d
