"""Never export a correction the data cannot show helps.

A derived correction (decoupling C, C-; trim effort) is evaluated on the model before it is exported: its predicted
leakage, the same metric the validation matrix measures on the truth (docs/validation.md G1/G2), is compared with the
uncorrected vehicle's over joint draws of everything uncertain:

  * the fit's posterior (masses, coefficients, gains, bias, CG offset), and
  * the vehicle's mixer, when it was measured from a per-thruster readback: a bootstrap over holds (whole holds are
    resampled within each axis and sign, so one odd hold moves the mixer the way it would on the water).

The correction is judged as the vehicle applies it (decoupling and trim together) and on every planar row, cross and
still (the same rows ``hydroid verify`` and the validation's per-axis never-worse rule judge): a part is kept only
if, in at least 95 % of the draws, it lowers the leakage it targets (cross for the decoupling, still for the trim)
AND no row rises by more than ROW_MARGIN. A correction can lower the worst row while it moves leakage into another
one; that is not an improvement. When the full correction fails, the same correction at half size is tried (a
partial correction is the robust one when the model is uncertain); otherwise it is withheld (identity / zero) and
the card says why in plain words. A decoupling in body-effort space needs the effort -> wrench
map of the vehicle's own mixer: when neither a body fit nor a readback measured it, it is withheld too.

``hydroid verify`` is the check on the water after a correction is applied; this is the check before it is exported.
"""
from __future__ import annotations

import copy

import numpy as np

from ..model import mixing as MX
from ..model.leakage import leakage_rows
from . import derive as X

PLANAR3 = {'surge': 0, 'sway': 1, 'yaw': 5}
KEEP_SHARE = 0.95
LEVEL_BIN = 0.05          # effort: holds within one bin are repeats of one design level
ROW_MARGIN = 0.02         # effort-equivalent: the most any planar row may rise (the validation never-worse band)
SHRINK = (1.0, 0.5)       # correction sizes tried, largest first
MIN_HOLD_S = 1.0          # s: a shorter steady single-axis run is a fragment, not a hold the bootstrap resamples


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


def mixer_ensemble(ds, n=30, seed=0, thr=None, min_hold_s=MIN_HOLD_S):
    """Mixer fits on hold-bootstrap resamples, stratified by main axis, sign and level (the plan's design: a resample
    that lost a level could no longer tell the two mixer families apart, which is data lost to resampling, not
    uncertainty about the vehicle); ``thr`` names the steered thrusters whose measured angles are part of the mixer.

    Only holds of at least ``min_hold_s`` are resampled: they are the plan's repeatable manoeuvres. Shorter runs (a
    few samples of a closed-loop return that pass the steady single-axis test) are in every resample: as units they
    would let a resample replace an axis's only real hold with a handful of fragments, a mixer no re-run of the plan
    could produce."""
    m = X.mixer_samples(ds)
    if m is None or m.sum() < 30:
        return []
    steer = X.steer_ranges(thr) if thr is not None and thr.steered else None
    if steer and ds.steer is None:
        return []
    E = np.nan_to_num(ds.body)
    groups, fixed = {}, [np.zeros(0, int)]
    for key, ix in holds(ds, m):
        if len(ix) * ds.dt >= min_hold_s:
            lvl = int(round(np.median(np.abs(E[ix]).max(axis=1)) / LEVEL_BIN))
            groups.setdefault((key, lvl), []).append(ix)
        else:
            fixed.append(ix)
    fixed = np.concatenate(fixed)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pick = np.concatenate([fixed] + [g[i] for g in groups.values() for i in rng.integers(0, len(g), len(g))])
        mm = X.mixer_fit(E[pick], ds.thr[pick], ds.steer[pick] if steer else None, steer)
        if mm is not None:
            out.append(mm)
    return out


def through_mixer(ph, mm, e, C, Cn, trim):
    """Thruster commands and wrench of body effort e through a measured mixer with a correction applied the way the
    vehicle applies it (hydroid.model.mixing)."""
    a, ang = MX.mix(MX.measured(mm), e, C, Cn, trim)
    return ph.thr.wrench(a, ang), a


def through_gain(bg, e, C, Cn, trim):
    e = np.asarray(e, float)
    return bg.wrench(C @ np.maximum(e, 0) + Cn @ np.minimum(e, 0) + trim), None


def _verdict(diffs, raw, rise=None):
    diffs = np.asarray(diffs)
    rise = np.zeros(len(diffs)) if rise is None else np.asarray(rise)
    ok = (diffs < 0) & (rise <= ROW_MARGIN)
    share = float(np.mean(ok)) if len(diffs) else 0.0
    return dict(kept=bool(len(diffs) and share >= KEEP_SHARE), share_better=share,
                raw_median=float(np.median(raw)) if len(raw) else float('nan'),
                change_median=float(np.median(diffs)) if len(diffs) else float('nan'),
                change_q95=float(np.percentile(diffs, 95)) if len(diffs) else float('nan'),
                row_rise_q95=float(np.percentile(rise, 95)) if len(rise) else float('nan'), draws=int(len(diffs)))


def scaled(C, Cn, trim, a, b):
    """The correction with its decoupling at size ``a`` (I + a (C - I)) and its trim at size ``b``."""
    I6 = np.eye(6)
    return I6 + a * (C - I6), I6 + a * (Cn - I6), b * trim


def _candidates(has_dec, has_trim):
    """(decoupling size, trim size) pairs, best first: both full, then the parts and halves."""
    ds = SHRINK if has_dec else (0.0,)
    ts = SHRINK if has_trim else (0.0,)
    out = [(a, b) for a in ds for b in ts]
    out += [(a, 0.0) for a in ds if has_trim and a > 0] + [(0.0, b) for b in ts if has_dec and b > 0]
    return [c for c in dict.fromkeys(out) if c != (0.0, 0.0)]


def _why(v, target):
    """Plain words for a withheld part: whether it would raise another axis or does not lower its own target."""
    if v.get('row_rise_q95', 0.0) > ROW_MARGIN:
        return (f'it would raise another axis by more than {ROW_MARGIN:.0%} of full effort in over 5 % of the '
                f'plausible vehicles (95th percentile {v["row_rise_q95"]:+.1%})')
    return (f'it lowers the predicted {target} in only {100 * v["share_better"]:.0f} % of the plausible vehicles '
            f'(needs 95 %)')


def _passes(v_dec, v_trim, a, b):
    return (a == 0 or v_dec['kept']) and (b == 0 or v_trim['kept'])


def gate(fit, ds, d, draws=100, seed=0, level=0.6):
    """Return a copy of derived corrections ``d`` with every correction that cannot be shown to help withheld (or
    halved), plus ``d['gate']`` (per correction: kept, share of draws where it helps without raising any row, the
    predicted leakage change, the size kept)."""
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
        C, Cn = I6, I6
    if not (has_dec or has_trim):
        d['gate'] = report
        return d
    cands = _candidates(has_dec, has_trim)
    measured_mixer = ds is not None and fit.actuator == 'thrusters' and d.get('mixer')
    ens = mixer_ensemble(ds, 30, seed, fit.physical().thr) if measured_mixer else []
    rng = np.random.default_rng(seed)
    Lc = np.linalg.cholesky(fit.sol.cov + 1e-12 * np.eye(len(fit.sol.mean)))
    raw_rows, cand_rows = [], {c: [] for c in cands}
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

            def rows(corr):
                return np.concatenate(leakage_rows(lambda e: w(e, *corr), full, axes, bias6, level))
            r0 = rows((I6, I6, zero))
            got = {c: rows(scaled(C, Cn, trim, *c)) for c in cands}
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue
        raw_rows.append(r0)
        for c in cands:
            cand_rows[c].append(got[c])
    R0 = np.array(raw_rows).reshape(-1, 6)
    raw_c, raw_s = R0[:, :3].max(axis=1), R0[:, 3:].max(axis=1)
    verdicts = {}
    for c in cands:
        Rc = np.array(cand_rows[c]).reshape(-1, 6)
        rise = (Rc - R0).max(axis=1) if len(Rc) else np.zeros(0)
        vd = _verdict(Rc[:, :3].max(axis=1) - raw_c, raw_c, rise)
        vt = _verdict(Rc[:, 3:].max(axis=1) - raw_s, raw_s, rise)
        verdicts[c] = (vd, vt)
    choice = next((c for c in cands if _passes(*verdicts[c], *c)), (0.0, 0.0))
    a, b = choice
    if not R0.size:                                  # no draw could be evaluated: nothing is shown to help
        d['notes'].append('corrections withheld: the plausible vehicles could not be evaluated (the fit or the '
                          'mixer bootstrap failed on every draw)')
    if has_dec:
        # report the decoupling at the size kept; if withheld, alone at full size (its own reason, not the trim's)
        v = report['decoupling'] = dict(verdicts[choice if a > 0 else (SHRINK[0], 0.0) if has_trim else cands[0]][0],
                                        size=a)
        if a == 0:
            d['decoupling'], d['decoupling_negative'] = I6.copy(), I6.copy()
            if R0.size:
                d['notes'].append('decoupling withheld (full and half size): ' + _why(v, 'cross-axis leakage') +
                                  '; more steady single-axis holds at 40-70 % effort would show it')
        else:
            d['decoupling'], d['decoupling_negative'], _ = scaled(C, Cn, trim, a, 0.0)
            if a < 1:
                d['notes'].append(f'decoupling exported at {a:.0%} size: the full one could not be shown to help '
                                  f'without raising another axis; more steady single-axis holds would sharpen it')
    if has_trim:
        v = report['trim'] = dict(verdicts[choice if b > 0 else (0.0, SHRINK[0]) if has_dec else cands[0]][1],
                                  size=b)
        if b == 0:
            d['trim_effort'] = np.zeros(6)
            # the bias velocity (a velocity controller's feed-forward) comes from the same bias estimate: if the
            # data cannot show the trim helps, they cannot show the bias is real either
            d['bias_velocity'] = np.zeros(3)
            if 'ci90' in d:
                d['ci90'] = dict(d['ci90'])
                for k in ('bias_velocity', 'trim_effort'):
                    if k in d['ci90']:
                        n = len(np.atleast_1d(d['ci90'][k][0]))
                        d['ci90'][k] = (np.zeros(n), np.zeros(n))
            if R0.size:
                d['notes'].append('trim withheld (full and half size): ' + _why(v, 'zero-command drift') +
                                  '; longer still segments would show it (the bias velocity for a velocity '
                                  'controller is withheld too)')
        elif b < 1:
            d['trim_effort'] = b * trim
            if 'ci90' in d and 'trim_effort' in d['ci90']:
                d['ci90'] = dict(d['ci90'])
                d['ci90']['trim_effort'] = tuple(b * np.asarray(x, float) for x in d['ci90']['trim_effort'])
            d['notes'].append(f'trim exported at {b:.0%} size: the full one could not be shown to help without '
                              f'raising another axis; longer still segments would sharpen it')
    d['gate'] = report
    return d
