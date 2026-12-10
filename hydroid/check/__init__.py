"""Setup and data checks before any fit trusts the data (SYSTEM.md 3.1): thrusters against the description, thruster
health per segment, and kinematic compatibility of the sensors. No hydrodynamic model is used anywhere here.

    from hydroid import check
    res = check.thrusters(log, spec)          # per channel: verdict, posterior, gain, evidence
    hl = check.health(log, spec)              # per window: relative gain per channel, dropout windows
    sn = check.sensors(log, spec)             # IMU mount / lever arm, heading bias and distortion, clock offsets
    print('\\n'.join(check.words(res, hl, sn)))

Works the same on tool-driven per-thruster pulses and on ordinary (manual, closed-loop) logs; the column
covariance says how well each channel was excited.
"""
from __future__ import annotations

import numpy as np

from . import signals
from .columns import ColumnFit, fit_columns
from . import hypotheses as _hyp
from .hypotheses import PRIOR, REASONS, TestResult, Verdict, test


# Thrust falls with inflow along the thruster axis: loss fraction V_a / (V_0 sqrt(T / T_max)) for a linear K_T(J).
# With the T200's V_0 = 3.5 m/s at full rpm (J_0 0.78, ASSUMED, Carlton 2012 ch. 6; world/thrusters.py), 0.25 m/s
# keeps the loss under 10 % at half thrust. Samples with every thruster's axial inflow below it are "low speed".
SPEED_LOW = 0.25                # m/s; sweep 0.15-0.4
SLOW_MIN_FRAC = 0.25            # judge on low-speed samples only when they are at least this fraction ...
SLOW_MIN_S = 60.0               # ... and this long (s); and the rest (fast) at least FAST_MIN_FRAC
FAST_MIN_FRAC = 0.05


def thrusters(log, spec, sig=None, prefer='imu', speed_split=True, **kw) -> TestResult:
    """Effect columns of every channel and the hypothesis test against ``spec``'s allocation.

    Thrust depends on the flow through the propeller, so a verdict from fast stretches is a statement about speed
    as much as about the thruster. The column fit profiles a heading offset of the velocity estimate (and, opt-in,
    an inflow loss: hydroid.check.columns). When the log has both enough low-speed data (every
    thruster's axial inflow under SPEED_LOW) and fast stretches, the test is repeated on the low-speed samples; a
    channel whose verdict differs between the two is not judged ("depends on speed"). Judging on the low-speed
    samples alone was worse on synthetic logs: slow stretches are the weakly commanded ones."""
    if sig is None:
        sig = signals.build(log, spec, prefer=prefer)
    fit = fit_columns(sig=sig, spec=spec, **kw)
    res = test(fit, spec)
    res.meta['fit'] = fit
    if kw.get('mask') is None and kw.get('profile_flow', True):
        external_check(res, lambda: test(fit_columns(sig=sig, spec=spec, external=True, **kw), spec))
    if not speed_split or kw.get('mask') is not None:
        return res
    from .columns import axial_inflow
    vmax = np.max(np.abs(axial_inflow(fit.sig, spec)), axis=1)
    slow = vmax < SPEED_LOW
    v = fit.sig.valid
    frac = float(np.mean(slow[v])) if v.any() else 1.0
    info = {'v_low': SPEED_LOW, 'frac_slow': round(frac, 3), 'split': False}
    res.meta['speed'] = info
    if frac > 1.0 - FAST_MIN_FRAC:
        return res
    if frac < SLOW_MIN_FRAC or (slow & v).sum() * fit.sig.dt < SLOW_MIN_S:
        info['note'] = (f'mostly at speed ({1 - frac:.0%} of samples with axial inflow > {SPEED_LOW:g} m/s): '
                        f'verdicts rest on the inflow model; low-speed driving or pulses would confirm them')
        return res
    kw2 = dict(kw, mask=slow, profile_flow=False, delay=fit.delays, lag=fit.lags, shape=fit.shape)
    try:
        rs = test(fit_columns(sig=fit.sig, spec=spec, **kw2), spec)
    except (np.linalg.LinAlgError, ValueError):
        return res
    info.update(split=True, slow=[x.verdict for x in rs.verdicts], all=[x.verdict for x in res.verdicts])
    swap_hit = False
    for a, b in zip(res.verdicts, rs.verdicts):
        if a.verdict != b.verdict and 'inconclusive' not in (a.verdict, b.verdict):
            a.evidence += (f'; depends on speed: all data read {a.verdict}, low-speed data {b.verdict} (thrust falls '
                           f'with the flow through the propeller; pulse it at rest to settle)')
            swap_hit |= a.verdict == 'permuted'
            a.verdict, a.slot, a.reason = 'inconclusive', None, 'depends_on_speed'
    if swap_hit:                                # a swap is one claim: the partner is not confirmed either
        for a in res.verdicts:
            if a.verdict == 'permuted':
                a.evidence += '; its swap partner reads differently at low speed'
                a.verdict, a.slot, a.reason = 'inconclusive', None, 'depends_on_speed'
        res.assignment = [k if res.verdicts[j].verdict == 'dead' else j for j, k in enumerate(res.assignment)]
    return res


def external_check(res, refit):
    """A misorientation must beat the described axis plus an external force fixed in the pool (a current, a
    waterfall jet, a tether or a wall push the vehicle with a force that turns with its heading and changes with its
    position; it correlates with the commands that drive the vehicle through it and bent a healthy thruster's column
    by ~20 deg in the loop's dock runs). When any channel reads misoriented and those terms were not already in the
    fit, the test is repeated with them (``refit``: () -> TestResult); a channel that no longer reads misoriented is
    not judged (reason 'external_force')."""
    mis = [j for j, v in enumerate(res.verdicts) if v.verdict == 'misoriented']
    ext = (res.meta.get('fit').meta.get('external') or {}) if res.meta.get('fit') is not None else {}
    if not mis or ext.get('applied'):
        return res
    try:
        alt = refit()
    except (np.linalg.LinAlgError, ValueError):
        return res
    lam = {m['j']: m['lam'] for m in alt.meta.get('rot', [])}
    res.meta['external_check'] = {'alt': [v.verdict for v in alt.verdicts], 'alt_lam': lam, 'demoted': []}
    for j in mis:
        b = alt.verdicts[j]
        # kept when the rotation still shows with the force modelled (the confirming bar: the extra terms soak up
        # part of any column error that moves with the heading, a real rotation included)
        if b.verdict == 'misoriented' or lam.get(j, 0.0) >= _hyp.ROT_LR_CONF:
            continue
        v = res.verdicts[j]
        v.evidence += (f'; {REASONS["external_force"]}: with a pool-fixed force (current, jet, tether, wall) in the '
                       f'model it reads {b.verdict} (gain {b.gain:+.2f}), so the rotation is not shown')
        v.verdict, v.reason, v.angle_deg = 'inconclusive', 'external_force', float('nan')
        res.meta['external_check']['demoted'].append(j)
    return res


def health(log, spec, res=None, **kw):
    from .segment import segment_health
    return segment_health(log, spec, res=res, **kw)


def sensors(log, spec, **kw):
    from .kinematic import check_sensors
    return check_sensors(log, spec, **kw)


def words(res=None, hl=None, sn=None):
    out = []
    if res is not None:
        fit = res.meta.get('fit')
        if fit is not None:
            dl = ''
            if fit.delays is not None and np.ptp(fit.delays) > 0:
                dl = ' (per channel ' + ' '.join(f'{d:.2f}' for d in fit.delays) + ')'
            out.append(f'thrusters: delay {fit.delay:.2f} s{dl}, lag {fit.lag:.2f} s, thrust exponent {fit.shape:g}, '
                       f'{fit.n_samples} samples '
                       f'({", ".join(f"{k}={v}" for k, v in fit.meta["src"].items())})')
            if np.isfinite(fit.inflow).any():
                out.append('  thrust corrected for inflow along each thruster axis (speed-dependent loss found): '
                           'zero-thrust inflow ' + ' / '.join(f'{v:g} m/s' for v in fit.inflow) +
                           ' (forward / reverse); verdicts are for the thruster at rest in the water')
            sp_ = res.meta.get('speed') or {}
            if sp_.get('split'):
                out.append(f'  verdicts cross-checked on the low-speed data ({sp_["frac_slow"]:.0%} of samples with '
                           f'every thruster\'s axial inflow under {sp_["v_low"]:g} m/s); a channel that reads '
                           f'differently there is not judged')
            elif sp_.get('note'):
                out.append('  ' + sp_['note'])
            hd = fit.meta.get('heading')
            if hd and hd.get('per_sample') is not None and hd.get('applied'):
                from .columns import HEADING_SPREAD_DEG
                lo, hi = hd['range_deg']
                if hd['spread_deg'] > HEADING_SPREAD_DEG:
                    out.append(f'  odometry heading unreliable: the velocity estimate is rotated {lo:+.0f}..{hi:+.0f} '
                               f'deg against the IMU across the session (a compass / heading error, a setup finding, '
                               f'not a thruster one); velocities de-rotated per window before the fit')
                elif abs(np.degrees(fit.yaw_offset)) > 5.0:
                    out.append(f'  velocity estimate heading offset {np.degrees(fit.yaw_offset):+.0f} deg against the '
                               f'IMU accelerations (a compass / heading error); de-rotated before the fit')
        if any(a != i for i, a in enumerate(res.assignment)):
            out.append(f'  channel -> slot assignment {res.assignment} (log posterior +{res.log_lr_perm:.1f} over '
                       f'the described wiring)')
        for v in res.verdicts:
            conf = '' if v.verdict == 'inconclusive' else f' (p {v.confidence:.2f})'
            word = v.verdict
            if v.verdict == 'inconclusive':
                word = REASONS.get(getattr(v, 'reason', '') or '', None) or (
                    'possible swap' if 'possible swap' in v.evidence else
                    'depends on speed' if 'depends on speed' in v.evidence else 'not enough data')
            out.append(f'  {v.name}: {word}{conf}: {v.evidence}')
    if hl is not None:
        out += hl.words()
    if sn is not None:
        out += sn.words()
    return out


__all__ = ['thrusters', 'external_check', 'health', 'sensors', 'words', 'fit_columns', 'test', 'ColumnFit',
           'TestResult', 'Verdict', 'REASONS', 'PRIOR']
