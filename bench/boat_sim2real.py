"""Sim-to-real check of the world boat (world owner_cat) against the owner's November boat bags (local only).

The real logged per-thruster PWM of every driven window is replayed through world.plant (owner_cat, open water:
a 400 x 400 x 5 m 'lake', calm) from the measured initial body velocity and battery voltage; the response is compared
with what the real boat did under the same commands. Holds come from the watch-mode body effort stream ('body': the
operator's held surge / sway / yaw effort), so real and sim are cut at the same instants:

  surge   end-of-hold speed u (mean of the last 1 s) per held surge effort; initial acceleration (u at +1 s minus u
          at the step, for steps from rest |u| < 0.1); coast-down (time for u to halve after the effort returns to 0,
          holds ending at |u| > 0.3)
  yaw     end-of-hold yaw rate per held yaw effort; turn-up time to 63 % of the end rate
  sway    end-of-hold sway speed per held sway effort
  coupling  sway speed and surge speed during yaw holds (body-frame sideslip in turns), v/r at the end of a yaw hold
  noise   PSD of IMU gyro z / acc x,y and odometry twist u, v, r at rest (no command for >= 5 s), real vs the world
          sensor suite (world.logs owner_boat) on a simulated rest session; levels in 2-10 Hz

Real: odometry twist (/odom/local, team EKF) for u, v and the IMU gyro for r; sim: world truth (the world's own
EKF is not in the loop here). Field caveats: the real runs were in a lake (wind, small waves); the replay is calm.

    .venv/bin/python -m bench.boat_sim2real stats [--tag base]        # 11-24/25 (before the 11-28 thruster change)
    .venv/bin/python -m bench.boat_sim2real check28                    # thruster-check verdicts, real vs replay

Outputs: aggregate tables only (results/boat_sim2real*.md); nothing derived per sample leaves the cache dir.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get('HYDROID_RUNS', '~/.cache/hydroid-runs/2026-12')).expanduser()
PRE = ('bb_27/fit.npz',)                               # 11-24/25 driven windows (with the body-effort stream)
D28 = ('bb_28/fit.npz',)                               # 11-28 155553 + 160646
DT = 0.02


def lake():
    from world import pool as WPO
    return WPO.rect('lake', 400.0, 400.0, 5.0)


def soc_for_volt(v, cells=4):
    from world.battery import OCV_CELL, OCV_SOC
    return float(np.interp(v / cells, OCV_CELL, OCV_SOC))


def windows(log, dedupe=True):
    """Segment windows of a clipped log. ``dedupe``: drop a window whose odometry is repeated verbatim inside
    another window (bb_27/fit.npz holds segment 2 again inside segment 4, from overlapping bags)."""
    seg = log.meta.get('segments') or []
    od = log['odom']
    if not seg:
        return [(float(od.t[0]), float(od.t[-1]))]
    W = [(float(s['t0']), float(s['t1'])) for s in seg]
    if not dedupe:
        return W
    lin_ = np.asarray(od['lin'], float)
    chunks = [lin_[(od.t >= a) & (od.t < b)] for a, b in W]
    keep = []
    for i, c in enumerate(chunks):
        dup = False
        if len(c) >= 300:
            head = c[:300]
            for j, d in enumerate(chunks):
                if j == i or len(d) < len(c) or (len(d) == len(c) and j > i):
                    continue
                v = np.lib.stride_tricks.sliding_window_view(d[:, 0], 300)
                hit = np.flatnonzero(np.all(v == head[:, 0], axis=1))
                if len(hit) and np.array_equal(d[hit[0]:hit[0] + 300], head):
                    dup = True
                    break
        if not dup:
            keep.append(W[i])
    return keep


def zoh(s, field, t):
    k = np.clip(np.searchsorted(s.t, t, side='right') - 1, 0, len(s.t) - 1)
    return np.asarray(s[field], float)[k]


def lin(s, field, t):
    y = np.asarray(s[field], float)
    return np.stack([np.interp(t, s.t, y[:, j]) for j in range(y.shape[1])], axis=1) if y.ndim > 1 else \
        np.interp(t, s.t, y)


def replay(log, t0, t1, veh, seed=1, env=None, make_log=False, suite=None):
    """World replay of the real commands in [t0, t1]: (t grid, sim truth on the grid {u, v, r, volt}, sim Log or
    None). Initial body velocity / yaw from the real odometry at t0, battery state from the logged voltage."""
    from world import logs as WL, plant as WP
    tg = np.arange(t0, t1, DT)
    a = zoh(log['thrusters'], 'a', tg)
    pwm = np.rint(1500.0 + 400.0 * a).astype(int)
    od = log['odom']
    k = int(np.clip(np.searchsorted(od.t, t0), 0, len(od.t) - 1))
    l0, w0, yaw0 = od['lin'][k], od['ang'][k], od['rpy'][k, 2]
    volt = float(zoh(log['battery'], 'v', np.array([t0]))[0]) if 'battery' in log else 16.0
    pl = WP.Plant(veh, lake(), env=env, seed=seed, pos=(200.0, 200.0, -0.17), rpy=(0.0, 0.0, float(yaw0)),
                  nu=(float(l0[0]), float(l0[1]), 0.0, 0.0, 0.0, float(w0[2])), soc0=soc_for_volt(volt))
    cmds = []
    for i in range(len(tg)):
        pl.step(pwm[i], DT)
        cmds.append(dict(t=i * DT, pwm=pwm[i].copy()))
    tr = pl.truth()
    ts = tr['t'] + t0
    out = dict(u=np.interp(tg, ts, tr['nu'][:, 0]), v=np.interp(tg, ts, tr['nu'][:, 1]),
               r=np.interp(tg, ts, tr['nu'][:, 5]), volt=np.interp(tg, ts, tr['volt']))
    g = None
    if make_log:
        from lab.data import owner_boat as OB
        g = WL.make_log(tr, cmds, suite or WL.owner_boat(optical=False), seed=seed)
        g = OB.shift(g, t0)
        g.meta['segments'] = [dict(id=0, t0=float(t0), t1=float(t1))]
    return tg, out, g, tr


# ============================================================================================ hold statistics
def holds(tg, e, min_s=3.0):
    """[(i0, i1, kind, level)] runs of constant held body effort (X, Y, N rounded to 0.01) lasting >= min_s."""
    q = np.round(e[:, [0, 1, 5]], 2)
    out = []
    i = 0
    n = len(tg)
    while i < n:
        j = i
        while j + 1 < n and np.array_equal(q[j + 1], q[i]):
            j += 1
        if (j - i) * DT >= min_s and np.any(q[i] != 0):
            nz = np.flatnonzero(q[i] != 0)
            kind = {0: 'surge', 1: 'sway', 2: 'yaw'}[int(nz[0])] if len(nz) == 1 else 'mixed'
            out.append((i, j, kind, float(q[i][nz[0]]) if len(nz) == 1 else tuple(q[i])))
        i = j + 1
    return out


def hold_stats(tg, e, sig):
    """Per hold the measured quantities of one trace (sig: dict u, v, r on tg)."""
    u, v, r = sig['u'], sig['v'], sig['r']
    one = int(round(1.0 / DT))
    rows = []
    hs = holds(tg, e)
    for (i0, i1, kind, lev) in hs:
        last = slice(max(i0, i1 - one), i1 + 1)
        spd = np.hypot(u, v)               # invariant to a rotated odometry twist (heading error in the stack)
        row = dict(kind=kind, level=lev, dur=(i1 - i0) * DT, u_end=float(np.mean(u[last])),
                   v_end=float(np.mean(v[last])), r_end=float(np.mean(r[last])), u0=float(u[i0]), r0=float(r[i0]),
                   s_end=float(np.mean(spd[last])), s0=float(spd[i0]))
        if i0 + one < len(tg):
            row['du_1s'] = float(u[i0 + one] - u[i0])
            row['dr_1s'] = float(r[i0 + one] - r[i0])
            row['ds_1s'] = float(spd[i0 + one] - spd[i0])
        if kind == 'yaw':
            tgt = 0.63 * row['r_end']
            k = np.flatnonzero(np.sign(tgt) * (r[i0:i1 + 1] - tgt) >= 0)
            row['t63_r'] = float(k[0] * DT) if len(k) and abs(row['r_end']) > 0.05 else np.nan
            row['v_over_r'] = float(row['v_end'] / row['r_end']) if abs(row['r_end']) > 0.1 else np.nan
        # coast-down after the hold: effort back to zero for >= 3 s
        j = i1 + 1
        k = j
        while k < len(tg) and np.all(np.round(e[k, [0, 1, 5]], 2) == 0):
            k += 1
        if kind == 'surge' and (k - j) * DT >= 3.0 and abs(u[i1]) > 0.3:
            half = 0.5 * u[i1]
            m = np.flatnonzero(np.sign(u[i1]) * (u[j:k] - half) <= 0)
            row['t_half_u'] = float(m[0] * DT) if len(m) else np.nan
        if kind in ('surge', 'sway') and (k - j) * DT >= 3.0 and spd[i1] > 0.3:
            m = np.flatnonzero(spd[j:k] <= 0.5 * spd[i1])
            row['t_half_s'] = float(m[0] * DT) if len(m) else np.nan
        if kind == 'yaw' and (k - j) * DT >= 3.0 and abs(r[i1]) > 0.3:
            half = 0.5 * r[i1]
            m = np.flatnonzero(np.sign(r[i1]) * (r[j:k] - half) <= 0)
            row['t_half_r'] = float(m[0] * DT) if len(m) else np.nan
        rows.append(row)
    return rows


def real_traces(log, tg):
    od = log['odom']
    l_ = lin(od, 'lin', tg)
    if 'imu' in log:
        r = lin(log['imu'], 'gyro', tg)[:, 2]
    else:
        r = lin(od, 'ang', tg)[:, 2]
    return dict(u=l_[:, 0], v=l_[:, 1], r=r)


def collect(files, veh, tag, seed=1, sim_odom=False):
    """Hold statistics of real and replayed traces over every window of the given logs. ``sim_odom``: the replay's
    statistics from its own simulated log (team odometry matched to the bags, ``owner_boat(odom_matched=True)``; u, v
    from the odometry twist and r from the gyro, as the real traces) instead of truth."""
    from hydroid.log import Log
    pairs = []
    for f in files:
        log = Log.load(CACHE / f)
        if 'body' not in log:
            print(f'{f}: no body-effort stream, skipped')
            continue
        for wi, (t0, t1) in enumerate(windows(log)):
            t = time.time()
            if sim_odom:
                from world import logs as WL
                tg, _, g, _ = replay(log, t0, t1, veh, seed=seed + wi, make_log=True,
                                     suite=WL.owner_boat(optical=False, odom_matched=True))
                sim = real_traces(g, tg)
            else:
                tg, sim, _, _ = replay(log, t0, t1, veh, seed=seed + wi)
            e = zoh(log['body'], 'e', tg)
            rs = hold_stats(tg, e, real_traces(log, tg))
            ss = hold_stats(tg, e, sim)
            for a, b in zip(rs, ss):
                pairs.append((a, b))
            print(f'{f} window {wi} {t1 - t0:.0f} s: {len(rs)} holds ({time.time() - t:.0f} s)', flush=True)
    return pairs


def _bin(level, edges=(0.1, 0.2, 0.35, 0.55, 0.7, 0.8)):
    a = abs(level)
    for e in edges:
        if a <= e:
            return e
    return 1.0


def summarise(pairs, label):
    """Markdown rows: per kind and effort bin, median real vs sim of each statistic and the ratio sim/real."""
    L = [f'### {label}', '', '| statistic | kind | effort bin | n | real (median) | sim (median) | sim/real |',
         '|---|---|---|---|---|---|---|']
    groups = {}
    for a, b in pairs:
        if a['kind'] == 'mixed':
            continue
        key = (a['kind'], np.sign(a['level']), _bin(a['level']))
        groups.setdefault(key, []).append((a, b))
    stats = (('surge', 'u_end', 'end-of-hold u (m/s)'), ('surge', 'du_1s', 'u gain in first 1 s (m/s)'),
             ('surge', 't_half_u', 'coast-down u half time (s)'), ('surge', 's_end', 'end-of-hold speed |V| (m/s)'),
             ('surge', 'ds_1s', '|V| gain in first 1 s (m/s)'),
             ('surge', 't_half_s', 'coast-down |V| half time (s)'), ('sway', 's_end', 'end-of-hold speed |V| (m/s)'),
             ('yaw', 'r_end', 'end-of-hold r (rad/s)'),
             ('yaw', 'dr_1s', 'r gain in first 1 s (rad/s)'), ('yaw', 't63_r', 'yaw turn-up t63 (s)'),
             ('yaw', 't_half_r', 'yaw coast-down half time (s)'), ('yaw', 'v_end', 'sway speed at end of yaw hold'),
             ('yaw', 'u_end', 'surge speed at end of yaw hold'), ('sway', 'v_end', 'end-of-hold v (m/s)'))
    rows = []
    for kind, key, name in stats:
        for (k, sg, bn), g in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
            if k != kind:
                continue
            ra = np.array([a.get(key, np.nan) for a, _ in g], float)
            sa = np.array([b.get(key, np.nan) for _, b in g], float)
            ok = np.isfinite(ra) & np.isfinite(sa)
            if key == 'du_1s':
                ok &= np.array([abs(a['u0']) < 0.1 for a, _ in g])
            if key == 'ds_1s':
                ok &= np.array([a['s0'] < 0.1 for a, _ in g])
            if key == 'dr_1s':
                ok &= np.array([abs(a['r0']) < 0.1 for a, _ in g])
            if ok.sum() == 0:
                continue
            mr, ms = float(np.median(ra[ok])), float(np.median(sa[ok]))
            ratio = ms / mr if abs(mr) > 1e-6 else np.nan
            lab = f'{"+" if sg > 0 else "-"}{bn:g}'
            L.append(f'| {name} | {kind} | {lab} | {int(ok.sum())} | {mr:+.3f} | {ms:+.3f} | {ratio:.2f} |')
            rows.append(dict(stat=key, kind=kind, bin=lab, n=int(ok.sum()), real=mr, sim=ms, ratio=ratio))
    return L, rows


# ============================================================================================ noise spectra
def rest_spans(log, min_s=5.0):
    """[(t0, t1)] spans with every thruster command 0 for >= min_s (inside the log's windows)."""
    th = log['thrusters']
    idle = np.abs(th['a']).max(axis=1) < 1e-3
    out = []
    i = 0
    while i < len(idle):
        if idle[i]:
            j = i
            while j + 1 < len(idle) and idle[j + 1]:
                j += 1
            if th.t[j] - th.t[i] >= min_s:
                out.append((th.t[i] + 1.0, th.t[j]))
            i = j + 1
        else:
            i += 1
    return out


def psd_level(t, y, band=(2.0, 10.0), fs=50.0):
    """Mean one-sided PSD in ``band`` (units^2/Hz) by Welch over a uniformly resampled signal."""
    from scipy.signal import welch
    if len(t) < 64:
        return np.nan
    tu = np.arange(t[0], t[-1], 1.0 / fs)
    yu = np.interp(tu, t, y)
    f, P = welch(yu - yu.mean(), fs=fs, nperseg=min(256, len(yu)))
    m = (f >= band[0]) & (f <= band[1])
    return float(np.mean(P[m]))


def noise_table(log, slog, label):
    """PSD levels (2-10 Hz) of IMU gyro z, acc x/y and odom twist u/v/r at rest, real vs sim."""
    out = {}
    for name, g in (('real', log), ('sim', slog)):
        spans = rest_spans(g) if name == 'real' else [(g['odom'].t[0] + 2.0, g['odom'].t[-1])]
        acc = {}
        for (a, b) in spans:
            for st, f, j, key in (('imu', 'gyro', 2, 'gyro_z'), ('imu', 'acc', 0, 'acc_x'), ('imu', 'acc', 1, 'acc_y'),
                                  ('odom', 'lin', 0, 'odom_u'), ('odom', 'lin', 1, 'odom_v'),
                                  ('odom', 'ang', 2, 'odom_r')):
                s = g[st]
                k = (s.t >= a) & (s.t <= b)
                if k.sum() < 64:
                    continue
                acc.setdefault(key, []).append(psd_level(s.t[k], np.asarray(s[f], float)[k, j]))
        out[name] = {k: float(np.nanmedian(v)) for k, v in acc.items()}
        out[name + '_spans'] = len(spans)
    L = [f'### {label}: noise at rest (median PSD 2-10 Hz; real spans {out["real_spans"]})', '',
         '| signal | real | sim | sim/real |', '|---|---|---|---|']
    for k in ('gyro_z', 'acc_x', 'acc_y', 'odom_u', 'odom_v', 'odom_r'):
        r_, s_ = out['real'].get(k, np.nan), out['sim'].get(k, np.nan)
        L.append(f'| {k} | {r_:.2e} | {s_:.2e} | {s_ / r_ if r_ else np.nan:.2f} |')
    return L, out


def sim_rest_log(seed=3, T=120.0, wind=0.0):
    from world import logs as WL, plant as WP, pool as WPO, vehicles as WV
    veh = WV.load('owner_cat')
    env = WPO.Env(wind_mean=wind, wind_gust_sd=0.3 * wind) if wind > 0 else None
    pl = WP.Plant(veh, lake(), env=env, seed=seed, pos=(200.0, 200.0, -0.17))
    cmds = []
    for i in range(int(T / DT)):
        pl.step(np.full(4, 1500), DT)
        cmds.append(dict(t=i * DT, pwm=np.full(4, 1500)))
    return WL.make_log(pl.truth(), cmds, WL.owner_boat(optical=False), seed=seed)


# ============================================================================================ 11-28 thruster check
def check_split(log, spec, label, flow=True, rows=None):
    """hydroid.check.thrusters on all samples, slow (|u| < 0.35 m/s) and fast (|u| > 0.6 m/s) stretches."""
    from hydroid.check import columns as CO, hypotheses as HY, signals as SG
    sig = SG.build(log, spec)
    u = sig.nu[:, 0]
    out = {}
    for nm, m in (('all', None), ('slow', np.abs(u) < 0.35), ('fast', np.abs(u) > 0.6)):
        n = int(sig.valid.sum() if m is None else (sig.valid & m).sum())
        try:
            fit = CO.fit_columns(sig=sig, spec=spec, mask=m, profile_flow=flow)
            res = HY.test(fit, spec)
            out[nm] = dict(n=n, verdicts=[v.verdict for v in res.verdicts],
                           gains=[round(float(v.gain), 2) for v in res.verdicts],
                           inflow=[float(x) for x in np.atleast_1d(fit.inflow)])
        except Exception as e:
            out[nm] = dict(n=n, error=f'{type(e).__name__}: {e}')
        vs = ' '.join(f'{nmv}:{v}({g:.2f})' for nmv, v, g in zip(('FL', 'FR', 'RR', 'RL'), out[nm].get('verdicts', []),
                                                                 out[nm].get('gains', [])))
        print(f'{label:34s} {nm:5s} n={n:6d} {vs or out[nm].get("error")}', flush=True)
        if rows is not None:
            rows.append(dict(label=label, split=nm, flow=flow, **out[nm]))
    return out


def heading_error(log, deg):
    """The odometry as a stack with a heading error of ``deg`` (reported yaw = true - deg; positions unchanged, as a
    GNSS-fused EKF; the body-frame twist is the true velocity rotated by +deg): the GPS course then reads ``deg``
    clockwise of the reported heading."""
    from hydroid.log import Log, Stream
    d = np.radians(deg)
    od = log['odom']
    rpy = np.array(od['rpy'], float)
    rpy[:, 2] = rpy[:, 2] - d
    l_ = np.array(od['lin'], float)
    c, s = np.cos(d), np.sin(d)
    l2 = l_.copy()
    l2[:, 0] = c * l_[:, 0] - s * l_[:, 1]
    l2[:, 1] = s * l_[:, 0] + c * l_[:, 1]
    data = dict(od.data)
    data['rpy'], data['lin'] = rpy, l2
    st = dict(log.streams)
    st['odom'] = Stream(od.t, data)
    return Log(dict(log.meta), st)


def sim_logs(log, veh, seed=1, suite=None):
    """Replay every window of a real log through the world and concatenate the simulated logs on one clock
    (``suite``: a callable returning the sensor suite per window, default owner_boat(optical=False))."""
    from lab.data import owner_boat as OB
    parts = []
    for wi, (t0, t1) in enumerate(windows(log)):
        _, _, g, _ = replay(log, t0, t1, veh, seed=seed + wi, make_log=True, suite=suite() if suite else None)
        parts.append(g)
    return OB.concat(parts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p1 = sub.add_parser('stats')
    p1.add_argument('--tag', default='base')
    p1.add_argument('--files', default=','.join(PRE))
    p1.add_argument('--indep', default=None, help='world/indep.py knobs for the replay plant (e.g. thruster)')
    p1.add_argument('--sim-odom', action='store_true', help='sim statistics from its simulated odometry (matched EKF)')
    p2 = sub.add_parser('check28')
    p2.add_argument('--files', default=','.join(D28))
    p2.add_argument('--no-flow', action='store_true')
    p3 = sub.add_parser('noise')
    for q in (p1, p2):
        q.add_argument('--j0r', type=float, default=None, help='override reverse-rotation J0 on every thruster')
        q.add_argument('--j0', type=float, default=None, help='override forward J0 on every thruster')
    a = ap.parse_args(argv)
    from hydroid.log import Log
    from world import indep as IND, vehicles as WV
    veh = WV.load('owner_cat')
    if getattr(a, 'j0r', None) is not None or getattr(a, 'j0', None) is not None:
        import dataclasses
        veh = dataclasses.replace(veh, thrusters=[dataclasses.replace(
            t, J0r=a.j0r if a.j0r is not None else t.J0r, J0=a.j0 if a.j0 is not None else t.J0)
            for t in veh.thrusters])
    if a.cmd == 'stats':
        if a.indep:
            veh = IND.apply(veh, a.indep)
        pairs = collect(a.files.split(','), veh, a.tag, sim_odom=a.sim_odom)
        L, rows = summarise(pairs, f'{a.files} (world owner_cat{" indep " + a.indep if a.indep else ""})')
        out = CACHE / 'sim2real'
        out.mkdir(parents=True, exist_ok=True)
        (out / f'stats_{a.tag}.json').write_text(json.dumps(rows, indent=1))
        (ROOT / f'results/boat_sim2real_{a.tag}.md').write_text('\n'.join(L) + '\n')
        print('\n'.join(L))
    elif a.cmd == 'noise':
        log = Log.load(CACHE / PRE[0])
        L, _ = noise_table(log, sim_rest_log(), 'owner boat 11-24/25 vs world owner_cat (calm)')
        L2, _ = noise_table(log, sim_rest_log(wind=3.0), 'same, world with 3 m/s wind')
        (ROOT / 'results/boat_sim2real_noise.md').write_text('\n'.join(L + [''] + L2) + '\n')
        print('\n'.join(L + [''] + L2))
    else:
        from lab.data import boat_bags as BB
        sp = BB.spec(10104)
        rows = []
        flow = not a.no_flow
        for f in a.files.split(','):
            log = Log.load(CACHE / f)
            check_split(log, sp, f'real {f}', flow, rows)
            for lab, v in (('fossen', veh), ('indep thruster', IND.apply(veh, 'thruster')),
                           ('indep all', IND.apply(veh, 'all'))):
                g = sim_logs(log, v)
                check_split(g, sp, f'sim {lab}', flow, rows)
                if lab == 'fossen':
                    check_split(heading_error(g, 36.0), sp, 'sim fossen + 36 deg heading error', flow, rows)
                    from world import logs as WL
                    for sd in (1, 11, 21):
                        g2 = sim_logs(log, v, seed=sd, suite=lambda: WL.owner_boat(optical=False, odom_matched=True))
                        check_split(g2, sp, f'sim fossen, bag-matched EKF, seed {sd}', flow, rows)
                        g3 = sim_logs(log, v, seed=sd, suite=lambda: WL.owner_boat(optical=False, odom_matched=True,
                                                                                 heading_fault=True))
                        check_split(g3, sp, f'sim fossen, bag-matched EKF + heading fault, seed {sd}', flow, rows)
        out = CACHE / 'sim2real'
        out.mkdir(parents=True, exist_ok=True)
        tag = '' if a.j0r is None else f'_j0r{a.j0r:g}'
        (out / f'check28_flow{int(flow)}{tag}.json').write_text(json.dumps(rows, indent=1, default=float))


if __name__ == '__main__':
    main()
