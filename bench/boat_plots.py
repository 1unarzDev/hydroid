"""Trace plots of the worst held-out boat trials (local only: ~/.cache/hydroid-runs/2026-12/boat/plots/).

    .venv/bin/python -m bench.boat_plots [--n 3] [--metric pos_err_m] [--horizon 10] [--anchor cmd] [--model fit]
"""
from __future__ import annotations

import argparse
import csv
import pickle

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from bench import boat_heldout as H, boat_scoring as S  # noqa: E402
from lab.data import owner_boat as B  # noqa: E402

COL = {'fit': '#1f77b4', 'fit_cfg': '#17becf', 'nominal': '#ff7f0e', 'zero': '#7f7f7f', 'const_vel': '#2ca02c'}


def worst(n, metric, horizon, anchor, model):
    with open(H.CACHE / 'per_trial.csv') as fh:
        rows = [r for r in csv.DictReader(fh) if r['session'] in H.TEST_SESSIONS and r['model'] == model
                and r['anchor'] == anchor and float(r['horizon']) == horizon and r[metric] not in ('', 'nan')]
    out = []
    for p in sorted({r['portion'] for r in rows}):
        rs = sorted((r for r in rows if r['portion'] == p), key=lambda r: -float(r[metric]))
        out += rs[:n]
    return out


def plot(session, trial_id, fitres, anchor, tag=''):
    tr = B.load_trial(session, trial_id)
    lg, truth = tr.log, tr.truth
    ms = H.models_for(fitres, lg.meta['config_id'])
    t0 = S.anchor_times(lg, truth, anchor)
    pose0, nu0 = S.initial_state(lg, truth, t0)
    th, od = lg['thrusters'], lg['odom']
    T = min(30.0, truth.t[-1] - t0)
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    v = truth['valid']
    m = (truth.t >= t0) & (truth.t <= t0 + T)
    ax[0, 0].plot(truth['pos'][m & v, 1], truth['pos'][m & v, 0], 'k.', ms=2, label='TRUTH valid')
    ax[0, 0].plot(truth['pos'][m & ~v, 1], truth['pos'][m & ~v, 0], 'r.', ms=2, label='TRUTH invalid')
    mo = (od.t >= t0) & (od.t <= t0 + T)
    ax[0, 0].plot(od['pos'][mo, 1], od['pos'][mo, 0], 'm-', lw=0.8, label='ODL')
    for mdl in ms:
        t, pose, nu = mdl.run(th.t, th['a'], t0, pose0, nu0, t0 + T)
        c = COL[mdl.name]
        ax[0, 0].plot(pose[:, 1], pose[:, 0], '-', color=c, label=mdl.name)
        for h in S.HORIZONS:
            k = np.searchsorted(t, t0 + h)
            if k < len(t):
                ax[0, 0].plot(pose[k, 1], pose[k, 0], 'o', color=c, ms=4)
        ax[0, 1].plot(t - t0, np.degrees(S.wrap(pose[:, 2] - np.interp(t, truth.t, truth['yaw']))), color=c,
                      label=mdl.name)
        for j, lab in enumerate(('u m/s', 'v m/s', 'r rad/s')):
            ax[1, j].plot(t - t0, nu[:, j], color=c, label=mdl.name)
    for j, f in enumerate((od['lin'][:, 0], od['lin'][:, 1], od['ang'][:, 2])):
        ax[1, j].plot(od.t[mo] - t0, f[mo], 'k-', lw=1.2, label='ODL')
        ax[1, j].set_title(('u (FRD) m/s', 'v (FRD) m/s', 'r (FRD) rad/s')[j])
        ax[1, j].set_ylim(np.nanmin(f[mo]) - 0.3, np.nanmax(f[mo]) + 0.3)
    mt = (th.t >= t0 - 1) & (th.t <= t0 + T)
    for j in range(4):
        ax[0, 2].plot(th.t[mt] - t0, th['pwm_us'][mt, j], lw=0.8, label=B.THRUSTERS[j])
    ax[0, 2].set_title('PWMA us')
    ax[0, 2].legend(fontsize=7)
    ax[0, 0].set_aspect('equal', 'datalim')
    ax[0, 0].set_xlabel('east m')
    ax[0, 0].set_ylabel('north m')
    ax[0, 0].legend(fontsize=7)
    ax[0, 1].set_title('heading error vs TRUTH (deg)')
    ax[0, 1].set_ylim(-90, 90)
    ax[1, 0].legend(fontsize=7)
    info = tr.info
    fig.suptitle(f'{trial_id} {info["portion"]} anchor={anchor} axis={lg.meta.get("axis")} amp_us='
                 f'{lg.meta.get("amp_us")} derate={info.get("derate_fl_1")} inj_delay={info.get("injected_delay_s")} '
                 f'outcome={info.get("outcome_code")} {tag}')
    fig.tight_layout()
    out = H.CACHE / 'plots' / f'{trial_id}_{anchor}.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=80)
    plt.close(fig)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=2)
    ap.add_argument('--metric', default='pos_err_m')
    ap.add_argument('--horizon', type=float, default=10.0)
    ap.add_argument('--anchor', default='cmd')
    ap.add_argument('--model', default='fit')
    ap.add_argument('--trial', nargs='*', default=[])
    a = ap.parse_args(argv)
    fitres = {}
    for k in ['pooled'] + [f'cfg{c}' for c in (10101, 10102, 10103, 10104)]:
        with open(H.CACHE / f'fit_{k}.pkl', 'rb') as fh:
            fitres[k] = pickle.load(fh)
    todo = [(r['session'], r['trial_id'], f'{a.metric}@{a.horizon:g}s={float(r[a.metric]):.2f}')
            for r in worst(a.n, a.metric, a.horizon, a.anchor, a.model)]
    todo += [('_'.join(t.split('_')[:2]), t, '') for t in a.trial]
    for s, t, tag in todo:
        print(plot(s, t, fitres, a.anchor, tag))


if __name__ == '__main__':
    main()
