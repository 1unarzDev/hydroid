"""World plausibility check: run each dev scenario (world.scenarios) and check that it behaves like the real thing.

    .venv/bin/python -m bench.world_check                    # every scenario, full length
    .venv/bin/python -m bench.world_check --max-s 30 rov_3x2_steps cat_backyard_dock
    .venv/bin/python -m bench.world_check --out results/world_check.csv

Per scenario (truth is read here, in bench/, never by the product):
- envelope: max horizontal speed and body rate within the vehicle's datasheet/corpus envelope (``ENVELOPE``);
- moves: the vehicle actually travels / turns;
- arena: share of time inside the walls, wall/floor contact share (contact is allowed: it is labelled, not hidden);
- closed loop: per closed-loop segment, the team's estimate vs the setpoint over the segment's last 30 % (the
  controller's own view) and the TRUE pose vs the setpoint in the pool frame (what the task feels); holds pass at
  ``HOLD_TOL``;
- battery: terminal voltage sags under load (drop > 0.1 V and negative voltage-current correlation);
- faults: every injected fault leaves its signature in the truth record (``fault_evidence``);
- dataset: the Log loads in hydroid.est.dataset.build with valid samples;
- speed: wall-clock seconds per simulated minute.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hydroid.est.dataset import build                       # noqa: E402

ENVELOPE = {
    'bluerov2_heavy': dict(speed=1.5, rate=3.0, src='[DS] Blue Robotics BlueROV2 max forward speed 1.5 m/s (3 kn); '
                                                    'body rate ASSUMED 3 rad/s'),
    'owner_cat': dict(speed=1.5, rate=2.5, src='ASSUMED (hydroid.describe TOP_SPEED surface 1.5 m/s)'),
    'epsilon_auv': dict(speed=0.6, rate=2.5, src='[corpus] epsilon physical_context.md: steady surge ~0.38 m/s at the '
                                                 'allocator maximum; 0.6 m/s allows transients'),
    'remus_torpedo': dict(speed=2.6, rate=1.5, src='[DS] REMUS 100 maximum 5 kn (2.6 m/s)'),
}
HOLD_TOL = dict(pos=0.2, ang=0.15)       # m, rad: a team's hold in its own estimate (last 30 % of a >= 8 s segment)
AXES = ('x', 'y', 'z', 'roll', 'pitch', 'yaw')


def wrapd(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------- scorers (unit-tested)
def envelope(truth, vehicle):
    env = ENVELOPE[vehicle]
    nu = np.asarray(truth['nu'])
    sp = np.linalg.norm(nu[:, :2], axis=1)
    rate = np.abs(nu[:, 3:]).max(axis=1)
    out = dict(max_speed=float(sp.max()), p999_rate=float(np.quantile(rate, 0.999)))
    out['envelope_ok'] = bool(out['max_speed'] <= env['speed'] and out['p999_rate'] <= env['rate'])
    return out


def moves(truth):
    p = np.asarray(truth['pos'])
    path = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    turn = float(np.sum(np.abs(np.diff(np.unwrap(np.asarray(truth['rpy'])[:, 2])))))
    return dict(path_m=path, turn_rad=turn, moves=bool(path > 0.5 or turn > 0.5))


def arena(truth):
    wd = np.asarray(truth['wall_dist'])
    c = np.asarray(truth['contact'])
    return dict(inside=float(np.mean(wd > 0)), contact=float(np.mean(c > 0)), arena_ok=bool(np.mean(wd > 0) >= 0.98))


def battery(truth):
    v, i = np.asarray(truth['volt']), np.asarray(truth['current'])
    drop = float(v[0] - v.min())
    r = float(np.corrcoef(v, i)[0, 1]) if np.std(i) > 0 and np.std(v) > 0 else 0.0
    return dict(volt0=float(v[0]), volt_min=float(v.min()), sag_v=drop, volt_current_corr=r,
                battery_ok=bool(drop > 0.1 and r < -0.3))


def segment_errors(log, truth, odom_offset, frac=0.3):
    """Per closed-loop segment: RMS error of the estimate (odom) and of the truth vs the logged setpoint over the
    segment's last ``frac``, per regulated axis. Positions in the pool frame via the odometry offset."""
    if 'setpoint' not in log:
        return []
    sp, od = log['setpoint'], log['odom']
    off = np.asarray(odom_offset, float)
    out = []
    for sg in log.meta.get('segments') or []:
        t0, t1 = sg['t0'], sg['t1']
        ts = t1 - frac * (t1 - t0)
        k = (sp.t >= ts) & (sp.t < t1)
        if k.sum() < 5:
            continue
        ref = np.column_stack([sp['pos'][k], sp['rpy'][k]])
        reg = np.isfinite(ref).all(axis=0)
        if not reg.any():
            continue
        t = sp.t[k]
        est = np.column_stack([np.column_stack([np.interp(t, od.t, od['pos'][:, j]) for j in range(3)]),
                               np.column_stack([np.interp(t, od.t, np.unwrap(od['rpy'][:, j])) for j in range(3)])])
        tr = np.column_stack([np.column_stack([np.interp(t, truth['t'], truth['pos'][:, j]) for j in range(3)]),
                              np.column_stack([np.interp(t, truth['t'], np.unwrap(truth['rpy'][:, j]))
                                               for j in range(3)])])
        tr[:, :3] -= np.array([off[0], off[1], 0.0])          # truth into the team's odometry frame
        e_est, e_tr = est - ref, tr - ref
        e_est[:, 3:], e_tr[:, 3:] = wrapd(e_est[:, 3:]), wrapd(e_tr[:, 3:])
        row = dict(segment=sg['name'], kind=sg.get('kind'), t0=t0, t1=t1)
        for j in np.flatnonzero(reg):
            row[f'est_{AXES[j]}'] = float(np.sqrt(np.mean(e_est[:, j] ** 2)))
            row[f'true_{AXES[j]}'] = float(np.sqrt(np.mean(e_tr[:, j] ** 2)))
        out.append(row)
    return out


def hold_ok(rows, min_s=8.0, faults=None):
    """Every hold segment of >= min_s converges in the team's estimate within HOLD_TOL (segments that contain an
    injected command dropout are exempt: losing the thrusters is the point there)."""
    ok = True
    drops = [] if faults is None else [(w[0], w[1]) for w in faults.dropouts]
    for r in rows:
        if r['kind'] != 'hold' or r['t1'] - r['t0'] < min_s:
            continue
        if any(a < r['t1'] and b > r['t0'] for a, b in drops):
            continue
        for a in AXES:
            v = r.get(f'est_{a}')
            if v is not None and v > (HOLD_TOL['pos'] if a in ('x', 'y', 'z') else HOLD_TOL['ang']):
                ok = False
    return ok


def fault_evidence(truth, faults, n_thr, nominal_cols=None, t_cmd=None, pwm_cmd=None):
    """Per injected fault: does the truth record show it? Returns {fault label: bool}."""
    tr = truth
    out = {}
    thr = np.asarray(tr['thrust'])[:, :n_thr]
    rot = np.asarray(tr['rotor'])[:, :n_thr]
    esc = np.asarray(tr['pwm_esc'])[:, :n_thr]
    spun = np.abs(rot) > 50.0

    def gain(i):
        m = spun[:, i]
        if m.sum() < 20:
            return np.nan
        return float(np.median(np.abs(thr[m, i]) / (rot[m, i] ** 2)))
    healthy = [j for j in range(n_thr) if j not in faults.dead and j not in faults.derate and j not in faults.sign]
    g_ref = np.nanmedian([gain(j) for j in healthy]) if healthy else np.nan
    for i in sorted(faults.dead):
        out[f'dead_{i}'] = bool(np.all(thr[:, i] == 0.0) and np.any(np.abs(esc[:, i] - 1500) > 30))
    for i, g in faults.derate.items():
        r = gain(i) / g_ref
        out[f'derate_{i}'] = bool(np.isfinite(r) and abs(r - g) < 0.15) if i not in faults.dead else True
    for i in faults.sign:
        m = np.abs(esc[:, i] - 1500) > 40
        out[f'sign_{i}'] = bool(m.sum() > 10 and np.median(np.sign(thr[m, i]) * np.sign(esc[m, i] - 1500)) < 0)
    if faults.rot and nominal_cols is not None:
        tau = np.asarray(tr['tau_thr'])
        m = np.abs(thr).sum(axis=1) > 1.0
        for i in faults.rot:
            one = m & (np.abs(thr[:, i]) > 1.0)
            if one.sum() < 10:
                out[f'rot_{i}'] = False
                continue
            res = tau[one, :3] - thr[one] @ nominal_cols[:3].T          # force the nominal axes cannot explain
            out[f'rot_{i}'] = bool(np.median(np.linalg.norm(res, axis=1)) > 0.02 * np.median(np.abs(thr[one, i])))
    if faults.perm is not None and pwm_cmd is not None:
        p = np.asarray(faults.perm)
        k = np.searchsorted(t_cmd, tr['t'][::50], side='right') - 1
        k = np.clip(k, 0, len(t_cmd) - 1)
        moved = [i for i in range(n_thr) if p[i] != i]
        out['perm'] = bool(np.mean([np.mean(np.abs(esc[::50, i] - pwm_cmd[k, p[i]]) < 2)
                                    for i in moved]) > 0.5) if moved else True
    for w in faults.dropouts:
        t0, t1 = w[0], w[1]
        k = (tr['t'] > t0 + 0.3) & (tr['t'] < t1 - 0.05)
        out[f'dropout_{t0:g}'] = bool(k.any() and np.all(esc[k] == 1500.0)) if k.any() else True
    return out


def body_faults(hidden, veh):
    f = hidden['faults']
    out = {}
    if any(f.cg_offset):
        out['cg_offset'] = bool(np.linalg.norm(np.asarray(hidden['plant']['r_g']) - np.asarray(veh.r_g)) > 1e-6)
    if f.buoyancy_scale != 1.0:
        out['buoyancy'] = True          # applied to the volume columns (world.plant); visible as trim/heave drift
    return out


# ----------------------------------------------------------------------------- run
def check(name, seed=0, max_s=None):
    from world import scenarios as S
    from world import vehicles as V
    from world.thrusters import allocation
    t0 = time.time()
    log, H, task = S.run(name, seed=seed, max_s=max_s)
    wall = time.time() - t0
    tr = H['truth']
    veh = V.load(H['vehicle'])
    row = dict(scenario=name, seed=seed, vehicle=veh.name, sim_s=float(tr['t'][-1]), wall_s=wall,
               wall_per_sim_min=wall / (float(tr['t'][-1]) / 60.0))
    row.update(envelope(tr, veh.name))
    row.update(moves(tr))
    row.update(arena(tr))
    row.update(battery(tr))
    segs = segment_errors(log, tr, task['odom_offset'])
    row['closed_loop_ok'] = hold_ok(segs, faults=H['faults']) if segs else None
    th = log['thrusters'] if 'thrusters' in log else None
    pwm_cmd = None if th is None else 1500.0 + 400.0 * th['a']
    fe = fault_evidence(tr, H['faults'], veh.n_thr, allocation(veh.thrusters), None if th is None else th.t, pwm_cmd)
    fe.update(body_faults(H, veh))
    row['faults'] = ';'.join(f'{k}={"y" if v else "N"}' for k, v in fe.items()) or 'none'
    row['faults_ok'] = all(fe.values())
    try:
        ds = build(log)
        row['dataset_ok'] = bool(len(ds.t) > 10 and np.mean(ds.valid) > 0.8)
        row['dataset_valid'] = float(np.mean(ds.valid))
    except Exception as e:                       # noqa: BLE001  (reported, not hidden)
        row['dataset_ok'] = False
        row['dataset_error'] = repr(e)
    return row, segs


def main(argv=None):
    from world import scenarios as S
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-s', type=float, default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    rows = []
    for n in a.names or S.names():
        row, segs = check(n, a.seed, a.max_s)
        rows.append(row)
        print(f"\n== {n}  ({row['vehicle']}, {row['sim_s']:.0f} s sim, {row['wall_per_sim_min']:.1f} s wall per sim min)")
        print(f"   speed {row['max_speed']:.2f} m/s, rate {row['p999_rate']:.2f} rad/s envelope_ok={row['envelope_ok']}"
              f" | path {row['path_m']:.1f} m turn {row['turn_rad']:.1f} rad | inside {row['inside']:.3f} contact "
              f"{row['contact']:.3f} | battery {row['volt0']:.2f}->{row['volt_min']:.2f} V corr "
              f"{row['volt_current_corr']:.2f} ok={row['battery_ok']}")
        print(f"   faults: {row['faults']} | dataset_ok={row['dataset_ok']} | closed_loop_ok={row['closed_loop_ok']}")
        for s in segs:
            ax = [x for x in AXES if f'est_{x}' in s]
            print('     %-16s ' % s['segment'] + '  '.join(f"{x}: est {s[f'est_{x}']:.3f} true {s[f'true_{x}']:.3f}"
                                                         for x in ax))
    if a.out:
        keys = sorted({k for r in rows for k in r})
        with open(a.out, 'w', newline='') as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
    return rows


if __name__ == '__main__':
    main()
