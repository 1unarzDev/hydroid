"""MBARI Long-Range AUV (LRAUV) fleet mission logs: https://dods.mbari.org/data/lrauv/<vehicle>/missionlogs/<year>/...
Licence basis: MBARI terms; research/non-commercial use, owner's judgment 12-06 (no licence attribute in the files;
mbari.org/legal allows non-commercial educational use). Vehicles: Tethys-class LRAUVs (2.3 m, 0.31 m diameter,
~110-120 kg; Hobson et al., "Tethys-class long range AUVs", IEEE/OES AUV 2012), one propeller, rudder and elevator,
a moving mass (pitch trim) and a variable-buoyancy engine. Vehicles differ in payload (and so mass, length and trim).

``extract`` (box side; h5py in a separate venv; reads only) turns one main ``<start>_<end>.nc4`` into a compact npz:
  prop      ThrusterHE/platform_propeller_rotation_rate (rad/s, measured), SpeedControl/propOmegaAction (command)
  rudder    RudderServo/platform_rudder_angle (rad, measured), HorizontalControl/rudderAngleCmd
  elevator  ElevatorServo/platform_elevator_angle (rad, measured), VerticalControl/elevatorAngleCmd
  mass      MassServo/platform_mass_position (m), VerticalControl/massPositionCmd
  buoy      BuoyancyServo/platform_buoyancy_position (cc), VerticalControl/buoyancyCmd
  ahrs      AHRS_M2 roll, pitch, platform_orientation (heading) (~2-3 Hz; the angular-rate array is empty)
  depth     Depth_Keller/depth (m)
  stw       SpeedCalculator/platform_speed_wrt_sea_water (m/s; derived from the propeller rate by the vehicle)
  dr        DeadReckonUsingMultipleVelocitySources latitude, longitude (deg)
  dvl       RDI_Pathfinder or Rowe_600 velocity wrt ground (3,), when fitted
  gps       NAL9602 fixes (surface only)
Actuator channels are logged on change, so the hold (zero-order) interpolation is the right reading.
Log (``load``): odom from dead-reckoned position (local NED about the first fix), AHRS attitude, depth; lin =
(speed through water, 0, depth rate) (the DVL often loses bottom lock, so it is a separate 'dvl' stream); ang
differentiated from the AHRS angles (no gyro). Not external truth. Logs without a measured propeller rate use the
commanded rate (meta notes say which); logs without heading or depth are skipped (``sessions``).
thrusters a = prop rate / PROP_REF (ASSUMED); surfaces a = (rudder, elevator) measured (rad).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from hydroid.actuate.surface import Surface
from hydroid.log import Log, Stream

from . import extspec as X

ROOT = Path(os.environ.get('HYDROID_EXT', '/data/hydroid/ext')) / 'mbari_lrauv'
PROP_REF = 60.0       # rad/s; ASSUMED full-scale propeller speed (typ. cruise 1 m/s ~ 30-40 rad/s); checked in summary
VARS = {
    'prop': 'ThrusterHE/platform_propeller_rotation_rate', 'prop_cmd': 'SpeedControl/propOmegaAction',
    'speed_cmd': 'SpeedControl/speedCmd',
    'rudder': 'RudderServo/platform_rudder_angle', 'rudder_cmd': 'HorizontalControl/rudderAngleCmd',
    'elevator': 'ElevatorServo/platform_elevator_angle', 'elevator_cmd': 'VerticalControl/elevatorAngleCmd',
    'mass': 'MassServo/platform_mass_position', 'mass_cmd': 'VerticalControl/massPositionCmd',
    'buoy': 'BuoyancyServo/platform_buoyancy_position', 'buoy_cmd': 'VerticalControl/buoyancyCmd',
    'roll': 'AHRS_M2/platform_roll_angle', 'pitch': 'AHRS_M2/platform_pitch_angle',
    'heading': 'AHRS_M2/platform_orientation', 'depth': 'Depth_Keller/depth',
    'stw': 'SpeedCalculator/platform_speed_wrt_sea_water',
    'lat': 'DeadReckonUsingMultipleVelocitySources/latitude', 'lon': 'DeadReckonUsingMultipleVelocitySources/longitude',
    'gps_lat': 'NAL9602/latitude_fix', 'gps_lon': 'NAL9602/longitude_fix',
    'vmode': 'VerticalControl/verticalMode', 'hmode': 'HorizontalControl/horizontalMode',
}
DVL_GROUPS = ('RDI_Pathfinder', 'Rowe_600', 'DVL_micro')


def extract(path, out):
    import h5py
    arrs, info = {}, {}
    with h5py.File(path, 'r') as f:
        for k, v in VARS.items():
            if v in f and f[v].shape and f[v].shape[0] > 0 and v + '_time' in f:
                arrs[k] = np.asarray(f[v][...], float).reshape(f[v].shape[0], -1)[:, 0]
                arrs[k + '_t'] = np.asarray(f[v + '_time'][...], float)
        for g in DVL_GROUPS:
            v = f'{g}/platform_velocity_wrt_ground'
            if v in f and f[v].shape[0] > 0:
                arrs['dvl'] = np.asarray(f[v][...], float).reshape(f[v].shape[0], -1)[:, :3]
                arrs['dvl_t'] = np.asarray(f[v + '_time'][...], float)
                info['dvl'] = g
                break
        info['groups'] = sorted(k for k in f.keys())[:400]
    arrs['__info__'] = np.array(json.dumps(info))
    np.savez_compressed(out, **arrs)
    return {k: v.shape for k, v in arrs.items() if not k.startswith('__')}


# ============================================================================================= local side
VALIDATION_VEHICLES = ('triton', 'aku')   # held out whole: rule = the vehicles ranked 6th and 9th by 2023-26 logged hours (crawl metadata only, before any data look)


def index(root=None):
    p = Path(root or ROOT) / 'meta' / 'selected.tsv'
    if not p.exists():
        return []
    rows = [ln.rstrip('\n').split('\t') for ln in open(p)]
    hdr = rows[0]
    return [dict(zip(hdr, r)) for r in rows[1:]]


def sessions(root=None):
    """Logs with heading, depth and a propeller channel (cached in derived/_usable.json)."""
    d = Path(root or ROOT) / 'derived'
    cache = d / '_usable.json'
    names = sorted(p.stem for p in d.glob('*.npz'))
    if cache.exists():
        c = json.load(open(cache))
        if c.get('names') == names:
            return c['usable']
    usable = []
    for s in names:
        try:
            g = load(s, root)
            if g['odom'].t[-1] - g['odom'].t[0] > 60:
                usable.append(s)
        except (ValueError, KeyError, IndexError):
            continue
    json.dump(dict(names=names, usable=usable), open(cache, 'w'))
    return usable


def platform_of(session):
    return 'mbari:' + session.split('__', 1)[0]


def _hold(t, tv, v):
    i = np.clip(np.searchsorted(tv, t, side='right') - 1, 0, len(tv) - 1)
    out = v[i].astype(float)
    out[t < tv[0]] = np.nan
    return out


def load(session, root=None):
    z = dict(np.load(Path(root or ROOT) / 'derived' / f'{session}.npz', allow_pickle=False))
    info = json.loads(str(z.pop('__info__', '{}')))
    import datetime as _dt
    a, b = session.split('__', 1)[1].split('_')[:2]
    ep = lambda x: _dt.datetime.strptime(x, '%Y%m%d%H%M').replace(tzinfo=_dt.timezone.utc).timestamp()
    lo, hi = ep(a) - 120.0, ep(b) + 180.0                   # the file name's span: drops corrupt time stamps
    for k in [k for k in z if not k.endswith('_t') and k + '_t' in z]:      # clip, sort, drop repeats and NaN
        tt, v = z[k + '_t'], z[k]
        good = np.isfinite(tt) & (tt >= lo) & (tt <= hi) & (np.isfinite(v).all(1) if v.ndim > 1 else np.isfinite(v))
        tt, v = tt[good], v[good]
        o = np.argsort(tt, kind='stable')
        tt, v = tt[o], v[o]
        keep = np.r_[True, np.diff(tt) > 0] if len(tt) else np.zeros(0, bool)
        z[k + '_t'], z[k] = tt[keep], v[keep]
    prop_src = 'measured propeller rate'
    if not ('prop' in z and z['prop'].size > 1) and 'prop_cmd' in z:
        z['prop'], z['prop_t'] = z['prop_cmd'], z['prop_cmd_t']
        prop_src = 'COMMANDED propeller rate (propOmegaAction; no measured rate in this log)'
    vehicle = session.split('__', 1)[0]
    has = lambda k: k in z and z[k].size > 1
    if not (has('heading') and has('depth') and has('prop')):
        raise ValueError(f'{session}: missing heading/depth/prop')
    t = np.unique(z['heading_t'])
    t0 = t[0]
    rpy = np.column_stack([np.interp(t, z['roll_t'], z['roll']) if has('roll') else np.zeros(len(t)),
                           np.interp(t, z['pitch_t'], z['pitch']) if has('pitch') else np.zeros(len(t)),
                           X.interp_angles(t, z['heading_t'], z['heading'][:, None])[:, 0]])
    rpy[:, 2] = (rpy[:, 2] + np.pi) % (2 * np.pi) - np.pi
    depth = np.interp(t, z['depth_t'], z['depth'])
    if has('lat'):
        lat0, lon0 = z['lat'][0], z['lon'][0]
        n = (np.interp(t, z['lat_t'], z['lat']) - lat0) * 111132.9
        e = (np.interp(t, z['lon_t'], z['lon']) - lon0) * 111319.5 * np.cos(np.radians(lat0))
    else:
        n = e = np.zeros(len(t))
    pos = np.column_stack([n, e, depth])
    lin_dr, ang = X.pose_twist(t, pos, rpy, smooth_s=2.0)
    oks = np.isfinite(z['stw']) if has('stw') else np.zeros(0, bool)
    if oks.sum() > 1:
        lin = np.column_stack([np.interp(t, z['stw_t'][oks], z['stw'][oks]), np.zeros(len(t)), lin_dr[:, 2]])
        src = 'speed through water (propeller-derived) + 0 sway + depth rate'
    else:
        lin, src = lin_dr, 'differentiated dead-reckoned position'
    S = {'odom': Stream(t - t0, {'pos': pos, 'rpy': rpy, 'lin': lin, 'ang': ang})}
    tp = np.unique(z['prop_t'])
    S['thrusters'] = Stream(tp - t0, {'a': (_hold(tp, z['prop_t'], z['prop']) / PROP_REF)[:, None]})
    ts = np.unique(np.concatenate([z[k + '_t'] for k in ('rudder', 'elevator') if has(k)] or [tp]))
    S['surfaces'] = Stream(ts - t0, {'a': np.column_stack([
        _hold(ts, z[k + '_t'], z[k]) if has(k) else np.full(len(ts), np.nan) for k in ('rudder', 'elevator')])})
    for k, name in (('mass', 'mass'), ('buoy', 'buoyancy')):
        if has(k):
            S[name] = Stream(z[k + '_t'] - t0, {'x': z[k]})
    cmd = {k: (z[k + '_t'] - t0, z[k]) for k in ('prop_cmd', 'rudder_cmd', 'elevator_cmd', 'mass_cmd', 'buoy_cmd',
                                                 'speed_cmd') if has(k)}
    for k, (tt, v) in cmd.items():
        S[k] = Stream(tt, {'x': v})
    S['depth'] = Stream(z['depth_t'] - t0, {'z': z['depth']})
    if has('dvl'):
        S['dvl'] = Stream(z['dvl_t'] - t0, {'v': z['dvl']})
    if has('gps_lat'):
        S['gps'] = Stream(z['gps_lat_t'] - t0, {'lat': z['gps_lat'],
                                                'lon': np.interp(z['gps_lat_t'], z['gps_lon_t'], z['gps_lon'])})
    if has('vmode'):
        S['mode'] = Stream(z['vmode_t'] - t0, {'vertical': z['vmode']})
    meta = dict(dataset='mbari_lrauv', run=session, vehicle=vehicle, vehicle_key=f'mbari_{vehicle}',
                licence="MBARI terms; research/non-commercial use, owner's judgment 12-06",
                source='https://dods.mbari.org/data/lrauv/' + vehicle, t0_epoch=float(t0),
                truth='onboard dead reckoning + AHRS (GPS at the surface only): not external truth',
                frames=dict(body='FRD (LRAUV convention, ASSUMED)', world='local NED about the first DR fix'),
                notes=[f'odom.lin from {src}', f'thrusters from the {prop_src}', 'odom.ang differentiated from AHRS angles at ~2-3 Hz',
                       f'thrusters.a = propeller rate / {PROP_REF:g} rad/s (ASSUMED full scale)',
                       'surfaces.a = (rudder, elevator) measured angles (rad)'])
    return Log(meta, S)


def spec(log=None):
    L, D, m = 2.3, 0.31, 120.0
    th = [X.thruster('prop', [-1.1, 0, 0], [1, 0, 0], 30.0, 10.0, lag=0.5)]
    surf = [Surface('rudder', np.array([-1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), 0.02, -0.26, 0.26),
            Surface('elevator', np.array([-1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, -1.0]), 0.02,
                    -0.26, 0.26)]
    v = (log.meta.get('vehicle') if log is not None else '') or ''
    return X.make_spec(f'mbari_lrauv_{v}', 'submerged', m, X.cylinder_inertia(m, L, D), th, surfaces=surf,
                       slender=True, hull_box=(-L / 2, L / 2, D), top_speed=1.2,
                       source='Hobson et al., IEEE/OES AUV 2012 (Tethys-class: 2.3 m, 0.31 m dia, ~110 kg)',
                       assumed={'mass': 'ASSUMED: 120 kg for every vehicle (payloads differ; not logged here)',
                                'inertia': 'ASSUMED: solid cylinder',
                                'thrust': 'ASSUMED: 30 N fwd / 10 N rev at PROP_REF',
                                'surfaces': 'ASSUMED: rudder and elevator 0.02 m^2 each, 1.0 m aft, +-15 deg; '
                                            'sign conventions not checked',
                                'mass_shifter_buoyancy': 'logged (streams mass, buoyancy) but not in the card'})


if __name__ == '__main__':
    if sys.argv[1] == 'extract':
        print(extract(sys.argv[2], sys.argv[3]))
