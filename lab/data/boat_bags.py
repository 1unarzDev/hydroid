"""The owner's later boat runs recorded with the hydroid tool itself (rosbag2 MCAP under ~/boatdata/<date>/bags;
local only, never committed; override with $HYDROID_BOAT_BAGS). Manual driving through `hydroid watch` (surge/sway
holds, yaw holds up to ~1.3 rad/s), November 24-28 2026, after the corpus window (10-23 to 11-21).

Streams (product reader hydroid.bag.to_log): odom = /odom/local (team EKF, 100 Hz), thrusters = /thrusters/pwm
(UInt16 x4, 20 Hz; neutral 1500, span 400; published in physical channel order FL RR FR RL, i.e. spec order
FL FR RR RL = elements 0 2 1 3, found by hydroid.check.thrusters on 11-25 021419: 'permuted'), imu = /imu/raw
or /mavros/imu/data, battery = /mavros/battery, command = /cmd_vel/applied. Reference for scoring only:
/odom/global (GNSS-fused) via ``reference()``. No optical truth in these runs: field conditions.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(os.environ.get('HYDROID_BOAT_BAGS', '~/boatdata')).expanduser()
MIN_S = 30.0


def _size(d):
    return sum(f.stat().st_size for f in d.glob('*.mcap'))


def bags(day=None):
    """[(day, bag dir, duration s or None, {topic: count} or None)] for bags with thruster PWM and odometry, longer
    than MIN_S, sorted by day and name. A recording may exist twice (day/bags/<name> and a later copy day/<name>,
    e.g. a cut recording with no metadata.yaml): the copy with the most bytes is used. Without metadata the duration
    and topic counts are None (the reader finds the topics)."""
    best = {}
    for d in sorted(ROOT.glob('2026-11-2*/bags/*')) + sorted(ROOT.glob('2026-11-2*/*')):
        if not d.is_dir() or not any(d.glob('*.mcap')):
            continue
        key = (d.parts[-3] if d.parent.name == 'bags' else d.parts[-2], d.name)
        if key not in best or _size(d) > _size(best[key]):
            best[key] = d
    out = []
    for (dd, name), d in sorted(best.items()):
        if day is not None and dd != day:
            continue
        meta = d / 'metadata.yaml'
        if meta.exists():
            m = yaml.safe_load(open(meta))['rosbag2_bagfile_information']
            tops = {t['topic_metadata']['name']: t['message_count'] for t in m['topics_with_message_count']}
            dur = m['duration']['nanoseconds'] / 1e9
            if dur < MIN_S or tops.get('/thrusters/pwm', 0) < 100 or tops.get('/odom/local', 0) < 100:
                continue
        else:
            tops = dur = None
        out.append((dd, d, dur, tops))
    return out


def spec(config_id=10104, bag_topics=None):
    """The corpus boat spec (lab.data.owner_boat.spec) with the bag io. IMU: /imu/raw when it has messages, else
    /mavros/imu/data."""
    from . import owner_boat as OB
    sp = copy.deepcopy(OB.spec(config_id))
    imu = '/imu/raw' if (bag_topics or {}).get('/imu/raw', 1) > 0 else '/mavros/imu/data'
    sp.io = dict(odom='/odom/local', imu=imu, battery='/mavros/battery', command='/cmd_vel/applied',
                 thrusters=dict(topic='/thrusters/pwm', type='pwm', neutral=1500.0, span=400.0,
                                    order=(0, 2, 1, 3)))
    return sp


def load(bag_dir, config_id=10104, tops=None):
    from hydroid.bag import to_log
    return to_log(str(bag_dir), spec(config_id, tops))


def reference(bag_dir, config_id=10104):
    """GNSS-fused odometry (/odom/global) as a Log 'odom' stream: scorer-only reference."""
    from hydroid.bag import to_log
    sp = spec(config_id)
    sp.io = dict(odom='/odom/global')
    return to_log(str(bag_dir), sp)


# ------------------------------------------------------------------------------------------------ windows
def has_twist(log, min_abs=0.05):
    """True when the odometry carries a body twist (some bags' EKF published pose only: twist ~0 throughout)."""
    od = log['odom']
    return bool(np.abs(od['lin'][:, :2]).max() > min_abs and np.abs(od['ang'][:, 2]).max() > min_abs)


def windows(log, thr=0.05, merge_gap=4.0, pre=3.0, post=10.0, min_len=8.0):
    """[(t0, t1)] driven windows: thruster activity (any |a| > thr) merged across gaps < merge_gap s, padded by pre s
    before and post s after (the coast-down), clipped to the odometry span, at least min_len s long."""
    th, od = log['thrusters'], log['odom']
    on = th.t[np.abs(th['a']).max(axis=1) > thr]
    if on.size == 0:
        return []
    out, a, b = [], on[0], on[0]
    for t in on[1:]:
        if t - b > merge_gap:
            out.append((a, b))
            a = t
        b = t
    out.append((a, b))
    lo, hi = od.t[0], od.t[-1]
    res = []
    for a, b in out:
        a, b = max(lo, a - pre), min(hi, b + post)
        if res and a <= res[-1][1]:
            res[-1] = (res[-1][0], b)
        elif b - a >= min_len:
            res.append((a, b))
    return [(float(a), float(b)) for a, b in res if b - a >= min_len]


def clip(log, t0, t1, seg_id=0):
    """The log restricted to [t0, t1] with one segment."""
    from hydroid.log import Log, Stream
    out = Log(dict(log.meta), {})
    for n, s in log.streams.items():
        k = (s.t >= t0) & (s.t <= t1)
        if k.sum() >= 2:
            out.streams[n] = Stream(s.t[k], {f: v[k] for f, v in s.data.items()})
    out.meta['segments'] = [dict(id=seg_id, t0=float(t0), t1=float(t1))]
    return out


def drop_covered(win, covered, min_len=8.0):
    """Windows [(t0, t1)] minus the absolute-time intervals already in ``covered`` (pieces >= min_len kept), then
    the kept pieces are added to ``covered``. Overlapping recordings (a bag restarted while another ran, or two
    copies of the same stretch under different names) otherwise enter a fit twice: 11-24/25 counted a 304 s
    segment twice (sim-to-real worker, 12-06)."""
    out = []
    for a, b in win:
        pieces = [(a, b)]
        for c, d in covered:
            nxt = []
            for x, y in pieces:
                if d <= x or c >= y:
                    nxt.append((x, y))
                    continue
                if c > x:
                    nxt.append((x, c))
                if d < y:
                    nxt.append((d, y))
            pieces = nxt
        out += [(x, y) for x, y in pieces if y - x >= min_len]
    covered.extend(out)
    return out


def fit_log(entries, config_id=10104, **wkw):
    """(concatenated Log of every driven window of the given bags on one clock, [(bag name, t0, t1)] in the bags'
    own clocks). ``entries`` as returned by bags()."""
    from . import owner_boat as OB
    parts, src, covered = [], [], []
    for d, p, dur, tops in entries:
        g = load(p, config_id, tops)
        for a, b in drop_covered(windows(g, **wkw), covered):
            parts.append(clip(g, a, b))
            src.append((p.name, a, b))
    return OB.concat(parts, meta=dict(bags=[s[0] for s in src])), src
