"""Bag ingest: a loopback run written as a real MCAP bag (Odometry, UInt16MultiArray PWM readback, Twist command,
REP-103 frames) and read back through hydroid.bag must fit like the original."""
import math
from pathlib import Path

import numpy as np

from hydroid import bag as B, loopback as L
from hydroid.describe import spec as S
from hydroid.est import dataset as D, fit as F
from hydroid.ros import convert as CV

from helpers import drive, steps

DESC = Path(__file__).resolve().parents[1] / 'descriptions'


def _odom(t, pos, rpy, lin, ang):
    # hydroid FRD/NED -> REP-103 (inverse of convert.odom_to_frd)
    x, y, z = pos[0], -pos[1], -pos[2]
    r, p, yw = rpy[0], -rpy[1], -rpy[2]
    cr, sr, cp, sp, cy, sy = (math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2),
                              math.cos(yw / 2), math.sin(yw / 2))
    q = (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
         cr * cp * cy + sr * sp * sy)
    w = B.CDRWriter().header(t, 'odom').string('base_link').put('d', 8, x, y, z).put('d', 8, *q)
    w.put('d', 8, *([0.0] * 36)).put('d', 8, lin[0], -lin[1], -lin[2]).put('d', 8, ang[0], -ang[1], -ang[2])
    return w.put('d', 8, *([0.0] * 36)).bytes()


def _u16(vals):
    w = B.CDRWriter().put('I', 4, 0).put('I', 4, 0).put('I', 4, len(vals))
    return w.put('H', 2, *[int(v) for v in vals]).bytes()


def _twist(e):
    lin, ang = CV.effort_to_twist(e)
    return B.CDRWriter().put('d', 8, *lin).put('d', 8, *ang).bytes()


def test_bag_round_trip_fits_like_the_log(tmp_path):
    sp = S.load(DESC / 'omni_boat')
    tr = L.truth(sp, seed=6, cg=[0, 0.03, 0], bias=[0, 0, 0.25])
    log = drive(L.Plant(sp, tr, current=(0.03, 0), seed=6), steps(sp, reps=2))
    od, th, bd = log['odom'], log['thrusters'], log['body']
    ch = {'/odom/local': [(t, _odom(t, *(od[k][i] for k in ('pos', 'rpy', 'lin', 'ang')))) for i, t in enumerate(od.t)],
          '/thrusters/pwm': [(t, _u16(np.round(1500 + 400 * th['a'][i]))) for i, t in enumerate(th.t)],
          '/cmd_vel_effort': [(t, _twist(bd['e'][i])) for i, t in enumerate(bd.t)]}
    path = B.write_mcap(tmp_path / 'run_0.mcap', ch)
    got = B.to_log(str(tmp_path), sp)
    assert {'odom', 'thrusters', 'body'} <= set(got.streams)
    assert np.allclose(got['odom']['lin'], od['lin'], atol=1e-9)
    f = F.fit(D.build(got), sp, actuator='thrusters')
    assert abs(f.sol['cgy'] - 0.03) < 0.006 and abs(f.sol['b2'] - 0.25) < 0.1


def test_truncated_mcap_keeps_records_before_the_cut(tmp_path):
    """A recorder killed mid-write (or a partly copied file) leaves a cut final record: everything before it reads."""
    p = tmp_path / 'cut.mcap'
    msgs = [(0.1 * k, _u16([1500 + k] * 4)) for k in range(50)]
    B.write_mcap(p, {'/thrusters/pwm': msgs})
    raw = p.read_bytes()
    full = B.read_mcap(p)['/thrusters/pwm']
    p.write_bytes(raw[:len(raw) // 2])
    got = B.read_mcap(p)['/thrusters/pwm']
    assert 10 < len(got) < len(full)
    assert got == full[:len(got)]
