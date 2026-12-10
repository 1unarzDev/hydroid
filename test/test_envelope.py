import numpy as np

from hydroid.est import envelope as E
from hydroid.log import Log, Stream


def _log(u_amp, twist=True, T=60.0):
    t = np.arange(0, T, 0.02)
    u = u_amp * np.clip(np.sin(2 * np.pi * t / 20), 0, None)
    x = np.cumsum(u) * 0.02
    pos = np.column_stack([x, 0 * t, 0 * t])
    rpy = np.zeros((len(t), 3))
    lin = np.column_stack([u, 0 * t, 0 * t]) if twist else np.zeros((len(t), 3))
    od = Stream(t, dict(pos=pos, rpy=rpy, lin=lin, ang=np.zeros((len(t), 3))))
    th = Stream(t[::2], dict(a=np.tile((u[::2] / max(u_amp, 1e-9))[:, None] * 0.5, (1, 4))))
    return Log({'segments': [dict(id=0, t0=0.0, t1=T)]}, {'odom': od, 'thrusters': th})


def test_envelope_from_twist_and_from_pose_agree_and_flag_extrapolation():
    env = E.of(_log(0.4))
    env_p = E.of(_log(0.4, twist=False))
    assert abs(env.hi[0] - 0.4) < 0.03 and abs(env_p.hi[0] - env.hi[0]) < 0.03
    frac, worst = E.check(env, np.array([[0.2, 0, 0], [1.0, 0, 0]]))
    assert frac == 0.5 and abs(worst['u'] - 1.0) < 1e-9
    assert E.check(env, np.array([[0.3, 0, 0]]))[0] == 0.0
    assert any('u' in w for w in env.words())
