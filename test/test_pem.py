

def test_level_acc_removes_gravity_leak():
    import numpy as np
    from hydroid.est.pem import level_acc
    from hydroid.model import six as SX
    rng = np.random.default_rng(0)
    for _ in range(5):
        r, p, y = rng.uniform(-0.2, 0.2, 3)
        R = SX.rotation(np, np.array([r, p, y]))
        a_lev = np.array([0.3, -0.1, 0.0])                         # horizontal accel in the heading frame
        Rz = SX.rotation(np, np.array([0.0, 0.0, y]))
        f = R.T @ (Rz @ a_lev - np.array([0, 0, SX.G]))           # body specific force
        out = level_acc(f[None], np.array([r]), np.array([p]))[0]
        assert np.allclose(out[:2], a_lev[:2], atol=1e-9)


def _synthetic_log(card, sp, T=60.0, dt=0.02, seed=0, noise=0.005):
    """Card truth on random per-thruster command holds; pose-only 'odom' with white noise."""
    import numpy as np
    from hydroid.est.pem import simulate
    from hydroid.log import Log, Stream
    rng = np.random.default_rng(seed)
    n = int(T / dt)
    t = dt * np.arange(n)
    a = np.zeros((n, sp.n))
    cur = np.zeros(sp.n)
    for k in range(n):
        if rng.random() < dt / 2.0:
            cur = rng.uniform(-0.6, 0.6, sp.n) * (rng.random(sp.n) < 0.7)
        a[k] = cur
    E, U = simulate(card, sp, a, dt, np.zeros(3), np.zeros(3))
    z = np.zeros(n)
    pos = np.column_stack([E[:, 0], E[:, 1], z]) + noise * rng.standard_normal((n, 3)) * [1, 1, 0]
    rpy = np.column_stack([z, z, E[:, 2] + noise * rng.standard_normal(n)])
    return Log({}, {'thrusters': Stream(t, {'a': a}), 'odom': Stream(t, {'pos': pos, 'rpy': rpy})}), E


def test_multistep_fit_runs_and_predicts():
    """Smoke + sanity: multistep PEM on card-generated data (speed terms on) returns a finite card whose free run
    tracks the truth better than the prior's. Small on purpose (~1-2 min with jit compile)."""
    import numpy as np
    from hydroid.est import pem
    from hydroid.model import six as SX
    from lab.data import owner_boat as OB
    sp = OB.spec(10101)
    truth = SX.Card.prior(sp)
    th = truth.theta.copy()
    L = truth.layout
    th[L.sl['Dx']] = [60.0, -10.0, 20.0, 3.0]
    th[L.sl['logM']] += np.log(1.3)
    th[L.sl['logkf']] += np.log(1.3)          # same force scale, different dynamics than the prior mean
    th[L.sl['logD2']] += np.log(0.6)
    truth = SX.Card(L, th)
    log, E = _synthetic_log(truth, sp)
    f = pem.fit(log, sp, [(0.5, 59.5)], use_imu=False, maxiter=40, maxiter_noise=10, rounds=1,
                multistep=dict(h=4.0), chunk_s=20.0, yaw_bias=False)   # exact heading by construction
    assert np.all(np.isfinite(f.card.theta))
    a = log['thrusters']['a']
    p0 = SX.Card.prior(sp)

    def err(card):
        Ep, _ = pem.simulate(card, sp, a, 0.02, np.zeros(3), np.zeros(3))
        return float(np.sqrt(np.mean(np.sum((Ep[:500, :2] - E[:500, :2]) ** 2, axis=1))))
    p = len(L.names)
    fitted = SX.Card(L, np.asarray(f.card.theta)[:p])
    assert err(fitted) < 0.5 * err(p0)


def test_card_thrust_uses_description_tables():
    import numpy as np
    from hydroid.model import six as SX
    from lab.data import owner_boat as OB
    sp = OB.spec(10101)
    L = SX.Card.prior(sp).layout
    th = L.mu.copy()
    a = np.array([[0.5, -0.5, 0.05, 1.0]])
    db = np.full(4, 0.08)
    base = SX.thrust(np, L, th, a, db)
    edge = (np.array([-1.0, -0.08, 0.08, 1.0]), np.array([-1.0, 0.0, 0.0, 1.0]))   # linear from the edge
    tabs = [edge, None, edge, None]
    got = SX.thrust(np, L, th, a, db, tables=tabs)
    kf = np.exp(th[L.sl['logkf']])
    kr = np.exp(th[L.sl['logkr']])
    assert np.isclose(got[0, 0], kf[0] * np.interp(0.5, *edge))
    assert np.isclose(got[0, 1], base[0, 1]) and np.isclose(got[0, 3], base[0, 3])
    assert got[0, 2] == 0.0                                       # inside the deadband
    assert SX.thrust_tables(sp) is None


def test_warm_start_keeps_prior_for_pinned_gains():
    import numpy as np
    from hydroid.est import pem
    from hydroid.est import dataset as D, fit as F
    from hydroid.model import six as SX
    from lab.data import owner_boat as OB
    sp = OB.spec(10101)
    L = SX.Card.prior(sp).layout

    class Thr:
        names = [t.name for t in sp.thrusters]
        kf = np.array([0.0, 30.0, 4e-18, 25.0])
        kr = np.array([20.0, 0.0, 20.0, 20.0])
        lag = None

    class Ph:
        M = np.diag([30.0, 60.0, 7.0])
        lin = np.array([2.0, 5.0, 1.0])
        quad = np.array([20.0, 100.0, 5.0])
        thr = Thr()
        delay = 0.2
        vertical = None
        speed_terms = {}
        M26 = 0.0
    th = pem.warm_from_physical(L, Ph())
    i = {n: k for k, n in enumerate(L.names)}
    nm = Thr.names
    assert th[i[f'logkf_{nm[0]}']] == L.mu[i[f'logkf_{nm[0]}']]      # pinned at 0: prior kept
    assert th[i[f'logkf_{nm[2]}']] == L.mu[i[f'logkf_{nm[2]}']]      # log(4e-18): prior kept
    assert np.isclose(th[i[f'logkf_{nm[1]}']], np.log(30.0))


def test_refit_cost_regression():
    """Speed regression, by counts (not wall time): a cold multistep fit pays the filter gradient only in the noise
    stage (no finite-difference Laplace: the covariance is Gauss-Newton / outer-product), the dynamics converge in a
    few Levenberg-Marquardt Jacobians, and a warm refit from the previous card (the poolside loop) skips the noise
    stage, reuses the compiled code and needs fewer Jacobians still."""
    import numpy as np
    from hydroid.est import pem
    from hydroid.model import six as SX
    from lab.data import owner_boat as OB
    sp = OB.spec(10101)
    truth = SX.Card.prior(sp)
    th = truth.theta.copy()
    L = truth.layout
    th[L.sl['Dx']] = [60.0, -10.0, 20.0, 3.0]
    th[L.sl['logM']] += np.log(1.3)
    th[L.sl['logkf']] += np.log(1.3)
    th[L.sl['logD2']] += np.log(0.6)
    log, E = _synthetic_log(SX.Card(L, th), sp, T=80.0, seed=3)
    kw = dict(use_imu=False, maxiter_noise=10, multistep=dict(h=4.0), chunk_s=20.0, yaw_bias=False)
    f = pem.fit(log, sp, [(0.5, 50.0)], **kw)
    t = f.card.info['timing']
    assert t['refit_noise'] and t['rounds'] == 2
    assert t['calls']['vg'] <= 20                       # noise L-BFGS only (maxiter 10 + line search; 13 now)
    assert 'ms_vg' not in t['calls']                    # no gradient-based simulation stage, no FD Laplace
    assert sum(r['n_jac'] for r in t['lm']) <= 25       # 13 now (inexact first round)
    assert sum(r['n_val'] for r in t['lm']) <= 50
    assert np.all(np.isfinite(f.card.cov)) and np.all(np.diag(f.card.cov) > 0)
    assert f.card.info['ok'], f.card.info['warnings']
    w = pem.fit(log, sp, [(0.5, 79.5)], theta0=f.card, **kw)          # previous card + new data
    t = w.card.info['timing']
    assert not t['refit_noise'] and t['rounds'] == 1 and t['cache_hit']
    assert 'vg' not in t['calls'] and t['calls']['states'] == 1
    assert t['lm'][0]['n_jac'] <= 15                    # 9 now
    i = [k for k, n in enumerate(w.card.layout.names) if n.startswith('logR_')]
    assert np.allclose(w.card.theta[i], f.card.theta[i])              # noise intensities carried over
    assert np.allclose(np.diag(w.card.cov)[i], np.diag(f.card.cov)[i])


def _coupled_card():
    """Planar card with a strong sway-yaw mass coupling: every diagonal D_ii / M_ii is mild (the old rule asks for 2
    substeps at 40 ms) but M^-1 D has an eigenvalue ~1400 /s."""
    import numpy as np
    from hydroid.model import six as SX
    from lab.data import owner_boat as OB
    sp = OB.spec(10101)
    L = SX.layout(sp, couplings=((1, 5),), speed_terms=False)
    th = L.mu.copy()
    th[L.sl['logM']] = np.log([30.0, 30.0, 3.0])
    th[L.sl['Mc']] = [9.2]                       # det [[30, 9.2], [9.2, 3]] = 5.4: near-singular sway-yaw block
    card = SX.Card(L, th, None, sp.allocation(), np.array([t.pos for t in sp.thrusters]),
                   np.array([t.dir for t in sp.thrusters]), np.array([t.deadband for t in sp.thrusters]))
    return sp, L, th, card


def test_stiff_nsub_sees_mass_coupling():
    """Stability-edge case: substeps from diagonal D/M (pem.n_substeps) leave Heun far past its stability limit for a
    coupled card (the free run hits the velocity clip); the coupled rule (stiff_nsub, eigenvalues of the linearised
    card with the full mass block) resolves it and matches a 400-substep reference."""
    import numpy as np
    from hydroid.est import pem
    sp, L, th, card = _coupled_card()
    dt = 0.04
    assert pem.stiff_rate(L, th) > 20 * pem.damping_rate(L, th)
    n_old, n_new = pem.n_substeps(L, th, dt), pem.stiff_nsub(L, th, dt)
    assert n_old <= 2 and n_new in pem.NSUB_BUCKETS and n_new * 1.0 >= dt * pem.stiff_rate(L, th)
    a = np.zeros((150, sp.n))
    a[:, 0], a[:, 1], a[:, 2] = 0.6, -0.6, 0.5
    ref, _ = pem.simulate(card, sp, a, dt, np.zeros(3), np.zeros(3), nsub=400)
    E_old, U_old = pem.simulate(card, sp, a, dt, np.zeros(3), np.zeros(3), nsub=n_old)
    E_new, U_new = pem.simulate(card, sp, a, dt, np.zeros(3), np.zeros(3), nsub=n_new)
    assert np.abs(U_old).max() >= 0.99 * pem.VBOUND_LIN               # blew up into the clip
    assert np.abs(E_new - ref).max() < 1e-3 and np.abs(U_new).max() < 1.0
    E_auto, _ = pem.simulate(card, sp, a, dt, np.zeros(3), np.zeros(3))  # default: the coupled rule
    assert np.abs(E_auto - ref).max() < 1e-3
    assert pem.stiff_nsub(L, th, dt, cap=8) == 9          # past the cap -> cap + 1 (the LM rejects such a step)


def test_model_substeps_follow_card():
    """Model substeps are static (jit) but follow the card: sized from a given theta, raised by with_nsub (a new
    Model with its own signature, start states kept), never lowered, and refused past the cap."""
    import numpy as np
    from hydroid.est import pem
    from hydroid.model import six as SX
    from lab.data import owner_boat as OB
    sp = OB.spec(10101)
    card = SX.Card.prior(sp)
    log, _ = _synthetic_log(card, sp, T=30.0)
    grid = pem.build_grid(log, sp, [(0.5, 29.5)], use_imu=False, chunk_s=20.0)
    L = pem.extend_layout(card.layout, grid, sp, multistep=True)
    m = pem.Model(L, sp, grid, multistep=dict(h=4.0), theta=L.mu)
    assert (m.nsub, m.nsub_ms) == pem.Model.need_nsub(m, L.mu)
    assert m.fits_nsub(L.mu) and m.with_nsub(L.mu) is m
    stiff = L.mu.copy()
    stiff[L.sl['logD1']] += np.log(20.0)                             # 20x the damping per mass
    assert not m.fits_nsub(stiff)
    m2 = m.with_nsub(stiff)
    assert m2 is not m and m2.fits_nsub(stiff) and m2.nsub_ms > m.nsub_ms and m2._signature() != m._signature()
    assert m2.with_nsub(L.mu) is m2                                  # not lowered back (no recompile ping-pong)
    insane = L.mu.copy()
    insane[L.sl['logM']] -= np.log(1e4)
    assert m.with_nsub(insane) is None


def test_yaw_bias_state_layout():
    """Heading-bias state: measured yaw = psi + b (H and h), positions untouched, the start covariance anticorrelates
    psi and b (the start yaw is the MEASURED one), random-walk intensity logQ_psi; default on for a surface vehicle
    on odometry, off for a reliable heading source."""
    import numpy as np
    import jax.numpy as jnp
    from hydroid.est import pem
    from hydroid.model import six as SX
    from lab.data import owner_boat as OB
    sp = OB.spec(10101)
    card = SX.Card.prior(sp)
    log, _ = _synthetic_log(card, sp, T=30.0)
    grid = pem.build_grid(log, sp, [(0.5, 29.5)], use_imu=False, chunk_s=20.0)
    L = pem.extend_layout(card.layout, grid, sp, multistep=True, yaw_bias=True)
    assert 'logQ_psi' in L.sl
    m = pem.Model(L, sp, grid, multistep=dict(h=4.0), yaw_bias=True)
    assert m.nyb == 1 and m.nx == 3 * 3 + 1
    x = jnp.asarray(np.r_[1.0, 2.0, 0.3, np.zeros(6), 0.5])
    hp = np.asarray(m.h(jnp.asarray(L.mu), x, jnp.zeros(6), None, 'pose'))
    assert np.allclose(hp, [1.0, 2.0, 0.8])
    H = m.H_lin('pose')
    assert np.allclose(H @ np.asarray(x), hp)
    P0 = np.asarray(m.P0(jnp.asarray(L.mu)))
    s2 = pem.YAW_BIAS_SD0 ** 2
    assert np.isclose(P0[m.ib, m.ib], s2) and np.isclose(P0[2, m.ib], -s2)
    assert (H @ P0 @ H.T)[2, 2] < 1e-3                                # measured yaw itself stays tight
    assert pem.yaw_bias_default(sp, 'odom')
    assert not pem.yaw_bias_default(sp, 'optical')
    sp2 = OB.spec(10101)
    sp2.io = dict(sp2.io, heading_source='mocap')
    assert not pem.yaw_bias_default(sp2, 'odom')


def test_yaw_bias_state_recovers_heading_offset():
    """Heading offset of 0.6 rad (34 deg) in the odometry yaw (compass/EKF error, as on the owner's boat): without the
    bias state the fit reads it as crabbing; with it the per-chunk bias comes out near 34 deg and the card's free run
    is closer to the truth (12-06: 0.144 m -> 0.105 m; no IMU here, so the likelihood-grid start is used, not the
    accelerometer alignment)."""
    import numpy as np
    from hydroid.est import pem
    from hydroid.model import six as SX
    from lab.data import owner_boat as OB
    sp = OB.spec(10101)
    truth = SX.Card.prior(sp)
    th = truth.theta.copy()
    L = truth.layout
    th[L.sl['Dx']] = [60.0, -10.0, 20.0, 3.0]
    th[L.sl['logM']] += np.log(1.3)
    th[L.sl['logkf']] += np.log(1.3)
    th[L.sl['logD2']] += np.log(0.6)
    truth = SX.Card(L, th)
    log, E = _synthetic_log(truth, sp)
    log['odom'].data['rpy'][:, 2] += 0.6
    a = log['thrusters']['a']
    err = {}
    for yb in (False, True):
        f = pem.fit(log, sp, [(0.5, 59.5)], use_imu=False, maxiter=40, maxiter_noise=10, rounds=1,
                    multistep=dict(h=4.0), chunk_s=20.0, yaw_bias=yb)
        Ep, _ = pem.simulate(SX.Card(L, np.asarray(f.card.theta)[:len(L.names)]), sp, a, 0.02, np.zeros(3), np.zeros(3))
        err[yb] = float(np.sqrt(np.mean(np.sum((Ep[:500, :2] - E[:500, :2]) ** 2, axis=1))))
        if yb:
            means = np.array(f.card.info['yaw_bias']['chunk_mean_deg'])
            assert np.all(np.abs(means - np.degrees(0.6)) < 8.0), means
        else:
            assert f.card.info['yaw_bias']['on'] is False
    assert err[True] < 0.8 * err[False], err          # 12-06: 0.144 -> 0.105 m (two-stage grid init, no IMU)


def test_yaw_bias_kinematic_alignment():
    """Card-free heading-bias start: world acceleration from the pose positions against the levelled accelerometer
    rotated by the measured yaw recovers an injected 0.6 rad offset per chunk (and ~0 without one)."""
    import numpy as np
    from hydroid.est import pem
    from hydroid.log import Stream
    from hydroid.model import six as SX
    from lab.data import owner_boat as OB
    sp = OB.spec(10101)
    truth = SX.Card.prior(sp)
    log, E = _synthetic_log(truth, sp, T=80.0, noise=0.002)
    t = log['odom'].t
    a = log['thrusters']['a']
    _, U = pem.simulate(truth, sp, a, 0.02, np.zeros(3), np.zeros(3))
    ud, vd = np.gradient(U[:, 0], t), np.gradient(U[:, 1], t)
    acc = np.column_stack([ud - U[:, 2] * U[:, 1], vd + U[:, 2] * U[:, 0], np.full(len(t), -SX.G)])
    gyro = np.column_stack([np.zeros(len(t)), np.zeros(len(t)), U[:, 2]])
    log.streams['imu'] = Stream(t, {'acc': acc, 'gyro': gyro})
    for off in (0.0, 0.6):
        lg = log if off == 0.0 else type(log)(dict(log.meta), dict(log.streams))
        if off:
            od = log['odom']
            rpy = np.array(od['rpy'])
            rpy[:, 2] += off
            lg.streams['odom'] = Stream(od.t, dict(od.data, rpy=rpy))
        grid = pem.build_grid(lg, sp, [(0.5, 79.5)], chunk_s=20.0)
        L = pem.extend_layout(SX.Card.prior(sp).layout, grid, sp, multistep=True, yaw_bias=True)
        m = pem.Model(L, sp, grid, multistep=dict(h=4.0), yaw_bias=True)
        b = m.yaw_bias_kinematic()
        assert b is not None and np.all(np.abs(np.degrees(b - off)) < 5.0), np.degrees(b)
        r = pem.kinematic_yaw_bias(grid.y['pose'], grid.m['pose'], grid.y['acc'], grid.m['acc'], grid.valid, 0.02,
                                   L.dofs, grid.t.shape[0])
        assert r[3] > 0.8 and abs(np.degrees(r[1] - off)) < 5.0          # pooled coherence: fit's default-on gate
    # an accelerometer that does not see the manoeuvres (boat 11-28: pooled coherence 0.14): the gate stays shut
    rng = np.random.default_rng(3)
    junk = acc.copy()
    junk[:, :2] = rng.permutation(acc[:, :2]) + 0.3 * rng.standard_normal((len(t), 2))
    lg = type(log)(dict(log.meta), dict(log.streams))
    lg.streams['imu'] = Stream(t, {'acc': junk, 'gyro': gyro})
    grid = pem.build_grid(lg, sp, [(0.5, 79.5)], chunk_s=20.0)
    r = pem.kinematic_yaw_bias(grid.y['pose'], grid.m['pose'], grid.y['acc'], grid.m['acc'], grid.valid, 0.02,
                               SX.Card.prior(sp).layout.dofs, grid.t.shape[0], min_coh=0.0)
    assert r[3] < pem.YAW_BIAS_KIN_COH, r[3]


def _imu_log(T=80.0, tilt=None, nan_axes=(), rest=False):
    """Synthetic boat log with an IMU (acc from the true body acceleration + gravity, optionally tilted by rpy
    ``tilt`` and with all-NaN channels ``nan_axes`` = [('acc', 2), ('gyro', 0), ...]); ``rest``: the first 10 s idle."""
    import numpy as np
    from hydroid.est import pem
    from hydroid.log import Stream
    from hydroid.check import signals as S
    from hydroid.model import six as SX
    from lab.data import owner_boat as OB
    sp = OB.spec(10101)
    truth = SX.Card.prior(sp)
    log, E = _synthetic_log(truth, sp, T=T, noise=0.002)
    t = log['odom'].t
    if rest:
        a = np.array(log['thrusters']['a'])
        a[t < 10.0] = 0.0
        log.streams['thrusters'] = Stream(log['thrusters'].t, {'a': a})
        E, U = pem.simulate(truth, sp, a, 0.02, np.zeros(3), np.zeros(3))
        od = log['odom']
        z = np.zeros(len(t))
        log.streams['odom'] = Stream(t, dict(od.data, pos=np.column_stack([E[:, 0], E[:, 1], z]),
                                             rpy=np.column_stack([z, z, E[:, 2]])))
    _, U = pem.simulate(truth, sp, log['thrusters']['a'], 0.02, np.zeros(3), np.zeros(3))
    ud, vd = np.gradient(U[:, 0], t), np.gradient(U[:, 1], t)
    acc = np.column_stack([ud - U[:, 2] * U[:, 1], vd + U[:, 2] * U[:, 0], np.full(len(t), -SX.G)])
    gyro = np.column_stack([np.zeros(len(t)), np.zeros(len(t)), U[:, 2]])
    if tilt is not None:                                  # sensor reads R^T (body vector): R = sensor -> body
        R = S.rpy_to_R(np.asarray(tilt, float))
        acc, gyro = acc @ R, gyro @ R
    rng = np.random.default_rng(0)
    acc = acc + 0.01 * rng.standard_normal(acc.shape)
    for blk, j in nan_axes:
        (acc if blk == 'acc' else gyro)[:, j] = np.nan
    log.streams['imu'] = Stream(t, {'acc': acc, 'gyro': gyro})
    return sp, log


def test_imu_tilt_from_rest_gravity_levels_the_accelerometer():
    """M-k: a 6 deg tilted IMU on a vehicle whose 2-D odometry reports roll = pitch = 0 (boat 11-24..28): the tilt
    comes back from the rest span, build_grid levels acc with it, and the plain-words finding says so."""
    import numpy as np
    from hydroid.check import kinematic as K
    from hydroid.est import pem
    sp, log = _imu_log(tilt=np.radians([-6.4, -6.1, 0.0]), rest=True)
    tl = K.imu_tilt(log, pose='odom')
    assert tl is not None and tl['n_spans'] >= 1
    assert abs(np.degrees(tl['roll']) + 6.4) < 0.5 and abs(np.degrees(tl['pitch']) + 6.1) < 0.5, tl
    assert 'tilted -6.4 deg roll / -6.1 deg pitch' in K.tilt_words(tl)
    g = pem.build_grid(log, sp, [(0.5, 79.5)], chunk_s=20.0)
    g0 = pem.build_grid(log, sp, [(0.5, 79.5)], chunk_s=20.0, imu_level=None)
    rest = g.valid & (g.t < 9.0)
    assert g.imu_tilt['applied']
    assert np.all(np.abs(g.y['acc'][rest].mean(axis=0)) < 0.05)            # gravity off x/y once levelled
    assert np.all(np.abs(g0.y['acc'][rest].mean(axis=0)) > 0.9)            # ~1.1 m/s^2 of gravity without
    rep = K.check_sensors(log, sp)
    assert rep.get('imu tilt (rest gravity)').flag


def test_nan_imu_channels_do_not_break_tilt_or_heading_bias():
    """The owner-boat corpus IMU logs acc x/y and gyro z only (acc z, gyro x/y all NaN): build_grid keeps finite,
    masked data, the tilt is skipped with a reason, the heading-bias alignment runs, the fit does not crash."""
    import numpy as np
    from hydroid.check import kinematic as K
    from hydroid.est import pem
    sp, log = _imu_log(nan_axes=(('acc', 2), ('gyro', 0), ('gyro', 1)), rest=True)
    assert K.imu_tilt(log) is None and 'z channel missing' in K.tilt_words(None, log)
    assert len(K.rest_spans(log)) >= 1                                     # gyro z alone finds the rest
    g = pem.build_grid(log, sp, [(0.5, 79.5)], chunk_s=20.0)
    assert np.isfinite(g.y['acc']).all() and g.m['acc'][g.valid].all()
    assert not g.imu_tilt['applied'] and 'missing' in g.imu_tilt['words']
    r = pem.kinematic_yaw_bias(g.y['pose'], g.m['pose'], g.y['acc'], g.m['acc'], g.valid, 0.02,
                               pem.SX.SURFACE, g.t.shape[0], min_coh=0.0)
    assert r is not None and r[3] > 0.8
    # a stretch of NaN in acc x/y as well: gaps are interpolated, never a crash
    acc = np.array(log['imu']['acc'])
    acc[1000:1100, :2] = np.nan
    log.streams['imu'].data['acc'] = acc
    f = pem.fit(log, sp, [(0.5, 79.5)], maxiter=3, maxiter_noise=2, rounds=1, multistep=dict(h=4.0), chunk_s=20.0)
    assert 'missing' in f.card.info['imu_tilt']['words'] and 'on' in f.card.info['yaw_bias']
