"""Prediction-error MAP fit of the 6-DOF card with random-walk disturbance states (the main fit, docs/SYSTEM.md §3.3).

Continuous-discrete stochastic grey box (Kristensen, Madsen & Joergensen 2004): the filter state is

    x = [eta_a, nu_a, b_a, b_g]     pose and velocity on the active DOFs, body disturbance acceleration, gyro bias

propagated by the card's dynamics (hydroid.model.six) with process noise on nu (model error), b (random walk:
current, tether, wakes, wall effects, bias) and b_g. Every sensor stream is a masked measurement block on a uniform
grid at its own sample times (no resampling of the sensors themselves, no velocity truth): pose (odometry or mocap),
gyro, specific force (IMU, through the dynamics and the lever arm), depth, and optionally the stack's twist. The
negative log-likelihood is the sum of the innovations' Gaussian terms; with the card's prior it is minimised over theta
(L-BFGS-B, jax gradients), and the Laplace approximation gives the covariance.

Why this and not output or equation error: under feedback the direct prediction-error method is consistent without
knowing the controller only if the disturbance model is right (Forssell & Ljung 1999); pure output error from logged
commands is biased by coloured disturbances that pass through the controller, and equation error on differentiated
pose is biased by regressor noise. Measurement and process noise intensities are fitted with everything else, so the
likelihood decides how much of the mismatch is model error, disturbance or sensor noise.

Segments (trials, manoeuvres) are chunked to at most ``chunk_s`` and run in parallel (vmap); each chunk starts from its
first pose sample with a wide covariance, so chunk boundaries cost little information.

jax is imported lazily (an optional dependency, as for hydroid.est.clid).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..model import six as SX

ANG = {0: False, 1: False, 2: False, 3: True, 4: True, 5: True}
BLOCKS = ('pose', 'gyro', 'acc', 'depth', 'twist')


def _jax():
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    return jax, jnp


# ------------------------------------------------------------------------------------------------ grid
@dataclass
class Grid:
    """Chunked uniform grid: arrays (S, K, ...) with a validity mask."""
    dt: float
    t: np.ndarray                  # (S, K) absolute time
    valid: np.ndarray              # (S, K) bool
    a: np.ndarray                  # (S, K, n) per-thruster commands in [-1, 1] (zero-order held)
    volt: np.ndarray               # (S, K) voltage scale (V/V0)^gamma, 1 without a battery stream
    y: dict = field(default_factory=dict)      # block -> (S, K, m)
    m: dict = field(default_factory=dict)      # block -> (S, K) bool
    x0: np.ndarray = None          # (S, nx) initial state per chunk
    seg: np.ndarray = None         # (S,) source segment index
    n_valid: np.ndarray = None     # (S,) valid samples per chunk
    chunk_s: float = 20.0
    min_chunk_s: float = 2.0
    w: np.ndarray = None           # (S, K) sample weight of the free-run checkpoints (quality labels), None = 1
    imu_tilt: dict = None          # IMU mount roll/pitch from rest gravity (hydroid.check.kinematic.imu_tilt), applied


def _active_pose(dofs, pos, rpy):
    full = np.concatenate([pos, rpy], axis=-1)
    return full[..., list(dofs)]


def _snap(t_s, t0, dt, K):
    k = np.rint((t_s - t0) / dt).astype(int)
    ok = (k >= 0) & (k < K)
    return k, ok


def build_grid(log, spec, segments, dofs=None, dt=0.02, chunk_s=20.0, pose_stream='odom', use_twist=False,
               use_imu=True, gamma=0.0, min_chunk_s=2.0, use_acc=True, weight=None, imu_level='auto'):
    """Grid from a hydroid.log.Log. ``segments``: list of (t0, t1). The 'thrusters' stream (per-thruster commands a in
    [-1, 1]) is required; ``pose_stream`` names the pose source ('odom' or a mocap/optical stream with pos, rpy).

    Planar cards (no roll/pitch state) get the accelerometer LEVELLED with the pose stream's roll/pitch: on a hull that
    rolls/pitches 0.5 deg, g*sin(angle) ~ 0.1 m/s^2 leaks into body x/y, larger than a boat's sway acceleration, and the
    disturbance state would soak it up. ``use_acc=False`` keeps the gyro only. ``weight``: callable t -> weight (e.g.
    hydroid.quality.Labels.weight_at): free-run checkpoints count with that weight in the simulation stage.
    ``imu_level='auto'``: rotate the IMU (acc and gyro) by its mount tilt measured from gravity at rest (rest spans of
    the WHOLE log: no command, still gyro, >= 2 s; hydroid.check.kinematic.imu_tilt), measured against the pose
    stream's own roll/pitch (the levelling below), when it exceeds TILT_MIN_DEG.
    Why: the boat's IMU reads gravity f = (-1.05, +1.13, -9.88) m/s^2 at rest (roll -6.4, pitch -6.1 deg, both Nov days)
    while its 2-D odometry reports roll = pitch = 0, so nothing levels it: ~1.5 m/s^2 of gravity sits on body x/y
    (the acc bias prior is 0.2) and, rotated by yaw, swamps the heading-bias alignment. None: no rotation; a (3, 3)
    array: that sensor -> body rotation."""
    dofs = tuple(dofs or (SX.SUBMERGED if spec.submerged else SX.SURFACE))
    na = len(dofs)
    ang_idx = [i for i, d in enumerate(dofs) if d >= 3]
    thr = log['thrusters']
    ta, A = thr.t, np.asarray(thr['a'], float)
    has_imu = use_imu and 'imu' in log
    R_imu, tilt = None, None
    if has_imu and isinstance(imu_level, str) and imu_level == 'auto':
        from hydroid.check import kinematic as KC
        # relative to the pose stream the accelerometer is levelled with below: an EKF that estimated its attitude
        # from this IMU already carries the tilt in its roll/pitch (world odometry); a 2-D odometry does not (boat)
        try:
            tilt = KC.imu_tilt(log, pose=pose_stream)
        except Exception as ex:                          # never fail the grid over a diagnostic   # noqa: BLE001
            tilt = dict(applied=False, words=f'IMU tilt not measured: {ex}')
        if tilt is None:
            tilt = dict(applied=False, words=KC.tilt_words(None, log))
        elif 'R' in tilt:
            tilt = dict(tilt, applied=bool(tilt['deg'] >= KC.TILT_MIN_DEG), words=KC.tilt_words(tilt))
            R_imu = tilt['R'] if tilt['applied'] else None
    elif has_imu and imu_level is not None:
        R_imu = np.asarray(imu_level, float)
        tilt = dict(R=R_imu, applied=True, words='IMU rotation given')
    has_depth = 'depth' in log and spec.submerged
    batt = 'battery' in log and gamma > 0
    chunks = []
    for si, (s0, s1) in enumerate(segments):
        t = s0
        while t < s1 - min_chunk_s:
            e = min(t + chunk_s, s1)
            if s1 - e < min_chunk_s:
                e = s1
            chunks.append((si, t, e))
            t = e
    if not chunks:
        raise ValueError('no segment long enough')
    K = int(np.ceil(max(e - s for _, s, e in chunks) / dt)) + 1
    S = len(chunks)
    n = A.shape[1]
    g = Grid(dt=dt, t=np.zeros((S, K)), valid=np.zeros((S, K), bool), a=np.zeros((S, K, n)), volt=np.ones((S, K)))
    g.imu_tilt = tilt
    ng = (1 if na == 3 else 3) if has_imu else 0
    nx = 3 * na + ng
    g.x0 = np.zeros((S, nx))
    g.seg = np.array([c[0] for c in chunks])
    g.n_valid = np.zeros(S, int)
    g.chunk_s, g.min_chunk_s = float(chunk_s), float(min_chunk_s)
    blocks = {'pose': na}
    if has_imu:
        blocks['gyro'] = len(ang_idx)
        if use_acc:
            blocks['acc'] = 2 if na == 3 else 3
    if has_depth:
        blocks['depth'] = 1
    if use_twist:
        blocks['twist'] = na
    for b, mdim in blocks.items():
        g.y[b] = np.zeros((S, K, mdim))
        g.m[b] = np.zeros((S, K), bool)
    P = log[pose_stream]
    pose_a = _active_pose(dofs, np.asarray(P['pos'], float), np.asarray(P['rpy'], float))
    level = na == 3 and 'acc' in blocks
    if level:
        prpy = np.asarray(P['rpy'], float)
    for c, (si, s0, s1) in enumerate(chunks):
        kk = int(np.floor((s1 - s0) / dt)) + 1
        tt = s0 + dt * np.arange(K)
        g.t[c] = tt
        g.valid[c, :kk] = True
        g.n_valid[c] = kk
        if weight is not None:
            if g.w is None:
                g.w = np.ones((S, K))
            g.w[c] = np.asarray(weight(tt), float)
        # zero-order hold of the commands
        j = np.searchsorted(ta, tt, side='right') - 1
        g.a[c] = np.where((j >= 0)[:, None], A[np.clip(j, 0, len(ta) - 1)], 0.0)
        if batt:
            B = log['battery']
            g.volt[c] = (np.interp(tt, B.t, B['v']) / SX.V0) ** gamma
        sel = (P.t >= s0) & (P.t <= s1)
        k, ok = _snap(P.t[sel], s0, dt, kk)
        ya = pose_a[sel][ok]
        g.y['pose'][c, k[ok]] = ya
        g.m['pose'][c, k[ok]] = True
        if ya.shape[0]:
            g.x0[c, :na] = ya[0]
            g.x0[c, :na][ang_idx] = ya[0][ang_idx]
        if use_twist and 'lin' in P.data:
            nu6 = np.concatenate([np.asarray(P['lin'], float), np.asarray(P['ang'], float)], axis=1)[sel][ok]
            g.y['twist'][c, k[ok]] = nu6[:, list(dofs)]
            g.m['twist'][c, k[ok]] = True
            if nu6.shape[0]:
                g.x0[c, na:2 * na] = nu6[0, list(dofs)]
        if has_imu:
            I = log['imu']
            sel = (I.t >= s0) & (I.t <= s1)
            k, ok = _snap(I.t[sel], s0, dt, kk)
            gyro = np.asarray(I['gyro'], float)[sel][ok]
            if R_imu is not None and np.isfinite(gyro).all():            # a missing gyro x/y: z left as logged
                gyro = gyro @ R_imu.T
            gsel = gyro[:, [d - 3 for d in dofs if d >= 3]]
            g.y['gyro'][c, k[ok]] = np.nan_to_num(gsel)
            g.m['gyro'][c, k[ok]] = np.all(np.isfinite(gsel), axis=1)
            if 'acc' in blocks:
                acc = np.asarray(I['acc'], float)[sel][ok]
                if R_imu is not None:
                    acc = acc @ R_imu.T                 # sensor -> body (mount tilt from rest gravity)
                if level and not np.isfinite(acc[:, 2]).any():
                    acc = acc.copy()                    # no z channel (planar cards use x/y): gravity for levelling
                    acc[:, 2] = -SX.G
                if level:
                    ti = I.t[sel][ok]
                    acc = level_acc(acc, np.interp(ti, P.t, prpy[:, 0]), np.interp(ti, P.t, prpy[:, 1]))
                asel = acc[:, :blocks['acc']]
                g.y['acc'][c, k[ok]] = np.nan_to_num(asel)
                g.m['acc'][c, k[ok]] = np.all(np.isfinite(asel), axis=1)
        if has_depth:
            D = log['depth']
            sel = (D.t >= s0) & (D.t <= s1)
            k, ok = _snap(D.t[sel], s0, dt, kk)
            g.y['depth'][c, k[ok], 0] = np.asarray(D['z'], float)[sel][ok]
            g.m['depth'][c, k[ok]] = True
    return g


def level_acc(f, roll, pitch):
    """Body specific force (FRD) -> heading-aligned level frame: f_lev = Ry(pitch) Rx(roll) f."""
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    y = cr * fy - sr * fz
    z = sr * fy + cr * fz
    return np.column_stack([cp * fx + sp * z, y, -sp * fx + cp * z])


def subgrid(grid, idx):
    """The chunks ``idx`` of a Grid (same structure, fewer chunks)."""
    idx = np.asarray(idx, int)
    g = Grid(dt=grid.dt, t=grid.t[idx], valid=grid.valid[idx], a=grid.a[idx], volt=grid.volt[idx],
             y={b: v[idx] for b, v in grid.y.items()}, m={b: v[idx] for b, v in grid.m.items()}, x0=grid.x0[idx],
             seg=grid.seg[idx], n_valid=None if grid.n_valid is None else grid.n_valid[idx], chunk_s=grid.chunk_s,
             min_chunk_s=grid.min_chunk_s, w=None if grid.w is None else grid.w[idx], imu_tilt=grid.imu_tilt)
    return g


# ---------------------------------------------------------------------------------------------- layout
YAW_BIAS_Q = 0.01         # rad/sqrt(s): prior centre of the heading-bias random walk (see extend_layout)
YAW_BIAS_GRID = np.radians(np.arange(-180.0, 180.0, 30.0))   # per-chunk start values tried (profile likelihood)
YAW_BIAS_SD0 = 0.3        # rad: filter prior sd of the bias around the chunk's best grid value (spacing 30 deg ->
                          # residual <= 15 deg). Why a grid and not a wide prior: with sd 1 rad the EKF's heading
                          # jumps by ~70 deg in the first 0.1 s from rest (lateral noise / tiny displacement) even with
                          # no offset (synthetic boat log, 12-06); the 11-24/25 offsets of ~-140 deg need the grid anyway
YAW_BIAS_KIN_WIN = 1.0    # s: smoothing window of the accelerometer/position heading alignment (2nd derivative of
                          # 50 Hz pose; shorter amplifies position noise, longer smears turns)
YAW_BIAS_KIN_COH = 0.5    # coherence below which a chunk takes the session value (world seeds: 0.62-0.98 when driven);
                          # also the pooled-session gate of the default-on state (world 0.85-0.93; boat 11-24..28
                          # 0.66 with the IMU tilt levelled, 0.14-0.31 without)
YAW_BIAS_MIN = np.radians(15.0)  # default-on also needs the median |b| of the coherent chunks above this: clean world
                      # seeds 21-25 give 1-7 deg (estimator noise; the state then costs 0.678 -> 0.701 m at 10 s),
                      # a 36 deg injected offset 35-43 deg (12-06)
YAW_BIAS_PRIOR = 1.0      # rad: tie-break sd (toward 0 for the session value, toward it for a chunk)
YAW_BIAS_LOCAL = np.radians(np.arange(-60.0, 61.0, 15.0))     # per-chunk offsets around the session value (the
                          # 11-28 spread was 58 deg; 15 deg steps -> residual <= 7.5 deg, inside YAW_BIAS_SD0)
RELIABLE_HEADING = ('mocap', 'optical', 'rtk_dual', 'gnss_dual', 'truth', 'reliable')


def kinematic_yaw_bias(y, m, ya, ma, valid, dt, dofs, S, win_s=YAW_BIAS_KIN_WIN, min_coh=YAW_BIAS_KIN_COH):
    """Per-chunk heading bias from the accelerometer alone (card-free, the GNSS/INS heading alignment): world
    horizontal acceleration from the pose positions (Savitzky-Golay 2nd derivative over ``win_s``) against the
    levelled body acceleration rotated by the MEASURED yaw: a_w = e^{-ib} e^{i psi_meas} a_b, so
    b = arg sum(z_m conj(z_w)). A chunk whose coherence |sum| / sqrt(sum|z_m|^2 sum|z_w|^2) is below ``min_coh``
    (little excitation) gets the session value (all chunks summed). Why not the filter
    likelihood alone: with a poor start card it is nearly flat in b and monotone toward wrong values (world seed
    21 clean: best +60 deg vs ~+5 true, 200 nats in 135 000; with a 36 deg offset: best +150), and the per-chunk
    grid picked flipped headings; this estimator gave 15-59 deg on the 26-46 deg injected offsets and 0 +- 10 on
    the clean world seeds 21-25 (12-06). On the owner's boat the accelerometer must first be levelled by its
    mount tilt (build_grid imu_level; the 2-D odometry carries no roll/pitch): unlevelled, pooled coherence 0.14
    (chunk means not removed) / 0.31 (removed); levelled from 15 rest spans and chunk means removed, 0.66. Arrays: pose/acc blocks (S', K', .) and masks, chunk validity; pose columns in ``dofs`` order. Returns
    (per-chunk b (S,), session b, coherences (S,), session coherence of all chunks pooled) or None when no chunk
    reaches ``min_coh``."""
    from scipy.signal import savgol_filter
    y, m, ya, ma, valid = (np.asarray(v) for v in (y, m, ya, ma, valid))
    ix, iy, iyaw = dofs.index(0), dofs.index(1), dofs.index(5)
    w = int(round(win_s / dt)) | 1
    sums, cohs, em, ew = np.zeros(S, complex), np.zeros(S), np.zeros(S), np.zeros(S)
    for c in range(S):
        n = int(valid[c].sum())
        k = np.arange(n)
        okp, oka = m[c, :n] & valid[c, :n], ma[c, :n] & valid[c, :n]
        okp &= np.all(np.isfinite(y[c, :n][:, [ix, iy, iyaw]]), axis=1)    # NaN samples/channels: gaps, interpolated
        oka &= np.all(np.isfinite(ya[c, :n][:, :2]), axis=1)
        if n < 3 * w or okp.sum() < 3 * w or oka.sum() < 3 * w:
            continue
        P = np.column_stack([np.interp(k, k[okp], y[c, :n][okp, i]) for i in (ix, iy, iyaw)])
        A = np.column_stack([np.interp(k, k[oka], ya[c, :n][oka, i]) for i in (0, 1)])
        aw = savgol_filter(P[:, :2], w, 2, deriv=2, delta=dt, axis=0)[w:n - w]
        ab = savgol_filter(A, w, 2, axis=0)[w:n - w]
        zm = (ab[:, 0] + 1j * ab[:, 1]) * np.exp(1j * np.unwrap(P[w:n - w, 2]))
        zw = aw[:, 0] + 1j * aw[:, 1]
        # chunk means out: an un-levelled accelerometer offset (mount tilt, bias) rotated by the yaw is a slow
        # world-frame term; a chunk's true mean acceleration is ~0 (boat 11-28: coherence 0.16-0.22 -> 0.63-0.73)
        zm, zw = zm - zm.mean(), zw - zw.mean()
        sums[c] = np.sum(zm * np.conj(zw))
        em[c], ew[c] = np.sum(np.abs(zm) ** 2), np.sum(np.abs(zw) ** 2)
        cohs[c] = abs(sums[c]) / np.sqrt(em[c] * ew[c]) if em[c] * ew[c] > 0 else 0.0
    den = np.sqrt(np.sum(em) * np.sum(ew))
    coh_s = float(abs(np.sum(sums)) / den) if den > 0 else 0.0
    if not np.any(cohs >= min_coh):
        return None
    g = float(np.angle(np.sum(sums[cohs >= min_coh])))
    return np.where(cohs >= min_coh, np.angle(sums), g), g, cohs, coh_s


def yaw_bias_default(spec, pose_stream='odom', dofs=None):
    """Heading-bias state on by default for SURFACE vehicles whose pose heading comes from a compass/EKF: off when the
    spec says the heading source is reliable (``spec.io['heading_source']`` in RELIABLE_HEADING), when the pose stream
    is not the odometry (mocap/optical), or when yaw is not an active DOF. Why: the owner's boat logged an EKF heading
    off by +37...-21 deg (11-28) and ~-140 deg (11-24/25); fitted as truth it reads as crabbing and corrupts sway/yaw."""
    dofs = tuple(dofs or (SX.SUBMERGED if spec.submerged else SX.SURFACE))
    src = str(getattr(spec, 'io', {}).get('heading_source', 'compass')).lower()
    return (not spec.submerged) and 5 in dofs and pose_stream == 'odom' and src not in RELIABLE_HEADING


DEFAULT_NOISE = {'pose_lin': 0.01, 'pose_ang': 0.005, 'gyro': 0.005, 'acc': 0.05, 'depth': 0.02, 'twist_lin': 0.03,
                 'twist_ang': 0.02}


def extend_layout(L, grid, spec, noise=None, q_nu=None, q_b=None, multistep=False, yaw_bias=False):
    """Add sensor-noise, process-noise and accelerometer-bias coordinates for the blocks present in ``grid``.
    ``yaw_bias``: also the random-walk intensity of the heading-measurement bias state (``logQ_psi``, rad/sqrt(s))."""
    nz = dict(DEFAULT_NOISE, **(noise or {}))
    dofs = L.dofs
    lin_ang = lambda a, b: np.array([b if d >= 3 else a for d in dofs])   # noqa: E731
    L.add('logR_pose', np.log(lin_ang(nz['pose_lin'], nz['pose_ang'])), 1.0, [f'logR_pose{i}' for i in range(len(dofs))])
    if 'gyro' in grid.y:
        mg = grid.y['gyro'].shape[-1]
        L.add('logR_gyro', np.log(np.full(mg, nz['gyro'])), 1.0)
        L.add('logQ_bg', np.log(1e-4), 1.5)
    if 'acc' in grid.y:
        ma = grid.y['acc'].shape[-1]
        L.add('logR_acc', np.log(np.full(ma, nz['acc'])), 1.0)
        L.add('ba', np.zeros(ma), 0.2)
    if 'depth' in grid.y:
        L.add('logR_depth', np.log(nz['depth']), 1.0)
    if 'twist' in grid.y:
        L.add('logR_twist', np.log(lin_ang(nz['twist_lin'], nz['twist_ang'])), 1.0)
    W = np.maximum(spec.max_wrench()[list(dofs)], 1.0)
    Mmu = np.exp(L.mu[L.sl['logM']])
    # process noise on nu: a few % of full authority per sqrt(s), in acceleration units
    qn = q_nu if q_nu is not None else 0.03 * W / Mmu
    L.add('logQ_nu', np.log(qn), 1.5)
    qb = q_b if q_b is not None else 0.02 * W / Mmu      # disturbance random walk, acceleration units
    L.add('logQ_b', np.log(qb), 1.5)
    if yaw_bias and 5 in dofs:
        # heading bias drift: owner boat 11-28 offsets +37...-21 deg between windows minutes apart -> ~0.01-0.03
        # rad/sqrt(s); prior 0.01 with sd 1.5 (x4.5) and fitted with the other intensities
        L.add('logQ_psi', np.log(YAW_BIAS_Q), 1.5)
    if multistep:
        # free-run pose error scale at the horizon (m, rad): a broad prior, learned
        L.add('logS_ms', np.log(lin_ang(0.3, 0.3)), 2.0)
    return L


# ----------------------------------------------------------------------------------------- integration
VBOUND_LIN, VBOUND_ANG = 5.0, 6.0     # m/s, rad/s: far above any pool vehicle; a free run is clipped there so a bad
                                      # candidate gives a large finite error instead of NaN (D2/OSL 12-06: 5 of 12
                                      # windows non-finite at the prior, line search dead on 1e12 with zero gradient)


def damping_rate(L, theta, v_typ=1.0):
    """Largest velocity-decay rate (1/s) of the card at speed ``v_typ``: (D1 + 2 D2 v + |Dx| v) / M per DOF."""
    th = np.asarray(theta, float)
    M = np.exp(th[L.sl['logM']])
    d = np.exp(th[L.sl['logD1']]) + 2.0 * np.exp(th[L.sl['logD2']]) * v_typ
    if L.xterms:
        ix = {dof: k for k, dof in enumerate(L.dofs)}
        for c, (i, j) in enumerate(L.xterms):
            d[ix[i]] += abs(th[L.sl['Dx']][c]) * v_typ
    return float(np.max(d / M))


def n_substeps(L, theta, dt, margin=1.0, cap=20):
    """Heun substeps so dt_sub * rate <= 1 / margin (explicit RK2 is stable to 2; D2 10_30 12-06 diverged at the
    prior with stiff yaw damping at 20 ms). Diagonal D/M only: kept for old callers; the fit uses ``stiff_nsub``."""
    return int(np.clip(np.ceil(dt * damping_rate(L, theta) * margin), 1, cap))


STIFF_V = 1.5         # m/s, rad/s: speed the quadratic damping is linearised at (above pool speeds: boat cruise
                      # <= 1.2 m/s on 11-28, BlueROV2 fig-8 ~1 m/s); same value as cloe.stiff_nsub
NSUB_BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)    # static substep counts (jit); 64 at 40 ms = 0.6 ms
NSUB_CAP = NSUB_BUCKETS[-1]
# Warm refit (theta0 a previous card; poolside budget <= 30 s on 4 cores, SYSTEM §5). Dev 40002/40008/40009 (180 s
# surface sessions, bench/poolside_time.py, 12-07): a warm LM walked a weakly identified coordinate stiff (stiff rate
# 32 -> 400 /s: six substep raises, 1/2 -> 8/16, 107 s) and a re-decided heading-bias state forced a full noise refit
# (145 s of 230 s). The previous card's substeps x WARM_NSUB_GROWTH cap the trial cards, the heading-bias decision is
# kept, the LM gets WARM_LM iterations: 78 -> 21 s and 144 -> 47 s, 10 s error 1.48 -> 1.23 and 1.12 -> 0.90 m.
# The substep cap and the LM budget are passed by hydroid.api.fit_pem (poolside path) only; the heading-bias keep is
# the default of every warm refit.
WARM_LM = 15
WARM_NSUB_GROWTH = 2.0
STIFF_STEP = 1.0 / 16  # LM: a step whose card needs more substeps is halved (eigenvalue checks only, no free run)
                      # down to this fraction; still stiff there -> raise the substeps to what that SHORT step needs


def stiff_rate(L, theta, v=STIFF_V):
    """Largest |eigenvalue| (1/s) of the card linearised at rest with the damping at speed ``v``:
    A = [[0, I], [-M^-1 K, -M^-1 D(v)]] on the active DOFs, M the FULL active mass block (couplings included), D the
    linear + 2 D2 v + |Dx| v damping, K the restoring stiffness (roll/pitch, central differences). Why not
    ``damping_rate``: D_ii / M_ii ignores the mass couplings; a card with M_ZM 0.89, M_M 0.15 (world BlueROV2 CLOE,
    12-06) or a low fitted mass has eigenvalues far above every diagonal ratio."""
    th = np.asarray(theta, float)
    ix = np.array(L.dofs)
    na = len(ix)
    M = np.asarray(SX.mass_matrix(np, L, th), float)[np.ix_(ix, ix)]
    D = np.diag(np.exp(th[L.sl['logD1']]) + 2.0 * np.exp(th[L.sl['logD2']]) * v)
    if L.xterms:
        k = {dof: i for i, dof in enumerate(L.dofs)}
        for c, (i, j) in enumerate(L.xterms):
            D[k[i], k[j]] += abs(th[L.sl['Dx']][c]) * v
    K = np.zeros((na, na))
    if L.restoring:
        eps = 1e-4
        for c, dof in enumerate(L.dofs):
            if dof in (3, 4):
                rp, rm = np.zeros(3), np.zeros(3)
                rp[dof - 3], rm[dof - 3] = eps, -eps
                K[:, c] = (np.asarray(SX.restoring(np, L, th, rp), float)[ix]
                           - np.asarray(SX.restoring(np, L, th, rm), float)[ix]) / (2 * eps)
    try:
        Mi = np.linalg.inv(M)
        A = np.block([[np.zeros((na, na)), np.eye(na)], [-Mi @ K, -Mi @ D]])
        rate = float(np.max(np.abs(np.linalg.eigvals(A))))
    except np.linalg.LinAlgError:
        return np.inf
    return rate if np.isfinite(rate) else np.inf


def stiff_nsub(L, theta, dt, v=STIFF_V, margin=1.0, cap=NSUB_CAP, bucket=True):
    """Heun substeps so that dt_sub * stiff_rate <= 1 / margin, rounded UP to a bucket (static shapes for jit).
    ``margin`` 1: |z| <= 1 is where Heun's decay factor 1 - z + z^2/2 is still monotone in the damping (z = 1 gives
    the fastest decay, 0.5; past it more damping decays LESS, and at z = 2 not at all). A fit evaluated past z = 1
    can buy fit by making a mode stiffer (world BlueROV2 fig-8 seed 1, 12-06: M_X 1.08 kg, D2_X 109 -> z = 2.06 at
    the 4 substeps the Model fixed from the prior). Returns cap + 1 when the card needs more than ``cap``."""
    r = stiff_rate(L, theta, v)
    if not np.isfinite(r):
        return cap + 1
    n = max(1, int(np.ceil(dt * r * margin - 1e-9)))
    if n > cap:
        return cap + 1
    if bucket:
        n = next(b for b in NSUB_BUCKETS if b >= n) if n <= NSUB_BUCKETS[-1] else n
    return int(n)


UNROLL_MAX = 2       # substeps unrolled in Python up to this; more run in lax.scan (the unrolled ms_jac compile took
                     # 2.5 min at 6 substeps under load, 12-06, and grows with the count)


def _substeps(jax, heun, x, n):
    """``n`` Heun substeps: unrolled when few (fastest at run time), a scan otherwise (compile time flat in n)."""
    if n <= UNROLL_MAX:
        for _ in range(n):
            x = heun(x)
        return x
    return jax.lax.scan(lambda c, _: (heun(c), None), x, None, length=n)[0]


def vbound(dofs):
    return np.array([VBOUND_ANG if d >= 3 else VBOUND_LIN for d in dofs])


# ----------------------------------------------------------------------------------------- the filter
_FNS = {}            # structural signature -> jitted entry points: a refit in the same process never retraces


def _bucket_chunks(S):
    """Chunk count padded to a bucket (padded chunks carry no data), so refits on growing data reuse compiled code."""
    step = 4 if S <= 16 else 8
    return int(-(-S // step) * step)


def _bucket_K(K, dt, chunk_s, min_chunk_s):
    """Grid length padded to one of two lengths: a full chunk, or a full chunk plus the merged remainder."""
    k1 = int(np.ceil(chunk_s / dt)) + 1
    k2 = int(np.ceil((chunk_s + min_chunk_s) / dt)) + 1
    return k1 if K <= k1 else max(K, k2)


def enable_compile_cache(path=None):
    """Persistent XLA compilation cache (default ~/.cache/hydroid/jax; env HYDROID_JAX_CACHE, '0' turns it off), so a
    refit in a NEW process loads the compiled filter/free-run code instead of compiling it (the Model's jitted
    functions take the data as arguments, so the cache key is the vehicle/sensor structure, not the data)."""
    import os
    jax, _ = _jax()
    path = path or os.environ.get('HYDROID_JAX_CACHE') or os.path.expanduser('~/.cache/hydroid/jax')
    if path in ('0', 'off', 'none'):
        return None
    try:
        if jax.config.jax_compilation_cache_dir != path:
            jax.config.update('jax_compilation_cache_dir', path)
            jax.config.update('jax_persistent_cache_min_compile_time_secs', 0.5)
            jax.config.update('jax_persistent_cache_min_entry_size_bytes', 0)
    except Exception:                                # an old jax without the options: no persistent cache
        return None
    return path


class Model:
    """Jitted likelihood and helpers for one (layout, grid structure, vehicle) combination.

    The grid is padded to bucketed shapes (chunks to a multiple of 4/8, length to a full chunk) and passed to the jitted
    functions as ARGUMENTS; the functions are cached per structural signature (layout, sensors, thrusters, priors,
    multistep settings), so refits on new data of the same vehicle reuse the compiled code (``self.cache_hit``)."""

    remat = True             # rematerialise the filter step in the backward pass (memory ~ K states, not K steps)

    def __init__(self, L, spec, grid, r_imu=None, multistep=None, pad=True, nsub=None, theta=None, yaw_bias=False):
        """``yaw_bias``: carry a heading-measurement bias state b_psi (measured yaw = psi + b_psi; positions stay in
        the world frame; the stack's body twist, if used, is rotated by -b_psi), a random walk of intensity
        ``logQ_psi`` (the layout must have it: ``extend_layout(yaw_bias=True)``), prior sd YAW_BIAS_SD0 per chunk.
        Free runs keep the start state's b_psi on the predicted yaw. ``nsub``: None (from ``stiff_nsub`` at ``theta``, default the prior mean) or (filter, free-run) Heun
        substep counts, static for jit (part of the cache signature); ``fit`` raises them when a candidate card needs
        more (``need_nsub``, ``with_nsub``). ``multistep``: None (one-step filter likelihood only) or dict(h=3.0, stride=2.0, every=0.5, b='zero',
        dt_sim=0.04). With it, ``fit`` alternates: (1) filter likelihood over the noise/bias coordinates with the
        dynamics fixed; (2) filtered start states; (3) the DYNAMICS coordinates scored only by open-loop free runs of
        ``h`` s started every ``stride`` s from those states (k-step predictor), compared with the pose stream every
        ``every`` s. Reason: with accurate 50 Hz pose+IMU the one-step likelihood is dominated by 20 ms accelerations
        the card cannot (and need not) explain; a flexible disturbance absorbs them and the free-run model is left
        unidentified."""
        jax, jnp = _jax()
        self.ms = None if not multistep else dict(dict(h=3.0, stride=2.0, every=0.5, b='zero', dt_sim=0.04),
                                                  **multistep)
        self.jax, self.jnp = jax, jnp
        self.L, self.spec, self.grid = L, spec, grid
        self.dofs = L.dofs
        self.na = len(self.dofs)
        self.ang_mask = np.array([d >= 3 for d in self.dofs])
        self.blocks = [b for b in BLOCKS if b in grid.y]
        self.bdim = {b: int(grid.y[b].shape[-1]) for b in self.blocks}
        self.dt = float(grid.dt)
        self.ng = (1 if self.na == 3 else 3) if 'gyro' in grid.y else 0
        self.yaw_bias = bool(yaw_bias) and 5 in self.dofs and 'logQ_psi' in L.sl
        self.nyb = 1 if self.yaw_bias else 0
        self.ib = 3 * self.na + self.ng                  # index of b_psi (when nyb)
        self.iyaw = self.dofs.index(5) if 5 in self.dofs else None
        self.nx = 3 * self.na + self.ng + self.nyb
        self.vb = jnp.asarray(vbound(self.dofs))
        self.r_imu_arg, self.pad_arg = r_imu, pad
        if self.ms is not None:
            self.sub = max(1, int(round(self.ms['dt_sim'] / grid.dt)))
        need = self.need_nsub(L.mu if theta is None else theta)
        n_f, n_ms = need if nsub is None else ((nsub, nsub) if np.isscalar(nsub) else nsub)
        self.nsub = int(min(n_f, NSUB_CAP))              # static for jit: filter step (dt)
        if self.ms is not None:
            self.nsub_ms = int(min(n_ms, NSUB_CAP))      # static for jit: free-run step (dt * sub)
        self.nsub_cap = NSUB_CAP                         # trial cards needing more are infeasible (fit: warm cap)
        self.pos = jnp.asarray(np.array([t.pos for t in spec.thrusters], float))
        self.dirs = jnp.asarray(np.array([t.dir for t in spec.thrusters], float))
        self.db = jnp.asarray(np.array([t.deadband for t in spec.thrusters], float))
        self.tables = SX.thrust_tables(spec)
        self.r_imu = jnp.asarray(np.zeros(3) if r_imu is None else np.asarray(r_imu, float))
        self.mu, self.sd = jnp.asarray(L.mu), jnp.asarray(L.sd)
        self.W = np.maximum(spec.max_wrench()[list(self.dofs)], 1.0)
        noise_keys = ('logR_', 'logQ_', 'ba', 'logS_ms')
        dyn = np.array([not any(n.startswith(k) for k in noise_keys) for n in L.names])
        self.dynmask = jnp.asarray(dyn)
        self.dyn_idx = np.flatnonzero(dyn)                    # coordinates of the simulation (LM) stage
        self.S = int(grid.t.shape[0])
        self._D = self._pad(grid, pad)
        self.Sp, self.Kp = (int(v) for v in self._D['valid'].shape)
        self.has_windows = self.ms is not None and bool(np.any(np.asarray(self._D['wm'])))
        sig = self._signature()
        self.cache_hit = sig in _FNS
        if not self.cache_hit:
            fns = dict(objective=jax.jit(self._objective), vg=jax.jit(jax.value_and_grad(self._objective)),
                       states=jax.jit(self._states), nll_chunks=jax.jit(self._nll_chunks),
                       nll_steps_jac=jax.jit(self._nll_steps_jac))
            if self.ms is not None:
                fns.update(ms_vg=jax.jit(jax.value_and_grad(self._ms_objective)), ms_val=jax.jit(self._ms_objective),
                           ms_err=jax.jit(self._ms_err), ms_jac=jax.jit(self._ms_jac))
            _FNS[sig] = fns
        self._fns = _FNS[sig]
        self.calls = dict.fromkeys(self._fns, 0)

    # -- heading bias: per-chunk start value by profile likelihood over a grid
    def init_yaw_bias(self, theta, cands=None):
        """Set every chunk's start b_psi by profile likelihood (chunk filter NLL over start values), the start yaw to
        measured - b: first ONE session-wide value from YAW_BIAS_GRID (summed NLL over chunks + a N(0,
        YAW_BIAS_PRIOR) tie-break), then per chunk the best of that value +- YAW_BIAS_LOCAL (tie-break toward the
        session value). Why two stages: chunk by chunk, a poor start card can prefer a flipped heading (world seed
        21 with a 36 deg offset and a corrupted EE start, 12-06: chunks at +-110-145 deg); the heading error drifts
        slowly (boat 11-28: +37...-21 deg over a session), so chunks should agree up to tens of degrees. The data are
        jit ARGUMENTS: 12 + 9 filter passes, no compile. Returns the chosen values (S,) in rad, or None."""
        if not self.nyb:
            return None
        jnp = self.jnp
        D = dict(self._D)
        x0 = np.array(D['x0'], float)
        ymeas = x0[:, self.iyaw] + x0[:, self.ib]               # measured yaw at the chunk start
        real = np.zeros(x0.shape[0], bool)
        real[:self.S] = True                                    # padded chunks carry no data
        try:
            kin = self.yaw_bias_kinematic() if 'acc' in self.blocks and 0 in self.dofs and 1 in self.dofs else None
        except Exception:                                # noqa: BLE001  (falls back to the likelihood grid)
            kin = None
        if kin is not None:
            bb = np.zeros(x0.shape[0])
            bb[:self.S] = kin
            x0[:, self.ib] = bb
            x0[:, self.iyaw] = ymeas - bb
            self._D = dict(self._D, x0=jnp.asarray(x0))
            return bb[:self.S]

        def nll(c):
            xc = x0.copy()
            xc[:, self.ib] = c
            xc[:, self.iyaw] = ymeas - c
            D['x0'] = jnp.asarray(xc)
            n = np.asarray(self._fns['nll_chunks'](jnp.asarray(theta), D))
            return np.where(np.isfinite(n), n, np.inf)
        cands = YAW_BIAS_GRID if cands is None else np.asarray(cands, float)
        tot = [float(np.sum(nll(np.full(x0.shape[0], c))[real])) + 0.5 * (c / YAW_BIAS_PRIOR) ** 2 for c in cands]
        g = float(cands[int(np.argmin(tot))])
        best = np.full(x0.shape[0], np.inf)
        bb = np.full(x0.shape[0], g)
        for d in YAW_BIAS_LOCAL:
            n = nll(np.full(x0.shape[0], g + d)) + 0.5 * (d / YAW_BIAS_PRIOR) ** 2
            better = n < best
            best[better] = n[better]
            bb[better] = g + d
        bb = np.arctan2(np.sin(bb), np.cos(bb))
        x0[:, self.ib] = bb
        x0[:, self.iyaw] = ymeas - bb
        self._D = dict(self._D, x0=jnp.asarray(x0))
        self.yaw_bias_global = g
        return bb[:self.S]

    def yaw_bias_kinematic(self, win_s=YAW_BIAS_KIN_WIN, min_coh=YAW_BIAS_KIN_COH):
        """Per-chunk heading bias from the accelerometer alone (``kinematic_yaw_bias`` on this Model's data).
        Returns (S,) rad or None (no coherent chunk)."""
        D = self._D
        out = kinematic_yaw_bias(D['y']['pose'], D['m']['pose'], D['y']['acc'], D['m']['acc'], D['valid'], self.dt,
                                 self.dofs, self.S, win_s, min_coh)
        if out is None:
            return None
        self.yaw_bias_global, self.yaw_bias_coherence = out[1], out[2]
        return out[0]

    # -- substeps (coupling-aware, bucketed; docs/SYSTEM.md 3.3)
    def need_nsub(self, theta):
        """(filter, free-run) substeps ``theta`` needs (``stiff_nsub``; NSUB_CAP + 1 = more than the cap)."""
        n_f = stiff_nsub(self.L, theta, self.dt)
        n_ms = stiff_nsub(self.L, theta, self.dt * self.sub) if self.ms is not None else 1
        return n_f, n_ms

    def fits_nsub(self, theta):
        """True when the Model's static substeps are enough for ``theta``."""
        n_f, n_ms = self.need_nsub(theta)
        return n_f <= self.nsub and (self.ms is None or n_ms <= self.nsub_ms)

    def with_nsub(self, theta):
        """This Model (same grid/layout) with substeps raised to what ``theta`` needs (never lowered: no recompile
        back and forth). Returns self when nothing changes; None when ``theta`` needs more than NSUB_CAP."""
        n_f, n_ms = self.need_nsub(theta)
        if n_f > self.nsub_cap or n_ms > self.nsub_cap:
            return None
        n_f = max(n_f, self.nsub)
        n_ms = max(n_ms, getattr(self, 'nsub_ms', 1))
        if n_f == self.nsub and (self.ms is None or n_ms == self.nsub_ms):
            return self
        m2 = Model(self.L, self.spec, self.grid, r_imu=self.r_imu_arg, multistep=self.ms, pad=self.pad_arg,
                   nsub=(n_f, n_ms), yaw_bias=self.yaw_bias)
        m2._D = dict(m2._D, x0=self._D['x0'])            # keep the chunk start states (heading-bias init)
        m2.calls = {k: self.calls.get(k, 0) for k in m2.calls}   # evaluation counts continue (card.info timing)
        m2.nsub_cap = self.nsub_cap
        return m2

    # -- shapes, signature, bound entry points
    def _pad(self, grid, pad):
        S, K = grid.valid.shape
        Sp = _bucket_chunks(S) if pad else S
        Kp = _bucket_K(K, grid.dt, getattr(grid, 'chunk_s', 20.0), getattr(grid, 'min_chunk_s', 2.0)) if pad else K

        def P(x, fill=0):
            out = np.full((Sp, Kp) + x.shape[2:], fill, dtype=x.dtype)
            out[:S, :K] = x
            return out
        x0 = np.zeros((Sp, self.nx))
        x0[:S, :grid.x0.shape[1]] = grid.x0             # b_psi (if carried) starts at 0
        D = dict(a=P(grid.a), volt=P(grid.volt, 1.0), valid=P(grid.valid, False), x0=x0,
                 y={b: P(grid.y[b]) for b in self.blocks}, m={b: P(grid.m[b], False) for b in self.blocks})
        if getattr(grid, 'w', None) is not None:
            D['w'] = P(np.asarray(grid.w, float), 0.0)
        if self.ms is not None:
            # the free runs of the UNPADDED grid (starts every stride up to the grid length minus the horizon, as
            # before padding); checkpoints past a chunk's end are masked by ``valid``
            st, _, Hc = self._windows(Kp)
            D['wm'] = np.broadcast_to(st[None, :] < K // self.sub - Hc - 1, (Sp, len(st))).copy()
        return self.jax.tree_util.tree_map(self.jnp.asarray, D)

    def _windows(self, K):
        """Free-run starts (coarse steps), checkpoints (coarse steps after a start) and the horizon in coarse steps."""
        ms, hs = self.ms, self.dt * self.sub
        Kc = K // self.sub
        Hc = int(round(ms['h'] / hs))
        evc = max(1, int(round(ms['every'] / hs)))
        stc = max(1, int(round(ms['stride'] / hs)))
        return np.arange(0, max(Kc - Hc - 1, 0), stc), np.arange(evc, Hc + 1, evc), Hc

    def _signature(self):
        L = self.L
        arr = lambda x: None if x is None else np.asarray(x, float).tobytes()   # noqa: E731
        tabs = None if self.tables is None else tuple(None if t is None else (arr(t[0]), arr(t[1]))
                                                      for t in self.tables)
        return (tuple(L.names), L.dofs, L.couplings, L.restoring, L.xterms, arr(L.mu), arr(L.sd), self.dt,
                tuple(self.bdim.items()), self.nsub, getattr(self, 'nsub_ms', None),
                None if self.ms is None else tuple(sorted(self.ms.items())), arr(self.pos), arr(self.dirs),
                arr(self.db), tabs, arr(self.r_imu), arr(self.W), self.nx, self.remat, self.nyb)

    def _call(self, name, *args):
        self.calls[name] += 1
        return self._fns[name](*args, self._D)

    def objective(self, theta):
        return self._call('objective', theta)

    def value_and_grad(self, theta):
        return self._call('vg', theta)

    def states(self, theta):
        """Filtered states (S_pad, K_pad, nx); chunks/samples beyond the grid are padding."""
        return self._call('states', theta)

    def nll_chunks(self, theta):
        return self._call('nll_chunks', theta)[:self.S]

    def ms_value_and_grad(self, theta, xs):
        return self._call('ms_vg', theta, xs)

    def ms_value(self, theta, xs):
        return self._call('ms_val', theta, xs)

    def ms_err(self, theta, xs):
        return self._call('ms_err', theta, xs)

    def ms_jac(self, theta, xs):
        return self._call('ms_jac', theta, xs)

    def nll_steps_jac(self, theta, idx):
        return self._call('nll_steps_jac', theta, self.jnp.asarray(np.asarray(idx)))

    # -- pieces
    def tau(self, theta, a, volt):
        jnp, L = self.jnp, self.L
        A = SX.allocation(jnp, (self.pos, self.dirs), theta, L)
        T = SX.thrust(jnp, L, theta, a, self.db, volt[..., None], tables=self.tables)
        return T @ A.T                                       # (..., 6)

    def eff(self, theta, a):
        jnp, L = self.jnp, self.L
        delay = jnp.exp(theta[L.sl['logdelay']][0])
        lag = jnp.exp(theta[L.sl['loglag']][0])
        return SX.effective_commands(jnp, a, self.dt, delay, lag)

    def f(self, theta, x, tau6, M, Minv=None):
        jnp, L, na = self.jnp, self.L, self.na
        eta, nu, b = x[:na], x[na:2 * na], x[2 * na:3 * na]
        _, rpy = SX.pose_full(jnp, L, eta)
        nud = SX.accel(jnp, L, theta, rpy, nu, tau6, b, Minv_a=Minv, M=M)
        etad = SX.eta_dot(jnp, L, eta, nu)
        return jnp.concatenate([etad, nud, jnp.zeros(na + self.ng + self.nyb)]), nud

    def step(self, theta, x, tau6, M):
        jnp, na = self.jnp, self.na
        h = self.dt / self.nsub
        def heun(x):
            k1, _ = self.f(theta, x, tau6, M)
            k2, _ = self.f(theta, x + h * k1, tau6, M)
            x = x + 0.5 * h * (k1 + k2)
            return x.at[na:2 * na].set(jnp.clip(x[na:2 * na], -self.vb, self.vb))
        return _substeps(self.jax, heun, x, self.nsub)

    def specific_force(self, theta, x, tau6, M):
        jnp, L, na = self.jnp, self.L, self.na
        eta, nu = x[:na], x[na:2 * na]
        _, nud = self.f(theta, x, tau6, M)
        nu6 = SX.full_nu(jnp, L, nu)
        nud6 = SX.full_nu(jnp, L, nud)
        _, rpy = SX.pose_full(jnp, L, eta)
        v, w, vd, wd = nu6[:3], nu6[3:], nud6[:3], nud6[3:]
        r = self.r_imu
        cr = SX._skew_cross
        a_imu = vd + cr(jnp, w, v) + cr(jnp, wd, r) + cr(jnp, w, cr(jnp, w, r))
        R = SX.rotation(jnp, rpy)
        f = a_imu - R.T @ jnp.array([0.0, 0.0, SX.G])
        return f

    def h(self, theta, x, tau6, M, block):
        jnp, na = self.jnp, self.na
        if block == 'pose':
            if self.nyb:
                return x[:na].at[self.iyaw].add(x[self.ib])
            return x[:na]
        if block == 'gyro':
            nu = x[na:2 * na]
            return nu[self.ang_mask] + x[3 * na:3 * na + self.ng]
        if block == 'acc':
            f = self.specific_force(theta, x, tau6, M)
            return f[:self.bdim['acc']] + theta[self.L.sl['ba']]
        if block == 'depth':
            pos, _ = SX.pose_full(jnp, self.L, x[:na])
            return pos[2:3]
        if block == 'twist':
            nu = x[na:2 * na]
            if self.nyb and 0 in self.dofs and 1 in self.dofs:
                # body twist built with the measured heading: R(psi + b)^T R(psi) nu = R(-b) nu
                b = x[self.ib]
                iu, iv = self.dofs.index(0), self.dofs.index(1)
                u, v = nu[iu], nu[iv]
                nu = nu.at[iu].set(jnp.cos(b) * u + jnp.sin(b) * v).at[iv].set(-jnp.sin(b) * u + jnp.cos(b) * v)
            return nu
        raise KeyError(block)

    def R(self, theta, block):
        return self.jnp.exp(2 * theta[self.L.sl[f'logR_{block}']]) * self.jnp.ones(self.bdim[block])

    def Q(self, theta):
        jnp, L, na = self.jnp, self.L, self.na
        q = [jnp.zeros(na), jnp.exp(2 * theta[L.sl['logQ_nu']]), jnp.exp(2 * theta[L.sl['logQ_b']])]
        if self.ng:
            q.append(jnp.exp(2 * theta[L.sl['logQ_bg']]) * jnp.ones(self.ng))
        if self.nyb:
            q.append(jnp.exp(2 * theta[L.sl['logQ_psi']]) * jnp.ones(1))
        return jnp.concatenate(q) * self.dt

    def P0(self, theta):
        jnp, na = self.jnp, self.na
        pose0 = jnp.exp(2 * theta[self.L.sl['logR_pose']]) * 4.0
        nu0 = jnp.where(jnp.asarray(self.ang_mask), 0.3 ** 2, 0.3 ** 2)
        b0 = jnp.asarray((0.15 * self.W / np.exp(self.L.mu[self.L.sl['logM']])) ** 2)   # acceleration, prior scale
        p = [pose0, nu0, b0]
        if self.ng:
            p.append(jnp.full(self.ng, 0.02 ** 2))
        if self.nyb:
            # the start yaw is the MEASURED yaw = psi + b: psi and b get the bias variance, anticorrelated
            s2 = YAW_BIAS_SD0 ** 2
            p.append(jnp.full(1, s2))
            P = jnp.diag(jnp.concatenate(p))
            iy, ib = self.iyaw, self.ib
            return P.at[iy, iy].add(s2).at[iy, ib].set(-s2).at[ib, iy].set(-s2)
        return jnp.diag(jnp.concatenate(p))

    # -- the filter over one chunk
    def H_lin(self, block):
        """Constant measurement matrix of the linear blocks (pose, gyro, depth, twist); None for acc."""
        na, nx = self.na, self.nx
        if block == 'pose':
            Hm = np.eye(nx)[:na].copy()
            if self.nyb:
                Hm[self.iyaw, self.ib] = 1.0
            return Hm
        if block == 'gyro':
            Hm = np.zeros((self.ng, nx))
            Hm[:, na:2 * na][:, self.ang_mask] = np.eye(self.ng)
            Hm[:, 3 * na:3 * na + self.ng] = np.eye(self.ng)
            return Hm
        if block == 'twist':
            return None if self.nyb else np.eye(nx)[na:2 * na]
        if block == 'depth':
            Hm = np.zeros((1, nx))
            Hm[0, 2] = 1.0
            return Hm
        return None

    def _chunk(self, theta, a, volt, valid, x0, ys, ms, M):
        """Filter over one chunk: per-step negative log-likelihood (K,) and filtered (pre-update) states (K, nx)."""
        jax, jnp = self.jax, self.jnp
        dt = self.dt
        ae = self.eff(theta, a)
        tau = self.tau(theta, ae, volt)                       # (K, 6)
        Q = jnp.diag(self.Q(theta))
        Rs = {b: jnp.diag(self.R(theta, b)) for b in self.blocks}
        Hs = {b: self.H_lin(b) for b in self.blocks}
        I = jnp.eye(self.nx)
        fx = lambda x, tau6: self.f(theta, x, tau6, M)[0]     # noqa: E731

        def update(x, P, y, m, block, tau6):
            if Hs[block] is None:
                hx, H = self.h(theta, x, tau6, M, block), jax.jacfwd(lambda xx: self.h(theta, xx, tau6, M, block))(x)
            else:
                H = jnp.asarray(Hs[block])
                hx = self.h(theta, x, tau6, M, block)
            e = y - hx
            if block == 'pose':
                e = jnp.where(jnp.asarray(self.ang_mask), jnp.arctan2(jnp.sin(e), jnp.cos(e)), e)
            PHt = P @ H.T
            S = H @ PHt + Rs[block]
            Sc = jax.scipy.linalg.cho_factor(S)
            Kg = jax.scipy.linalg.cho_solve(Sc, PHt.T).T         # P H^T S^-1
            ll = 0.5 * (e @ jax.scipy.linalg.cho_solve(Sc, e) + 2 * jnp.sum(jnp.log(jnp.diag(Sc[0])))
                        + e.shape[0] * np.log(2 * np.pi))
            xn = x + Kg @ e
            IKH = I - Kg @ H
            Pn = IKH @ P @ IKH.T + Kg @ Rs[block] @ Kg.T        # Joseph form
            m = m.astype(x.dtype)
            return m * xn + (1 - m) * x, m * Pn + (1 - m) * P, m * ll

        def body(carry, inp):
            x, P = carry
            tau6, v, yk, mk = inp
            nll = 0.0
            for b in self.blocks:
                x, P, ll = update(x, P, yk[b], mk[b] & v, b, tau6)
                nll = nll + ll
            J = jax.jacfwd(fx)(x, tau6)
            F = I + dt * J + 0.5 * dt * dt * (J @ J)
            xn = self.step(theta, x, tau6, M)
            Pn = F @ P @ F.T + Q
            return (xn, Pn), (nll, x)

        if self.remat:
            body = jax.checkpoint(body)
        (_, _), (nll, xs) = jax.lax.scan(body, (x0, self.P0(theta)), (tau, valid, ys, ms))
        return nll, xs

    def _filter(self, theta, D):
        jax, jnp = self.jax, self.jnp
        M = SX.mass_matrix(jnp, self.L, theta)
        f = jax.vmap(lambda a, volt, valid, x0, ys, ms: self._chunk(theta, a, volt, valid, x0, ys, ms, M))
        return f(D['a'], D['volt'], D['valid'], D['x0'], D['y'], D['m'])

    def _nll_chunks(self, theta, D):
        return self._filter(theta, D)[0].sum(axis=1)

    def _states(self, theta, D):
        """Filtered states of every chunk (S, K, nx)."""
        return self._filter(theta, D)[1]

    def _objective(self, theta, D=None):
        jnp = self.jnp
        D = self._D if D is None else D
        nll = self._nll_chunks(theta, D).sum()
        prior = 0.5 * jnp.sum(((theta - self.mu) / self.sd) ** 2)
        return nll + prior

    def _nll_steps_jac(self, theta, idx, D):
        """Per-step filter NLL (S, K) and its Jacobian (S, K, len(idx)) in the coordinates ``idx`` (forward mode): the
        outer-product-of-scores information of the noise coordinates, at the cost of a few forward filter passes."""
        jax = self.jax

        def f(v):
            th = theta.at[idx].add(v)
            n = self._filter(th, D)[0]
            return n, n
        J, n = jax.jacfwd(f, has_aux=True)(self.jnp.zeros(idx.shape[0], theta.dtype))
        return n, J

    # -- multi-step (free-run) stage
    def _free_runs(self, theta, a, volt, xs, M):
        """Open-loop runs of one chunk from its filtered states: pose at the checkpoints (W, C, na)."""
        jax, jnp = self.jax, self.jnp
        na, sub = self.na, self.sub
        K = xs.shape[0]
        starts, chk, Hc = self._windows(K)
        Kc = K // sub
        hs = self.dt * sub
        ae = self.eff(theta, a)
        tau = self.tau(theta, ae, volt)[:Kc * sub].reshape(Kc, sub, 6).mean(axis=1)   # (Kc, 6)
        idx = np.array(self.dofs)
        Minv = jnp.linalg.inv(M[np.ix_(idx, idx)])
        nsub = self.nsub_ms
        h = hs / nsub

        def stp(x, t6):
            def heun(x):
                k1, _ = self.f(theta, x, t6, M, Minv)
                k2, _ = self.f(theta, x + h * k1, t6, M, Minv)
                x = x + 0.5 * h * (k1 + k2)
                return x.at[na:2 * na].set(jnp.clip(x[na:2 * na], -self.vb, self.vb))
            x = _substeps(jax, heun, x, nsub)
            return x, x[:na]

        def run(k0c):
            x = jax.lax.stop_gradient(xs[k0c * sub])
            if self.ms['b'] == 'zero':
                x = x.at[2 * na:3 * na].set(0.0)
            tk = jax.lax.dynamic_slice_in_dim(tau, k0c, Hc, 0)
            _, eta = jax.lax.scan(stp, x, tk)                  # eta[j] = pose after j+1 coarse steps
            if self.nyb:                                       # measured yaw = psi + b (b held over the run)
                eta = eta.at[:, self.iyaw].add(x[self.ib])
            return eta[chk - 1]
        return jax.vmap(run)(jnp.asarray(starts))

    def _ms_err(self, theta, xs, D):
        """Free-run pose errors at the checkpoints e (S, W, C, na) (angles wrapped), their mask (S, W, C) and the
        checkpoint fraction of the horizon (C,)."""
        jax, jnp = self.jax, self.jnp
        M = SX.mass_matrix(jnp, self.L, theta)
        K = xs.shape[1]
        starts, chk, Hc = self._windows(K)
        eta = jax.vmap(lambda a, volt, x: self._free_runs(theta, a, volt, x, M))(D['a'], D['volt'], xs)
        kf = starts[:, None] * self.sub + chk[None, :] * self.sub          # (W, C) fine-grid checkpoint indices
        y = D['y']['pose'][:, kf]                                           # (S, W, C, na)
        m = D['m']['pose'][:, kf] & D['valid'][:, kf] & D['wm'][:, :, None]
        if 'w' in D:                                                        # quality weights (0..1)
            m = m * D['w'][:, kf]
        e = y - eta
        e = jnp.where(jnp.asarray(self.ang_mask), jnp.arctan2(jnp.sin(e), jnp.cos(e)), e)
        return e, m, chk * self.dt * self.sub / self.ms['h']

    def ms_sd(self, theta, frac):
        """Free-run error sd per checkpoint and DOF (C, na): the learned horizon scale grows linearly with lead time, on
        top of the pose noise."""
        jnp = self.jnp if not isinstance(theta, np.ndarray) else np
        sH = jnp.exp(theta[self.L.sl['logS_ms']])
        rp = jnp.exp(theta[self.L.sl['logR_pose']])
        return jnp.sqrt((sH * frac[:, None]) ** 2 + rp ** 2)

    def _ms_objective(self, theta, xs, D=None):
        """Simulation-error objective of the dynamics from fixed start states ``xs`` (+ the full prior)."""
        jnp = self.jnp
        D = self._D if D is None else D
        if self.ms is None or xs.shape[1] // self.sub - int(round(self.ms['h'] / (self.dt * self.sub))) - 1 <= 0:
            return 0.5 * jnp.sum(((theta - self.mu) / self.sd) ** 2)
        e, m, frac = self._ms_err(theta, xs, D)
        sd = self.ms_sd(theta, jnp.asarray(frac))
        ll = 0.5 * ((e / sd) ** 2 + 2 * jnp.log(sd) + np.log(2 * np.pi))
        nll = jnp.sum(ll * m[..., None])
        return nll + 0.5 * jnp.sum(((theta - self.mu) / self.sd) ** 2)

    def _ms_jac(self, theta, xs, D):
        """Free-run errors and their Jacobian in the prior-whitened dynamics coordinates (forward mode, one pass for
        all ~25-50 coordinates): e (S, W, C, na), J (S, W, C, na, p_dyn), mask, fraction."""
        jax, jnp = self.jax, self.jnp
        idx = self.dyn_idx
        sdw = self.sd[idx]

        def f(z):
            e, m, frac = self._ms_err(theta.at[idx].add(sdw * z), xs, D)
            return e, (e, m)
        J, (e, m) = jax.jacfwd(f, has_aux=True)(jnp.zeros(len(idx), theta.dtype))
        return e, J, m

    def filtered(self, theta, c):
        """Filtered states (K, nx) of chunk c (diagnostics: velocity, disturbance, bias estimates)."""
        jnp = self.jnp
        K = self.grid.t.shape[1]
        return np.asarray(self.states(jnp.asarray(theta)))[c, :K]


# ------------------------------------------------------------------------------------------- warm start
def warm_from_physical(L, ph, theta=None):
    """Theta with the physical coordinates taken from a planar/vertical hydroid.model.physical.Physical (e.g. the
    equation-error fit's MAP, ``hydroid.est.fit.fit(...).physical()``); everything else stays at ``theta`` (default the
    prior mean). Only a starting point: the prior is unchanged."""
    th = np.array(L.mu if theta is None else theta, float)
    names = {n: i for i, n in enumerate(L.names)}

    def put(name, v, log=True):
        if name in names and v is not None and np.isfinite(v) and (not log or v > 0):
            th[names[name]] = np.log(v) if log else v
    for k, ax in zip(range(3), 'XYN'):
        put(f'logM_{ax}', ph.M[k, k])
        put(f'logD1_{ax}', max(float(ph.lin[k]), 1e-3))
        put(f'logD2_{ax}', max(float(ph.quad[k]), 1e-3))
    put('M_YN', float(ph.M[1, 2]), log=False)
    for k, v in (getattr(ph, 'speed_terms', None) or {}).items():   # Dx_Yuv ... (EE fit with speed_terms=True)
        put(k, float(v), log=False)
    for j, nm in enumerate(ph.thr.names or ()):
        # a gain the EE fit pinned at its bound (0) keeps the prior: log(~0) would start the PEM in a flat region
        # it never leaves (Epsilon 12-06: horizontal gains pinned by deadband chatter, copied as log(4e-18))
        for key, v in ((f'logkf_{nm}', float(ph.thr.kf[j])), (f'logkr_{nm}', float(ph.thr.kr[j]))):
            if key in names and v > 0.05 * np.exp(L.mu[names[key]]):
                put(key, v)
    put('logdelay', max(float(ph.delay), 0.01))
    if ph.thr.lag is not None:
        put('loglag', max(float(np.mean(ph.thr.lag)), 0.01))
    v = ph.vertical
    if v is not None:
        put('logM_Z', v.m_w), put('logD1_Z', max(v.d1_w, 1e-3)), put('logD2_Z', max(v.d2_w, 1e-3))
        put('logM_K', v.I_p), put('logD1_K', max(v.d1_p, 1e-3)), put('logM_M', v.I_q), put('logD1_M', max(v.d1_q, 1e-3))
        if 'rest' in L.sl:
            r = L.sl['rest']
            # a net weight whose sign contradicts the description's (prior mean) is not copied: the EE fit can flip it
            # (generality bench 12-06, seed 1010) and the free-run stage then starts on the wrong side of trim
            if L.mu[r.start] == 0.0 or np.sign(v.F_net) == np.sign(L.mu[r.start]):
                th[r.start] = v.F_net
            th[r.start + 3] = 0.5 * (v.k_p + v.k_q)
    return th


# ------------------------------------------------------------------------------------------------- fit
@dataclass
class Fit:
    card: SX.Card
    model: Model
    nll: float
    iters: int
    seconds: float
    message: str = ''


def _start(theta0, L):
    """Start point: None -> prior mean; a Physical (equation-error fit) -> ``warm_from_physical``; a Card or Fit (a
    previous PEM fit: the poolside refit) -> its coordinates BY NAME, new coordinates at the prior mean; else an array
    of length L.p. Returns (theta, names carried from a card, the card or None)."""
    if theta0 is None:
        return L.mu.copy(), set(), None
    if hasattr(theta0, 'card') and hasattr(theta0, 'model'):
        theta0 = theta0.card
    if hasattr(theta0, 'M'):
        return warm_from_physical(L, theta0), set(), None
    if hasattr(theta0, 'layout'):
        th = L.mu.copy()
        src = {n: i for i, n in enumerate(theta0.layout.names)}
        prev = np.asarray(theta0.theta, float)
        carried = set()
        for k, n in enumerate(L.names):
            if n in src and src[n] < len(prev) and np.isfinite(prev[src[n]]):
                th[k] = prev[src[n]]
                carried.add(n)
        return th, carried, theta0
    return np.asarray(theta0, float).copy(), set(), None


def fit(log, spec, segments, dofs=None, dt=0.02, chunk_s=20.0, pose_stream='odom', use_twist=False, use_imu=True,
        r_imu=None, noise=None, mass_known=None, maxiter=300, theta0=None, verbose=False, card_kw=None, q_b=None,
        use_acc=True, q_nu=None, multistep=None, rounds=None, maxiter_noise=30,
        delay_grid=((0.05, 0.1, 0.2, 0.3, 0.45), (0.03, 0.1, 0.25)), solver='lm', refit_noise=None, cov='gn',
        maxiter_lm=40, noise_rounds=1, noise_chunks=8, weight=None, yaw_bias=None,
        imu_level='auto', prior='default', nsub_growth=None):
    """Prediction-error MAP fit. Returns a Fit with a hydroid.model.six.Card (theta, covariance).

    ``prior``: 'default' (the hand-coded description prior, hydroid.model.six.layout) or 'learned' (the
    context-conditioned prior of hydroid.est.prior_learned: mean and sd of the dynamics coordinates from the
    description; a LearnedPrior instance or a path to its npz also works). The noise coordinates keep their defaults.

    ``theta0``: None (prior), a Physical (EE warm start), a previous PEM Card/Fit (warm refit: coordinates by name) or
    an array. A warm refit keeps the card's heading-bias decision (``yaw_bias`` None). ``nsub_growth`` (warm refit
    only; hydroid.api's poolside path passes WARM_NSUB_GROWTH, with ``maxiter_lm`` WARM_LM): trial cards needing more
    than the card's substeps x this are damped instead of raising the substeps. ``multistep`` (dict(h=...)): alternate the filter stage (noise coordinates) and the simulation stage
    (dynamics by free-run error). ``solver``: 'lm' (Levenberg-Marquardt on the free-run residuals with a forward-mode
    Jacobian; the horizon scale logS_ms is minimised exactly between steps; rounds before the last stop once a step
    gains less than 0.1 % of the objective, since the next round re-filters the start states anyway) or 'lbfgs'
    (L-BFGS-B on the same objective, the old path). ``refit_noise``: None = re-fit the noise coordinates unless ``theta0`` is a card that
    carries all of them (warm refit: the previous intensities are reused, the filter only supplies start states).
    ``rounds``: None = 2 when the noise is re-fitted, else 1; ``noise_rounds``: in how many of them (None = all).
    ``noise_chunks``: the filter stage uses at most this many chunks (evenly spread over the data; None = all): the
    18-30 noise intensities are global and the filter gradient costs ~60 us per sample, so a refit on long sessions
    does not pay the filter gradient on all of it.
    ``cov``: 'gn' (Gauss-Newton J'WJ + prior for the
    dynamics, Fisher for the horizon scale, outer-product scores for re-fitted noise coordinates, carried covariance for
    reused ones), 'laplace' (finite-difference Hessians, 2p gradients) or None (prior diagonal).
    ``yaw_bias``: carry a heading-measurement bias state (Model); None = ``yaw_bias_default(spec, pose_stream)`` (on for
    surface vehicles with compass/EKF heading) AND a coherent accelerometer alignment (``kinematic_yaw_bias``) that
    shows a bias of at least YAW_BIAS_MIN, else off with ``card.info['yaw_bias']['reason']``; True forces it on (filter-likelihood init without an accelerometer).
    ``card.info['yaw_bias']``: per-chunk mean filtered bias (deg).
    ``imu_level``: IMU mount tilt from rest gravity ('auto'; see ``build_grid``); ``card.info['imu_tilt']``: the
    measured roll/pitch (deg), rest spans used, whether applied, and the plain-words finding.
    ``weight``: callable t -> sample weight (hydroid.quality.Labels.weight_at): degraded stretches count less in the
    simulation stage (segments should already leave suspect/invalid stretches out).
    ``card.info['timing']``: seconds per stage and evaluation counts. ``card.info['ok']`` / ``['warnings']``: an
    unconverged or abnormal stage, non-finite free runs or variances, and a FALLBACK to the start point (when the
    fitted objective is non-finite or worse than the start's on the final start states) are reported, never silent."""
    import time
    from scipy.optimize import minimize
    t0 = time.time()
    T = dict(build=0.0, noise=0.0, states=0.0, grid=0.0, dyn=0.0, cov=0.0)
    grid = build_grid(log, spec, segments, dofs=dofs, dt=dt, chunk_s=chunk_s, pose_stream=pose_stream,
                      use_twist=use_twist, use_imu=use_imu, use_acc=use_acc, weight=weight, imu_level=imu_level)
    card = SX.Card.prior(spec, dofs=dofs, mass_known=mass_known, **(card_kw or {}))
    if prior is not None and not (isinstance(prior, str) and prior == 'default'):
        from . import prior_learned as PLR
        PLR.apply(card, spec, None if (isinstance(prior, str) and prior == 'learned') else prior, mass_known)
    pc = theta0.card if (hasattr(theta0, 'card') and hasattr(theta0, 'model')) else theta0
    warm = getattr(pc, 'info', None) if hasattr(pc, 'layout') else None     # a previous card's info: warm refit
    if warm is not None and yaw_bias is None and 'on' in (warm.get('yaw_bias') or {}):
        yaw_bias = bool(warm['yaw_bias']['on'])         # keep its state structure: its noise intensities carry
    yb = yaw_bias_default(spec, pose_stream, card.layout.dofs) if yaw_bias is None else bool(yaw_bias)
    yb = yb and 5 in card.layout.dofs
    yb_off = None
    if yb and yaw_bias is None:
        # default-on only where the data identify the bias: a coherent card-free accelerometer alignment. Without it
        # the filter-likelihood init is flat/wrong and the state degrades the card (boat 11-28 same-plant split,
        # 12-06: held-out 10 s position 1.28 -> 2.89 m with the state on)
        dd = card.layout.dofs
        try:
            kin = (kinematic_yaw_bias(grid.y['pose'], grid.m['pose'], grid.y['acc'], grid.m['acc'], grid.valid, dt, dd,
                                      int(grid.t.shape[0])) if 'acc' in grid.y and 0 in dd and 1 in dd else None)
        except Exception as ex:                          # a diagnostic never fails the fit   # noqa: BLE001
            kin, yb_err = None, f'heading-bias alignment failed: {ex}'
        else:
            yb_err = None
        if yb_err:
            yb, yb_off = False, yb_err
        elif kin is None or kin[3] < YAW_BIAS_KIN_COH:
            # pooled over the session: a bias that drifts slowly keeps it high (world 26-46 deg); a few coherent
            # chunks pointing every way do not (boat 11-28: 5 of 60 chunks >= 0.5 at 1 s, values over +-170 deg)
            yb, yb_off = False, ('heading bias not identifiable: session accelerometer-alignment coherence '
                                 f'{0.0 if kin is None else kin[3]:.2f} < {YAW_BIAS_KIN_COH}' if 'acc' in grid.y
                                 else 'heading bias: no accelerometer')
        elif np.median(np.abs(kin[0][kin[2] >= YAW_BIAS_KIN_COH])) < YAW_BIAS_MIN:
            b_med = np.degrees(np.median(np.abs(kin[0][kin[2] >= YAW_BIAS_KIN_COH])))
            yb, yb_off = False, (f'heading bias small: median |b| {b_med:.0f} deg < '
                                 f'{np.degrees(YAW_BIAS_MIN):.0f} (accelerometer alignment)')
    L = extend_layout(card.layout, grid, spec, noise=noise,
                      q_b=None if q_b is None else np.full(len(card.layout.dofs), float(q_b)),
                      q_nu=None if q_nu is None else np.full(len(card.layout.dofs), float(q_nu)),
                      multistep=bool(multistep), yaw_bias=yb)
    if q_nu is not None:
        L.sd[L.sl['logQ_nu']] = 0.3
    if q_b is not None:
        L.sd[L.sl['logQ_b']] = 0.3
    card.theta = L.mu.copy()
    enable_compile_cache()
    x0, carried, prev = _start(theta0, L)
    # substeps sized from the START card (coupled stiffness), raised during the fit when a candidate needs more
    model = Model(L, spec, grid, r_imu=r_imu, multistep=multistep, theta=x0, yaw_bias=yb)
    pn = (getattr(prev, 'info', None) or {}).get('nsub') if prev is not None else None
    if not model.cache_hit and pn and pn.get('filter'):
        # warm refit whose own substeps were never compiled in this process: the previous fit's (>=, so still
        # enough) if THOSE are compiled; a compile costs more than the extra substeps (world planar: ~60-90 s vs
        # ~10 s of free runs under load, 12-06)
        nf = max(model.nsub, int(pn['filter']))
        nm = max(getattr(model, 'nsub_ms', 1), int(pn.get('free_run') or 1))
        m2 = Model(L, spec, grid, r_imu=r_imu, multistep=multistep, nsub=(nf, nm), yaw_bias=yb)
        model = m2 if m2.cache_hit else model
    nsub_cap = NSUB_CAP
    if nsub_growth and warm is not None and (warm.get('nsub') or {}).get('free_run'):
        g = float(nsub_growth) * max(int(warm['nsub']['free_run']), int(warm['nsub'].get('filter') or 1))
        nsub_cap = max(next((b for b in NSUB_BUCKETS if b >= g), NSUB_CAP), model.nsub,
                       getattr(model, 'nsub_ms', 1))
    model.nsub_cap = nsub_cap
    nmodel = model
    if multistep and noise_chunks and grid.t.shape[0] > noise_chunks:
        sel = np.unique(np.round(np.linspace(0, grid.t.shape[0] - 1, int(noise_chunks))).astype(int))
        nmodel = Model(L, spec, subgrid(grid, sel), r_imu=r_imu, multistep=multistep, nsub=(model.nsub,
                       getattr(model, 'nsub_ms', model.nsub)), yaw_bias=yb)
        nmodel.nsub_cap = nsub_cap
    nsub_log = [dict(at='start', nsub=model.nsub, nsub_ms=getattr(model, 'nsub_ms', None))]

    def raise_nsub(th, why):
        """Rebuild model/nmodel with the substeps ``th`` needs (never fewer). False when past NSUB_CAP."""
        nonlocal model, nmodel
        m2 = model.with_nsub(th)
        if m2 is None:
            return False
        if m2 is not model:
            same = nmodel is model
            model = m2
            nmodel = model if same else nmodel.with_nsub(th)
            nsub_log.append(dict(at=why, nsub=model.nsub, nsub_ms=getattr(model, 'nsub_ms', None)))
            if verbose:
                print(f'  substeps -> filter {model.nsub}, free run {getattr(model, "nsub_ms", None)} ({why})',
                      flush=True)
        return True
    T['build'] = time.time() - t0
    it = [0]

    mu, sd = np.asarray(L.mu, float), np.asarray(L.sd, float)

    def wrap(vg, free, base):
        """scipy objective over the ``free`` coordinates of theta (others fixed at ``base``), in prior-whitened
        coordinates z = (theta - mu) / sd: the L-BFGS metric then matches the prior's scales (masses in log, damping
        in log, couplings in N) instead of raw units."""
        last = [None]

        def fg(z):
            th = base.copy()
            th[free] = mu[free] + sd[free] * z
            v, g = vg(th)
            it[0] += 1
            if verbose and it[0] % 10 == 0:
                print(f'  iter {it[0]}: J = {float(v):.2f}', flush=True)
            v, g = float(v), np.asarray(g, float)[free] * sd[free]
            if not (np.isfinite(v) and np.all(np.isfinite(g))):
                # still non-finite despite the velocity bounds: report a value above the last finite one with a
                # gradient pointing back toward it, so the line search backtracks instead of dying
                if last[0] is None:
                    return 1e12, z.copy()
                v0, z0 = last[0]
                return abs(v0) * 2 + 1e3, (z - z0) * 1e3
            last[0] = (v, z.copy())
            return v, g
        return fg

    def zof(th, free):
        return (th[free] - mu[free]) / sd[free]

    def thof(z, free, base):
        th = base.copy()
        th[free] = mu[free] + sd[free] * z
        return th

    opts = dict(maxiter=maxiter, maxcor=30)
    timing = dict(cache_hit=bool(model.cache_hit))
    warn = []
    timing['solver'] = solver
    if not multistep:
        allc = np.ones(L.p, bool)
        yb_init = model.init_yaw_bias(x0)
        res = minimize(wrap(model.value_and_grad, allc, x0), zof(x0, allc), jac=True, method='L-BFGS-B', options=opts)
        theta = thof(res.x, allc, x0)
        tc = time.time()
        cov = laplace_cov(model, theta) if cov else np.diag(L.sd ** 2).astype(float)
        T['cov'] = time.time() - tc
        nll, msg, nit = float(res.fun), str(res.message), int(res.nit)
        if not res.success:
            warn.append(f'L-BFGS: {msg}')
    else:
        dyn = np.asarray(model.dynmask)
        noise_c = ~dyn
        ims = np.array([n.startswith('logS_ms') for n in L.names])
        noise_f = noise_c & ~ims                            # filter-set coordinates
        dyn_f = dyn | ims                                   # simulation-set coordinates
        if refit_noise is None:
            refit_noise = not all(n in carried for n in np.asarray(L.names)[noise_f])
        if rounds is None:
            rounds = 2 if refit_noise else 1
        theta, nit = x0.copy(), 0
        lm_info = []
        msg = ''
        for rnd in range(rounds):
            tn = time.time()
            if rnd > 0 and model.fits_nsub(theta):
                need = model.need_nsub(theta)
                if need[0] < model.nsub or need[1] < getattr(model, 'nsub_ms', 1):
                    # the fitted card needs fewer substeps than an earlier trial asked for: size down once per round
                    # (a compile, but free runs at the needed count from here on)
                    same, old = nmodel is model, model
                    model = Model(L, spec, grid, r_imu=r_imu, multistep=multistep, nsub=need, yaw_bias=yb)
                    model._D = dict(model._D, x0=old._D['x0'])
                    model.calls = {k: old.calls.get(k, 0) for k in model.calls}
                    nmodel = model if same else Model(L, spec, nmodel.grid, r_imu=r_imu, multistep=multistep,
                                                      nsub=need, yaw_bias=yb)
                    model.nsub_cap = nmodel.nsub_cap = nsub_cap
                    nsub_log.append(dict(at=f'round {rnd} (down)', nsub=model.nsub, nsub_ms=model.nsub_ms))
            if refit_noise and rnd < (rounds if noise_rounds is None else noise_rounds):
                if nmodel is not model:
                    nmodel.init_yaw_bias(theta)
                r1 = minimize(wrap(nmodel.value_and_grad, noise_f, theta), zof(theta, noise_f), jac=True,
                              method='L-BFGS-B', options=dict(maxiter=maxiter_noise, maxcor=30))
                theta = thof(r1.x, noise_f, theta)
                nit += int(r1.nit)
                if not r1.success and 'ITERATIONS REACHED LIMIT' not in str(r1.message).upper():
                    warn.append(f'noise stage: {r1.message}')
            T['noise'] += time.time() - tn
            ts = time.time()
            yb_init = model.init_yaw_bias(theta)            # None without the heading-bias state
            xs = model.states(theta)
            T['states'] += time.time() - ts
            tg = time.time()
            if rnd == 0 and delay_grid:
                theta = _grid_start(lambda th: model.ms_value(th, xs), theta, L, delay_grid, verbose)
            T['grid'] += time.time() - tg
            td = time.time()
            if not model.has_windows:
                msg = 'no free-run window: segments shorter than the multistep horizon'
                nll = float(model.ms_value(theta, xs))
            elif solver == 'lm':
                budget = maxiter_lm if maxiter_lm else maxiter
                lam_c = 1e-3
                while True:
                    # after a substep raise, continue with the damping reached (a reset to 1e-3 retakes the long
                    # Gauss-Newton step that asked for the stiffer card in the first place)
                    theta, info = _lm(model, theta, xs, maxiter=budget, verbose=verbose,
                                      rtol=1e-3 if rnd < rounds - 1 else None, lam0=lam_c)
                    lam_c = max(1e-3, float(info.get('lam', 1e-3)))
                    lm_info.append(info)
                    nll, msg = info['cost'], info['message']
                    nit += info['iters']
                    budget -= info['iters']
                    # a step wanted a stiffer card than the substeps resolve: more substeps, continue from theta
                    if msg != 'substeps' or budget <= 0 or not raise_nsub(info['stiffer'], f'lm round {rnd}'):
                        break
            else:
                for _ in range(3):
                    vg = lambda th: model.ms_value_and_grad(th, xs)      # noqa: E731
                    r2 = minimize(wrap(vg, dyn_f, theta), zof(theta, dyn_f), jac=True, method='L-BFGS-B',
                                  options=opts)
                    theta = thof(r2.x, dyn_f, theta)
                    if model.fits_nsub(theta) or not raise_nsub(theta, f'lbfgs round {rnd}'):
                        break                    # refit from the result with the substeps it needs
                nll, msg = float(r2.fun), str(r2.message)
                nit += int(r2.nit)
            T['dyn'] += time.time() - td
            if verbose:
                print(f'  round {rnd}: sim J {nll:.1f} ({msg})', flush=True)
        tc = time.time()
        cov_m = np.diag(L.sd ** 2).astype(float)
        if cov == 'laplace':
            vg = lambda th: model.ms_value_and_grad(th, xs)      # noqa: E731
            cov_m[np.ix_(dyn_f, dyn_f)] = laplace_cov(_Sub(vg), theta, idx=np.where(dyn_f)[0])
            cov_m[np.ix_(noise_f, noise_f)] = laplace_cov(model, theta, idx=np.where(noise_f)[0])
        elif cov:
            if solver == 'lbfgs' and model.has_windows:  # the GN pieces come from a Jacobian at the end point
                _, info = _lm(model, theta, xs, maxiter=0)
                lm_info.append(info)
            if lm_info:
                info = lm_info[-1]
                ix = model.dyn_idx
                cov_m[np.ix_(ix, ix)] = info['cov_dyn']
                isl = np.flatnonzero(ims)
                cov_m[isl, isl] = info['var_scale']
            nidx = np.flatnonzero(noise_f)
            if refit_noise:
                cov_m[np.ix_(nidx, nidx)] = opg_cov(nmodel, theta, nidx)
            elif prev is not None and getattr(prev, 'cov', None) is not None:
                src = {n: i for i, n in enumerate(prev.layout.names)}
                pc = np.asarray(prev.cov, float)
                j = [src.get(L.names[i], -1) for i in nidx]
                ok = np.array([0 <= jj < pc.shape[0] for jj in j])
                if ok.all():
                    cov_m[np.ix_(nidx, nidx)] = pc[np.ix_(j, j)]
        cov = cov_m
        T['cov'] = time.time() - tc
        fin = lm_info[-1] if lm_info else {}
        if fin.get('message') in ('max iterations', 'stalled: damping', 'substeps'):
            warn.append(f"dynamics stage not converged: {fin['message']}" + (
                f' (warm refit: {maxiter_lm} iterations)' if nsub_growth and fin['message'] == 'max iterations'
                else ''))
        if solver == 'lbfgs' and 'ABNORMAL' in str(msg).upper():
            warn.append(f'dynamics stage: {msg}')
        if any(i.get('nonfinite') for i in lm_info):
            warn.append(f"{max(i.get('nonfinite', 0) for i in lm_info)} free-run residuals non-finite (left out)")
        # fall back to the start point when the fit ended worse than it (or non-finite) on the final start states
        th0 = theta.copy()
        th0[model.dyn_idx] = x0[model.dyn_idx]             # the start's dynamics, the fitted noise and scale
        j0 = float(model.ms_value(th0, xs)) if model.has_windows else np.inf
        j1 = float(model.ms_value(theta, xs)) if model.has_windows else nll
        if not (np.all(np.isfinite(theta)) and np.isfinite(j1)) or (np.isfinite(j0) and j1 > j0):
            warn.append(f'FALLBACK to the start point: fitted objective {j1:.1f} vs start {j0:.1f}')
            theta, nll = th0, j0
            ix = model.dyn_idx
            cov[np.ix_(ix, ix)] = np.diag(L.sd[ix] ** 2)
        timing.update(lm=[{k: v for k, v in i.items() if k not in ('cov_dyn', 'var_scale', 'stiffer', 'lam')}
                          for i in lm_info],
                      refit_noise=bool(refit_noise), rounds=int(rounds), nsub_cap=int(nsub_cap),
                      maxiter_lm=int(maxiter_lm))
    calls = {k: v for k, v in model.calls.items() if v}
    calls.update({f'noise_{k}': v for k, v in nmodel.calls.items() if v and nmodel is not model})
    timing.update({f'{k}_s': round(v, 2) for k, v in T.items()}, calls=calls, noise_chunks=int(nmodel.S),
                  total_s=round(time.time() - t0, 2))
    d = np.diag(cov)
    if not (np.all(np.isfinite(d)) and np.all(d > 0)):
        warn.append(f'covariance: {int(np.sum(~(np.isfinite(d) & (d > 0))))} non-finite/non-positive variances')
    if not model.fits_nsub(theta):
        warn.append(f'substeps: the card needs {model.need_nsub(theta)} (filter, free run), evaluated at '
                    f'{(model.nsub, getattr(model, "nsub_ms", None))} (cap {NSUB_CAP})')
    timing['nsub'] = nsub_log
    ybi = None
    if model.nyb:
        try:
            v = np.asarray(grid.valid, bool)
            xb = np.asarray(model.states(theta))[:model.S, :v.shape[1], model.ib]     # states run on padded K
            ybi = dict(on=True, q=float(np.exp(theta[L.sl['logQ_psi']][0])),
                       chunk_mean_deg=[round(float(np.degrees(np.mean(xb[c][v[c]]))), 1) for c in range(model.S)],
                       grid_init_deg=None if yb_init is None else [round(float(np.degrees(b)), 0) for b in yb_init])
        except Exception as ex:                      # diagnostics only
            ybi = dict(on=True, error=str(ex))
    card.theta, card.cov = theta, cov
    prior_info = card.info.get('prior', dict(kind='default'))
    card.info = dict(dofs=L.dofs, dt=dt, chunks=int(grid.t.shape[0]), blocks=list(grid.y), nll=nll, message=msg,
                     prior=prior_info,
                     multistep=model.ms, timing=timing, ok=not warn, warnings=warn,
                     nsub=dict(filter=int(model.nsub), free_run=getattr(model, 'nsub_ms', None),
                               stiff_rate=round(float(stiff_rate(L, theta)), 2)),
                     yaw_bias=ybi if ybi is not None else dict(on=False, reason=yb_off),
                     imu_tilt=None if grid.imu_tilt is None else {
                         k: (np.round(np.degrees(v), 2).tolist() if k in ('roll', 'pitch', 'sd') else v)
                         for k, v in grid.imu_tilt.items() if k in ('roll', 'pitch', 'sd', 'n_spans', 'applied', 'words')})
    return Fit(card, model, nll, nit, time.time() - t0, msg)


def _lm(model, theta, xs, maxiter=40, xtol=1e-3, ftol=1e-7, ctol=0.01, gtol=1e-4, lam0=1e-3, verbose=False,
        rtol=None):
    """Levenberg-Marquardt on the simulation-stage objective (the same as ``Model._ms_objective``): free-run residuals
    e / sd at the checkpoints plus the prior, in prior-whitened dynamics coordinates z; the Jacobian is one forward-mode
    pass over all dynamics coordinates. The horizon scale logS_ms enters only through sd: it is minimised exactly (per
    DOF, 1-D) at every Jacobian, so every step decreases the same objective. Non-finite free runs at the start are
    left out (counted); a trial step with a non-finite run is rejected. ``maxiter=0`` only evaluates the Jacobian
    (covariance). ``rtol``: also stop ('inexact') once an accepted step gains less than this fraction of the objective
    (rounds before the last). A trial step whose card needs more substeps than the Model's static ones
    (``Model.fits_nsub``) is never scored: the LM stops with message 'substeps' and ``info['stiffer']`` = that card,
    so ``fit`` rebuilds the Model and continues (past NSUB_CAP the step is rejected as infeasible). Returns (theta, info)
    with the Gauss-Newton covariance of the dynamics block (J'J + I in whitened coordinates) and the Fisher variance of
    logS_ms."""
    L = model.L
    mu, sd = np.asarray(L.mu, float), np.asarray(L.sd, float)
    idx = model.dyn_idx
    p = len(idx)
    isl = L.sl['logS_ms']
    th = np.array(theta, float)
    _, chk, _ = model._windows(model.Kp)
    frac = chk * model.dt * model.sub / model.ms['h']
    rp = lambda t: np.exp(t[L.sl['logR_pose']])               # noqa: E731
    n_jac = n_val = 0

    def sdC(t):
        return np.sqrt((np.exp(t[isl])[None, :] * frac[:, None]) ** 2 + rp(t)[None, :] ** 2)

    def cost(e, mm, t):
        s = sdC(t)
        return float(np.sum(mm * (0.5 * (e / s) ** 2 + np.log(s) + 0.5 * np.log(2 * np.pi)))
                     + 0.5 * np.sum(((t - mu) / sd) ** 2))

    def update_scale(t, e, mm):
        from scipy.optimize import minimize_scalar
        t = t.copy()
        A = np.sum(mm * e ** 2, axis=(0, 1))                  # (C, na)
        N = np.sum(mm, axis=(0, 1)) * np.ones_like(A)
        r2 = rp(t) ** 2
        for i, k in enumerate(range(isl.start, isl.stop)):
            def g(s):
                v = np.exp(2 * s) * frac ** 2 + r2[i]
                return float(np.sum(0.5 * A[:, i] / v + 0.5 * N[:, i] * np.log(v)) + 0.5 * ((s - mu[k]) / sd[k]) ** 2)
            r = minimize_scalar(g, bounds=(t[k] - 8.0, t[k] + 8.0), method='bounded', options=dict(xatol=1e-6))
            if r.fun <= g(t[k]):
                t[k] = r.x
        return t

    z = (th[idx] - mu[idx]) / sd[idx]
    lam, nu = lam0, 2.0
    msg, it, n_bad, last = 'max iterations', 0, 0, None
    stiffer = None                              # a trial card that needs more substeps (message 'substeps')
    while True:
        e, J, m = (np.asarray(v) for v in model.ms_jac(th, xs))
        n_jac += 1
        mm = np.broadcast_to(m[..., None], e.shape).astype(float)
        fin = np.isfinite(e) & np.all(np.isfinite(J), axis=-1)
        if it == 0:
            n_bad = int(np.sum((mm > 0) & ~fin))
        mm = np.where(fin, mm, 0.0)
        e = np.where(fin, e, 0.0)
        J = np.where(fin[..., None], J, 0.0)
        th = update_scale(th, e, mm)
        s = sdC(th)
        w = np.sqrt(mm) / s                         # mm: 0/1 mask times the quality weight (cost is linear in it)
        r = (e * w).reshape(-1)
        Jr = (J * w[..., None]).reshape(-1, p)
        g = Jr.T @ r + z
        A = Jr.T @ Jr + np.eye(p)
        c0 = cost(e, mm, th)
        if last is not None:
            dzmax, dc = last
            if dzmax < xtol:
                msg = 'converged: step'
                break
            if dc < max(ftol * abs(c0), ctol):       # ctol nats: a smaller gain moves theta well inside its sd
                msg = 'converged: cost'
                break
            if rtol and dc < rtol * abs(c0):
                msg = 'inexact'
                break
        if np.max(np.abs(g)) < gtol:
            msg = 'converged: gradient'
            break
        if it >= maxiter:
            break
        it += 1
        while True:
            dA = np.diag(A)
            dz = np.linalg.solve(A + lam * np.diag(dA), -g)
            tt = th.copy()
            tt[idx] = mu[idx] + sd[idx] * (z + dz)
            # the trial card is stiffer than the static substeps resolve (|z| > 1): never score it there (the
            # integrator would under-damp it). Backtrack along the step first (a long Gauss-Newton step can ask for
            # 12-48 substeps that a shorter one does not need: world seeds 22/24, 12-06, cold fit 155 -> 1250 s and
            # 168 -> 492 s with no accuracy change); if even STIFF_STEP of it is stiff (the iterate sits at the edge
            # and the data pulls it stiffer), stop so ``fit`` rebuilds the Model with the substeps that SHORT step
            # needs. Past NSUB_CAP: infeasible, damp like a rejected step.
            s_bt = 1.0
            while not model.fits_nsub(tt) and s_bt > STIFF_STEP:
                s_bt *= 0.5
                tt[idx] = mu[idx] + sd[idx] * (z + s_bt * dz)
            if not model.fits_nsub(tt):
                if max(model.need_nsub(tt)) <= model.nsub_cap:
                    msg, stiffer = 'substeps', tt
                    break
                lam *= nu
                nu *= 2.0
                if lam > 1e12:
                    break
                continue
            dz = s_bt * dz
            et, mt, _ = (np.asarray(v) for v in model.ms_err(tt, xs))
            n_val += 1
            mmt = np.broadcast_to(mt[..., None], et.shape).astype(float) * (mm > 0)
            ok = np.all(np.isfinite(et[mmt > 0]))
            ct = cost(np.where(mmt > 0, et, 0.0), mmt, tt) if ok else np.inf
            pred = -(g @ dz + 0.5 * dz @ A @ dz)
            rho = (c0 - ct) / pred if pred > 0 else -1.0
            if ok and rho > 0:
                lam *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                nu = 2.0
                th, z = tt, z + dz
                last = (float(np.max(np.abs(dz))), c0 - ct)
                if verbose:
                    print(f'  LM {it}: J {ct:.2f} (dz {last[0]:.3g}, lam {lam:.2g})', flush=True)
                break
            lam *= nu
            nu *= 2.0
            if lam > 1e12:
                break
        if msg == 'substeps':
            break
        if lam > 1e12:
            msg = 'stalled: damping'
            break
    Hi = np.linalg.inv(A)
    cov_dyn = Hi * np.outer(sd[idx], sd[idx])
    s = sdC(th)
    wsc = (np.exp(th[isl])[None, :] * frac[:, None]) ** 2 / s ** 2
    N = np.sum(mm, axis=(0, 1))
    var_scale = 1.0 / (np.sum(2.0 * N * wsc ** 2, axis=0) + 1.0 / sd[isl] ** 2)
    return th, dict(iters=it, n_jac=n_jac, n_val=n_val, cost=c0, message=msg, nonfinite=n_bad, cov_dyn=cov_dyn,
                    var_scale=var_scale, stiffer=stiffer, lam=lam)


def opg_cov(model, theta, idx):
    """Covariance of the filter-stage coordinates ``idx`` from the outer product of the per-step scores (BHHH; the
    innovations are independent under the model) plus the prior: one forward-mode filter pass instead of the 2p
    reverse-mode gradients of a finite-difference Hessian."""
    n, J = model.nll_steps_jac(theta, idx)
    J = np.asarray(J).reshape(-1, len(idx))
    J = J[np.all(np.isfinite(J), axis=1)]
    sd = np.asarray(model.L.sd, float)[idx]
    H = J.T @ J + np.diag(1.0 / sd ** 2)
    w, V = np.linalg.eigh(0.5 * (H + H.T))
    w = np.maximum(w, 1e-12 * max(w.max(), 1.0))
    return (V / w) @ V.T


def _grid_start(vf, theta, L, grid, verbose=False):
    """Start the simulation stage at the best (delay, lag) of a small grid, other coordinates fixed. Why: delay and
    lag trade off along a ridge with local optima; a warm start's delay can trap the local solver (world held-out seed
    14, 12-06: delay 0.365 vs 0.15 on the other seeds, 10 s error 1.43 vs EE 1.36 while PEM won the other 4 seeds).
    ``vf``: theta -> objective value (or (value, grad))."""
    i_d, i_l = L.sl['logdelay'].start, L.sl['loglag'].start

    def val(th):
        v = vf(th)
        return float(v[0] if isinstance(v, tuple) else v)
    best = (val(theta), theta[i_d], theta[i_l])
    for d in grid[0]:
        for lg in grid[1]:
            th = theta.copy()
            th[i_d], th[i_l] = np.log(d), np.log(lg)
            v = val(th)
            if np.isfinite(v) and v < best[0]:
                best = (v, th[i_d], th[i_l])
    out = theta.copy()
    out[i_d], out[i_l] = best[1], best[2]
    if verbose:
        print(f'  grid start: delay {np.exp(best[1]):.3f} lag {np.exp(best[2]):.3f} (J {best[0]:.1f})', flush=True)
    return out


class _Sub:
    """Adapter: laplace_cov over a plain value_and_grad function."""
    def __init__(self, vg):
        self.value_and_grad = vg


def laplace_cov(model, theta, rel=1e-4, idx=None):
    """Covariance from the Hessian of the negative log posterior, by central differences of the jitted gradient
    (2p gradient evaluations; forward-over-reverse through the filter scan compiles too slowly on a laptop)."""
    idx = np.arange(len(theta)) if idx is None else np.asarray(idx)
    p = len(idx)
    H = np.zeros((p, p))
    for c, i in enumerate(idx):
        h = rel * max(1.0, abs(theta[i]))
        e = np.zeros(len(theta))
        e[i] = h
        gp = np.asarray(model.value_and_grad(theta + e)[1])[idx]
        gm = np.asarray(model.value_and_grad(theta - e)[1])[idx]
        H[:, c] = (gp - gm) / (2 * h)
    H = 0.5 * (H + H.T)
    bad = ~np.isfinite(H)
    if bad.any():                                   # a non-finite gradient at a step: that coordinate gets no information
        import warnings
        warnings.warn(f'laplace_cov: {int(bad.any(axis=0).sum())} coordinates with non-finite curvature')
        rows = bad.any(axis=0)
        H[rows, :] = 0.0
        H[:, rows] = 0.0
        H[rows, rows] = 1e-8
    w, V = np.linalg.eigh(H)
    w = np.maximum(w, 1e-8 * max(w.max(), 1.0))
    return (V / w) @ V.T


# ------------------------------------------------------------------------------------------- simulate
def simulate(card, spec, a_cmd, dt, x0_eta, x0_nu, b=None, volt=None, hold_until=0, nsub=None):
    """Free-run prediction (no measurement updates) of the card on commands a_cmd (N, n) from (eta, nu) on the active
    DOFs, constant disturbance b. ``hold_until``: the state is held at (x0_eta, x0_nu) for the first samples while the
    command pipeline (delay, lag) warms up on the logged history. ``nsub``: Heun substeps per dt (None:
    ``stiff_nsub``, coupled stiffness, unbucketed). numpy; returns (eta (N, na), nu (N, na))."""
    L = card.layout
    th = np.asarray(card.theta, float)
    na = len(L.dofs)
    delay, lag = float(np.exp(th[L.sl['logdelay']][0])), float(np.exp(th[L.sl['loglag']][0]))
    ae = SX.effective_commands(np, np.asarray(a_cmd, float), dt, delay, lag)
    pos = np.array([t.pos for t in spec.thrusters], float)
    dirs = np.array([t.dir for t in spec.thrusters], float)
    db = np.array([t.deadband for t in spec.thrusters], float)
    A = SX.allocation(np, (pos, dirs), th, L)
    vs = np.ones(len(ae)) if volt is None else np.asarray(volt, float)
    tau = (SX.thrust(np, L, th, ae, db, vs[:, None], tables=SX.thrust_tables(spec))) @ A.T
    M = SX.mass_matrix(np, L, th)
    bb = np.zeros(na) if b is None else np.asarray(b, float)
    eta, nu = np.array(x0_eta, float), np.array(x0_nu, float)
    E, U = np.zeros((len(ae), na)), np.zeros((len(ae), na))
    ns = int(nsub) if nsub else min(stiff_nsub(L, th, dt, cap=4 * NSUB_CAP, bucket=False), 4 * NSUB_CAP)
    h = dt / ns
    vb = vbound(L.dofs)

    def f(e, n, t6):
        _, rpy = SX.pose_full(np, L, e)
        return SX.eta_dot(np, L, e, n), SX.accel(np, L, th, rpy, n, t6, bb, M=M)
    for k in range(len(ae)):
        E[k], U[k] = eta, nu
        if k < hold_until:
            continue
        for _ in range(ns):
            e1, n1 = f(eta, nu, tau[k])
            e2, n2 = f(eta + h * e1, nu + h * n1, tau[k])
            eta, nu = eta + 0.5 * h * (e1 + e2), np.clip(nu + 0.5 * h * (n1 + n2), -vb, vb)
    return E, U
