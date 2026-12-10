"""Bench re-implementation of ArduSub's MOTORDETECT mode (ArduSub >= 4.0), the field baseline for thruster setup
checks. Reimplemented from its documented behaviour (ArduSub mode_motordetect.cpp is GPLv3; no code copied):

  settle   all motors at 1500 us until the gyro magnitude squared stays below 0.01 (rad/s)^2 for 500 ms
  thrust   only the motor under test at 1500 +- 300 us (positive direction first) for 500 ms
  detect   each gyro axis -> +1 / 0 / -1 with thresholds roll 0.4, pitch 0.4, yaw 0.5 (rad/s), times the test
           direction; compared for exact equality with the motor's roll/pitch/yaw factors:
             equal         -> ok (any reversed flag cleared), next motor
             equal negated -> reversed (flag saved), next motor
             neither       -> "bad read": retry once in the negative direction; a second bad read ends the whole
                              test with "check thruster and frame" (later motors are never tested)
  motors   tested in index order; only roll/pitch/yaw response is checked (pure forward/lateral/vertical motors
           cannot match a non-zero factor vector), ArduPilot issue #32174 (stale MOT_n_DIRECTION).

Motor factors: ArduSub frames carry -1/0/+1 roll/pitch/yaw factors per motor; here they come from the description's
moment column (sign of each moment component; components below ``FACTOR_FRAC`` of the motor's largest moment are 0),
which reproduces the BlueROV2 Heavy vectored-6DOF factors.

The onboard gyro is the plant's true body rate plus the IMU model's white noise and a turn-on bias (generous to the
baseline: no filtering lag). ``tuned=True`` is the equal-tuning variant: thresholds scaled per vehicle
(``threshold_scale``) and thrust duration (``thrust_s``), the test continues after a failed motor instead of stopping.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FACTOR_FRAC = 0.4
THRESH = (0.4, 0.4, 0.5)          # rad/s roll, pitch, yaw (ArduSub documented constants)
SETTLE_GYRO_SQ = 0.01
SETTLE_S = 0.5
THRUST_S = 0.5
DELTA_US = 300
GYRO_SIGMA = 0.003                # world.sensors.IMU default gyro white noise (rad/s)
GYRO_BIAS_SD = 0.005
SETTLE_TIMEOUT_S = 30.0


@dataclass
class MDResult:
    status: list                   # per motor: ok | reversed | failed | untested
    duration_s: float
    log: list = field(default_factory=list)

    def words(self):
        return [f'motor {i + 1}: {s}' for i, s in enumerate(self.status)] + self.log


def factors(spec, frac=FACTOR_FRAC):
    """(n, 3) -1/0/+1 roll/pitch/yaw factor per motor from the described moment columns."""
    A = spec.allocation()
    out = np.zeros((spec.n, 3), int)
    for j in range(spec.n):
        m = A[3:, j]
        mx = np.abs(m).max()
        if mx <= 1e-9:
            continue
        out[j] = np.where(np.abs(m) >= frac * mx, np.sign(m), 0).astype(int)
    return out


def run(plant, spec, n_channels=None, seed=0, tuned=False, threshold_scale=1.0, thrust_s=THRUST_S, factor_frac=FACTOR_FRAC, dt=0.02):
    """Drive ``plant`` (world.plant.Plant) through MOTORDETECT; returns per-motor status and the time it took."""
    rng = np.random.default_rng(seed)
    nch = plant.nch if n_channels is None else n_channels
    n = spec.n
    F = factors(spec, factor_frac if tuned else FACTOR_FRAC)
    thr = np.asarray(THRESH) * (threshold_scale if tuned else 1.0)
    bias = GYRO_BIAS_SD * rng.standard_normal(3)
    neutral = np.full(nch, 1500, int)
    status = ['untested'] * n
    msgs = []
    t_start = plant.t

    def gyro():
        return plant.state['nu'][3:6] + bias + GYRO_SIGMA * rng.standard_normal(3)

    def settle():
        still = 0.0
        t0 = plant.t
        while still < SETTLE_S:
            plant.step(neutral, dt)
            still = still + dt if float(np.sum(gyro() ** 2)) <= SETTLE_GYRO_SQ else 0.0
            if plant.t - t0 > SETTLE_TIMEOUT_S:
                return False
        return True

    for j in range(n):
        direction = 1
        done = False
        while not done:
            if not settle():
                msgs.append(f'motor {j + 1}: vehicle never settled')
                status[j] = 'untested'
                done = True
                break
            pwm = neutral.copy()
            pwm[j] = 1500 + DELTA_US * direction
            for _ in range(int(round((thrust_s if tuned else THRUST_S) / dt))):
                plant.step(pwm, dt)
            g = gyro()
            s = np.where(g > thr, 1, np.where(g < -thr, -1, 0)) * direction
            if np.array_equal(s, F[j]):
                status[j] = 'ok'
                done = True
            elif np.array_equal(s, -F[j]) and np.any(F[j]):
                status[j] = 'reversed'
                done = True
            elif direction == 1:
                msgs.append(f'motor {j + 1}: bad read, trying the other direction')
                direction = -1
            else:
                status[j] = 'failed'
                msgs.append(f'motor {j + 1}: check the thruster and the frame setup')
                done = True
        if status[j] == 'failed' and not tuned:
            break                                           # stock: the test ends at the first failed motor
    plant.step(neutral, dt)
    return MDResult(status, float(plant.t - t_start), msgs)
