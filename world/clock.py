"""When each sample was taken, when the logger got it, and on whose clock.

Real logs (owner boat protocol.md): every stream has its own native rate and an independent acquisition phase;
``t_src`` is the acquisition time mapped into the logger's monotonic clock, ``t_mono`` (here ``t_rx``) the logger's
receipt time, and ``t_rx = t_src + source age`` with the age centred on a nominal latency plus scheduling jitter.
Streams recorded on another computer (an optical/mocap PC, a second bag) carry that computer's clock: an offset of
-0.32 to +0.58 s and oscillator drift relative to the vehicle (owner logs; lab/est/logsim.py DEFECT_MODEL, measured
on DFKI D1). Samples go missing at random and in bursts. A logger receives in FIFO order per stream: a later
acquisition is never received before an earlier one.

Times here: ``tau`` is the plant's true time (hidden); a clock domain maps it to logged time
``t = tau * (1 + drift) + offset``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class StreamConfig:
    """Timing and loss of one logged stream. Every default is a source-cited or ASSUMED value; see ``src``."""
    rate: float                         # Hz, native
    latency: float = 0.0                # s, nominal source age (t_rx - t_src)
    jitter: float | None = None         # s, sd of the age around ``latency``; None = 0.1 * latency (owner rates.csv
    #                                     latency_tolerance_fraction 0.3 read as a 3-sigma band)
    period_jitter: float = 0.01         # sd of each sample period as a fraction of 1/rate (ASSUMED; sweep 0-0.1)
    spike_p: float = 0.002              # prob. of an extra scheduling delay per sample (ASSUMED; sweep 0-0.02)
    spike_s: float = 0.02               # mean of that extra delay, exponential (ASSUMED; sweep 0.005-0.1 s)
    drop: float = 0.0                   # prob. a sample is lost (independent)
    burst_per_min: float = 0.0          # Poisson rate of dropout bursts
    burst_s: tuple = (0.2, 1.0)         # burst length range, uniform (s)
    domain: str = 'vehicle'             # clock domain the stream is stamped and received in
    stamp: str = 'source'               # 'source': t = acquisition time; 'receipt': t = t_rx (stack stamps on arrival)
    phase: float | None = None          # acquisition phase in [0, 1/rate); None = random
    src: str = 'ASSUMED'

    def age_sd(self):
        return 0.1 * self.latency if self.jitter is None else self.jitter


@dataclass
class ClockDomain:
    offset: float = 0.0                 # s
    drift: float = 0.0                  # fractional (1e-6 = 1 ppm)

    def __call__(self, tau):
        return np.asarray(tau, float) * (1.0 + self.drift) + self.offset

    def inverse(self, t):
        return (np.asarray(t, float) - self.offset) / (1.0 + self.drift)


# vehicle oscillator vs true time; second-computer skew vs the vehicle (owner logs -0.32..+0.58 s)
VEHICLE_DRIFT_PPM = 20.0     # ASSUMED (typical crystal +-20 ppm); sweep 0-100 ppm. Owner clock.csv: "oscillator drift"
EXTERNAL_OFFSET = (-0.32, 0.58)   # s; owner logs / lab/est/logsim.py DEFECT_MODEL['offset'] (DFKI D1 per-run offsets)
EXTERNAL_DRIFT_PPM = 50.0    # ASSUMED (unsynced PCs, NTP off); sweep 0-200 ppm


def draw_domains(names, rng, skew=True):
    """One ClockDomain per name. 'vehicle' keeps offset 0 (the log's own clock) with small drift; every other domain
    gets an offset in EXTERNAL_OFFSET and EXTERNAL_DRIFT_PPM drift (or none with skew=False)."""
    out = {}
    for n in names:
        if n == 'vehicle':
            out[n] = ClockDomain(0.0, rng.uniform(-1, 1) * VEHICLE_DRIFT_PPM * 1e-6 if skew else 0.0)
        else:
            out[n] = ClockDomain(float(rng.uniform(*EXTERNAL_OFFSET)) if skew else 0.0,
                                 rng.uniform(-1, 1) * EXTERNAL_DRIFT_PPM * 1e-6 if skew else 0.0)
    return out


@dataclass
class Timing:
    """Sample times of one stream. ``tau`` true acquisition times (for the sensor model), ``t`` and ``t_rx`` logged
    stamp and receipt time in the stream's clock domain; ``age`` = t_rx - t_src (both in that domain)."""
    tau: np.ndarray
    t: np.ndarray
    t_rx: np.ndarray
    age: np.ndarray
    dropped: np.ndarray = field(default=None)   # true acquisition times lost to random/burst dropouts

    def keep(self, m):
        m = np.asarray(m, bool)
        return Timing(self.tau[m], self.t[m], self.t_rx[m], self.age[m],
                      np.sort(np.concatenate([self.dropped, self.tau[~m]])))


def acquisition_times(cfg: StreamConfig, tau0, tau1, rng):
    """True acquisition instants in [tau0, tau1): native rate, random phase, small period jitter (no reordering)."""
    T = 1.0 / cfg.rate
    phase = rng.uniform(0, T) if cfg.phase is None else cfg.phase
    n = int(np.ceil((tau1 - tau0) / T)) + 2
    per = T * (1.0 + cfg.period_jitter * rng.standard_normal(n))
    per = np.clip(per, 0.2 * T, None)
    tau = tau0 + phase + np.concatenate([[0.0], np.cumsum(per[:-1])])
    return tau[tau < tau1]


def burst_mask(tau, cfg: StreamConfig, rng):
    """True where a sample survives dropout bursts and independent drops."""
    keep = np.ones(len(tau), bool)
    if len(tau) == 0:
        return keep
    span = tau[-1] - tau[0]
    if cfg.burst_per_min > 0:
        nb = rng.poisson(cfg.burst_per_min * span / 60.0)
        for a in rng.uniform(tau[0], tau[-1], nb):
            keep &= ~((tau >= a) & (tau < a + rng.uniform(*cfg.burst_s)))
    if cfg.drop > 0:
        keep &= rng.random(len(tau)) >= cfg.drop
    return keep


def ages(cfg: StreamConfig, n, rng):
    """Source ages: nominal latency + Gaussian jitter (clipped at 0.2x latency below), plus rare scheduling spikes."""
    sd = cfg.age_sd()
    a = cfg.latency + sd * rng.standard_normal(n)
    a = np.maximum(a, 0.2 * cfg.latency)
    if cfg.spike_p > 0:
        sp = rng.random(n) < cfg.spike_p
        a = a + sp * rng.exponential(cfg.spike_s, n)
    return a


def receive(tau, cfg: StreamConfig, dom: ClockDomain, rng):
    """Stamps for samples acquired at true times ``tau``: t_src in the domain, t_rx = t_src + age, made FIFO
    (non-decreasing) and the age recomputed; with stamp='receipt' the logged t is t_rx itself."""
    t_src = dom(tau)
    a = ages(cfg, len(tau), rng)
    t_rx = np.maximum.accumulate(t_src + a) if len(tau) else t_src + a
    age = t_rx - t_src
    t = t_rx.copy() if cfg.stamp == 'receipt' else t_src
    return Timing(np.asarray(tau, float), t, t_rx, age, np.zeros(0))


def schedule(cfg: StreamConfig, tau0, tau1, dom: ClockDomain, rng):
    """Full timing of one stream over the true interval [tau0, tau1): acquisition, losses, ages."""
    tau = acquisition_times(cfg, tau0, tau1, rng)
    tm = receive(tau, cfg, dom, rng)
    return tm.keep(burst_mask(tau, cfg, rng))
