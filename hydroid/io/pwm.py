"""The one PWM <-> effort map (per channel: neutral, span, reversed).

effort = sign * (pwm - neutral) / span, clipped to [-1, 1]; sign = -1 on a reversed channel. Used for the
per-thruster readback (``io.thrusters`` of type pwm: ROS taps and bags), the RC override sink (per body axis) and
the crane export. A deadband is a property of the thrust curve, not of this map (docs/GLOSSARY.md "thrust-intent
space": +1 is full thrust along the thruster's described axis once the stack's wiring flip is undone).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

NEUTRAL, SPAN = 1500.0, 400.0


@dataclass(frozen=True)
class PwmMap:
    neutral: float = NEUTRAL
    span: float = SPAN
    reversed: Optional[Sequence[bool]] = None      # per channel; None = none reversed

    @classmethod
    def of(cls, cfg, n=None):
        """From a sidecar block such as ``io.thrusters`` ({neutral, span, reversed}); defaults when not a dict."""
        if not isinstance(cfg, dict):
            return cls(reversed=None if n is None else (False,) * n)
        rev = cfg.get('reversed')
        if rev is None and n is not None:
            rev = (False,) * n
        return cls(float(cfg.get('neutral', NEUTRAL)), float(cfg.get('span', SPAN)),
                   None if rev is None else tuple(bool(x) for x in rev))

    def sign(self, n):
        if self.reversed is None:
            return np.ones(n)
        s = np.where(np.asarray(self.reversed, bool), -1.0, 1.0)
        if len(s) != n:
            raise ValueError(f'reversed has {len(s)} entries for {n} channels')
        return s

    def to_effort(self, pwm):
        p = np.asarray(pwm, float)
        return np.clip(self.sign(p.shape[-1]) * (p - self.neutral) / self.span, -1.0, 1.0)

    def readback(self, values, kind='pwm'):
        """A per-thruster readback in thrust-intent space: PWM pulses through the map, or efforts (``kind`` float)
        with the same per-channel sign (a stack that reads back efforts after its own wiring flip needs it too)."""
        v = np.asarray(values, float)
        if kind == 'pwm':
            return self.to_effort(v)
        return np.clip(self.sign(v.shape[-1]) * v, -1.0, 1.0)

    def to_pwm(self, effort):
        e = np.clip(np.nan_to_num(np.asarray(effort, float)), -1.0, 1.0)
        return self.neutral + self.sign(e.shape[-1]) * self.span * e
