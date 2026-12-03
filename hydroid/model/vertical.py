"""Decoupled vertical channel for submerged vehicles: heave, roll and pitch, each one degree of freedom.

    m_w  w_dot = -d1_w w - d2_w w|w| + F_net + tau_z            (F_net = weight - buoyancy, positive = sinks)
    I_p  p_dot = -d1_p p - k_p sin(phi)   + L_0 + tau_k          (k_p = W * BG_z, L_0 from a lateral CG-CB offset)
    I_q  q_dot = -d1_q q - k_q sin(theta) + M_0 + tau_m

At rest the vehicle settles at phi_0 = asin(L_0 / k_p), theta_0 = asin(M_0 / k_q): that static trim, the net
buoyancy and the vertical thrust needed to hold depth are the sub's "drift" (it sinks, floats up or hangs nose down).
Kept decoupled from the planar model on purpose (owner, 2026-12-03): planar + vertical channel, not full 6-DOF.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Vertical:
    m_w: float                     # heave mass incl. added mass, kg
    d1_w: float
    d2_w: float
    F_net: float                   # N, positive = negatively buoyant (sinks)
    I_p: float
    d1_p: float
    k_p: float                     # N m / rad (small angle); W * BG_z
    L_0: float
    I_q: float
    d1_q: float
    k_q: float
    M_0: float

    def accel(self, w, phi, theta, p, q, tau_z, tau_k, tau_m):
        wd = (-self.d1_w * w - self.d2_w * w * abs(w) + self.F_net + tau_z) / self.m_w
        pd = (-self.d1_p * p - self.k_p * np.sin(phi) + self.L_0 + tau_k) / self.I_p
        qd = (-self.d1_q * q - self.k_q * np.sin(theta) + self.M_0 + tau_m) / self.I_q
        return wd, pd, qd

    def trim(self):
        """Static roll and pitch (rad) at rest with no vertical command."""
        return (float(np.arcsin(np.clip(self.L_0 / self.k_p, -1, 1))) if self.k_p > 0 else float('nan'),
                float(np.arcsin(np.clip(self.M_0 / self.k_q, -1, 1))) if self.k_q > 0 else float('nan'))
