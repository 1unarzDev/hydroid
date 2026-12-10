"""Battery: a series-cell pack with OCV(SoC), ohmic resistance and one RC polarization branch (Thevenin model).

    V_term = n_s OCV_cell(SoC) - I R0 - v1,      dv1/dt = (I R1 - v1) / tau1,      dSoC/dt = -I / (3600 Q)

(Plett 2015, "Battery Management Systems vol. 1", ch. 2 equivalent-circuit model; Chen & Rincon-Mora 2006,
IEEE Trans. Energy Conversion 21(2):504-511, for the RC structure.) The current is the sum of the thrusters'
battery currents (world.thrusters, fitted to the T200 data) plus a hotel load, so the terminal voltage sags under
load and drifts down over a session: 16.8 V full -> ~14-15 V under several T200s at high throttle, i.e. the
"16.8 -> 14 V, about -20 % thrust" of REALITY.md.

The per-cell OCV table is a typical LiPo resting-voltage curve; every constant carries a source string or
'ASSUMED' with a suggested sweep range.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# per-cell resting voltage vs SoC (0..1 step 0.05)
OCV_SOC = np.linspace(0.0, 1.0, 21)
OCV_CELL = np.array([3.27, 3.61, 3.69, 3.71, 3.73, 3.75, 3.77, 3.79, 3.80, 3.82, 3.84,
                     3.85, 3.87, 3.91, 3.95, 3.98, 4.02, 4.08, 4.11, 4.15, 4.20])

SOURCES = {
    'OCV_CELL': 'ASSUMED typical LiPo resting-voltage-vs-SoC curve (vendor LiPo charts; 4.20 V full, 3.27 V empty; '
                'shape as Chen & Rincon-Mora 2006 Fig. 7). Sweep: shift +-0.05 V/cell',
    'cells': '[REALITY.md] 4S LiPo (16.8 V full)',
    'capacity_ah': 'ASSUMED 10 Ah (sweep 5-18 Ah; Blue Robotics Li-ion pack 15.6/18 Ah, typical 4S LiPo 5-16 Ah)',
    'R0': 'ASSUMED pack + wiring ohmic resistance 0.03 ohm (sweep 0.01-0.06; 4S LiPo 10 Ah ~ 4x3-5 mOhm cells '
          'plus connectors, wiring and the power module). Chosen so 4 T200 near full throttle sag ~1.5-3 V, '
          'consistent with [D1]/[D2] 0.6-1.1 V per 100 N (docs/SOURCES.md)',
    'R1/tau1': 'ASSUMED polarization branch R1 0.015 ohm, tau1 30 s (sweep R1 0-0.03, tau1 10-100 s; '
               'Chen & Rincon-Mora 2006 transient branch time constants tens of seconds)',
    'hotel_a': 'ASSUMED hotel load 1.5 A (computer, sensors, lights off; sweep 0.5-3 A)',
    'soc0': 'ASSUMED initial SoC drawn by the scenario (sweep 0.6-1.0)',
}


@dataclass
class Battery:
    cells: int = 4
    capacity_ah: float = 10.0
    R0: float = 0.03
    R1: float = 0.015
    tau1: float = 30.0
    hotel_a: float = 1.5
    soc0: float = 0.95

    def params(self) -> np.ndarray:
        """[cells, capacity_ah, R0, R1, tau1, hotel_a] for the numba side."""
        return np.array([self.cells, self.capacity_ah, self.R0, self.R1, self.tau1, self.hotel_a], float)

    def ocv(self, soc):
        return self.cells * np.interp(np.clip(soc, 0.0, 1.0), OCV_SOC, OCV_CELL)

    def terminal(self, soc, current, v1=0.0):
        """Terminal voltage at a given SoC, current (A) and polarization voltage."""
        return self.ocv(soc) - current * self.R0 - v1


def ocv_tables():
    return OCV_SOC.copy(), OCV_CELL.copy()
