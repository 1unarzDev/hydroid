"""Blue Robotics T200 static thrust map from the public performance data (Sept 2019, 10-20 V).

Source: "T200-Public-Performance-Data-10-20V-September-2019.xlsx" (Blue Robotics; a copy ships in the D2 repo,
rosbags/T200/). Read with the standard library only (an xlsx is a zip of XML); the file is treated as data.
The map is thrust(PWM, battery voltage) in newtons: linear in PWM within each voltage sheet, then linear in voltage
(clipped to 10-20 V). It is a bench (bollard, single thruster, no hull interaction) curve: on a vehicle it is only an
estimate of thrust, which is exactly why qualification must treat "thrust from command" as uncertain.
"""
from __future__ import annotations

import zipfile
import xml.etree.ElementTree as ET

import numpy as np

KGF = 9.80665
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _read_sheets(path):
    z = zipfile.ZipFile(path)
    names = [s.get("name") for s in ET.fromstring(z.read("xl/workbook.xml")).find("m:sheets", _NS)]
    ss = ["".join(t.itertext()) for t in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS)]
    out = {}
    for i, name in enumerate(names, start=1):
        rows = []
        sh = ET.fromstring(z.read(f"xl/worksheets/sheet{i}.xml"))
        for row in sh.find("m:sheetData", _NS):
            vals = []
            for c in row:
                v = c.find("m:v", _NS)
                vals.append(None if v is None else (ss[int(v.text)] if c.get("t") == "s" else v.text))
            rows.append(vals)
        out[name.strip()] = rows
    return out


class T200Map:
    def __init__(self, volts, pwm, thrust_n):
        self.volts = np.asarray(volts, float)       # (S,)
        self.pwm = np.asarray(pwm, float)           # (P,) common PWM grid
        self.thrust = np.asarray(thrust_n, float)   # (S, P) newtons

    @classmethod
    def from_xlsx(cls, path):
        sheets = _read_sheets(path)
        volts, curves = [], []
        for name, rows in sheets.items():
            if not name.upper().endswith("V") or not name[:-1].strip().isdigit():
                continue
            hdr = [str(h).strip().lower() if h else "" for h in rows[0]]
            ip = next(i for i, h in enumerate(hdr) if h.startswith("pwm"))
            iff = next(i for i, h in enumerate(hdr) if h.startswith("force"))
            data = np.array([[float(r[ip]), float(r[iff])] for r in rows[1:]
                             if len(r) > max(ip, iff) and r[ip] is not None and r[iff] is not None])
            data = data[np.argsort(data[:, 0])]
            volts.append(float(name[:-1]))
            curves.append(data)
        order = np.argsort(volts)
        grid = np.arange(1100.0, 1900.0 + 1e-9, 4.0)
        thr = np.array([np.interp(grid, curves[k][:, 0], curves[k][:, 1]) * KGF for k in order])
        return cls(np.array(volts)[order], grid, thr)

    def thrust_n(self, pwm, volt):
        """Thrust (N) for PWM (us) at battery voltage (V); broadcasting over arrays."""
        pwm = np.clip(np.asarray(pwm, float), self.pwm[0], self.pwm[-1])
        v = np.clip(np.broadcast_to(np.asarray(volt, float), pwm.shape), self.volts[0], self.volts[-1])
        j = np.clip(np.searchsorted(self.volts, v) - 1, 0, len(self.volts) - 2)
        w = (v - self.volts[j]) / (self.volts[j + 1] - self.volts[j])
        lo = np.empty_like(pwm)
        hi = np.empty_like(pwm)
        for k in range(len(self.volts) - 1):
            m = j == k
            if np.any(m):
                lo[m] = np.interp(pwm[m], self.pwm, self.thrust[k])
                hi[m] = np.interp(pwm[m], self.pwm, self.thrust[k + 1])
        return (1 - w) * lo + w * hi

    def deadband_us(self, volt=16.0, tol_n=0.05):
        f = self.thrust_n(self.pwm, volt)
        z = self.pwm[np.abs(f) < tol_n]
        return (float(z.min()), float(z.max())) if z.size else (1500.0, 1500.0)


def normalized_to_pwm(u, pwm_min=1100.0, pwm_max=1900.0):
    """PX4 reversible motor output: normalised thrust setpoint [-1, 1] -> PWM (linear; NaN = motor stopped -> 1500)."""
    u = np.nan_to_num(np.asarray(u, float), nan=0.0)
    return 0.5 * (pwm_min + pwm_max) + 0.5 * (pwm_max - pwm_min) * np.clip(u, -1, 1)


def allocation_matrix(thrusters):
    """B (6, n): body wrench per unit thrust of each thruster, from meta["thrusters"] {pos, dir} (FRD)."""
    P = np.asarray(thrusters["pos"], float)
    D = np.asarray(thrusters["dir"], float)
    D = D / np.linalg.norm(D, axis=1, keepdims=True)
    return np.vstack([D.T, np.cross(P, D).T])


def thruster_forces(log, tmap, t, volt_override=None):
    """Per-thruster thrust (N) at times t from the logged command (zero-order hold) and battery voltage."""
    u = log.interp("cmd", "u", t, hold=True)
    pwm = u if log.meta["cmd_kind"] == "pwm_us" else normalized_to_pwm(u)
    if volt_override is not None:
        v = np.full(len(t), float(volt_override))
    elif "battery" in log:
        v = log.interp("battery", "voltage", t)
    else:
        v = np.full(len(t), 16.0)
    return tmap.thrust_n(pwm, v[:, None])


def body_wrench(log, tmap, t, volt_override=None):
    """Estimated body wrench tau (N, 6) = B F(cmd, V); thrust is *estimated from command*, not measured."""
    F = thruster_forces(log, tmap, t, volt_override)
    return F @ allocation_matrix(log.meta["thrusters"]).T
