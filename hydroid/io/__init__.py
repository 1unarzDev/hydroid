"""How hydroid talks to a vehicle. Everything above this layer (plans, TUI, watch) uses the Vehicle interface:

    now() -> s, sleep(dt), sample() -> {stream: {field: array}}, send_body(e6), send_thrusters(a), stop()

Implementations: LoopbackVehicle (in-process test plant, below) and hydroid.ros.vehicle.RosVehicle (the two-topic
contract over ROS 2). Observe-only use (a team drives with its own controller) never calls send_*.
"""
from __future__ import annotations

import numpy as np


class LoopbackVehicle:
    """The loopback plant behind the Vehicle interface; sleep() advances the simulation (no wall clock)."""

    def __init__(self, plant):
        self.plant = plant
        self._last = None

    def now(self):
        return self.plant.t

    def sleep(self, dt):
        self.plant.advance(dt)

    def sample(self):
        return self.plant.measure()

    def send_body(self, e):
        self.plant.send_body(np.asarray(e, float))

    def send_thrusters(self, a):
        self.plant.send_thrusters(np.asarray(a, float))

    def stop(self):
        self.plant.send_body(np.zeros(6))
