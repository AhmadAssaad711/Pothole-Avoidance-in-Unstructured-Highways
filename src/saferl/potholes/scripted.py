"""Scripted reference maneuvers for reward calibration and diagnostics.

All controllers emit *physical* accelerations (m/s^2) for the PPO wrapper's
physical action box; the simulator's own normalisation is untouched.  The
baseline lateral behaviour of every maneuver is "hold the initial lateral
position", so maneuvers differ only in how they treat the potholes.

* ``hold_speed`` - track the cruise target, keep the initial line;
* ``brake_cross:<v>`` - slow to ``v`` m/s before each pothole, hold it until
  the rear axle has passed, then recover the cruise target;
* ``bypass`` - keep speed; steer to the nearest contact-free lateral
  position for each upcoming pothole, then return to the initial line;
* ``bypass_brake:<v>`` - ``bypass`` where a contact-free corridor exists,
  ``brake_cross:<v>`` where none does (the intended v2 behaviour);
* ``wait`` - brake to a standstill and wait for the time limit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .geometry import Pothole
from .scenarios import contact_free_center_intervals

SPEED_GAIN = 1.5
LATERAL_KP = 1.2
LATERAL_KD = 2.2
COMFORT_DECEL = 2.5


@dataclass
class ScriptedController:
    maneuver: str
    cruise_mps: float
    accel_limit: float = 3.0

    def __post_init__(self) -> None:
        self.crossing_speed = None
        self.bypass = self.maneuver == "bypass"
        if self.maneuver.startswith("brake_cross:"):
            self.crossing_speed = float(self.maneuver.split(":", 1)[1])
        elif self.maneuver.startswith("bypass_brake:"):
            self.crossing_speed = float(self.maneuver.split(":", 1)[1])
            self.bypass = True
        elif self.maneuver not in {"hold_speed", "bypass", "wait"}:
            raise ValueError(f"unknown maneuver {self.maneuver!r}")
        self._home_y: float | None = None

    def reset(self, task: Any) -> None:
        self._home_y = float(task.scenario.initial_state.y_m)

    def _upcoming(self, task: Any) -> Pothole | None:
        wheels = task.experiment.wheels
        x = task.unwrapped_x_m
        pending = [p for p in task.scenario.potholes if x + wheels.rear_axle_offset_m <= p.far_edge_x_m]
        return min(pending, key=lambda p: p.near_edge_x_m) if pending else None

    def action(self, task: Any) -> np.ndarray:
        base = task.base
        ego = base.vehicle
        vx, vy, y = float(ego.vx), float(ego.vy), float(ego.position[1])
        wheels = task.experiment.wheels
        target_speed = self.cruise_mps
        target_y = self._home_y
        pothole = self._upcoming(task)
        if self.maneuver == "wait":
            target_speed = 0.0
        elif pothole is not None:
            distance = pothole.near_edge_x_m - (task.unwrapped_x_m + wheels.front_axle_offset_m)
            intervals = ()
            if self.bypass and distance <= task.experiment.observation.preview_m:
                group = [
                    p for p in task.scenario.potholes
                    if abs(p.center_x_m - pothole.center_x_m) < 3.0
                ]
                intervals = contact_free_center_intervals(
                    group, wheels, task.experiment.scenario_space.center_y_bounds_m
                )
                if intervals:
                    margin = 0.15
                    candidates = []
                    for low, high in intervals:
                        lo, hi = low + margin, high - margin
                        if hi < lo:
                            lo = hi = 0.5 * (low + high)
                        candidates.append(float(np.clip(self._home_y, lo, hi)))
                    target_y = min(candidates, key=lambda c: abs(c - y))
            if self.crossing_speed is not None and not intervals:
                v_c = self.crossing_speed
                brake_distance = max(vx * vx - v_c * v_c, 0.0) / (2.0 * COMFORT_DECEL) + 3.0
                if distance <= brake_distance:
                    target_speed = v_c
        ax = float(np.clip(SPEED_GAIN * (target_speed - vx), -self.accel_limit, self.accel_limit))
        ay = float(np.clip(LATERAL_KP * (target_y - y) - LATERAL_KD * vy, -self.accel_limit, self.accel_limit))
        return np.array([ax, ay], dtype=np.float32)


DEFAULT_CROSSING_SPEEDS = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0)


def default_maneuvers(crossing_speeds=DEFAULT_CROSSING_SPEEDS, combined: bool = False) -> list[str]:
    maneuvers = ["hold_speed", "bypass", "wait"] + [f"brake_cross:{v:g}" for v in crossing_speeds]
    if combined:
        maneuvers += [f"bypass_brake:{v:g}" for v in crossing_speeds]
    return maneuvers
