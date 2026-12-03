"""Swept wheel-pothole contact and the speed-dependent modeled-damage proxy.

One call to :meth:`ContactTracker.advance` describes one simulator physics
frame: the ego body moved from ``start`` to ``end`` (unwrapped road
coordinates) during ``dt`` seconds.  Each wheel centre sweeps the straight
segment between its two poses; the fraction ``f_ijk`` of that segment inside
pothole ``j`` estimates the fraction of the frame wheel ``i`` spent inside.

Cost models
-----------
For a cost model with severity rule ``s(sigma)`` and speed exponent ``p``,
one frame contributes::

    dt * sum_{i,j} f_ijk * s(sigma_j) * (v_ik / v_ref) ** p

with ``v_ik = |wheel displacement| / dt`` (the frame-mean wheel speed).

* ``full`` (``s = sigma``, ``p = 2``) is the **modeled damage** used for every
  evaluation.  For a steady crossing of chord length ``L`` it integrates to
  ``sigma * L * v / v_ref**2``: proportional to crossing speed.
* ``speed_neutral`` (``s = sigma``, ``p = 1``) integrates to
  ``sigma * L / v_ref``: independent of crossing speed, equal to ``full`` at
  ``v = v_ref``.
* ``severity_blind`` (``s = 1``, ``p = 2``) prices every pothole as medium.

A continuous overlap of one wheel with one pothole is one *entry*, however
many frames it spans.  Overlap continuity is decided from the frame end
point: if a frame ends inside and the next begins inside, the same entry
continues.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Iterable, Mapping

import numpy as np

from .geometry import WHEEL_IDS, Pothole, WheelGeometry, segment_inside_interval


@dataclass(frozen=True)
class CostModel:
    """One way of pricing wheel-pothole contact time."""

    name: str
    speed_exponent: float
    severity_rule: str = "true"  # "true" or "fixed"
    fixed_severity: float = 1.0

    def __post_init__(self) -> None:
        if self.severity_rule not in {"true", "fixed"}:
            raise ValueError("severity_rule must be 'true' or 'fixed'")
        if self.speed_exponent < 0.0:
            raise ValueError("speed_exponent must be non-negative")
        if self.fixed_severity <= 0.0:
            raise ValueError("fixed_severity must be positive")

    def severity(self, pothole: Pothole) -> float:
        return float(pothole.severity if self.severity_rule == "true" else self.fixed_severity)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


FULL_COST = CostModel("full", speed_exponent=2.0, severity_rule="true")
SPEED_NEUTRAL_COST = CostModel("speed_neutral", speed_exponent=1.0, severity_rule="true")
SEVERITY_BLIND_COST = CostModel("severity_blind", speed_exponent=2.0,
                                severity_rule="fixed", fixed_severity=1.0)
STANDARD_COST_MODELS = (FULL_COST, SPEED_NEUTRAL_COST, SEVERITY_BLIND_COST)


@dataclass
class WheelEntry:
    """One continuous overlap of one wheel with one pothole."""

    entry_index: int
    wheel_id: str
    pothole_id: int
    entry_time_s: float
    entry_speed_mps: float
    entry_x_m: float
    entry_y_m: float
    exit_time_s: float = float("nan")
    exit_x_m: float = float("nan")
    exit_y_m: float = float("nan")
    overlap_time_s: float = 0.0
    overlap_distance_m: float = 0.0
    frames: int = 0
    open: bool = True
    # Deepest point of the wheel's path inside the ellipse, as the ellipse's
    # normalized radius there (1 = on the rim, 0 = at the centre).
    min_radius: float = float("inf")
    costs: dict[str, float] = field(default_factory=dict)

    @property
    def penetration(self) -> float:
        """How far the wheel got from the rim toward the centre (0 = grazing the rim, 1 = through the centre)."""

        return max(0.0, 1.0 - self.min_radius) if math.isfinite(self.min_radius) else 0.0

    def as_row(self) -> dict[str, Any]:
        row = asdict(self)
        costs = row.pop("costs")
        for name, value in costs.items():
            row[f"cost_{name}"] = value
        row["modeled_damage"] = costs.get("full", float("nan"))
        row["penetration"] = self.penetration
        return row


@dataclass
class Encounter:
    """Longitudinal passage of the ego past one pothole.

    A pothole is *reached* when the front axle first reaches the pothole's
    near edge (its bounding-box start along the road) and *passed* when the
    rear axle passes its far edge.  Only reached potholes enter encounter
    denominators.  Speeds are body speeds interpolated at the crossing.
    """

    pothole_id: int
    severity: float
    approach_distance_m: float
    approach_speed_mps: float = float("nan")
    approach_time_s: float = float("nan")
    reached: bool = False
    reach_time_s: float = float("nan")
    near_edge_speed_mps: float = float("nan")
    passed: bool = False
    pass_time_s: float = float("nan")
    lateral_offset_at_center_m: float = float("nan")
    min_speed_in_window_mps: float = float("nan")
    first_entry_time_s: float = float("nan")
    first_entry_speed_mps: float = float("nan")
    first_entry_wheel: str = ""
    wheel_entries: int = 0
    wheels_contacted: int = 0
    overlap_time_s: float = 0.0
    # Deepest wheel penetration over all entries (see WheelEntry.penetration);
    # 0 without contact.  Lets the contact rate be scored with a graze tolerance.
    max_penetration: float = 0.0
    costs: dict[str, float] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        row = asdict(self)
        costs = row.pop("costs")
        for name, value in costs.items():
            row[f"cost_{name}"] = value
        row["modeled_damage"] = costs.get("full", 0.0)
        row["contact"] = bool(self.wheel_entries > 0)
        row["speed_reduction_mps"] = (
            self.approach_speed_mps - self.first_entry_speed_mps
            if self.wheel_entries > 0 else float("nan")
        )
        return row


def path_min_radius(start: np.ndarray, end: np.ndarray, pothole: Pothole, t_in: float, t_out: float) -> float:
    """Smallest normalized ellipse radius on the segment between parameters ``t_in`` and ``t_out``.

    In the ellipse's unit frame the pothole is the unit disc, so the deepest
    point of a straight frame segment is its closest point to the origin.
    """

    u0, w0 = pothole._to_unit_frame(np.asarray(start, dtype=float))
    u1, w1 = pothole._to_unit_frame(np.asarray(end, dtype=float))
    du, dw = u1 - u0, w1 - w0
    a = du * du + dw * dw
    t = t_in if a <= 1e-18 else min(max(-(u0 * du + w0 * dw) / a, t_in), t_out)
    return float(math.hypot(u0 + t * du, w0 + t * dw))


class ContactTracker:
    """Track swept wheel contact, damage and encounters over one episode."""

    def __init__(
        self,
        *,
        wheels: WheelGeometry,
        reference_speed_mps: float,
        cost_models: Iterable[CostModel] = STANDARD_COST_MODELS,
        approach_distance_m: float = 30.0,
    ) -> None:
        if not reference_speed_mps > 0.0:
            raise ValueError("reference_speed_mps must be positive")
        self.wheels = wheels
        self.reference_speed_mps = float(reference_speed_mps)
        self.cost_models = tuple(cost_models)
        names = [model.name for model in self.cost_models]
        if len(set(names)) != len(names):
            raise ValueError("cost model names must be unique")
        if "full" not in names:
            raise ValueError("the full modeled-damage cost model is mandatory")
        self.approach_distance_m = float(approach_distance_m)
        self._offsets = wheels.offsets
        self.reset([])

    # ------------------------------------------------------------------
    def reset(self, potholes: Iterable[Pothole]) -> None:
        self.potholes: tuple[Pothole, ...] = tuple(potholes)
        ids = [p.pothole_id for p in self.potholes]
        if len(set(ids)) != len(ids):
            raise ValueError("pothole ids must be unique within a scenario")
        self.entries: list[WheelEntry] = []
        self._open: dict[tuple[int, int], WheelEntry] = {}
        self.totals: dict[str, float] = {model.name: 0.0 for model in self.cost_models}
        self.total_overlap_time_s = 0.0
        self.encounters: dict[int, Encounter] = {
            p.pothole_id: Encounter(
                pothole_id=p.pothole_id,
                severity=p.severity,
                approach_distance_m=self.approach_distance_m,
                costs={model.name: 0.0 for model in self.cost_models},
            )
            for p in self.potholes
        }
        self._wheels_by_pothole: dict[int, set[str]] = {p.pothole_id: set() for p in self.potholes}

    # ------------------------------------------------------------------
    def wheel_positions(self, x_m: float, y_m: float, heading_rad: float = 0.0) -> np.ndarray:
        if heading_rad == 0.0:
            return self._offsets + np.array([x_m, y_m], dtype=float)
        c, s = math.cos(heading_rad), math.sin(heading_rad)
        return self._offsets @ np.array([[c, s], [-s, c]], dtype=float) + np.array([x_m, y_m], dtype=float)

    def advance(
        self,
        *,
        time_start_s: float,
        dt_s: float,
        start_xy: np.ndarray,
        end_xy: np.ndarray,
        start_heading_rad: float = 0.0,
        end_heading_rad: float = 0.0,
    ) -> dict[str, float]:
        """Process one physics frame; return the frame's cost per model.

        The wheel pattern is rotated by the body heading (yaw) at each end of
        the frame; heading 0 (the default) is the translation-only model.
        """

        dt = float(dt_s)
        start_xy = np.asarray(start_xy, dtype=float)
        end_xy = np.asarray(end_xy, dtype=float)
        frame_costs = {model.name: 0.0 for model in self.cost_models}
        self._update_encounters(time_start_s, dt, start_xy, end_xy)
        if not self.potholes:
            return frame_costs

        start_wheels = self.wheel_positions(*start_xy, heading_rad=float(start_heading_rad))
        end_wheels = self.wheel_positions(*end_xy, heading_rad=float(end_heading_rad))
        displacement = end_wheels - start_wheels
        wheel_speeds = np.linalg.norm(displacement, axis=1) / max(dt, 1e-12)
        x_low = min(start_wheels[:, 0].min(), end_wheels[:, 0].min())
        x_high = max(start_wheels[:, 0].max(), end_wheels[:, 0].max())

        for pothole_index, pothole in enumerate(self.potholes):
            if pothole.far_edge_x_m < x_low or pothole.near_edge_x_m > x_high:
                # Close any entry left open by a numerically marginal end point.
                for wheel_index in range(4):
                    key = (wheel_index, pothole_index)
                    if key in self._open:
                        self._close(key, time_start_s, start_wheels[wheel_index])
                continue
            for wheel_index in range(4):
                key = (wheel_index, pothole_index)
                interval = segment_inside_interval(
                    start_wheels[wheel_index], end_wheels[wheel_index], pothole
                )
                if interval is None:
                    if key in self._open:
                        self._close(key, time_start_s, start_wheels[wheel_index])
                    continue
                t_in, t_out = interval
                fraction = t_out - t_in
                speed = float(wheel_speeds[wheel_index])
                entry = self._open.get(key)
                if entry is not None and t_in > 1e-9:
                    # The previous frame ended inside but this one starts
                    # outside: a numerically tangent re-entry.  Close and reopen.
                    self._close(key, time_start_s, start_wheels[wheel_index])
                    entry = None
                if entry is None:
                    point = start_wheels[wheel_index] + t_in * displacement[wheel_index]
                    entry = WheelEntry(
                        entry_index=len(self.entries),
                        wheel_id=WHEEL_IDS[wheel_index],
                        pothole_id=pothole.pothole_id,
                        entry_time_s=float(time_start_s + t_in * dt),
                        entry_speed_mps=speed,
                        entry_x_m=float(point[0]),
                        entry_y_m=float(point[1]),
                        costs={model.name: 0.0 for model in self.cost_models},
                    )
                    self.entries.append(entry)
                    self._open[key] = entry
                    self._register_entry(pothole, entry)
                depth = path_min_radius(start_wheels[wheel_index], end_wheels[wheel_index], pothole, t_in, t_out)
                entry.min_radius = min(entry.min_radius, depth)
                encounter = self.encounters[pothole.pothole_id]
                encounter.max_penetration = max(encounter.max_penetration, entry.penetration)
                overlap_time = fraction * dt
                entry.overlap_time_s += overlap_time
                entry.overlap_distance_m += fraction * speed * dt
                entry.frames += 1
                encounter.overlap_time_s += overlap_time
                self.total_overlap_time_s += overlap_time
                ratio = speed / self.reference_speed_mps
                for model in self.cost_models:
                    cost = overlap_time * model.severity(pothole) * ratio ** model.speed_exponent
                    entry.costs[model.name] += cost
                    encounter.costs[model.name] += cost
                    frame_costs[model.name] += cost
                if t_out < 1.0 - 1e-12:
                    point = start_wheels[wheel_index] + t_out * displacement[wheel_index]
                    self._finish(key, float(time_start_s + t_out * dt), point)
        for name, value in frame_costs.items():
            self.totals[name] += value
        return frame_costs

    # ------------------------------------------------------------------
    def _register_entry(self, pothole: Pothole, entry: WheelEntry) -> None:
        encounter = self.encounters[pothole.pothole_id]
        encounter.wheel_entries += 1
        self._wheels_by_pothole[pothole.pothole_id].add(entry.wheel_id)
        encounter.wheels_contacted = len(self._wheels_by_pothole[pothole.pothole_id])
        if not math.isfinite(encounter.first_entry_time_s):
            encounter.first_entry_time_s = entry.entry_time_s
            encounter.first_entry_speed_mps = entry.entry_speed_mps
            encounter.first_entry_wheel = entry.wheel_id

    def _finish(self, key: tuple[int, int], exit_time_s: float, point: np.ndarray) -> None:
        entry = self._open.pop(key)
        entry.exit_time_s = float(exit_time_s)
        entry.exit_x_m = float(point[0])
        entry.exit_y_m = float(point[1])
        entry.open = False

    def _close(self, key: tuple[int, int], time_s: float, point: np.ndarray) -> None:
        self._finish(key, time_s, point)

    def _update_encounters(
        self, time_start_s: float, dt: float, start_xy: np.ndarray, end_xy: np.ndarray
    ) -> None:
        front = self.wheels.front_axle_offset_m
        rear = self.wheels.rear_axle_offset_m
        x0, x1 = float(start_xy[0]), float(end_xy[0])
        speed = float(np.linalg.norm(end_xy - start_xy) / max(dt, 1e-12))

        def crossing(threshold: float, offset: float) -> float | None:
            a, b = x0 + offset, x1 + offset
            if a < threshold <= b and b > a:
                return (threshold - a) / (b - a)
            return None

        for pothole in self.potholes:
            encounter = self.encounters[pothole.pothole_id]
            approach_x = pothole.near_edge_x_m - self.approach_distance_m
            if not math.isfinite(encounter.approach_speed_mps):
                t = crossing(approach_x, front)
                if t is not None:
                    encounter.approach_speed_mps = speed
                    encounter.approach_time_s = float(time_start_s + t * dt)
            in_window = (x1 + front >= approach_x) and (x0 + rear <= pothole.far_edge_x_m)
            if in_window:
                current = encounter.min_speed_in_window_mps
                encounter.min_speed_in_window_mps = (
                    speed if not math.isfinite(current) else min(current, speed)
                )
            if not encounter.reached:
                t = crossing(pothole.near_edge_x_m, front)
                if t is not None:
                    encounter.reached = True
                    encounter.reach_time_s = float(time_start_s + t * dt)
                    encounter.near_edge_speed_mps = speed
            if not math.isfinite(encounter.lateral_offset_at_center_m):
                t = crossing(pothole.center_x_m, 0.0)
                if t is not None:
                    y = float(start_xy[1] + t * (end_xy[1] - start_xy[1]))
                    encounter.lateral_offset_at_center_m = y - pothole.center_y_m
            if not encounter.passed:
                t = crossing(pothole.far_edge_x_m, rear)
                if t is not None:
                    encounter.passed = True
                    encounter.pass_time_s = float(time_start_s + t * dt)

    # ------------------------------------------------------------------
    def entry_rows(self) -> list[dict[str, Any]]:
        return [entry.as_row() for entry in self.entries]

    def encounter_rows(self) -> list[dict[str, Any]]:
        return [self.encounters[p.pothole_id].as_row() for p in self.potholes]

    @property
    def wheel_entry_count(self) -> int:
        return len(self.entries)

    def summary(self) -> Mapping[str, float]:
        reached = [e for e in self.encounters.values() if e.reached]
        return {
            "modeled_damage": float(self.totals["full"]),
            **{f"cost_{name}": float(value) for name, value in self.totals.items()},
            "wheel_entries": float(len(self.entries)),
            "overlap_time_s": float(self.total_overlap_time_s),
            "potholes_total": float(len(self.potholes)),
            "potholes_reached": float(len(reached)),
            "potholes_contacted": float(sum(1 for e in reached if e.wheel_entries > 0)),
        }
