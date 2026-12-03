"""Pothole ellipses, wheel geometry and exact segment-ellipse overlap.

Coordinates are road coordinates: ``x`` is the *unwrapped* forward position
along the periodic road (metres) and ``y`` is the lateral position measured
from the right road edge, as in ``lane_free_env``.  Every pothole is an
ellipse with a centre, two semi-axes and an orientation; its severity is a
positive, dimensionless multiplier.

The overlap primitive is exact for a straight segment: inside an ellipse the
squared normalised radius along the segment is a quadratic in the segment
parameter, so the inside set is one interval whose length is the overlap
fraction.  Within one physics frame the simulator integrates a constant
acceleration, so the true path is a parabola; at ``dt = 0.01 s`` and
``|a| <= 3 m/s^2`` its chord deviates from the arc by at most
``a dt^2 / 8 < 4e-5 m``, which the chord approximation ignores.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping

import numpy as np


WHEEL_IDS = ("front_left", "front_right", "rear_left", "rear_right")


@dataclass(frozen=True)
class Pothole:
    """One elliptical pothole.

    ``semi_major_m`` is measured along the orientation direction
    ``orientation_rad`` (counter-clockwise from the road's +x axis);
    ``semi_minor_m`` is perpendicular to it.  Constructors canonicalise
    ``semi_major_m >= semi_minor_m`` and ``orientation_rad in [0, pi)``, so one
    physical ellipse has one parameterisation.
    """

    pothole_id: int
    center_x_m: float
    center_y_m: float
    semi_major_m: float
    semi_minor_m: float
    orientation_rad: float
    severity: float

    def __post_init__(self) -> None:
        for name in ("center_x_m", "center_y_m", "semi_major_m", "semi_minor_m",
                     "orientation_rad", "severity"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"pothole {name} must be finite")
        if self.semi_major_m <= 0.0 or self.semi_minor_m <= 0.0:
            raise ValueError("pothole semi-axes must be positive")
        if self.semi_major_m < self.semi_minor_m:
            raise ValueError("semi_major_m must be >= semi_minor_m; use Pothole.make")
        if not 0.0 <= self.orientation_rad < math.pi:
            raise ValueError("orientation_rad must lie in [0, pi); use Pothole.make")
        if self.severity <= 0.0:
            raise ValueError("pothole severity must be positive")

    @classmethod
    def make(
        cls,
        pothole_id: int,
        center_x_m: float,
        center_y_m: float,
        semi_axis_1_m: float,
        semi_axis_2_m: float,
        orientation_rad: float,
        severity: float,
    ) -> "Pothole":
        """Build a pothole from any semi-axis order and any angle."""

        first, second = float(semi_axis_1_m), float(semi_axis_2_m)
        angle = float(orientation_rad)
        if second > first:
            first, second = second, first
            angle += 0.5 * math.pi
        angle = math.fmod(angle, math.pi)
        if angle < 0.0:
            angle += math.pi
        if angle >= math.pi:  # fmod rounding guard
            angle = 0.0
        return cls(int(pothole_id), float(center_x_m), float(center_y_m),
                   first, second, angle, float(severity))

    def with_severity(self, severity: float) -> "Pothole":
        return Pothole(self.pothole_id, self.center_x_m, self.center_y_m,
                       self.semi_major_m, self.semi_minor_m,
                       self.orientation_rad, float(severity))

    def shifted(self, dx_m: float) -> "Pothole":
        return Pothole(self.pothole_id, self.center_x_m + float(dx_m), self.center_y_m,
                       self.semi_major_m, self.semi_minor_m,
                       self.orientation_rad, self.severity)

    @property
    def half_extent_x_m(self) -> float:
        """Half-width of the axis-aligned bounding box along the road."""

        c, s = math.cos(self.orientation_rad), math.sin(self.orientation_rad)
        return math.sqrt((self.semi_major_m * c) ** 2 + (self.semi_minor_m * s) ** 2)

    @property
    def half_extent_y_m(self) -> float:
        """Half-width of the axis-aligned bounding box across the road."""

        c, s = math.cos(self.orientation_rad), math.sin(self.orientation_rad)
        return math.sqrt((self.semi_major_m * s) ** 2 + (self.semi_minor_m * c) ** 2)

    @property
    def near_edge_x_m(self) -> float:
        return self.center_x_m - self.half_extent_x_m

    @property
    def far_edge_x_m(self) -> float:
        return self.center_x_m + self.half_extent_x_m

    def contains(self, x_m: float, y_m: float) -> bool:
        return self.normalized_radius_sq(x_m, y_m) <= 1.0

    def normalized_radius_sq(self, x_m: float, y_m: float) -> float:
        u, w = self._to_unit_frame(np.array([x_m, y_m], dtype=float))
        return float(u * u + w * w)

    def _to_unit_frame(self, point: np.ndarray) -> tuple[float, float]:
        c, s = math.cos(self.orientation_rad), math.sin(self.orientation_rad)
        dx = float(point[0]) - self.center_x_m
        dy = float(point[1]) - self.center_y_m
        along = c * dx + s * dy
        across = -s * dx + c * dy
        return along / self.semi_major_m, across / self.semi_minor_m

    def chord_interval_at_y(self, y_m: float) -> tuple[float, float] | None:
        """Return the x-interval of the line ``y = y_m`` inside the ellipse."""

        start = np.array([self.near_edge_x_m - 1.0, y_m], dtype=float)
        end = np.array([self.far_edge_x_m + 1.0, y_m], dtype=float)
        interval = segment_inside_interval(start, end, self)
        if interval is None:
            return None
        t0, t1 = interval
        length = end[0] - start[0]
        return float(start[0] + t0 * length), float(start[0] + t1 * length)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.update(
            {
                "half_extent_x_m": self.half_extent_x_m,
                "half_extent_y_m": self.half_extent_y_m,
                "near_edge_x_m": self.near_edge_x_m,
                "far_edge_x_m": self.far_edge_x_m,
            }
        )
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Pothole":
        return cls(
            int(data["pothole_id"]),
            float(data["center_x_m"]),
            float(data["center_y_m"]),
            float(data["semi_major_m"]),
            float(data["semi_minor_m"]),
            float(data["orientation_rad"]),
            float(data["severity"]),
        )


@dataclass(frozen=True)
class WheelGeometry:
    """Wheel-centre points of the ego, relative to the body centre.

    Defaults describe a 3.5 m city car, matching the simulator's 3.5 m x 1.8 m
    body: a 2.40 m wheelbase placed symmetrically (front and rear overhang
    0.55 m) and a 1.50 m track, i.e. typical A-segment proportions (wheelbase
    about 68% of length, track about 83% of body width).  These are *wheel*
    dimensions; the 3.5 m x 1.8 m simulator body and the 3.6 m x 1.8 m CBF
    reference vehicle are separate quantities and are not used here.

    A wheel is represented by its centre point (the tyre contact-patch width is
    not modelled); a pothole therefore "contacts" a wheel when the wheel centre
    is inside the ellipse.
    """

    front_axle_offset_m: float = 1.20
    rear_axle_offset_m: float = -1.20
    track_width_m: float = 1.50

    def __post_init__(self) -> None:
        if not self.front_axle_offset_m > self.rear_axle_offset_m:
            raise ValueError("front axle must be ahead of the rear axle")
        if self.track_width_m <= 0.0:
            raise ValueError("track width must be positive")

    @property
    def wheelbase_m(self) -> float:
        return self.front_axle_offset_m - self.rear_axle_offset_m

    @property
    def offsets(self) -> np.ndarray:
        """``(4, 2)`` body-frame offsets in :data:`WHEEL_IDS` order.

        +y is to the left of the direction of travel (+x), consistent with the
        simulator's road frame.
        """

        half = 0.5 * self.track_width_m
        return np.array(
            [
                [self.front_axle_offset_m, half],
                [self.front_axle_offset_m, -half],
                [self.rear_axle_offset_m, half],
                [self.rear_axle_offset_m, -half],
            ],
            dtype=float,
        )

    def positions(self, x_m: float, y_m: float, heading_rad: float = 0.0) -> np.ndarray:
        """World positions of the four wheel centres for one body pose."""

        offsets = self.offsets
        if heading_rad == 0.0:
            return offsets + np.array([x_m, y_m], dtype=float)
        c, s = math.cos(heading_rad), math.sin(heading_rad)
        rotation = np.array([[c, -s], [s, c]], dtype=float)
        return offsets @ rotation.T + np.array([x_m, y_m], dtype=float)

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "wheelbase_m": self.wheelbase_m,
            "wheel_ids": list(WHEEL_IDS),
            "contact_point": "wheel_centre",
            "rationale": (
                "3.5 m city-car proportions matching the simulator body: "
                "2.40 m wheelbase centred on the body (0.55 m overhangs), "
                "1.50 m track inside the 1.80 m body width"
            ),
        }


def segment_inside_interval(
    start: np.ndarray, end: np.ndarray, pothole: Pothole
) -> tuple[float, float] | None:
    """Return ``(t_in, t_out)`` in ``[0, 1]`` where the segment is inside.

    ``None`` means the closed segment never enters the ellipse (a tangent
    touch counts as an empty interval).  A zero-length segment is inside on
    the whole interval or not at all.
    """

    u0, w0 = pothole._to_unit_frame(np.asarray(start, dtype=float))
    u1, w1 = pothole._to_unit_frame(np.asarray(end, dtype=float))
    du, dw = u1 - u0, w1 - w0
    a = du * du + dw * dw
    b = 2.0 * (u0 * du + w0 * dw)
    c = u0 * u0 + w0 * w0 - 1.0
    if a <= 1e-18:
        return (0.0, 1.0) if c <= 0.0 else None
    discriminant = b * b - 4.0 * a * c
    if discriminant <= 0.0:
        return None
    root = math.sqrt(discriminant)
    # Numerically stable roots.
    q = -0.5 * (b + math.copysign(root, b))
    r1 = q / a
    r2 = c / q if q != 0.0 else -r1
    t_low, t_high = (r1, r2) if r1 <= r2 else (r2, r1)
    t_in = min(max(t_low, 0.0), 1.0)
    t_out = min(max(t_high, 0.0), 1.0)
    if t_out <= t_in:
        return None
    return t_in, t_out


def segment_inside_fraction(start: np.ndarray, end: np.ndarray, pothole: Pothole) -> float:
    interval = segment_inside_interval(start, end, pothole)
    return 0.0 if interval is None else float(interval[1] - interval[0])


def ellipses_disjoint(first: Pothole, second: Pothole, *, samples: int = 720) -> bool:
    """Conservative disjointness test used by the scenario generator.

    Two ellipses are reported disjoint only when no sampled boundary point of
    either lies inside the other and their bounding boxes do not nest.  With
    720 boundary samples this is exact for the convex sizes used here up to
    sub-millimetre slivers; the generator also enforces an explicit gap.
    """

    def boundary(p: Pothole) -> np.ndarray:
        angles = np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False)
        c, s = math.cos(p.orientation_rad), math.sin(p.orientation_rad)
        local = np.column_stack((p.semi_major_m * np.cos(angles), p.semi_minor_m * np.sin(angles)))
        rotation = np.array([[c, -s], [s, c]])
        return local @ rotation.T + np.array([p.center_x_m, p.center_y_m])

    for inner, outer in ((first, second), (second, first)):
        if outer.contains(inner.center_x_m, inner.center_y_m):
            return False
        if any(outer.contains(x, y) for x, y in boundary(inner)):
            return False
    return True
