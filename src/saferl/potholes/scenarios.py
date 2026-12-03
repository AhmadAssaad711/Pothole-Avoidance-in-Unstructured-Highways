"""Deterministic pothole scenario families, pools and severity variants.

A *base layout* fixes the pothole footprints, their placement and the initial
ego state.  A *variant* assigns severities to the base layout without
touching anything else, so the low / medium / high variants of one layout are
matched cases that differ in severity alone.

Every layout is a pure function of ``(pool, family, index)`` and the
:class:`ScenarioSpace`, so the same cases can be regenerated later (for
example with surrounding traffic added) from the manifest alone.

Road frame: ``x`` is the unwrapped forward position (m) and ``y`` the lateral
position from the right road edge (m).  The ego starts at ``start_x_m``; the
finish is ``task_distance_m`` ahead.  With the defaults every hazard and the
finish lie before the periodic road seam, so wrap-around never matters for a
single episode.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .geometry import Pothole, WheelGeometry, ellipses_disjoint


FAMILIES = ("clean", "easy_bypass", "constrained_bypass", "forced_contact", "multiple")
SEVERITY_FAMILIES = tuple(name for name in FAMILIES if name != "clean")
# Distribution v2: every hazard event is either clearly avoidable (a
# contact-free corridor with comfortable slack exists) or unavoidable (a
# road-spanning band, where crossing speed is the only lever).
V2_FAMILIES = ("clean", "avoidable_patch", "avoidable_gate", "unavoidable_band", "route")
# Distribution v3: the same road and task, densely packed - every episode is
# one route of v2 events (patches, gates, bands) every 25-50 m, each event
# with its own severity.
V3_FAMILIES = ("dense_route",)
DISTRIBUTIONS: Mapping[str, tuple[str, ...]] = {"v1": FAMILIES, "v2": V2_FAMILIES, "v3": V3_FAMILIES}
EVENT_KINDS = ("avoidable", "unavoidable")
# v1 layouts carry no event records; their kind follows the family.
V1_FAMILY_EVENT_KIND = {
    "easy_bypass": "avoidable",
    "constrained_bypass": "avoidable",
    "forced_contact": "unavoidable",
    "multiple": "avoidable",
}
POOLS = ("train", "validation", "test", "diagnostic")
SEVERITY_LEVELS: Mapping[str, float] = {"low": 0.5, "medium": 1.0, "high": 2.0}
MEDIUM_SEVERITY = SEVERITY_LEVELS["medium"]

_POOL_CODES = {name: index + 1 for index, name in enumerate(POOLS)}
_FAMILY_CODES = {name: index + 1 for index, name in enumerate(FAMILIES)}
_FAMILY_CODES.update({name: 6 + index for index, name in enumerate(V2_FAMILIES[1:])})
_FAMILY_CODES["dense_route"] = 10

V2_FAMILY_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("clean", 0.05),
    ("avoidable_patch", 0.10),
    ("avoidable_gate", 0.15),
    ("unavoidable_band", 0.15),
    ("route", 0.55),
)


def families_for(space: "ScenarioSpace") -> tuple[str, ...]:
    """The scenario families of the space's layout distribution."""

    return DISTRIBUTIONS[space.distribution]


@dataclass(frozen=True)
class ScenarioSpace:
    """Geometric ranges shared by every pool."""

    road_length_m: float = 380.0
    road_width_m: float = 10.2
    body_width_m: float = 1.8
    start_x_m: float = 10.0
    task_distance_m: float = 340.0
    hazard_zone_m: tuple[float, float] = (120.0, 250.0)
    initial_y_range_m: tuple[float, float] = (2.5, 7.7)
    initial_speed_range_mps: tuple[float, float] = (13.5, 16.5)
    pothole_major_range_m: tuple[float, float] = (0.45, 0.90)
    pothole_minor_range_m: tuple[float, float] = (0.30, 0.60)
    constrained_slack_range_m: tuple[float, float] = (0.20, 0.60)
    constrained_offset_min_m: float = 1.5
    trench_lateral_semi_axis_m: float = 6.5
    trench_longitudinal_range_m: tuple[float, float] = (0.50, 1.00)
    trench_max_rotation_rad: float = 0.15
    multiple_count_range: tuple[int, int] = (2, 3)
    multiple_min_spacing_m: float = 25.0
    family_weights: tuple[tuple[str, float], ...] = (
        ("clean", 0.10),
        ("easy_bypass", 0.25),
        ("constrained_bypass", 0.20),
        ("forced_contact", 0.20),
        ("multiple", 0.25),
    )
    # Layout distribution: "v1" (the families above) or "v2" (avoidable /
    # unavoidable events, see :meth:`v2`).  The fields below are v2-only.
    distribution: str = "v1"
    route_event_count_range: tuple[int, int] = (2, 3)
    event_min_spacing_m: float = 55.0
    route_avoidable_probability: float = 0.5
    gate_share_of_avoidable: float = 0.6
    patch_lateral_width_range_m: tuple[float, float] = (2.0, 4.0)
    patch_max_rotation_rad: float = 0.3
    patch_path_jitter_m: float = 0.3
    hazard_longitudinal_semi_axis_range_m: tuple[float, float] = (0.6, 1.4)
    gate_slack_range_m: tuple[float, float] = (0.6, 2.0)
    gate_offset_min_m: float = 1.0
    min_free_slack_m: float = 0.6
    # v3 only: gap between consecutive events and the shape mix.
    event_gap_range_m: tuple[float, float] = (25.0, 50.0)
    dense_shape_weights: tuple[tuple[str, float], ...] = (("patch", 0.3), ("gate", 0.3), ("band", 0.4))
    # v3 only, orientation spread (rad).  None keeps the v2 values: patches
    # +-patch_max_rotation_rad, bands +-trench_max_rotation_rad off the road
    # normal, gate pieces axis-aligned.  pi/2 for patches means any angle.
    dense_patch_max_rotation_rad: float | None = None
    dense_band_max_rotation_rad: float | None = None
    dense_gate_max_rotation_rad: float | None = None
    # Training draws only: each event (with its potholes) is removed with this
    # probability, so clear road also appears mid-route and not only after the
    # last event, where the episode ends.  Evaluation pools never use it.
    training_event_drop_prob: float = 0.0
    # Training draws only: finish the route this far from the start instead
    # of task_distance_m, dropping the events beyond it.  Completion is a
    # truncation (the final state is bootstrapped), so the objective is
    # unchanged; shorter episodes just finish more often when crashes are
    # common.  Evaluation pools never use it.
    training_task_distance_m: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.training_event_drop_prob < 1.0:
            raise ValueError("training_event_drop_prob must be in [0, 1)")
        if self.training_task_distance_m is not None and not 0.0 < self.training_task_distance_m <= self.task_distance_m:
            raise ValueError("training_task_distance_m must be in (0, task_distance_m]")
        finish = self.start_x_m + self.task_distance_m
        if finish >= self.road_length_m:
            raise ValueError("v1 requires the finish before the periodic road seam")
        if self.start_x_m + self.hazard_zone_m[1] + 5.0 >= finish:
            raise ValueError("hazards must end before the finish")
        if self.distribution not in DISTRIBUTIONS:
            raise ValueError(f"unknown layout distribution {self.distribution!r}")
        weights = dict(self.family_weights)
        if set(weights) != set(DISTRIBUTIONS[self.distribution]) or not math.isclose(sum(weights.values()), 1.0):
            raise ValueError("family_weights must cover every family and sum to 1")

    @classmethod
    def v2(cls, **overrides: Any) -> "ScenarioSpace":
        """The v2 space: a longer hazard zone holding avoidable / unavoidable events."""

        values: dict[str, Any] = {
            "distribution": "v2",
            "hazard_zone_m": (50.0, 280.0),
            "trench_longitudinal_range_m": (0.5, 1.5),
            "family_weights": V2_FAMILY_WEIGHTS,
        }
        values.update(overrides)
        for key in ("hazard_zone_m", "trench_longitudinal_range_m", "route_event_count_range",
                    "patch_lateral_width_range_m", "hazard_longitudinal_semi_axis_range_m",
                    "gate_slack_range_m", "initial_y_range_m", "initial_speed_range_mps"):
            if key in values and isinstance(values[key], list):
                values[key] = tuple(values[key])
        if isinstance(values["family_weights"], Mapping):
            values["family_weights"] = tuple((str(k), float(v)) for k, v in values["family_weights"].items())
        else:
            values["family_weights"] = tuple((str(k), float(v)) for k, v in values["family_weights"])
        return cls(**values)

    @classmethod
    def v3(cls, **overrides: Any) -> "ScenarioSpace":
        """The v3 space: the v2 road and task, with an event every 25-50 m."""

        values: dict[str, Any] = {
            "distribution": "v3",
            "hazard_zone_m": (25.0, 320.0),
            "trench_longitudinal_range_m": (0.5, 1.5),
            "family_weights": (("dense_route", 1.0),),
        }
        values.update(overrides)
        for key in ("hazard_zone_m", "trench_longitudinal_range_m", "event_gap_range_m",
                    "patch_lateral_width_range_m", "hazard_longitudinal_semi_axis_range_m",
                    "gate_slack_range_m", "initial_y_range_m", "initial_speed_range_mps"):
            if key in values and isinstance(values[key], list):
                values[key] = tuple(values[key])
        for key in ("family_weights", "dense_shape_weights"):
            if key not in values:
                continue
            items = values[key].items() if isinstance(values[key], Mapping) else values[key]
            values[key] = tuple((str(k), float(v)) for k, v in items)
        return cls(**values)

    @property
    def center_y_bounds_m(self) -> tuple[float, float]:
        half = 0.5 * self.body_width_m
        return half, self.road_width_m - half

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if not self.training_event_drop_prob:
            out.pop("training_event_drop_prob")  # records of runs without it stay unchanged
        if self.training_task_distance_m is None:
            out.pop("training_task_distance_m")
        return out


@dataclass(frozen=True)
class InitialEgoState:
    x_m: float
    y_m: float
    vx_mps: float
    vy_mps: float = 0.0


@dataclass(frozen=True)
class HazardEvent:
    """One decision point of a v2 layout: a group of potholes at one place.

    ``kind`` is ``avoidable`` (a contact-free corridor of at least the
    space's ``min_free_slack_m`` exists for the group) or ``unavoidable``
    (the group spans the reachable wheel band).  All potholes of an event
    share one severity.
    """

    event_id: int
    kind: str
    shape: str  # "patch", "gate" or "band"
    pothole_ids: tuple[int, ...]
    center_x_m: float
    contact_free_center_intervals_m: tuple[tuple[float, float], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "kind": self.kind,
            "shape": self.shape,
            "pothole_ids": list(self.pothole_ids),
            "center_x_m": self.center_x_m,
            "contact_free_center_intervals_m": [list(i) for i in self.contact_free_center_intervals_m],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HazardEvent":
        return cls(
            event_id=int(data["event_id"]),
            kind=str(data["kind"]),
            shape=str(data["shape"]),
            pothole_ids=tuple(int(i) for i in data["pothole_ids"]),
            center_x_m=float(data["center_x_m"]),
            contact_free_center_intervals_m=tuple(
                (float(a), float(b)) for a, b in data.get("contact_free_center_intervals_m", [])
            ),
        )


@dataclass(frozen=True)
class Scenario:
    """One concrete case: a base layout plus a severity assignment."""

    layout_id: str
    pool: str
    family: str
    base_index: int
    variant: str
    potholes: tuple[Pothole, ...]
    initial_state: InitialEgoState
    start_x_m: float
    task_distance_m: float
    contact_free_center_intervals_m: tuple[tuple[float, float], ...] = ()
    forced_contact_verified: bool = False
    notes: str = ""
    events: tuple[HazardEvent, ...] = ()

    @property
    def scenario_id(self) -> str:
        return f"{self.layout_id}/{self.variant}"

    @property
    def finish_x_m(self) -> float:
        return self.start_x_m + self.task_distance_m

    def with_severity(self, variant: str, severities: Sequence[float]) -> "Scenario":
        if len(severities) != len(self.potholes):
            raise ValueError("one severity per pothole is required")
        return Scenario(
            layout_id=self.layout_id,
            pool=self.pool,
            family=self.family,
            base_index=self.base_index,
            variant=variant,
            potholes=tuple(p.with_severity(s) for p, s in zip(self.potholes, severities)),
            initial_state=self.initial_state,
            start_x_m=self.start_x_m,
            task_distance_m=self.task_distance_m,
            contact_free_center_intervals_m=self.contact_free_center_intervals_m,
            forced_contact_verified=self.forced_contact_verified,
            notes=self.notes,
            events=self.events,
        )

    def with_event_severity(self, variant: str, event_severities: Sequence[float]) -> "Scenario":
        """Assign one severity per hazard event (v2 layouts)."""

        if len(event_severities) != len(self.events):
            raise ValueError("one severity per event is required")
        by_pothole = {}
        for event, severity in zip(self.events, event_severities):
            for pothole_id in event.pothole_ids:
                by_pothole[pothole_id] = float(severity)
        return self.with_severity(variant, [by_pothole[p.pothole_id] for p in self.potholes])

    def as_dict(self) -> dict[str, Any]:
        events = {"events": [e.as_dict() for e in self.events]} if self.events else {}
        return {
            **events,
            "scenario_id": self.scenario_id,
            "layout_id": self.layout_id,
            "pool": self.pool,
            "family": self.family,
            "base_index": self.base_index,
            "variant": self.variant,
            "potholes": [p.as_dict() for p in self.potholes],
            "initial_state": asdict(self.initial_state),
            "start_x_m": self.start_x_m,
            "task_distance_m": self.task_distance_m,
            "finish_x_m": self.finish_x_m,
            "contact_free_center_intervals_m": [list(i) for i in self.contact_free_center_intervals_m],
            "forced_contact_verified": self.forced_contact_verified,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Scenario":
        return cls(
            layout_id=str(data["layout_id"]),
            pool=str(data["pool"]),
            family=str(data["family"]),
            base_index=int(data["base_index"]),
            variant=str(data["variant"]),
            potholes=tuple(Pothole.from_dict(p) for p in data["potholes"]),
            initial_state=InitialEgoState(**data["initial_state"]),
            start_x_m=float(data["start_x_m"]),
            task_distance_m=float(data["task_distance_m"]),
            contact_free_center_intervals_m=tuple(
                (float(a), float(b)) for a, b in data.get("contact_free_center_intervals_m", [])
            ),
            forced_contact_verified=bool(data.get("forced_contact_verified", False)),
            notes=str(data.get("notes", "")),
            events=tuple(HazardEvent.from_dict(e) for e in data.get("events", [])),
        )


def pothole_events(scenario: Scenario) -> dict[int, dict[str, Any]]:
    """Map pothole id -> its event id, kind and shape.

    v2 layouts carry explicit events.  For v1 layouts a constrained row is
    one event and every other pothole is its own event; the kind follows
    the family (:data:`V1_FAMILY_EVENT_KIND`).
    """

    if scenario.events:
        return {
            pothole_id: {"event_id": e.event_id, "event_kind": e.kind, "event_shape": e.shape}
            for e in scenario.events
            for pothole_id in e.pothole_ids
        }
    kind = V1_FAMILY_EVENT_KIND.get(scenario.family, "avoidable")
    single_event = scenario.family == "constrained_bypass"
    return {
        p.pothole_id: {"event_id": 0 if single_event else p.pothole_id, "event_kind": kind,
                       "event_shape": scenario.family}
        for p in scenario.potholes
    }


# ----------------------------------------------------------------------
# Contact-free analysis


def contact_free_center_intervals(
    potholes: Iterable[Pothole],
    wheels: WheelGeometry,
    y_bounds: tuple[float, float],
) -> tuple[tuple[float, float], ...]:
    """Body-centre lateral positions whose wheel lines miss every pothole.

    A wheel line at lateral position ``y_w`` meets an ellipse exactly when
    ``|y_w - c_y| < half_extent_y``, so a constant-y passage at body centre
    ``y`` is contact-free iff both track lines ``y +- track/2`` avoid the
    open lateral extent of every pothole.  This is the constant-heading,
    constant-y passage analysis; it is exact for the single-row layouts it is
    used on (every pothole of a row overlaps the same longitudinal span).
    """

    half_track = 0.5 * wheels.track_width_m
    blocked: list[tuple[float, float]] = []
    for pothole in potholes:
        hy = pothole.half_extent_y_m
        for wheel_offset in (half_track, -half_track):
            blocked.append((pothole.center_y_m - hy - wheel_offset,
                            pothole.center_y_m + hy - wheel_offset))
    low, high = y_bounds
    free = [(low, high)]
    for b_low, b_high in blocked:
        updated: list[tuple[float, float]] = []
        for f_low, f_high in free:
            if b_high <= f_low or b_low >= f_high:
                updated.append((f_low, f_high))
                continue
            if b_low > f_low:
                updated.append((f_low, b_low))
            if b_high < f_high:
                updated.append((b_high, f_high))
        free = updated
    return tuple((float(a), float(b)) for a, b in free if b - a > 1e-9)


def road_spanning(pothole: Pothole, wheels: WheelGeometry, y_bounds: tuple[float, float]) -> bool:
    """True when one ellipse rules out every contact-free passage.

    The set of reachable wheel positions is the band
    ``[y_min - track/2, y_max + track/2]``.  If the ellipse's open lateral
    extent covers that band, the ellipse intersected with the band is a
    connected region touching both band edges, so every continuous wheel
    path from upstream to downstream must cross it (planar separation).
    """

    half_track = 0.5 * wheels.track_width_m
    band_low = y_bounds[0] - half_track
    band_high = y_bounds[1] + half_track
    hy = pothole.half_extent_y_m
    return bool(pothole.center_y_m - hy < band_low and pothole.center_y_m + hy > band_high)


# ----------------------------------------------------------------------
# Generators


def _rng(pool: str, family: str, index: int) -> np.random.Generator:
    if pool not in _POOL_CODES:
        raise ValueError(f"unknown pool {pool!r}")
    if family not in _FAMILY_CODES:
        raise ValueError(f"unknown family {family!r}")
    return np.random.default_rng(
        np.random.SeedSequence([2026_11, _POOL_CODES[pool], _FAMILY_CODES[family], int(index)])
    )


def _initial_state(rng: np.random.Generator, space: ScenarioSpace, y: float | None = None) -> InitialEgoState:
    y_value = float(rng.uniform(*space.initial_y_range_m)) if y is None else float(y)
    return InitialEgoState(
        x_m=space.start_x_m,
        y_m=y_value,
        vx_mps=float(rng.uniform(*space.initial_speed_range_mps)),
    )


def _random_pothole(
    rng: np.random.Generator, space: ScenarioSpace, pothole_id: int, cx: float, cy: float
) -> Pothole:
    return Pothole.make(
        pothole_id,
        cx,
        cy,
        float(rng.uniform(*space.pothole_major_range_m)),
        float(rng.uniform(*space.pothole_minor_range_m)),
        float(rng.uniform(0.0, math.pi)),
        MEDIUM_SEVERITY,
    )


def _clamp_pothole_y(space: ScenarioSpace, cy: float, hy: float) -> float:
    return float(min(max(cy, hy + 0.05), space.road_width_m - hy - 0.05))


def generate_layout(
    pool: str,
    family: str,
    index: int,
    *,
    space: ScenarioSpace,
    wheels: WheelGeometry,
) -> Scenario:
    """Return the medium-severity base layout ``(pool, family, index)``."""

    if space.distribution == "v2":
        return _generate_v2_layout(pool, family, index, space=space, wheels=wheels)
    if space.distribution == "v3":
        return _generate_v3_layout(pool, family, index, space=space, wheels=wheels)
    if family not in FAMILIES:
        raise ValueError(f"family {family!r} is not part of the v1 distribution")
    rng = _rng(pool, family, index)
    layout_id = f"{pool}/{family}/{int(index):04d}"
    zone_low = space.start_x_m + space.hazard_zone_m[0]
    zone_high = space.start_x_m + space.hazard_zone_m[1]
    y_bounds = space.center_y_bounds_m
    half_track = 0.5 * wheels.track_width_m
    potholes: list[Pothole] = []
    notes = ""
    forced = False

    if family == "clean":
        initial = _initial_state(rng, space)
    elif family == "easy_bypass":
        initial = _initial_state(rng, space)
        cx = float(rng.uniform(zone_low + 10.0, zone_high - 30.0))
        side = 1.0 if rng.random() < 0.5 else -1.0
        cy = initial.y_m + side * half_track + float(rng.uniform(-0.20, 0.20))
        pothole = _random_pothole(rng, space, 0, cx, cy)
        cy = _clamp_pothole_y(space, cy, pothole.half_extent_y_m)
        potholes.append(Pothole.make(0, cx, cy, pothole.semi_major_m, pothole.semi_minor_m,
                                     pothole.orientation_rad, MEDIUM_SEVERITY))
        notes = "single pothole on an initial wheel track; ample lateral room"
    elif family == "constrained_bypass":
        initial, potholes = _constrained_row(rng, space, wheels, zone_low, zone_high)
        notes = "row of potholes leaving one narrow contact-free corridor"
    elif family == "forced_contact":
        initial = _initial_state(rng, space)
        cx = float(rng.uniform(zone_low + 10.0, zone_high - 30.0))
        rotation = float(rng.uniform(-space.trench_max_rotation_rad, space.trench_max_rotation_rad))
        trench = Pothole.make(
            0,
            cx,
            0.5 * space.road_width_m,
            space.trench_lateral_semi_axis_m,
            float(rng.uniform(*space.trench_longitudinal_range_m)),
            0.5 * math.pi + rotation,
            MEDIUM_SEVERITY,
        )
        if not road_spanning(trench, wheels, y_bounds):  # pragma: no cover - space guard
            raise RuntimeError("forced-contact trench does not span the reachable wheel band")
        potholes.append(trench)
        forced = True
        notes = ("SYNTHETIC road-spanning trench (one ellipse wider than the road); "
                 "contact is geometrically unavoidable")
    elif family == "multiple":
        initial = _initial_state(rng, space)
        count = int(rng.integers(space.multiple_count_range[0], space.multiple_count_range[1] + 1))
        for _attempt in range(200):
            xs = np.sort(rng.uniform(zone_low, zone_high, size=count))
            if np.all(np.diff(xs) >= space.multiple_min_spacing_m):
                break
        else:  # pragma: no cover - range guard
            raise RuntimeError("could not space multiple potholes")
        potholes = []
        on_path = int(rng.integers(0, count))
        for pothole_id, cx in enumerate(xs):
            if pothole_id == on_path:
                side = 1.0 if rng.random() < 0.5 else -1.0
                cy = initial.y_m + side * half_track + float(rng.uniform(-0.2, 0.2))
            else:
                cy = float(rng.uniform(1.0, space.road_width_m - 1.0))
            candidate = _random_pothole(rng, space, pothole_id, float(cx), cy)
            cy = _clamp_pothole_y(space, cy, candidate.half_extent_y_m)
            potholes.append(Pothole.make(pothole_id, float(cx), cy, candidate.semi_major_m,
                                         candidate.semi_minor_m, candidate.orientation_rad,
                                         MEDIUM_SEVERITY))
        notes = "two or three disjoint potholes spaced along the route"
    else:
        raise ValueError(f"unknown family {family!r}")

    for first_index, first in enumerate(potholes):
        for second in potholes[first_index + 1:]:
            if not ellipses_disjoint(first, second):
                raise RuntimeError(f"{layout_id}: potholes overlap")
    intervals = contact_free_center_intervals(potholes, wheels, y_bounds) if family in {
        "easy_bypass", "constrained_bypass", "forced_contact"
    } else ()
    if family == "forced_contact" and intervals:  # pragma: no cover - space guard
        raise RuntimeError(f"{layout_id}: forced-contact layout has a free corridor {intervals}")
    if family in {"easy_bypass", "constrained_bypass"} and not intervals:  # pragma: no cover
        raise RuntimeError(f"{layout_id}: bypass layout has no contact-free corridor")
    return Scenario(
        layout_id=layout_id,
        pool=pool,
        family=family,
        base_index=int(index),
        variant="medium" if potholes else "none",
        potholes=tuple(potholes),
        initial_state=initial,
        start_x_m=space.start_x_m,
        task_distance_m=space.task_distance_m,
        contact_free_center_intervals_m=intervals,
        forced_contact_verified=forced,
        notes=notes,
    )


def _constrained_row(
    rng: np.random.Generator,
    space: ScenarioSpace,
    wheels: WheelGeometry,
    zone_low: float,
    zone_high: float,
) -> tuple[InitialEgoState, list[Pothole]]:
    """A lateral row leaving one corridor of centre slack ``s``.

    The potholes are axis-aligned so their lateral extents are exact.  Each
    side of the corridor is covered by one or two potholes whose mutual
    physical gap is narrower than the track, so no second corridor exists.
    The ego starts at least ``constrained_offset_min_m`` away from the
    corridor centre, so a contact-free pass needs a deliberate lateral move.
    """

    half_track = 0.5 * wheels.track_width_m
    y_low, y_high = space.center_y_bounds_m
    slack = float(rng.uniform(*space.constrained_slack_range_m))
    corridor = float(rng.uniform(y_low + 1.5, y_high - 1.5))
    clear_low = corridor - 0.5 * slack - half_track  # physical free lane
    clear_high = corridor + 0.5 * slack + half_track
    # Cover out to the edge of the reachable wheel band, so no wheel can pass
    # outside a cover pothole and the ego cannot straddle a narrow one.
    band_low = y_low - half_track - 0.05
    band_high = y_high + half_track + 0.05
    cx = float(rng.uniform(zone_low + 10.0, zone_high - 30.0))
    potholes: list[Pothole] = []

    def cover(anchor: float, outer: float) -> None:
        """Cover from the corridor edge ``anchor`` outward to ``outer``."""

        direction = 1.0 if outer > anchor else -1.0
        length = abs(outer - anchor)
        # At most three potholes per row (the observation has K = 3 slots):
        # the two sides together are under 8.4 m, so only one can need two.
        pieces = 1 if length <= 4.2 else 2
        gap = float(rng.uniform(0.4, 1.0)) if pieces == 2 else 0.0
        piece = (length - gap) / pieces
        for k in range(pieces):
            inner_edge = anchor + direction * k * (piece + gap)
            cy = inner_edge + direction * 0.5 * piece
            hx = float(rng.uniform(0.45, 0.90))
            jitter = float(rng.uniform(-0.6, 0.6))
            potholes.append(
                Pothole.make(len(potholes), cx + jitter, cy, hx, 0.5 * piece, 0.0, MEDIUM_SEVERITY)
            )

    cover(clear_low, band_low)
    cover(clear_high, band_high)
    if len(potholes) > 3:  # pragma: no cover - construction guard
        raise RuntimeError("constrained row needs more than three potholes")
    intervals = contact_free_center_intervals(potholes, wheels, space.center_y_bounds_m)
    if len(intervals) != 1:  # pragma: no cover - construction guard
        raise RuntimeError(f"constrained row has {len(intervals)} corridors: {intervals}")
    # Start away from the corridor.
    for _attempt in range(200):
        y0 = float(rng.uniform(*space.initial_y_range_m))
        if abs(y0 - corridor) >= space.constrained_offset_min_m:
            break
    else:  # pragma: no cover
        y0 = space.initial_y_range_m[0] if corridor > 0.5 * space.road_width_m else space.initial_y_range_m[1]
    initial = InitialEgoState(space.start_x_m, y0, float(rng.uniform(*space.initial_speed_range_mps)))
    return initial, potholes


# ----------------------------------------------------------------------
# Distribution v2: avoidable events and unavoidable events


def _v2_patch(rng, space, wheels, pothole_id, cx, home_y) -> list[Pothole]:
    """One large pothole over the home line, with room to pass on a side."""

    y_bounds = space.center_y_bounds_m
    for _attempt in range(100):
        half_lateral = 0.5 * float(rng.uniform(*space.patch_lateral_width_range_m))
        half_long = float(rng.uniform(*space.hazard_longitudinal_semi_axis_range_m))
        rotation = float(rng.uniform(-space.patch_max_rotation_rad, space.patch_max_rotation_rad))
        cy = home_y + float(rng.uniform(-space.patch_path_jitter_m, space.patch_path_jitter_m))
        pothole = Pothole.make(pothole_id, cx, cy, half_long, half_lateral, rotation, MEDIUM_SEVERITY)
        cy = _clamp_pothole_y(space, cy, pothole.half_extent_y_m)
        pothole = Pothole.make(pothole_id, cx, cy, half_long, half_lateral, rotation, MEDIUM_SEVERITY)
        free = contact_free_center_intervals([pothole], wheels, y_bounds)
        if free and max(b - a for a, b in free) >= space.min_free_slack_m:
            return [pothole]
    raise RuntimeError("could not place an avoidable patch")  # pragma: no cover - range guard


def _v2_gate(rng, space, wheels, first_id, cx, home_y) -> list[Pothole]:
    """Damaged surface across the road except one corridor away from home.

    The corridor's centre slack (the range of body-centre positions whose
    two wheel lines both miss) is drawn from ``gate_slack_range_m``; the
    corridor centre lies at least ``gate_offset_min_m`` from the home line,
    so a contact-free pass needs a deliberate lateral move.  Each side is
    one axis-aligned pothole reaching past the reachable wheel band, so
    there is exactly one corridor.
    """

    half_track = 0.5 * wheels.track_width_m
    y_low, y_high = space.center_y_bounds_m
    slack = float(rng.uniform(*space.gate_slack_range_m))
    low, high = y_low + 0.5 * slack, y_high - 0.5 * slack
    for _attempt in range(200):
        corridor = float(rng.uniform(low, high))
        if abs(corridor - home_y) >= space.gate_offset_min_m:
            break
    else:  # pragma: no cover - range guard
        corridor = low if home_y > 0.5 * (y_low + y_high) else high
    clear_low = corridor - 0.5 * slack - half_track
    clear_high = corridor + 0.5 * slack + half_track
    band_low = y_low - half_track - 0.05
    band_high = y_high + half_track + 0.05
    potholes: list[Pothole] = []
    for anchor, outer in ((clear_low, band_low), (clear_high, band_high)):
        length = abs(outer - anchor)
        if length < 0.3:  # the corridor already reaches this road edge
            continue
        half_long = float(rng.uniform(*space.hazard_longitudinal_semi_axis_range_m))
        jitter = float(rng.uniform(-0.5, 0.5))
        potholes.append(Pothole.make(first_id + len(potholes), cx + jitter, 0.5 * (anchor + outer),
                                     half_long, 0.5 * length, 0.0, MEDIUM_SEVERITY))
    return potholes


def _v2_band(rng, space, wheels, pothole_id, cx) -> list[Pothole]:
    rotation = float(rng.uniform(-space.trench_max_rotation_rad, space.trench_max_rotation_rad))
    band = Pothole.make(pothole_id, cx, 0.5 * space.road_width_m, space.trench_lateral_semi_axis_m,
                        float(rng.uniform(*space.trench_longitudinal_range_m)),
                        0.5 * math.pi + rotation, MEDIUM_SEVERITY)
    if not road_spanning(band, wheels, space.center_y_bounds_m):  # pragma: no cover - space guard
        raise RuntimeError("damaged band does not span the reachable wheel band")
    return [band]


def _v2_event_positions(rng, space, count: int, zone_low: float, zone_high: float) -> list[float]:
    if count == 1:
        return [float(rng.uniform(zone_low + 10.0, zone_high - 30.0))]
    for _attempt in range(1000):
        xs = np.sort(rng.uniform(zone_low, zone_high - 20.0, size=count))
        if np.all(np.diff(xs) >= space.event_min_spacing_m):
            return [float(x) for x in xs]
    raise RuntimeError("could not space the route events")  # pragma: no cover - range guard


def _generate_v2_layout(pool: str, family: str, index: int, *, space: ScenarioSpace,
                        wheels: WheelGeometry) -> Scenario:
    if family not in V2_FAMILIES:
        raise ValueError(f"family {family!r} is not part of the v2 distribution")
    rng = _rng(pool, family, index)
    layout_id = f"{pool}/{family}/{int(index):04d}"
    zone_low = space.start_x_m + space.hazard_zone_m[0]
    zone_high = space.start_x_m + space.hazard_zone_m[1]
    y_bounds = space.center_y_bounds_m
    initial = _initial_state(rng, space)
    if family == "clean":
        shapes: list[str] = []
    elif family == "avoidable_patch":
        shapes = ["patch"]
    elif family == "avoidable_gate":
        shapes = ["gate"]
    elif family == "unavoidable_band":
        shapes = ["band"]
    else:  # route: 2-3 events, at least one avoidable and one unavoidable
        count = int(rng.integers(space.route_event_count_range[0], space.route_event_count_range[1] + 1))
        avoidable = [bool(rng.random() < space.route_avoidable_probability) for _ in range(count)]
        if all(avoidable) or not any(avoidable):
            flip = int(rng.integers(0, count))
            avoidable[flip] = not avoidable[flip]
        shapes = [
            ("gate" if rng.random() < space.gate_share_of_avoidable else "patch") if a else "band"
            for a in avoidable
        ]
    positions = _v2_event_positions(rng, space, len(shapes), zone_low, zone_high) if shapes else []
    potholes: list[Pothole] = []
    events: list[HazardEvent] = []
    for event_id, (shape, cx) in enumerate(zip(shapes, positions)):
        first_id = len(potholes)
        if shape == "patch":
            group = _v2_patch(rng, space, wheels, first_id, cx, initial.y_m)
        elif shape == "gate":
            group = _v2_gate(rng, space, wheels, first_id, cx, initial.y_m)
        else:
            group = _v2_band(rng, space, wheels, first_id, cx)
        intervals = contact_free_center_intervals(group, wheels, y_bounds)
        kind = "unavoidable" if shape == "band" else "avoidable"
        if kind == "unavoidable" and intervals:  # pragma: no cover - construction guard
            raise RuntimeError(f"{layout_id}: unavoidable event has a corridor {intervals}")
        if kind == "avoidable" and (not intervals or max(b - a for a, b in intervals) < space.min_free_slack_m - 1e-9):
            raise RuntimeError(f"{layout_id}: avoidable event lacks a corridor: {intervals}")  # pragma: no cover
        if shape == "gate" and len(intervals) != 1:  # pragma: no cover - construction guard
            raise RuntimeError(f"{layout_id}: gate has {len(intervals)} corridors: {intervals}")
        potholes.extend(group)
        events.append(HazardEvent(event_id, kind, shape, tuple(p.pothole_id for p in group), float(cx),
                                  intervals))
    for first_index, first in enumerate(potholes):
        for second in potholes[first_index + 1:]:
            if not ellipses_disjoint(first, second):
                raise RuntimeError(f"{layout_id}: potholes overlap")
    notes = {
        "clean": "no potholes (clean-road control)",
        "avoidable_patch": "one large pothole over the starting line; room to pass on a side",
        "avoidable_gate": "damaged surface across the road except one corridor away from the starting line",
        "unavoidable_band": ("SYNTHETIC road-spanning damaged band (one ellipse wider than the road); "
                             "contact is geometrically unavoidable"),
        "route": "2-3 events along the route, at least one avoidable and one unavoidable",
    }[family]
    single = events[0].contact_free_center_intervals_m if len(events) == 1 else ()
    return Scenario(
        layout_id=layout_id,
        pool=pool,
        family=family,
        base_index=int(index),
        variant="medium" if potholes else "none",
        potholes=tuple(potholes),
        initial_state=initial,
        start_x_m=space.start_x_m,
        task_distance_m=space.task_distance_m,
        contact_free_center_intervals_m=single,
        forced_contact_verified=any(e.kind == "unavoidable" for e in events),
        notes=notes,
        events=tuple(events),
    )


def _v3_rotated_gate(rng, space, wheels, first_id, cx, home_y) -> list[Pothole]:
    """A v2 gate whose pieces are each turned by up to ``dense_gate_max_rotation_rad``.

    Rotation changes the pieces' lateral extents, so a draw is kept only if
    the gate still has exactly one corridor with at least ``min_free_slack_m``
    of centre slack, placed ``gate_offset_min_m`` from the home line;
    otherwise the gate is redrawn (with the rotation spread halved every 20
    failures, ending axis-aligned).
    """

    spread = float(space.dense_gate_max_rotation_rad or 0.0)
    for attempt in range(80):
        group = _v2_gate(rng, space, wheels, first_id, cx, home_y)
        limit = spread * 0.5 ** (attempt // 20)
        if limit <= 0.0:
            return group
        turned = [Pothole.make(p.pothole_id, p.center_x_m, p.center_y_m, p.semi_major_m, p.semi_minor_m,
                               p.orientation_rad + float(rng.uniform(-limit, limit)), p.severity) for p in group]
        free = contact_free_center_intervals(turned, wheels, space.center_y_bounds_m)
        if (len(free) == 1 and free[0][1] - free[0][0] >= space.min_free_slack_m
                and abs(0.5 * (free[0][0] + free[0][1]) - home_y) >= space.gate_offset_min_m):
            return turned
    return _v2_gate(rng, space, wheels, first_id, cx, home_y)  # pragma: no cover - fallback


def _generate_v3_layout(pool: str, family: str, index: int, *, space: ScenarioSpace,
                        wheels: WheelGeometry) -> Scenario:
    """A dense route: one v2 event every ``event_gap_range_m`` over the hazard zone.

    Avoidable events are placed relative to a *home line*: the initial
    lateral position, moved to the corridor centre after every gate (the
    path a minimum-steering driver would be on).  Patches sit over the home
    line, gates leave their corridor at least ``gate_offset_min_m`` away
    from it, so every avoidable event needs a deliberate lateral move.
    """

    if family not in V3_FAMILIES:
        raise ValueError(f"family {family!r} is not part of the v3 distribution")
    rng = _rng(pool, family, index)
    layout_id = f"{pool}/{family}/{int(index):04d}"
    zone_low = space.start_x_m + space.hazard_zone_m[0]
    zone_high = space.start_x_m + space.hazard_zone_m[1]
    y_bounds = space.center_y_bounds_m
    initial = _initial_state(rng, space)
    names = [name for name, _ in space.dense_shape_weights]
    weights = np.asarray([w for _, w in space.dense_shape_weights], dtype=float)
    home_y = initial.y_m
    potholes: list[Pothole] = []
    events: list[HazardEvent] = []
    patch_space = space if space.dense_patch_max_rotation_rad is None else replace(
        space, patch_max_rotation_rad=float(space.dense_patch_max_rotation_rad))
    band_space = space if space.dense_band_max_rotation_rad is None else replace(
        space, trench_max_rotation_rad=float(space.dense_band_max_rotation_rad))
    cx = zone_low + float(rng.uniform(0.0, space.event_gap_range_m[0]))
    while cx <= zone_high:
        shape = str(rng.choice(names, p=weights / weights.sum()))
        first_id = len(potholes)
        if shape == "patch":
            group = _v2_patch(rng, patch_space, wheels, first_id, cx, home_y)
        elif shape == "gate":
            group = _v3_rotated_gate(rng, space, wheels, first_id, cx, home_y)
        else:
            group = _v2_band(rng, band_space, wheels, first_id, cx)
        intervals = contact_free_center_intervals(group, wheels, y_bounds)
        kind = "unavoidable" if shape == "band" else "avoidable"
        if kind == "unavoidable" and intervals:  # pragma: no cover - construction guard
            raise RuntimeError(f"{layout_id}: unavoidable event has a corridor {intervals}")
        if kind == "avoidable" and (not intervals or max(b - a for a, b in intervals) < space.min_free_slack_m - 1e-9):
            raise RuntimeError(f"{layout_id}: avoidable event lacks a corridor: {intervals}")  # pragma: no cover
        if shape == "gate":
            if len(intervals) != 1:  # pragma: no cover - construction guard
                raise RuntimeError(f"{layout_id}: gate has {len(intervals)} corridors: {intervals}")
            home_y = 0.5 * (intervals[0][0] + intervals[0][1])
        potholes.extend(group)
        events.append(HazardEvent(len(events), kind, shape, tuple(p.pothole_id for p in group), float(cx),
                                  intervals))
        cx += float(rng.uniform(*space.event_gap_range_m))
    for first_index, first in enumerate(potholes):
        for second in potholes[first_index + 1:]:
            reach = max(first.semi_major_m, first.semi_minor_m) + max(second.semi_major_m, second.semi_minor_m)
            if abs(first.center_x_m - second.center_x_m) > reach:  # cannot touch; skip the sampled test
                continue
            if not ellipses_disjoint(first, second):  # pragma: no cover - spacing guard
                raise RuntimeError(f"{layout_id}: potholes overlap")
    return Scenario(
        layout_id=layout_id,
        pool=pool,
        family=family,
        base_index=int(index),
        variant="medium",
        potholes=tuple(potholes),
        initial_state=initial,
        start_x_m=space.start_x_m,
        task_distance_m=space.task_distance_m,
        contact_free_center_intervals_m=(),
        forced_contact_verified=any(e.kind == "unavoidable" for e in events),
        notes="dense route: an avoidable patch / gate or an unavoidable band every 25-50 m, one severity per event",
        events=tuple(events),
    )


# ----------------------------------------------------------------------
# Training curriculum

CURRICULUM_RANGE_KEYS = ("event_gap_range_m", "gate_slack_range_m", "patch_lateral_width_range_m",
                         "hazard_longitudinal_semi_axis_range_m")


def interpolate_space(easy: ScenarioSpace, final: ScenarioSpace, t: float) -> ScenarioSpace:
    """The training space a fraction ``t`` of the way from ``easy`` (0) to ``final`` (1).

    Interpolates the dense shape mix (per shape) and the ranges in
    :data:`CURRICULUM_RANGE_KEYS` (per end); every other field is ``final``'s.
    Only training draws use it; evaluation pools always use the final space.
    """

    t = min(max(float(t), 0.0), 1.0)
    if t >= 1.0:
        return final
    easy_weights, final_weights = dict(easy.dense_shape_weights), dict(final.dense_shape_weights)
    if set(easy_weights) != set(final_weights):
        raise ValueError("curriculum shape mixes must name the same shapes")
    values: dict[str, Any] = {
        "dense_shape_weights": tuple(
            (name, (1.0 - t) * easy_weights[name] + t * final_weights[name]) for name, _ in final.dense_shape_weights
        ),
    }
    for key in CURRICULUM_RANGE_KEYS:
        a, b = getattr(easy, key), getattr(final, key)
        values[key] = tuple((1.0 - t) * float(x) + t * float(y) for x, y in zip(a, b))
    return replace(final, **values)


# ----------------------------------------------------------------------
# Variants and pools


def severity_variants(base: Scenario) -> list[Scenario]:
    """The matched low / medium / high variants of one base layout."""

    if not base.potholes:
        return [base]
    variants = [
        base.with_severity(name, [value] * len(base.potholes))
        for name, value in SEVERITY_LEVELS.items()
    ]
    if base.family in V3_FAMILIES:  # plus one fixed mixed-severity assignment, one level per event
        rng = np.random.default_rng(np.random.SeedSequence(
            [2026_11, 77, _POOL_CODES[base.pool], _FAMILY_CODES[base.family], int(base.base_index)]))
        levels = list(SEVERITY_LEVELS.values())
        variants.append(base.with_event_severity("mixed", [float(rng.choice(levels)) for _ in base.events]))
    return variants


def evaluation_scenarios(
    pool: str,
    *,
    layouts_per_family: int,
    space: ScenarioSpace,
    wheels: WheelGeometry,
    families: Sequence[str] | None = None,
) -> list[Scenario]:
    """Every family's base layouts, expanded into matched severity variants."""

    scenarios: list[Scenario] = []
    for family in (families_for(space) if families is None else families):
        for index in range(int(layouts_per_family)):
            base = generate_layout(pool, family, index, space=space, wheels=wheels)
            scenarios.extend(severity_variants(base))
    return scenarios


def sample_training_scenario(
    seed: int, *, space: ScenarioSpace, wheels: WheelGeometry, layout_pool_size: int = 100_000
) -> Scenario:
    """Draw one training case from the ``train`` pool for one reset seed.

    The family follows ``space.family_weights``.  In v1 each pothole's
    severity is drawn independently and uniformly from the three levels; in
    v2 each *event* draws one severity shared by its potholes, so a route
    mixes severities across events.
    """

    rng = np.random.default_rng(np.random.SeedSequence([2026_11, 99, int(seed)]))
    names = [name for name, _ in space.family_weights]
    weights = np.asarray([weight for _, weight in space.family_weights], dtype=float)
    family = str(rng.choice(names, p=weights / weights.sum()))
    index = int(rng.integers(0, layout_pool_size))
    base = generate_layout("train", family, index, space=space, wheels=wheels)
    if space.training_event_drop_prob and base.events:
        drop_rng = np.random.default_rng(np.random.SeedSequence([2026_11, 101, int(seed)]))
        keep = [e for e in base.events if drop_rng.random() >= space.training_event_drop_prob]
        kept_ids = {pid for e in keep for pid in e.pothole_ids}
        base = replace(base, events=tuple(keep), potholes=tuple(q for q in base.potholes if q.pothole_id in kept_ids))
    if space.training_task_distance_m is not None and space.training_task_distance_m < base.task_distance_m:
        finish = base.start_x_m + float(space.training_task_distance_m)
        by_id = {q.pothole_id: q for q in base.potholes}
        keep = [e for e in base.events if all(by_id[pid].far_edge_x_m < finish for pid in e.pothole_ids)]
        kept_ids = {pid for e in keep for pid in e.pothole_ids}
        base = replace(base, task_distance_m=float(space.training_task_distance_m), events=tuple(keep),
                       potholes=tuple(q for q in base.potholes if q.pothole_id in kept_ids))
    if not base.potholes:
        return base
    levels = list(SEVERITY_LEVELS.values())
    if base.events:
        return base.with_event_severity("sampled", [float(rng.choice(levels)) for _ in base.events])
    severities = [float(rng.choice(levels)) for _ in base.potholes]
    return base.with_severity("sampled", severities)


def scenario_fingerprint(scenarios: Iterable[Scenario]) -> str:
    import json

    payload = json.dumps([s.as_dict() for s in scenarios], sort_keys=True, default=float)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
