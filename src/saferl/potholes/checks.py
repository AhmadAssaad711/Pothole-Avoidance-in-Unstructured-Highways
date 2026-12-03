"""Deterministic contact-model checks run before any PPO training.

Each check returns a JSON-compatible record with the measured values, the
analytic expectation, the tolerance and ``passed``.  The unit tests assert
``passed``; ``scripts.evaluation.check_pothole_contact_model`` writes the
records to a report.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from .contact import ContactTracker
from .geometry import Pothole, WheelGeometry

WHEELS = WheelGeometry()
V_REF = 16.0


def steady_pass(
    potholes: list[Pothole],
    *,
    speed_mps: float,
    y_m: float,
    dt_s: float = 0.01,
    x_start_m: float = 0.0,
    x_end_m: float = 40.0,
    wheels: WheelGeometry = WHEELS,
    reference_speed_mps: float = V_REF,
    y_rate_mps: float = 0.0,
) -> ContactTracker:
    """Drive the tracker along a straight constant-speed path."""

    tracker = ContactTracker(wheels=wheels, reference_speed_mps=reference_speed_mps)
    tracker.reset(potholes)
    frames = int(math.ceil((x_end_m - x_start_m) / (speed_mps * dt_s)))
    for k in range(frames):
        x0 = x_start_m + speed_mps * dt_s * k
        start = np.array([x0, y_m + y_rate_mps * dt_s * k])
        end = np.array([x0 + speed_mps * dt_s, y_m + y_rate_mps * dt_s * (k + 1)])
        tracker.advance(time_start_s=k * dt_s, dt_s=dt_s, start_xy=start, end_xy=end)
    return tracker


def _record(name: str, passed: bool, **values: Any) -> dict[str, Any]:
    return {"check": name, "passed": bool(passed), **values}


def check_between_tracks() -> dict[str, Any]:
    # Lateral semi-axis 0.5 m < half track 0.75 m: the pothole passes between the wheels.
    pothole = Pothole.make(0, 20.0, 5.0, 0.8, 0.5, 0.0, 1.0)
    tracker = steady_pass([pothole], speed_mps=16.0, y_m=5.0)
    return _record(
        "pothole_between_tracks",
        tracker.wheel_entry_count == 0 and tracker.totals["full"] == 0.0,
        wheel_entries=tracker.wheel_entry_count,
        modeled_damage=tracker.totals["full"],
        expected="zero contact",
    )


def check_one_side_front_rear() -> dict[str, Any]:
    speed = 16.0
    a = 0.6
    pothole = Pothole.make(0, 20.0, 5.0 + 0.75, a, 0.4, 0.0, 1.0)
    tracker = steady_pass([pothole], speed_mps=speed, y_m=5.0)
    rows = tracker.entry_rows()
    wheels = [row["wheel_id"] for row in rows]
    expected_overlap = 2.0 * a / speed
    lag = rows[1]["entry_time_s"] - rows[0]["entry_time_s"] if len(rows) == 2 else float("nan")
    expected_lag = WHEELS.wheelbase_m / speed
    overlap_errors = [abs(row["overlap_time_s"] - expected_overlap) for row in rows]
    passed = (
        wheels == ["front_left", "rear_left"]
        and abs(lag - expected_lag) < 1e-9
        and max(overlap_errors, default=1.0) < 1e-9
        and all(not row["open"] for row in rows)
    )
    return _record(
        "one_side_separate_front_and_rear_entries",
        passed,
        wheels=wheels,
        entry_lag_s=lag,
        expected_entry_lag_s=expected_lag,
        overlap_time_s=[row["overlap_time_s"] for row in rows],
        expected_overlap_time_s=expected_overlap,
    )


def check_glancing() -> dict[str, Any]:
    speed = 12.0
    a, b = 0.7, 0.4
    offset = 0.95 * b  # wheel line 95% of the way to the lateral edge
    pothole = Pothole.make(0, 20.0, 5.0 + 0.75 + offset, a, b, 0.0, 1.0)
    tracker = steady_pass([pothole], speed_mps=speed, y_m=5.0)
    rows = [r for r in tracker.entry_rows() if r["wheel_id"] == "front_left"]
    chord = 2.0 * a * math.sqrt(1.0 - (offset / b) ** 2)
    expected = chord / speed
    measured = rows[0]["overlap_time_s"] if rows else float("nan")
    return _record(
        "glancing_pass",
        bool(rows) and abs(measured - expected) < 1e-9 and tracker.wheel_entry_count == 2,
        overlap_time_s=measured,
        expected_overlap_time_s=expected,
        chord_m=chord,
        wheel_entries=tracker.wheel_entry_count,
    )


def check_full_substep_crossing() -> dict[str, Any]:
    speed = 16.0  # 0.16 m per 0.01 s frame
    radius = 0.03  # 0.06 m diameter, crossed inside one frame
    # Front-left wheel x at frame k start: 1.2 + 0.16 k.  Place the centre at
    # the middle of frame 100 so both end points are outside.
    centre_x = 1.2 + 0.16 * 100 + 0.08
    pothole = Pothole.make(0, centre_x, 5.0 + 0.75, radius, radius, 0.0, 1.0)
    tracker = steady_pass([pothole], speed_mps=speed, y_m=5.0)
    rows = [r for r in tracker.entry_rows() if r["wheel_id"] == "front_left"]
    expected = 2.0 * radius / speed
    row = rows[0] if rows else {}
    return _record(
        "full_substep_crossing_endpoints_outside",
        bool(rows)
        and row["frames"] == 1
        and abs(row["overlap_time_s"] - expected) < 1e-12
        and row["exit_time_s"] - row["entry_time_s"] < 0.01,
        frames=row.get("frames"),
        overlap_time_s=row.get("overlap_time_s"),
        expected_overlap_time_s=expected,
    )


def check_rotated_ellipse() -> dict[str, Any]:
    speed = 10.0
    a, b, theta = 0.8, 0.3, math.pi / 4.0
    pothole = Pothole.make(0, 20.0, 5.0 + 0.75, a, b, theta, 1.0)
    tracker = steady_pass([pothole], speed_mps=speed, y_m=5.0)
    rows = [r for r in tracker.entry_rows() if r["wheel_id"] == "front_left"]
    half_chord = 1.0 / math.sqrt(math.cos(theta) ** 2 / a**2 + math.sin(theta) ** 2 / b**2)
    expected = 2.0 * half_chord / speed
    measured = rows[0]["overlap_time_s"] if rows else float("nan")
    # Brute-force confirmation by point sampling along the wheel line.
    xs = np.linspace(17.0, 23.0, 600_001)
    inside = np.array([pothole.contains(x, 5.75) for x in xs[::50]])
    sampled_chord = inside.sum() * (xs[50] - xs[0])
    return _record(
        "rotated_ellipse",
        abs(measured - expected) < 1e-9 and abs(sampled_chord - 2 * half_chord) < 2e-3,
        overlap_time_s=measured,
        expected_overlap_time_s=expected,
        sampled_chord_m=float(sampled_chord),
        analytic_chord_m=2.0 * half_chord,
    )


def check_clean_road() -> dict[str, Any]:
    tracker = steady_pass([], speed_mps=16.0, y_m=5.0)
    return _record(
        "clean_road_zero_contact",
        tracker.wheel_entry_count == 0 and tracker.totals["full"] == 0.0,
        wheel_entries=tracker.wheel_entry_count,
        modeled_damage=tracker.totals["full"],
    )


def check_continuous_overlap_single_entry() -> dict[str, Any]:
    pothole = Pothole.make(0, 20.0, 5.0 + 0.75, 1.5, 0.4, 0.0, 1.0)
    tracker = steady_pass([pothole], speed_mps=5.0, y_m=5.0)
    rows = tracker.entry_rows()
    return _record(
        "multi_frame_overlap_is_one_entry",
        len(rows) == 2 and all(row["frames"] > 10 for row in rows),
        entries=len(rows),
        frames=[row["frames"] for row in rows],
    )


def check_severity_scaling() -> dict[str, Any]:
    base = Pothole.make(0, 20.0, 5.0 + 0.75, 0.6, 0.4, 0.3, 1.0)
    one = steady_pass([base], speed_mps=14.0, y_m=5.0).totals["full"]
    two = steady_pass([base.with_severity(2.0)], speed_mps=14.0, y_m=5.0).totals["full"]
    return _record(
        "doubling_severity_doubles_cost",
        abs(two / one - 2.0) < 1e-12,
        ratio=two / one,
        cost_severity_1=one,
        cost_severity_2=two,
    )


def check_speed_scaling() -> dict[str, Any]:
    base = Pothole.make(0, 20.0, 5.0 + 0.75, 0.6, 0.4, 0.3, 1.0)
    slow = steady_pass([base], speed_mps=8.0, y_m=5.0)
    fast = steady_pass([base], speed_mps=16.0, y_m=5.0)
    ratio = fast.totals["full"] / slow.totals["full"]
    neutral_ratio = fast.totals["speed_neutral"] / slow.totals["speed_neutral"]
    return _record(
        "doubling_speed_doubles_full_cost",
        abs(ratio - 2.0) < 1e-9 and abs(neutral_ratio - 1.0) < 1e-9,
        full_ratio=ratio,
        speed_neutral_ratio=neutral_ratio,
        full_cost_8mps=slow.totals["full"],
        full_cost_16mps=fast.totals["full"],
        speed_neutral_equals_full_at_vref=abs(
            fast.totals["speed_neutral"] - fast.totals["full"]
        ) < 1e-12,
    )


UNIT_CHECKS: tuple[Callable[[], dict[str, Any]], ...] = (
    check_between_tracks,
    check_one_side_front_rear,
    check_glancing,
    check_full_substep_crossing,
    check_rotated_ellipse,
    check_clean_road,
    check_continuous_overlap_single_entry,
    check_severity_scaling,
    check_speed_scaling,
)


def run_unit_checks() -> list[dict[str, Any]]:
    return [check() for check in UNIT_CHECKS]


# ----------------------------------------------------------------------
# Environment-level checks (need the notebook runtime)


def scripted_crossing_metrics(
    physics_hz: int,
    *,
    brake_mps2: float = -2.0,
    brake_start_distance_m: float = 20.0,
    project_root: Any = None,
) -> dict[str, Any]:
    """Cross a fixed forced-contact trench in the real environment.

    The scripted controller holds speed, starts braking ``brake_start_distance_m``
    before the trench near edge (front axle) and keeps braking through the
    crossing, so the crossing is deliberately *not* steady and the integral
    depends on the time discretisation.
    """

    from .config import PotholeExperimentConfig
    from .env import find_task_wrapper, make_pothole_env
    from .runtime import load_pothole_runtime
    from .scenarios import InitialEgoState, Scenario

    runtime = load_pothole_runtime(project_root, physics_hz=physics_hz)
    experiment = PotholeExperimentConfig(damage_weight=0.0)
    env = make_pothole_env(
        runtime.namespace, env_config=runtime.env_config, reward_config=runtime.reward_config,
        experiment=experiment, arm="full",
    )
    trench = Pothole.make(0, 80.0, 5.1, 6.5, 0.8, 0.5 * math.pi + 0.1, 2.0)
    scenario = Scenario(
        layout_id="check/forced/0000", pool="diagnostic", family="forced_contact", base_index=0,
        variant="high", potholes=(trench,), initial_state=InitialEgoState(10.0, 4.3, 16.0),
        start_x_m=10.0, task_distance_m=120.0, forced_contact_verified=True,
    )
    env.reset(seed=0, options={"scenario": scenario})
    task = find_task_wrapper(env)
    front = experiment.wheels.front_axle_offset_m
    while True:
        distance = trench.near_edge_x_m - (task.unwrapped_x_m + front)
        ax = brake_mps2 if distance <= brake_start_distance_m else 0.0
        if task.unwrapped_x_m + experiment.wheels.rear_axle_offset_m > trench.far_edge_x_m + 2.0:
            ax = 0.0
        _obs, _r, terminated, truncated, _info = env.step(np.array([ax, 0.0], dtype=np.float32))
        if terminated or truncated:
            break
    rows = task.tracker.entry_rows()
    env.close()
    return {
        "physics_hz": physics_hz,
        "frames_per_policy_step": int(round(physics_hz / 20)),
        "status": task.status,
        "wheel_entries": len(rows),
        "overlap_time_s": float(sum(r["overlap_time_s"] for r in rows)),
        "modeled_damage": float(task.tracker.totals["full"]),
        "first_entry_speed_mps": float(min(rows, key=lambda r: r["entry_time_s"])["entry_speed_mps"])
        if rows else float("nan"),
        "entry_times_s": {r["wheel_id"]: r["entry_time_s"] for r in rows},
    }


def check_physics_resolution(
    *, coarse_hz: int = 100, fine_hz: int = 500, tolerance: float = 0.01, project_root: Any = None
) -> dict[str, Any]:
    coarse = scripted_crossing_metrics(coarse_hz, project_root=project_root)
    fine = scripted_crossing_metrics(fine_hz, project_root=project_root)
    overlap_rel = abs(coarse["overlap_time_s"] - fine["overlap_time_s"]) / fine["overlap_time_s"]
    damage_rel = abs(coarse["modeled_damage"] - fine["modeled_damage"]) / fine["modeled_damage"]
    return _record(
        "physics_resolution_convergence",
        overlap_rel < tolerance and damage_rel < tolerance
        and coarse["wheel_entries"] == fine["wheel_entries"] == 4,
        tolerance_relative=tolerance,
        overlap_time_relative_difference=overlap_rel,
        modeled_damage_relative_difference=damage_rel,
        coarse=coarse,
        fine=fine,
    )
