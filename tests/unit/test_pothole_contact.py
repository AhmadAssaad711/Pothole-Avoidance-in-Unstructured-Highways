"""Contract tests for the swept wheel-pothole contact and damage model."""

from __future__ import annotations

import math

import numpy as np
import pytest

from saferl.potholes import FAMILIES, Pothole, ScenarioSpace, WheelGeometry
from saferl.potholes.checks import UNIT_CHECKS
from saferl.potholes.geometry import segment_inside_fraction
from saferl.potholes.scenarios import (
    contact_free_center_intervals,
    evaluation_scenarios,
    generate_layout,
    road_spanning,
    sample_training_scenario,
    scenario_fingerprint,
    severity_variants,
)


@pytest.mark.parametrize("check", UNIT_CHECKS, ids=lambda c: c.__name__)
def test_deterministic_contact_check(check):
    record = check()
    assert record["passed"], record


def test_segment_fraction_is_exact_for_a_centred_crossing():
    pothole = Pothole.make(0, 0.0, 0.0, 1.0, 0.5, 0.0, 1.0)
    # Segment from x=-2 to x=2 along the major axis: inside for |x| <= 1.
    fraction = segment_inside_fraction(np.array([-2.0, 0.0]), np.array([2.0, 0.0]), pothole)
    assert fraction == pytest.approx(0.5, abs=1e-12)


def test_canonical_parameterisation_is_unique():
    first = Pothole.make(0, 1.0, 2.0, 0.3, 0.8, 0.2, 1.0)
    second = Pothole.make(0, 1.0, 2.0, 0.8, 0.3, 0.2 + math.pi / 2.0 + math.pi, 1.0)
    assert first.semi_major_m == second.semi_major_m == 0.8
    assert first.orientation_rad == pytest.approx(second.orientation_rad)
    assert 0.0 <= first.orientation_rad < math.pi


def test_layouts_are_deterministic_and_pools_disjoint():
    space, wheels = ScenarioSpace(), WheelGeometry()
    for family in FAMILIES:
        a = generate_layout("test", family, 7, space=space, wheels=wheels)
        b = generate_layout("test", family, 7, space=space, wheels=wheels)
        c = generate_layout("validation", family, 7, space=space, wheels=wheels)
        assert a.as_dict() == b.as_dict()
        if family != "clean":
            assert a.potholes != c.potholes


def test_severity_variants_change_severity_only():
    space, wheels = ScenarioSpace(), WheelGeometry()
    base = generate_layout("test", "multiple", 3, space=space, wheels=wheels)
    variants = severity_variants(base)
    assert [v.variant for v in variants] == ["low", "medium", "high"]
    for variant in variants:
        assert variant.initial_state == base.initial_state
        for p, q in zip(variant.potholes, base.potholes):
            assert (p.center_x_m, p.center_y_m, p.semi_major_m, p.semi_minor_m, p.orientation_rad) == (
                q.center_x_m, q.center_y_m, q.semi_major_m, q.semi_minor_m, q.orientation_rad)
    assert [v.potholes[0].severity for v in variants] == [0.5, 1.0, 2.0]


def test_family_geometry_contracts():
    space, wheels = ScenarioSpace(), WheelGeometry()
    y_bounds = space.center_y_bounds_m
    finish = space.start_x_m + space.task_distance_m
    for index in range(40):
        forced = generate_layout("test", "forced_contact", index, space=space, wheels=wheels)
        assert forced.forced_contact_verified
        assert road_spanning(forced.potholes[0], wheels, y_bounds)
        assert contact_free_center_intervals(forced.potholes, wheels, y_bounds) == ()
        constrained = generate_layout("test", "constrained_bypass", index, space=space, wheels=wheels)
        intervals = contact_free_center_intervals(constrained.potholes, wheels, y_bounds)
        assert len(intervals) == 1
        assert intervals[0][1] - intervals[0][0] <= max(space.constrained_slack_range_m) + 1e-9
        assert len(constrained.potholes) <= 3
        for family in FAMILIES:
            layout = generate_layout("test", family, index, space=space, wheels=wheels)
            for pothole in layout.potholes:
                assert pothole.far_edge_x_m < finish - 80.0  # recovery room before the finish
            assert finish < space.road_length_m  # finish before the periodic seam


def test_evaluation_pool_size_and_fingerprint_stability():
    space, wheels = ScenarioSpace(), WheelGeometry()
    scenarios = evaluation_scenarios("validation", layouts_per_family=2, space=space, wheels=wheels)
    # clean: 2 layouts, others: 2 layouts x 3 severities
    assert len(scenarios) == 2 + 4 * 2 * 3
    again = evaluation_scenarios("validation", layouts_per_family=2, space=space, wheels=wheels)
    assert scenario_fingerprint(scenarios) == scenario_fingerprint(again)


def test_training_sampler_uses_train_pool_and_listed_severities():
    space, wheels = ScenarioSpace(), WheelGeometry()
    families = set()
    for seed in range(200):
        scenario = sample_training_scenario(seed, space=space, wheels=wheels)
        assert scenario.pool == "train"
        families.add(scenario.family)
        assert all(p.severity in (0.5, 1.0, 2.0) for p in scenario.potholes)
    assert families == set(FAMILIES)


# ----------------------------------------------------------------------
# Distribution v2: avoidable events vs unavoidable events


def test_v2_events_are_avoidable_or_unavoidable_by_construction():
    from saferl.potholes.scenarios import V2_FAMILIES

    space, wheels = ScenarioSpace.v2(), WheelGeometry()
    for pool in ("train", "test"):
        for family in V2_FAMILIES:
            for index in range(25):
                scenario = generate_layout(pool, family, index, space=space, wheels=wheels)
                assert sorted(i for e in scenario.events for i in e.pothole_ids) == [
                    p.pothole_id for p in scenario.potholes]
                by_id = {p.pothole_id: p for p in scenario.potholes}
                for event in scenario.events:
                    group = [by_id[i] for i in event.pothole_ids]
                    free = contact_free_center_intervals(group, wheels, space.center_y_bounds_m)
                    if event.kind == "unavoidable":
                        assert not free
                        assert any(road_spanning(p, wheels, space.center_y_bounds_m) for p in group)
                    else:
                        assert max(b - a for a, b in free) >= space.min_free_slack_m - 1e-9
                    if event.shape == "gate":
                        assert len(free) == 1
                        assert abs(0.5 * sum(free[0]) - scenario.initial_state.y_m) >= space.gate_offset_min_m - 1.0
                if family == "route":
                    kinds = {e.kind for e in scenario.events}
                    assert kinds == {"avoidable", "unavoidable"}
                    xs = [e.center_x_m for e in scenario.events]
                    assert all(b - a >= space.event_min_spacing_m for a, b in zip(xs, xs[1:]))
                    assert len(scenario.potholes) <= 6


def test_v2_training_severity_is_shared_within_an_event():
    space, wheels = ScenarioSpace.v2(), WheelGeometry()
    mixed_routes = 0
    for seed in range(150):
        scenario = sample_training_scenario(seed, space=space, wheels=wheels)
        by_id = {p.pothole_id: p.severity for p in scenario.potholes}
        severities = []
        for event in scenario.events:
            values = {by_id[i] for i in event.pothole_ids}
            assert len(values) == 1 and values <= {0.5, 1.0, 2.0}
            severities.extend(values)
        mixed_routes += len(set(severities)) > 1
    assert mixed_routes > 0


def test_v1_layouts_are_unchanged_by_the_v2_extension():
    from saferl.potholes.scenarios import Scenario

    space, wheels = ScenarioSpace(), WheelGeometry()
    scenario = generate_layout("test", "constrained_bypass", 0, space=space, wheels=wheels)
    assert "events" not in scenario.as_dict() and not scenario.events
    space2 = ScenarioSpace.v2()
    route = generate_layout("test", "route", 0, space=space2, wheels=wheels)
    assert Scenario.from_dict(route.as_dict()) == route


def test_training_event_drop_thins_training_routes_only():
    wheels = WheelGeometry()
    base_space = ScenarioSpace.v3()
    drop_space = ScenarioSpace.v3(training_event_drop_prob=0.3)
    assert "training_event_drop_prob" not in base_space.as_dict()  # unchanged records without it
    assert drop_space.as_dict()["training_event_drop_prob"] == 0.3
    kept = total = 0
    for seed in range(40):
        full = sample_training_scenario(seed, space=base_space, wheels=wheels)
        thin = sample_training_scenario(seed, space=drop_space, wheels=wheels)
        assert {e.event_id for e in thin.events} <= {e.event_id for e in full.events}
        ids = {pid for e in thin.events for pid in e.pothole_ids}
        assert {q.pothole_id for q in thin.potholes} == ids
        kept, total = kept + len(thin.events), total + len(full.events)
        assert thin == sample_training_scenario(seed, space=drop_space, wheels=wheels)  # deterministic per seed
    assert 0.55 < kept / total < 0.85
    pool = evaluation_scenarios("validation", layouts_per_family=3, space=drop_space, wheels=wheels)
    assert scenario_fingerprint(pool) == scenario_fingerprint(
        evaluation_scenarios("validation", layouts_per_family=3, space=base_space, wheels=wheels))
    with pytest.raises(ValueError):
        ScenarioSpace.v3(training_event_drop_prob=1.0)


def test_training_route_length_shortens_training_routes_only():
    wheels = WheelGeometry()
    base_space = ScenarioSpace.v3()
    short_space = ScenarioSpace.v3(training_task_distance_m=120.0)
    assert "training_task_distance_m" not in base_space.as_dict()
    assert short_space.as_dict()["training_task_distance_m"] == 120.0
    for seed in range(20):
        full = sample_training_scenario(seed, space=base_space, wheels=wheels)
        short = sample_training_scenario(seed, space=short_space, wheels=wheels)
        assert short.task_distance_m == 120.0 and short.events
        assert all(q.far_edge_x_m < short.start_x_m + 120.0 for q in short.potholes)
        assert [e.event_id for e in short.events] == [e.event_id for e in full.events][: len(short.events)]
    pool = evaluation_scenarios("validation", layouts_per_family=3, space=short_space, wheels=wheels)
    assert all(s.task_distance_m == base_space.task_distance_m for s in pool)
    assert scenario_fingerprint(pool) == scenario_fingerprint(
        evaluation_scenarios("validation", layouts_per_family=3, space=base_space, wheels=wheels))
    with pytest.raises(ValueError):
        ScenarioSpace.v3(training_task_distance_m=400.0)


def test_penetration_measures_how_deep_a_wheel_goes():
    """A wheel skimming the rim has small penetration; one through the centre has penetration ~1."""
    from saferl.potholes.contact import ContactTracker
    from saferl.potholes.geometry import Pothole, WheelGeometry

    wheels = WheelGeometry()
    left_wheel_y = wheels.offsets[:, 1].max()
    depths = {}
    for name, inset in (("graze", 0.02), ("centre", 0.5)):
        # a 1 m-radius pothole whose left rim the left wheels cut into by `inset` m
        pothole = Pothole.make(1, 20.0, 5.0 + left_wheel_y + 1.0 - inset, 1.0, 1.0, 0.0, 1.0)
        tracker = ContactTracker(wheels=wheels, reference_speed_mps=16.0)
        tracker.reset([pothole])
        for k in range(400):
            tracker.advance(time_start_s=0.01 * k, dt_s=0.01, start_xy=np.array([0.1 * k, 5.0]), end_xy=np.array([0.1 * (k + 1), 5.0]))
        enc = tracker.encounter_rows()[0]
        assert enc["contact"]
        depths[name] = enc["max_penetration"]
    assert depths["graze"] == pytest.approx(0.02, abs=1e-6)
    assert depths["centre"] == pytest.approx(0.5, abs=1e-6)
