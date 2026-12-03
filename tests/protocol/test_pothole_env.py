"""Protocol tests for the traffic-free pothole environment assembly."""

from __future__ import annotations

import math

import numpy as np
import pytest

from saferl.potholes import ARM_ORDER, PotholeExperimentConfig, ScenarioSpace, WheelGeometry
from saferl.potholes.checks import check_physics_resolution
from saferl.potholes.config import SLOT_FEATURES
from saferl.potholes.env import find_slot_wrapper, find_task_wrapper, make_pothole_env
from saferl.potholes.runtime import load_pothole_runtime
from saferl.potholes.scenarios import generate_layout, severity_variants

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def runtime():
    return load_pothole_runtime()


def _forced_high():
    space, wheels = ScenarioSpace(), WheelGeometry()
    return severity_variants(generate_layout("test", "forced_contact", 0, space=space, wheels=wheels))[2]


def test_runtime_reads_canonical_contract(runtime):
    contract = runtime.contract()
    assert contract["physics_hz"] == 100 and contract["policy_hz"] == 20
    assert contract["physics_frames_per_policy_action"] == 5
    assert contract["vehicles_count"] == 1
    assert contract["reference_speed_mps"] == 16.0
    assert contract["action_bounds_mps2"] == {"ax_min": -3.0, "ax_max": 3.0, "ay_min": -3.0, "ay_max": 3.0}


@pytest.mark.parametrize("arm", ARM_ORDER)
def test_observation_shape_finite_and_traffic_free(runtime, arm):
    experiment = PotholeExperimentConfig(damage_weight=10.0)
    env = make_pothole_env(runtime.namespace, env_config=runtime.env_config,
                           reward_config=runtime.reward_config, experiment=experiment, arm=arm)
    slot = find_slot_wrapper(env)
    declared = slot.canonical_dimension + experiment.observation.dimension
    assert slot.canonical_dimension == 32
    assert declared == 32 + 3 * len(SLOT_FEATURES)
    obs, _info = env.reset(seed=3, options={"scenario": _forced_high()})
    assert obs.shape == env.observation_space.shape and np.all(np.isfinite(obs))
    task = find_task_wrapper(env)
    for _ in range(60):
        obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        assert obs.shape == env.observation_space.shape and np.all(np.isfinite(obs))
        assert len(task.base.road.vehicles) == 1
        # Declared components sum to the returned reward (CBF wrapper adds zero).
        parts = info["pothole_reward_highway"] + info["pothole_reward_terminal"] + info["pothole_reward_damage"]
        assert reward == pytest.approx(parts, abs=1e-9)
        assert info["cbf_substep_filter_enabled"] is False
        assert info["intervention"] is False
    trench = task.scenario.potholes[0]
    front = experiment.wheels.front_axle_offset_m
    while trench.near_edge_x_m - (task.unwrapped_x_m + front) > experiment.observation.preview_m - 1.0:
        obs, *_ = env.step(np.array([0.0, 0.0], dtype=np.float32))
    slots = obs[32:32 + experiment.observation.dimension].reshape(3, -1)
    if arm == "highway_only":
        assert np.all(slots == 0.0)
    else:
        assert slots[0, 0] == 1.0
        assert 0.95 <= slots[0, 1] <= 1.0  # near-edge distance / preview
        assert np.all(slots[1:] == 0.0)
        expected_severity = (2.0 if arm != "severity_blind" else 1.0) / experiment.observation.severity_scale
        assert slots[0, -1] == pytest.approx(expected_severity)
    env.close()


def test_executed_physical_action_is_logged(runtime):
    env = make_pothole_env(runtime.namespace, env_config=runtime.env_config,
                           reward_config=runtime.reward_config,
                           experiment=PotholeExperimentConfig(), arm="full")
    env.reset(seed=0, options={"scenario": _forced_high()})
    _obs, _r, _te, _tr, info = env.step(np.array([-1.5, 0.7], dtype=np.float32))
    assert info["pothole_executed_ax_mps2"] == pytest.approx(-1.5, abs=1e-6)
    assert info["pothole_executed_ay_mps2"] == pytest.approx(0.7, abs=1e-6)
    assert np.allclose(info["executed_phys"], [-1.5, 0.7], atol=1e-6)
    env.close()


def test_task_status_completion_and_boundary(runtime):
    experiment = PotholeExperimentConfig()
    env = make_pothole_env(runtime.namespace, env_config=runtime.env_config,
                           reward_config=runtime.reward_config, experiment=experiment, arm="full")
    env.reset(seed=0, options={"scenario": _forced_high()})
    while True:
        _o, _r, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
        if terminated or truncated:
            break
    assert info["pothole_status"] == "completed" and truncated and not terminated
    assert info["pothole_progress_m"] >= 340.0
    # Steer hard into the left edge: a boundary failure terminates.
    env.reset(seed=0, options={"scenario": _forced_high()})
    while True:
        _o, reward, terminated, truncated, info = env.step(np.array([0.0, 3.0], dtype=np.float32))
        if terminated or truncated:
            break
    assert info["pothole_status"] == "boundary_failure" and terminated
    assert info["pothole_reward_terminal"] == pytest.approx(runtime.reward_config["collision_penalty"])
    env.close()


def test_recorded_trace_agrees_with_contact_log(runtime):
    env = make_pothole_env(runtime.namespace, env_config=runtime.env_config,
                           reward_config=runtime.reward_config,
                           experiment=PotholeExperimentConfig(), arm="full", record_trace=True)
    env.reset(seed=0, options={"scenario": _forced_high()})
    task = find_task_wrapper(env)
    while True:
        _o, _r, terminated, truncated, _info = env.step(np.zeros(2, dtype=np.float32))
        if terminated or truncated:
            break
    trace_damage = sum(row["frame_modeled_damage"] for row in task.trace)
    assert trace_damage == pytest.approx(task.tracker.totals["full"], rel=1e-12)
    trench = task.scenario.potholes[0]
    for entry in task.tracker.entry_rows():
        assert trench.contains(entry["entry_x_m"], entry["entry_y_m"]) or math.isclose(
            trench.normalized_radius_sq(entry["entry_x_m"], entry["entry_y_m"]), 1.0, rel_tol=1e-6)
    env.close()


def test_physics_resolution_convergence():
    record = check_physics_resolution()
    assert record["passed"], record


def test_corridor_v2_reports_depth_inside_the_corridor(runtime):
    """v1 calls the car clear 1 cm inside a corridor edge; v2 needs the margin and gives the offset to the corridor centre."""
    from saferl.potholes.config import PotholeObservationConfig

    space, wheels = ScenarioSpace(), WheelGeometry()
    scenario = severity_variants(generate_layout("test", "constrained_bypass", 0, space=space, wheels=wheels))[2]
    (a, b), = scenario.contact_free_center_intervals_m
    feats = {}
    for version in (1, 2):
        observation = PotholeObservationConfig(slots=3, corridor_features=True, corridor_version=version)
        experiment = PotholeExperimentConfig(damage_weight=10.0, observation=observation)
        env = make_pothole_env(runtime.namespace, env_config=runtime.env_config,
                               reward_config=runtime.reward_config, experiment=experiment, arm="full")
        env.reset(seed=3, options={"scenario": scenario})
        task, slot = find_task_wrapper(env), find_slot_wrapper(env)
        half_road = 0.5 * float(task.base.config["road_width"])
        while slot.corridor_features()[0] == 0.0:  # drive until the hazard group is in preview
            env.step(np.array([0.0, 0.0], dtype=np.float32))
        task.base.vehicle.position[1] = a + 0.05  # just inside the corridor edge
        feats[version] = slot.corridor_features()
        if version == 2:  # move to the reported corridor centre: clear, zero offset
            task.base.vehicle.position[1] = a + 0.05 + feats[2][4] * half_road
            centred = slot.corridor_features()
        env.close()
    assert feats[1][3] == 0.0 and feats[1][4] == 0.0  # v1: "clear", no offset
    assert feats[2][3] == 1.0  # v2: still blocked (less than the margin inside)
    assert feats[2][4] > 0.0 and feats[2][5] > 0.0  # centre is further in; corridor has a width
    assert centred[3] == 0.0 and centred[4] == pytest.approx(0.0, abs=1e-5)
    assert centred[5] == pytest.approx(feats[2][5])


def test_corridor_v3_appends_the_group_severity(runtime):
    """v3 is v2 plus the group's max severity / severity_scale."""
    from saferl.potholes.config import PotholeObservationConfig

    space, wheels = ScenarioSpace(), WheelGeometry()
    feats = {}
    for index in (0, 2):  # low and high severity variants of the same layout
        scenario = severity_variants(generate_layout("test", "constrained_bypass", 0, space=space, wheels=wheels))[index]
        for version in (2, 3):
            observation = PotholeObservationConfig(slots=3, corridor_features=True, corridor_version=version)
            experiment = PotholeExperimentConfig(damage_weight=10.0, observation=observation)
            env = make_pothole_env(runtime.namespace, env_config=runtime.env_config,
                                   reward_config=runtime.reward_config, experiment=experiment, arm="full")
            env.reset(seed=3, options={"scenario": scenario})
            slot = find_slot_wrapper(env)
            while slot.corridor_features()[0] == 0.0:
                env.step(np.array([0.0, 0.0], dtype=np.float32))
            feats[index, version] = slot.corridor_features()
            env.close()
        expected = max(p.severity for p in scenario.potholes) / 2.0
        assert len(feats[index, 3]) == len(feats[index, 2]) + 1
        assert np.allclose(feats[index, 3][:-1], feats[index, 2])
        assert feats[index, 3][-1] == pytest.approx(expected)
    assert feats[0, 3][-1] < feats[2, 3][-1]


def test_road_edge_filter_keeps_a_full_swerve_on_the_road(runtime):
    """Holding the full lateral target from one edge to the other leaves the road without the filter."""

    import dataclasses

    from saferl.potholes.config import TaskConfig
    from saferl.potholes.rollout import run_episode
    from saferl.potholes.scenarios import InitialEgoState

    statuses = {}
    for flag in (False, True):
        task = TaskConfig(lateral_action="target", lateral_boundary_filter=flag)
        experiment = PotholeExperimentConfig(task=task)
        env = make_pothole_env(runtime.namespace, env_config=runtime.env_config, reward_config=runtime.reward_config,
                               experiment=experiment, arm="full")
        base = generate_layout("validation", "forced_contact", 0, space=ScenarioSpace(), wheels=WheelGeometry())
        scenario = dataclasses.replace(base, potholes=(), contact_free_center_intervals_m=(),
                                       initial_state=InitialEgoState(x_m=10.0, y_m=1.2, vx_mps=14.0))
        ys = []

        def act(_obs, t):
            ys.append(float(t.base.vehicle.position[1]))
            return np.array([1.5 * (14.0 - t.base.vehicle.vx), 3.0], dtype=np.float32)

        result = run_episode(env, scenario, act, seed=1, gamma=0.98)
        statuses[flag] = (result["episode"]["status"], max(ys))
        env.close()
    assert statuses[False][0] == "boundary_failure"
    assert statuses[True][0] == "completed"
    assert statuses[True][1] <= 10.2 - 0.9 - 0.04  # within 1 cm of the 5 cm buffer (frame discretisation)


def test_traffic_env_spawns_vehicles_and_prices_a_crash(runtime):
    """vehicles_count > 1 adds the canonical traffic; a collision ends the episode with collision_penalty."""
    import dataclasses

    from saferl.potholes.config import TaskConfig

    experiment = PotholeExperimentConfig(damage_weight=10.0, task=TaskConfig(vehicles_count=12, collision_penalty=-321.0))
    env = make_pothole_env(runtime.namespace, env_config=runtime.env_config,
                           reward_config=runtime.reward_config, experiment=experiment, arm="full")
    env.reset(seed=4, options={"scenario": _forced_high()})
    task = find_task_wrapper(env)
    assert len(task.base.road.vehicles) == 12
    assert task.unwrapped_x_m == pytest.approx(_forced_high().initial_state.x_m)
    status, reward = "running", 0.0
    for _ in range(1500):  # crawl at the speed floor until something hits the ego (or the route ends)
        _o, reward, terminated, truncated, info = env.step(np.array([-3.0, 0.0], dtype=np.float32))
        status = info["pothole_status"]
        if terminated or truncated:
            break
    env.close()
    if status == "collision":
        assert info["pothole_reward_terminal"] <= -321.0 + 1e-6
    assert dataclasses.asdict(experiment.task)["vehicles_count"] == 12


def test_traffic_cbf_filter_and_penalty_and_density_mix(runtime):
    """traffic_cbf projects / prices the executed action; density choices apply to training draws only."""
    from saferl.potholes.config import TaskConfig

    with pytest.raises(ValueError):
        TaskConfig(traffic_cbf="filter")  # needs traffic
    assert "traffic_cbf" not in TaskConfig(vehicles_count=12).as_dict()
    with pytest.raises(ValueError):
        TaskConfig(vehicles_count=12, traffic_cbf="filter", traffic_cbf_boundary_rows=False)  # needs edge priority
    with pytest.raises(ValueError):
        TaskConfig(vehicles_count=12, traffic_cbf="filter", traffic_cbf_rear="assume_brake")  # needs a deceleration
    for mode, rows, rear in (("filter", True, "hard"), ("filter", False, "assume_brake"), ("penalty", True, "hard")):
        task_cfg = TaskConfig(vehicles_count=12, collision_penalty=-500.0, traffic_cbf=mode, traffic_cbf_penalty=5.0,
                              traffic_density_choices=(6, 9), lateral_action="target", lateral_boundary_filter=True,
                              traffic_cbf_edge_priority=(mode == "filter"), traffic_cbf_boundary_rows=rows,
                              traffic_cbf_rear=rear,
                              traffic_cbf_rear_brake_cap_mps2=(2.0 if rear == "assume_brake" else None))
        assert ("traffic_cbf_boundary_rows" in task_cfg.as_dict()) is (not rows)
        experiment = PotholeExperimentConfig(damage_weight=10.0, task=task_cfg)
        env = make_pothole_env(runtime.namespace, env_config=runtime.env_config,
                               reward_config=runtime.reward_config, experiment=experiment, arm="full")
        env.reset(seed=4, options={"scenario": _forced_high()})
        task = find_task_wrapper(env)
        assert len(task.base.road.vehicles) == 12  # explicit (evaluation) scenario: vehicles_count
        charges = []
        for _ in range(40):
            _o, _r, terminated, truncated, info = env.step(np.array([4.0, 1.0], dtype=np.float32))
            assert info["traffic_cbf_correction"] >= 0.0
            charges.append(info["traffic_cbf_charge"])
            if mode == "filter":
                assert info["pothole_status"] != "boundary_failure"
            if terminated or truncated:
                break
        if mode == "filter":
            assert all(c == 0.0 for c in charges)
        else:
            assert all(c == pytest.approx(0.0) or c > 0.0 for c in charges)
        counts = set()
        for k in range(4):
            env.reset(seed=10 + k)
            counts.add(len(task.base.road.vehicles))
        assert counts <= {6, 9}
        env.close()
    blind = PotholeExperimentConfig(damage_weight=10.0, task=TaskConfig(vehicles_count=12, traffic_blind_observation=True))
    env = make_pothole_env(runtime.namespace, env_config=runtime.env_config,
                           reward_config=runtime.reward_config, experiment=blind, arm="full")
    obs, _ = env.reset(seed=4, options={"scenario": _forced_high()})
    rows = 1 + int(find_task_wrapper(env).base.config["neighbors_count"])
    width = (32 - 2) // rows
    assert np.all(obs[width:rows * width] == 0.0) and np.any(obs[:width] != 0.0)
    env.close()


def test_traffic_cbf_charge_cap_saturates_the_penalty(runtime):
    """traffic_cbf_charge_cap c: charge = penalty x c tanh(correction / c), never above penalty x c."""
    import math

    from saferl.potholes.config import TaskConfig

    with pytest.raises(ValueError):
        TaskConfig(vehicles_count=12, traffic_cbf="penalty", traffic_cbf_penalty=5.0, traffic_cbf_charge_cap=0.0)
    assert "traffic_cbf_charge_cap" not in TaskConfig(vehicles_count=12).as_dict()
    task_cfg = TaskConfig(vehicles_count=28, collision_penalty=-500.0, traffic_cbf="penalty", traffic_cbf_penalty=5.0,
                          lateral_action="target", lateral_boundary_filter=True, traffic_cbf_charge_cap=0.2)
    assert task_cfg.as_dict()["traffic_cbf_charge_cap"] == 0.2
    experiment = PotholeExperimentConfig(damage_weight=10.0, task=task_cfg)
    env = make_pothole_env(runtime.namespace, env_config=runtime.env_config,
                           reward_config=runtime.reward_config, experiment=experiment, arm="full")
    env.reset(seed=4, options={"scenario": _forced_high()})
    seen = []
    for _ in range(80):
        _o, _r, terminated, truncated, info = env.step(np.array([1.0, 1.0], dtype=np.float32))
        corr = info["traffic_cbf_correction"]
        assert info["traffic_cbf_charge"] == pytest.approx(5.0 * 0.2 * math.tanh(corr / 0.2))
        assert info["traffic_cbf_charge"] <= 1.0 + 1e-9
        seen.append(corr)
        if terminated or truncated:
            break
    env.close()
    assert max(seen) > 0.0  # the cap was exercised on a non-zero correction


def test_traffic_cbf_accel_charge_cap_bounds_only_the_acceleration_demand(runtime):
    """traffic_cbf_accel_charge_cap saturates the longitudinal part only when the correction asks for more a_x."""
    import math

    from saferl.potholes.config import TaskConfig

    with pytest.raises(ValueError):
        TaskConfig(vehicles_count=12, traffic_cbf="penalty", traffic_cbf_penalty=5.0, traffic_cbf_accel_charge_cap=-1.0)
    task_cfg = TaskConfig(vehicles_count=28, collision_penalty=-500.0, traffic_cbf="penalty", traffic_cbf_penalty=5.0,
                          lateral_action="target", lateral_boundary_filter=True, traffic_cbf_accel_charge_cap=0.05)
    assert task_cfg.as_dict()["traffic_cbf_accel_charge_cap"] == 0.05
    experiment = PotholeExperimentConfig(damage_weight=10.0, task=task_cfg)
    env = make_pothole_env(runtime.namespace, env_config=runtime.env_config,
                           reward_config=runtime.reward_config, experiment=experiment, arm="full")
    env.reset(seed=4, options={"scenario": _forced_high()})
    wrapper = env
    while not hasattr(wrapper, "accel_charge_cap"):
        wrapper = wrapper.env
    span = wrapper.high - wrapper.low
    seen = 0
    for k in range(120):
        _o, _r, terminated, truncated, info = env.step(np.array([-1.0 if k % 2 else 1.0, 1.0], dtype=np.float32))
        dx = 2.0 * info["traffic_cbf_dax"] / span[0]
        dy = 2.0 * info["traffic_cbf_day"] / span[1]
        x_part = 0.05 * math.tanh(dx * dx / 0.05) if dx > 0.0 else dx * dx
        assert info["traffic_cbf_charge"] == pytest.approx(5.0 * (x_part + dy * dy), abs=1e-6)
        seen += info["traffic_cbf_correction"] > 0.0
        if terminated or truncated:
            break
    env.close()
    assert seen > 0


def test_pothole_aware_traffic_slows_npcs_at_potholes(runtime):
    """traffic_pothole_aware lowers an NPC's desired speed ahead of a pothole in its path, by severity."""
    from saferl.potholes.config import TaskConfig

    with pytest.raises(ValueError):
        TaskConfig(traffic_pothole_aware=True)  # needs traffic
    assert "traffic_pothole_aware" not in TaskConfig(vehicles_count=12).as_dict()
    task_cfg = TaskConfig(vehicles_count=12, collision_penalty=-500.0, traffic_pothole_aware=True)
    assert task_cfg.as_dict()["traffic_pothole_speeds_mps"] == [15.0, 13.3, 7.8]
    env = make_pothole_env(runtime.namespace, env_config=runtime.env_config, reward_config=runtime.reward_config,
                           experiment=PotholeExperimentConfig(damage_weight=10.0, task=task_cfg), arm="full")
    env.reset(seed=4, options={"scenario": _forced_high()})
    task = find_task_wrapper(env)
    base = task.base
    npc = next(v for v in base.road.vehicles if v is not base.vehicle)
    own = task._npc_base_speed[id(npc)]
    near, span, y_lo, y_hi, target = task._pothole_table[0]
    L = float(base.config["road_length"])
    # Put the NPC's front bumper 10 m before the pothole, centred on it.
    npc.position[0] = (near - 10.0 - 0.5 * float(npc.length)) % L
    npc.position[1] = 0.5 * (y_lo + y_hi)
    task._update_pothole_aware_traffic()
    expected = min(own, float(np.sqrt(target ** 2 + 2.0 * 2.0 * 10.0)))
    assert npc.desired_speed == pytest.approx(expected)
    # Far from every pothole laterally and longitudinally: own desired speed.
    npc.position[0] = (near - 200.0) % L
    task._update_pothole_aware_traffic()
    lane_clear = not any((y_hi_ >= npc.position[1] - 1.5) and (y_lo_ <= npc.position[1] + 1.5)
                         and ((n_ - npc.position[0]) % L < 160.0) for n_, _s, y_lo_, y_hi_, _t in task._pothole_table)
    if lane_clear:
        assert npc.desired_speed == pytest.approx(own)
    env.close()


def test_kinematic_bicycle_ego_realises_commanded_lateral_acceleration(runtime):
    """ego_dynamics kinematic_bicycle: a_y is realised through steering, the wheels rotate with yaw."""
    from saferl.potholes.config import TaskConfig

    with pytest.raises(ValueError):
        TaskConfig(ego_dynamics="unicycle")
    assert "ego_dynamics" not in TaskConfig().as_dict()
    task_cfg = TaskConfig(ego_dynamics="kinematic_bicycle")
    env = make_pothole_env(runtime.namespace, env_config=runtime.env_config, reward_config=runtime.reward_config,
                           experiment=PotholeExperimentConfig(damage_weight=10.0, task=task_cfg), arm="full")
    env.reset(seed=4, options={"scenario": _forced_high()})
    base = find_task_wrapper(env).base
    assert base.config["ego_dynamics"] == "kinematic_bicycle"
    ego = base.vehicle
    # Direct simulator step: ay command 1.5 m/s^2 held for 0.5 s.
    for _ in range(10):
        base.step(np.array([0.0, 0.5], dtype=np.float32))
    state = ego.bicycle
    assert state is not None and state["delta"] > 0.0 and state["psi"] > 0.0
    assert ego.ay == pytest.approx(1.5, abs=0.1)
    assert ego.heading == pytest.approx(state["psi"])
    # The wheel pattern rotates with the yaw angle.
    from saferl.potholes.contact import ContactTracker
    tracker = find_task_wrapper(env).tracker
    flat = tracker.wheel_positions(0.0, 0.0)
    turned = tracker.wheel_positions(0.0, 0.0, heading_rad=0.1)
    assert not np.allclose(flat, turned)
    assert np.allclose(np.linalg.norm(flat, axis=1), np.linalg.norm(turned, axis=1))
    env.close()


def test_conflict_cases_block_the_ego_line_and_put_a_safe_car_in_the_corridor(runtime):
    """traffic_conflict_fraction turns training draws (never explicit scenarios) into patch-plus-car conflicts."""
    from saferl.potholes.config import TaskConfig
    from saferl.potholes.scenarios import contact_free_center_intervals

    with pytest.raises(ValueError):
        TaskConfig(traffic_conflict_fraction=0.5)  # needs traffic
    assert "traffic_conflict_fraction" not in TaskConfig(vehicles_count=12).as_dict()
    task_cfg = TaskConfig(vehicles_count=28, collision_penalty=-500.0, traffic_cbf="penalty", traffic_cbf_penalty=5.0,
                          traffic_pothole_aware=True, traffic_conflict_fraction=1.0)
    experiment = PotholeExperimentConfig(damage_weight=10.0, task=task_cfg)
    env = make_pothole_env(runtime.namespace, env_config=runtime.env_config,
                           reward_config=runtime.reward_config, experiment=experiment, arm="full")
    task = find_task_wrapper(env)
    env.reset(seed=4, options={"scenario": _forced_high()})
    assert task.scenario.family == "forced_contact"  # explicit scenarios are left alone
    bounds = experiment.scenario_space.center_y_bounds_m
    conflicts = 0
    for seed in range(8):
        _obs, info = env.reset(seed=seed)
        if task.scenario.family != "conflict":
            continue
        conflicts += 1
        assert info["cbf_initial_safe_set"]
        ego = task.base.vehicle
        patch = task.scenario.potholes[0]
        free = contact_free_center_intervals([patch], experiment.wheels, bounds)
        y0 = float(ego.position[1])
        assert free and not any(lo <= y0 <= hi for lo, hi in free)  # the ego's line is blocked, a corridor exists
        side = 1.0 if free[0][0] > y0 else -1.0
        road_length = float(task.base.config["road_length"])
        beside = [v for v in task.base.road.vehicles if v is not ego
                  and abs(((v.position[0] - ego.position[0] + road_length / 2) % road_length) - road_length / 2) <= 30.0
                  and side * (v.position[1] - y0) > 0.5 * (v.width + ego.width)]
        assert beside  # a car in the corridor
        assert 28.0 <= patch.center_x_m - task.scenario.start_x_m <= 55.0
    assert conflicts >= 6


def test_traffic_corridor_block_reports_cars_on_the_swerve_path(runtime):
    """The opt-in traffic block flags the conflict car beside the ego and is inert without the flag."""
    from saferl.potholes.config import TRAFFIC_CORRIDOR_FEATURES, PotholeObservationConfig, TaskConfig

    with pytest.raises(ValueError):
        PotholeObservationConfig(traffic_corridor_features=True)  # needs the corridor block
    plain = PotholeObservationConfig(corridor_features=True, corridor_version=3)
    assert "traffic_corridor_features" not in plain.as_dict()
    obs_cfg = PotholeObservationConfig(corridor_features=True, corridor_version=3, traffic_corridor_features=True)
    assert obs_cfg.dimension == plain.dimension + len(TRAFFIC_CORRIDOR_FEATURES)
    task_cfg = TaskConfig(vehicles_count=28, collision_penalty=-500.0, traffic_cbf="penalty", traffic_cbf_penalty=5.0,
                          traffic_pothole_aware=True, traffic_conflict_fraction=1.0)
    experiment = PotholeExperimentConfig(damage_weight=10.0, task=task_cfg, observation=obs_cfg)
    env = make_pothole_env(runtime.namespace, env_config=runtime.env_config,
                           reward_config=runtime.reward_config, experiment=experiment, arm="full")
    task = find_task_wrapper(env)
    slot = find_slot_wrapper(env)
    k = len(TRAFFIC_CORRIDOR_FEATURES)
    near_seen = 0
    for seed in range(10):
        obs, _info = env.reset(seed=seed)
        if task.scenario.family != "conflict":
            continue
        block = np.asarray(obs, dtype=np.float32).reshape(-1)[slot.canonical_dimension + obs_cfg.dimension - k:
                                                               slot.canonical_dimension + obs_cfg.dimension]
        np.testing.assert_allclose(block, slot.traffic_corridor_features())
        assert block[0] == 1.0  # the patch covers the ego line: a swerve is needed
        assert 0.0 <= block[2] <= 1.0 and 0.0 <= block[3] <= 1.0
        near_seen += int(block[1] == 1.0 or min(block[2], block[3]) < 0.25)
    assert near_seen >= 3  # most conflicts put the car within a few metres
    env.reset(seed=0, options={"scenario": _forced_high()})
    np.testing.assert_allclose(slot.traffic_corridor_features()[[1, 4, 5]], 0.0)
