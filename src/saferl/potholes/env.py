"""Opt-in pothole wrappers and the traffic-free pothole environment factory.

Assembly order (inner to outer)::

    lane-free-v0 (vehicles_count = 1, CBF off)
      -> PotholeTaskWrapper        scenario reset, swept contact per physics
                                   frame, unwrapped progress, task status
      -> KaralakouRewardWrapper    notebook highway reward + target-y and
         (+ previous-action obs)   previous executed action (canonical 32D)
      -> PotholeSlotRewardWrapper  appends K pothole slots; adds the terminal
                                   term and the arm's damage cost
      -> CBFContextPhysicalActionWrapper (project_inputs=False)
                                   physical m/s^2 action box, CBF bypassed;
                                   its context is sliced off by the policy

Episode ends
------------
* **completion** (unwrapped body progress >= task distance) and **timeout**
  (policy steps >= limit) are *truncations*: the road continues, so the value
  of the final state is bootstrapped.  A positive per-step highway reward
  would otherwise make finishing a loss and teach the ego to stop short of
  the line.
* **boundary failure** (the body was clamped at a road edge during any
  physics frame) is a true termination, with the reward's collision penalty.
* **stall failure** (opt-in, ``TaskConfig.stall_window_s``): progress over the
  last window fell below ``stall_min_progress_m`` before completion.  A true
  termination with the stall penalty: stopping on the highway is a failure,
  so waiting in front of an unavoidable hazard is not an option.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from typing import Any, Callable, Mapping

import gymnasium as gym
import numpy as np

from .config import ARMS, ArmSpec, PotholeExperimentConfig, resolve_reference_speed
from .contact import FULL_COST, SPEED_NEUTRAL_COST, STANDARD_COST_MODELS, ContactTracker
from .geometry import Pothole
from .scenarios import Scenario, sample_training_scenario


STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_TIMEOUT = "timeout"
STATUS_BOUNDARY = "boundary_failure"
STATUS_STALL = "stall_failure"
STATUS_COLLISION = "collision"

MONITOR_INFO_KEYS = (
    "pothole_status",
    "pothole_episode_modeled_damage",
    "pothole_episode_training_cost",
    "pothole_episode_wheel_entries",
    "pothole_progress_m",
    "pothole_scenario_family",
)


class PotholeTaskWrapper(gym.Wrapper):
    """Scenario reset, per-frame swept contact and the fixed-distance task."""

    def __init__(
        self,
        env: gym.Env,
        *,
        experiment: PotholeExperimentConfig,
        reference_speed_mps: float,
        record_trace: bool = False,
    ) -> None:
        super().__init__(env)
        self.experiment = experiment
        self.reference_speed_mps = float(reference_speed_mps)
        self.record_trace = bool(record_trace)
        self.tracker = ContactTracker(
            wheels=experiment.wheels,
            reference_speed_mps=self.reference_speed_mps,
            cost_models=experiment.cost_models(),
            approach_distance_m=experiment.approach_distance_m,
        )
        self.scenario: Scenario | None = None
        self._scenario_rng: np.random.Generator | None = None
        # Space for training draws (a curriculum may move it; evaluation
        # passes explicit scenarios and never reads it).
        self.training_space = experiment.scenario_space
        self.unwrapped_x_m = 0.0
        self.policy_steps = 0
        self.status = STATUS_RUNNING
        self.trace: list[dict[str, Any]] = []
        self._step_costs = {model.name: 0.0 for model in STANDARD_COST_MODELS}
        self._step_boundary = False
        self._step_frames = 0
        self._npc_base_speed: dict[int, float] = {}
        self._pothole_table: np.ndarray | None = None
        # Set by make_pothole_env when a CBF wrapper checks the reset state:
        # conflict placements must pass the same safe-set test.
        self.reset_safety_check: Callable[[], bool] | None = None
        self.base.set_ego_substep_observer(self._observe_frame)

    @property
    def base(self) -> Any:
        return self.env.unwrapped

    # ------------------------------------------------------------------
    # Pothole-aware traffic (TaskConfig.traffic_pothole_aware)
    def _setup_pothole_aware_traffic(self, route_offset_m: float) -> None:
        self._npc_base_speed = {}
        self._pothole_table = None
        task = self.experiment.task
        if not (self.has_traffic and task.traffic_pothole_aware):
            return
        ego = self.base.vehicle
        self._npc_base_speed = {id(v): float(v.desired_speed) for v in self.base.road.vehicles if v is not ego}
        targets = np.interp([q.severity for q in self.scenario.potholes], [0.5, 1.0, 2.0],
                            task.traffic_pothole_speeds_mps)
        # Physical ring coordinates: the route starts where the ego spawned.
        self._pothole_table = np.asarray(
            [[q.near_edge_x_m + route_offset_m, q.far_edge_x_m - q.near_edge_x_m,
              q.center_y_m - q.half_extent_y_m, q.center_y_m + q.half_extent_y_m, v]
             for q, v in zip(self.scenario.potholes, targets)], dtype=float).reshape(-1, 5)

    def _update_pothole_aware_traffic(self) -> None:
        if self._pothole_table is None or not len(self._pothole_table):
            return
        base = self.base
        ego = base.vehicle
        road_length = float(base.config["road_length"])
        decel = float(self.experiment.task.traffic_pothole_decel_mps2)
        near, span, y_lo, y_hi, target = self._pothole_table.T
        for v in base.road.vehicles:
            if v is ego:
                continue
            own = self._npc_base_speed.setdefault(id(v), float(v.desired_speed))
            half = 0.5 * float(v.length)
            y, half_w = float(v.position[1]), 0.5 * float(v.width) + 0.3
            # Distance from the front bumper to each near edge, along the ring.
            ahead = (near - (float(v.position[0]) + half)) % road_length
            on = ahead > road_length - (span + 2.0 * half)  # front already past the near edge, rear not past the far edge
            gap = np.where(on, 0.0, ahead)
            hit = (y_hi >= y - half_w) & (y_lo <= y + half_w) & (on | (ahead < 150.0))
            desired = own
            if hit.any():
                desired = min(own, float(np.min(np.sqrt(target[hit] ** 2 + 2.0 * decel * gap[hit]))))
            v.desired_speed = desired

    # ------------------------------------------------------------------
    # Conflict cases (TaskConfig.traffic_conflict_fraction), training only
    def _inject_conflict(self, scenario: Scenario, rng: np.random.Generator) -> Scenario:
        """Turn a training draw into a pothole-versus-traffic conflict.

        One elliptical patch, 28-55 m ahead, covers both of the ego's wheel
        lines and the road on one side; the only contact-free corridor is on
        the other side, where a car is moved beside the ego: close (the
        swerve collides; the answer is to take the patch slowly or to brake
        and slip in behind) with probability 0.65, otherwise 12-30 m ahead or
        behind (the swerve is safe).  With probability 0.3 a second car
        follows the ego on its line.  The drawn layout's potholes near the
        patch are dropped.  Returns the scenario unchanged when no placement
        fits (no corridor, or every spot overlaps a car or leaves the CBF safe
        set that the spawn sampler guarantees).
        """

        base = self.base
        ego = base.vehicle
        road_length = float(base.config["road_length"])
        road_width = float(base.config["road_width"])
        half_track = 0.5 * self.experiment.wheels.track_width_m
        y_low, y_high = self.experiment.scenario_space.center_y_bounds_m
        y0, v0, x_ego = float(ego.position[1]), float(ego.vx), float(ego.position[0])
        others = [v for v in base.road.vehicles if v is not ego]
        if not others:
            return scenario

        def ring_dx(x: float, ref: float) -> float:
            return ((x - ref + 0.5 * road_length) % road_length) - 0.5 * road_length

        def fits(x: float, y: float, vehicle: Any, skip: tuple) -> bool:
            if y - 0.5 * vehicle.width < 0.0 or y + 0.5 * vehicle.width > road_width:
                return False
            for u in base.road.vehicles:
                if u is vehicle or u in skip:
                    continue
                if (abs(ring_dx(float(u.position[0]), x)) < 0.5 * (u.length + vehicle.length) + 1.0
                        and abs(float(u.position[1]) - y) < 0.5 * (u.width + vehicle.width) + 0.3):
                    return False
            return True

        def nearest(x: float, y: float, exclude: tuple) -> Any:
            pool = [v for v in others if v not in exclude]
            return min(pool, key=lambda v: ring_dx(float(v.position[0]), x) ** 2 + (float(v.position[1]) - y) ** 2)

        def place(vehicle: Any, x: float, y: float, vx: float) -> None:
            vehicle.position[:] = [x % road_length, y]
            vehicle.vx = vehicle.speed = float(vx)
            vehicle.vy = vehicle.ax = vehicle.ay = 0.0
            vehicle.desired_speed = float(vx)
            vehicle._sync_graphics_fields()

        def try_place(vehicle: Any, x: float, y: float, vx: float) -> bool:
            if not fits(x, y, vehicle, ()):
                return False
            saved = (vehicle.position.copy(), vehicle.vx, vehicle.vy, vehicle.speed,
                     vehicle.desired_speed, vehicle.ax, vehicle.ay)
            place(vehicle, x, y, vx)
            base._active_state_arrays = None
            if self.reset_safety_check is None or self.reset_safety_check():
                return True
            vehicle.position[:] = saved[0]
            vehicle.vx, vehicle.vy, vehicle.speed, vehicle.desired_speed, vehicle.ax, vehicle.ay = saved[1:]
            vehicle._sync_graphics_fields()
            base._active_state_arrays = None
            return False

        sides = []
        for side in (1.0, -1.0):
            margin = float(rng.uniform(0.15, 0.6))
            edge = y0 + side * (half_track + margin)
            clear = edge + side * (half_track + 0.3)
            if y_low <= clear <= y_high:
                sides.append((side, edge))
        if not sides:
            return scenario
        side, edge = sides[int(rng.integers(len(sides)))]
        far = -0.5 if side > 0 else road_width + 0.5
        semi_long = float(rng.uniform(1.5, 3.0))
        center_x = float(scenario.initial_state.x_m) + float(rng.uniform(28.0, 55.0))
        severity = float(rng.choice([0.5, 1.0, 2.0]))

        car = None
        for attempt in range(20):
            if rng.random() < 0.65:
                dx = float(rng.uniform(-6.0, 5.0))
            else:
                dx = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(12.0, 30.0))
            candidate = nearest(x_ego + dx, y0, ())
            gap = float(rng.uniform(0.6, 2.0)) + 0.1 * attempt  # widen when the safe set rejects
            y_car = y0 + side * (0.5 * (ego.width + candidate.width) + gap)
            if try_place(candidate, x_ego + dx, y_car, max(5.0, v0 + float(rng.uniform(-1.5, 1.0)))):
                car = candidate
                break
        if car is None:
            return scenario
        if rng.random() < 0.3 and len(others) > 1:
            dx = -float(rng.uniform(9.0, 16.0))
            try_place(nearest(x_ego + dx, y0, (car,)), x_ego + dx, y0, v0)

        patch = Pothole.make(0, center_x, 0.5 * (edge + far), semi_long, 0.5 * abs(edge - far), 0.0, severity)
        kept = [q for q in scenario.potholes
                if q.far_edge_x_m < patch.near_edge_x_m - 12.0 or q.near_edge_x_m > patch.far_edge_x_m + 12.0]
        potholes = (patch,) + tuple(dataclasses.replace(q, pothole_id=i + 1) for i, q in enumerate(kept))
        return dataclasses.replace(scenario, family="conflict", potholes=potholes, events=(),
                                   contact_free_center_intervals_m=(),
                                   notes=f"conflict side={side:+.0f} sev={severity}")

    # ------------------------------------------------------------------
    @property
    def has_traffic(self) -> bool:
        return int(self.experiment.task.vehicles_count) > 1

    def _assert_traffic_free(self) -> None:
        if self.has_traffic:
            return
        vehicles = self.base.road.vehicles
        if len(vehicles) != 1 or vehicles[0] is not self.base.vehicle:
            raise AssertionError(
                f"pothole study is traffic-free: expected only the ego, found {len(vehicles)} vehicles"
            )

    def _next_scenario(self, seed: int | None) -> Scenario:
        if seed is not None:
            self._scenario_rng = np.random.default_rng(int(seed))
        if self._scenario_rng is None:
            self._scenario_rng = np.random.default_rng()
        draw = int(self._scenario_rng.integers(0, 2**31 - 1))
        return sample_training_scenario(draw, space=self.training_space, wheels=self.experiment.wheels)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        options = dict(options or {})
        scenario = options.pop("scenario", None)
        training_draw = scenario is None
        if scenario is None:
            scenario = self._next_scenario(seed)
        elif seed is not None:
            self._scenario_rng = np.random.default_rng(int(seed))
        choices = self.experiment.task.traffic_density_choices
        if self.has_traffic:
            count = int(self.experiment.task.vehicles_count)
            if choices and training_draw:
                count = int(self._scenario_rng.choice(choices))
            self.base.config["vehicles_count"] = count
        observation, info = self.env.reset(seed=seed, options=options or None)
        self._assert_traffic_free()
        base = self.base
        road_length = float(base.config["road_length"])
        state = scenario.initial_state
        ego = base.vehicle
        # With traffic the ego keeps the simulator's spawn state (position,
        # lateral position and speed), which the canonical safe-spawn sampler
        # placed CBF-safe relative to the traffic; moving it could start the
        # episode inside another vehicle's safety set.  The route starts where
        # the ego spawned: potholes live in unwrapped route coordinates, so
        # only the physical offset changes (renderers read ego x - unwrapped x).
        if not self.has_traffic:
            ego.position[0] = float(state.x_m % road_length)
            ego.position[1] = float(state.y_m)
            ego.vx = float(state.vx_mps)
            ego.vy = float(state.vy_mps)
            ego.ax = 0.0
            ego.ay = 0.0
            ego._sync_graphics_fields()
        if (training_draw and self.has_traffic and self.experiment.task.traffic_conflict_fraction
                and self._scenario_rng.random() < self.experiment.task.traffic_conflict_fraction):
            scenario = self._inject_conflict(scenario, self._scenario_rng)
        base._last_accelerations = np.zeros_like(np.asarray(base._last_accelerations, dtype=float))
        base._last_action = np.zeros(2, dtype=np.float32)
        base._active_state_arrays = None

        self.scenario = scenario
        self.tracker.reset(scenario.potholes)
        self.unwrapped_x_m = float(state.x_m)
        self._setup_pothole_aware_traffic(float(ego.position[0]) - float(state.x_m))
        self.policy_steps = 0
        self.status = STATUS_RUNNING
        self._progress_history = [0.0]
        self.trace = []
        if self.record_trace:
            self.trace.append(self._trace_row(base.time, 0.0, np.zeros(2), {}, False))
        observation = base._observe()
        info = dict(info)
        info.update(self._scenario_info())
        return observation, info

    # ------------------------------------------------------------------
    def _observe_frame(self, record: Mapping[str, Any]) -> None:
        start = np.asarray(record["start_state"], dtype=float)
        end = np.asarray(record["end_state"], dtype=float)
        length = float(record["road_length_m"])
        dx = ((end[0] - start[0] + 0.5 * length) % length) - 0.5 * length
        x0 = self.unwrapped_x_m
        x1 = x0 + dx
        bicycle = record.get("ego_dynamics") == "kinematic_bicycle"
        costs = self.tracker.advance(
            time_start_s=float(record["time_start_s"]),
            dt_s=float(record["dt_s"]),
            start_xy=np.array([x0, start[1]]),
            end_xy=np.array([x1, end[1]]),
            start_heading_rad=float(record.get("start_heading", 0.0)) if bicycle else 0.0,
            end_heading_rad=float(record.get("end_heading", 0.0)) if bicycle else 0.0,
        )
        self.unwrapped_x_m = x1
        for name, value in costs.items():
            self._step_costs[name] += value
        boundary = bool(record.get("ego_boundary_violation", False))
        self._step_boundary = self._step_boundary or boundary
        self._step_frames += 1
        if self.record_trace:
            self.trace.append(
                self._trace_row(
                    float(record["time_start_s"]) + float(record["dt_s"]),
                    float(np.hypot(dx, end[1] - start[1]) / max(float(record["dt_s"]), 1e-12)),
                    np.asarray(record["executed_acceleration"], dtype=float),
                    costs,
                    boundary,
                )
            )

    def _trace_row(
        self, time_s: float, frame_speed: float, accel: np.ndarray,
        costs: Mapping[str, float], boundary: bool,
    ) -> dict[str, Any]:
        ego = self.base.vehicle
        return {
            "time_s": float(time_s),
            "policy_step": int(self.policy_steps),
            "x_m": float(self.unwrapped_x_m),
            "y_m": float(ego.position[1]),
            "vx_mps": float(ego.vx),
            "vy_mps": float(ego.vy),
            "frame_speed_mps": float(frame_speed),
            "executed_ax_mps2": float(accel[0]) if accel.size else 0.0,
            "executed_ay_mps2": float(accel[1]) if accel.size > 1 else 0.0,
            "frame_modeled_damage": float(costs.get("full", 0.0)),
            "open_contacts": int(len(self.tracker._open)),
            "boundary_violation": bool(boundary),
        }

    def step(self, action):
        self._step_costs = {model.name: 0.0 for model in STANDARD_COST_MODELS}
        self._step_boundary = False
        self._step_frames = 0
        if self.status != STATUS_RUNNING:
            raise RuntimeError("step() called after the pothole episode ended; reset first")
        self._update_pothole_aware_traffic()
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._assert_traffic_free()
        self.policy_steps += 1
        progress = self.progress_m
        if self._step_boundary:
            self.status = STATUS_BOUNDARY
        elif bool(terminated):
            self.status = STATUS_COLLISION
        elif progress >= self.scenario.task_distance_m:
            self.status = STATUS_COMPLETED
        elif self._stalled(progress):
            self.status = STATUS_STALL
        elif self.policy_steps >= int(self.experiment.task.max_policy_steps) or bool(truncated):
            self.status = STATUS_TIMEOUT
        terminated = self.status in {STATUS_BOUNDARY, STATUS_COLLISION, STATUS_STALL}
        truncated = self.status in {STATUS_COMPLETED, STATUS_TIMEOUT}
        info = dict(info)
        executed = np.asarray(self.base._last_accelerations, dtype=float)[0, :2]
        info.update(
            {
                "pothole_status": self.status,
                "pothole_progress_m": float(progress),
                "pothole_unwrapped_x_m": float(self.unwrapped_x_m),
                "pothole_policy_steps": int(self.policy_steps),
                "pothole_physics_frames": int(self._step_frames),
                "pothole_boundary_violation": bool(self._step_boundary),
                "pothole_executed_ax_mps2": float(executed[0]),
                "pothole_executed_ay_mps2": float(executed[1]),
                **{f"pothole_step_cost_{name}": float(v) for name, v in self._step_costs.items()},
                "pothole_step_modeled_damage": float(self._step_costs["full"]),
                "pothole_episode_modeled_damage": float(self.tracker.totals["full"]),
                "pothole_episode_wheel_entries": int(self.tracker.wheel_entry_count),
                "pothole_open_contacts": int(len(self.tracker._open)),
            }
        )
        info.update(self._scenario_info())
        return observation, reward, terminated, truncated, info

    def _stalled(self, progress: float) -> bool:
        """Progress over the last stall window fell below the minimum."""

        self._progress_history.append(float(progress))
        window_s = self.experiment.task.stall_window_s
        if window_s is None:
            return False
        steps = int(round(float(window_s) * float(self.base.config["policy_frequency"])))
        if len(self._progress_history) <= steps:
            return False
        return progress - self._progress_history[-1 - steps] < float(self.experiment.task.stall_min_progress_m)

    @property
    def progress_m(self) -> float:
        if self.scenario is None:
            return 0.0
        return float(self.unwrapped_x_m - self.scenario.start_x_m)

    @property
    def step_costs(self) -> Mapping[str, float]:
        return dict(self._step_costs)

    def _scenario_info(self) -> dict[str, Any]:
        scenario = self.scenario
        return {
            "pothole_scenario_id": "" if scenario is None else scenario.scenario_id,
            "pothole_scenario_family": "" if scenario is None else scenario.family,
            "pothole_count": 0 if scenario is None else len(scenario.potholes),
        }

    def close(self):
        try:
            self.base.set_ego_substep_observer(None)
        finally:
            super().close()


class PotholeSlotRewardWrapper(gym.Wrapper):
    """Append the pothole slots and form the arm's training reward.

    ``r_t = r_highway,t + r_terminal,t - lambda_D * C_arm,t`` where
    ``r_highway`` is the unchanged notebook reward, ``r_terminal`` is the
    boundary-failure (or timeout) term shared by every arm, and ``C_arm`` is
    the arm's training cost for this policy step.  ``pothole_eval_reward``
    publishes the same total with the *full* modeled damage for every arm;
    it is the common checkpoint-selection objective.
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        task: PotholeTaskWrapper,
        arm: ArmSpec,
        experiment: PotholeExperimentConfig,
        collision_penalty: float,
        ideal_step_reward: float = float("nan"),
    ) -> None:
        super().__init__(env)
        self.ideal_step_reward = float(ideal_step_reward)
        self.task = task
        self.arm = arm
        self.experiment = experiment
        self.obs_config = experiment.observation
        penalty = experiment.task.boundary_failure_penalty
        self.boundary_penalty = float(collision_penalty if penalty is None else penalty)
        self.timeout_penalty = float(experiment.task.timeout_penalty)
        stall = experiment.task.stall_failure_penalty
        self.stall_penalty = float(self.boundary_penalty if stall is None else stall)
        crash = experiment.task.collision_penalty
        self.collision_penalty = float(self.boundary_penalty if crash is None else crash)
        self.damage_weight = float(experiment.damage_weight)
        low = np.asarray(env.observation_space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(env.observation_space.high, dtype=np.float32).reshape(-1)
        self.canonical_dimension = int(low.size)
        width = self.obs_config.dimension
        self.observation_space = gym.spaces.Box(
            low=np.concatenate((low, np.full(width, -np.inf, dtype=np.float32))),
            high=np.concatenate((high, np.full(width, np.inf, dtype=np.float32))),
            dtype=np.float32,
        )

    # ------------------------------------------------------------------
    def slot_features(self) -> np.ndarray:
        cfg = self.obs_config
        features = np.zeros((cfg.slots, cfg.features_per_slot), dtype=np.float32)
        if not self.arm.observe_potholes or self.task.scenario is None:
            return features.reshape(-1)
        base = self.task.base
        wheels = self.experiment.wheels
        x = self.task.unwrapped_x_m
        y = float(base.vehicle.position[1])
        half_width = 0.5 * float(base.config["road_width"])
        visible = []
        for pothole in self.task.scenario.potholes:
            distance = pothole.near_edge_x_m - (x + wheels.front_axle_offset_m)
            if distance > cfg.preview_m:
                continue
            if x + wheels.rear_axle_offset_m > pothole.far_edge_x_m:
                continue
            offset = pothole.center_y_m - y
            visible.append((distance, abs(offset), pothole.pothole_id, offset, pothole))
        visible.sort(key=lambda item: (item[0], item[1], item[2]))
        for slot, (distance, _abs, _pid, offset, pothole) in enumerate(visible[: cfg.slots]):
            severity = (
                pothole.severity if self.arm.observed_severity == "true"
                else self.experiment.medium_severity
            )
            features[slot] = (
                1.0,
                float(np.clip(distance / cfg.preview_m, -1.0, 1.0)),
                float(offset / half_width),
                float(pothole.semi_major_m / cfg.axis_scale_m),
                float(pothole.semi_minor_m / cfg.axis_scale_m),
                float(math.sin(2.0 * pothole.orientation_rad)),
                float(math.cos(2.0 * pothole.orientation_rad)),
                float(severity / cfg.severity_scale),
            )
        return features.reshape(-1)

    def corridor_features(self) -> np.ndarray:
        """The opt-in next-hazard-group corridor block (``CORRIDOR_FEATURES``)."""

        from .scenarios import contact_free_center_intervals

        cfg = self.obs_config
        out = np.zeros(cfg.corridor_dimension, dtype=np.float32)
        if not cfg.corridor_features or not self.arm.observe_potholes or self.task.scenario is None:
            return out
        wheels = self.experiment.wheels
        x = self.task.unwrapped_x_m
        y = float(self.task.base.vehicle.position[1])
        half_width = 0.5 * float(self.task.base.config["road_width"])
        ahead = [
            p for p in self.task.scenario.potholes
            if p.near_edge_x_m - (x + wheels.front_axle_offset_m) <= cfg.preview_m
            and x + wheels.rear_axle_offset_m <= p.far_edge_x_m
        ]
        if not ahead:
            return out
        nearest = min(ahead, key=lambda p: p.near_edge_x_m)
        group = [p for p in ahead if p.near_edge_x_m <= nearest.far_edge_x_m]
        distance = min(p.near_edge_x_m for p in group) - (x + wheels.front_axle_offset_m)
        intervals = contact_free_center_intervals(group, wheels, self.experiment.scenario_space.center_y_bounds_m)
        if cfg.corridor_version in (2, 3):
            margin = float(cfg.corridor_margin_m)
            inside = any(a + min(margin, 0.5 * (b - a)) <= y <= b - min(margin, 0.5 * (b - a)) for a, b in intervals)
            offset = half = 0.0
            if intervals:
                a, b = min(intervals, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - y))
                offset, half = 0.5 * (a + b) - y, 0.5 * (b - a)
            values = (
                1.0,
                float(np.clip(distance / cfg.preview_m, -1.0, 1.0)),
                1.0 if intervals else 0.0,
                0.0 if inside else 1.0,
                float(offset / half_width),
                float(half / half_width),
            )
            if cfg.corridor_version == 3:
                severity = (
                    max(p.severity for p in group) if self.arm.observed_severity == "true"
                    else self.experiment.medium_severity
                )
                values = values + (float(severity / cfg.severity_scale),)
            out[:] = values
            return out
        blocked = not any(a < y < b for a, b in intervals)
        offset = 0.0
        if intervals and blocked:
            targets = []
            for a, b in intervals:
                margin = min(float(cfg.corridor_margin_m), 0.5 * (b - a))
                targets.append(min(max(y, a + margin), b - margin))
            offset = min(targets, key=lambda t: abs(t - y)) - y
        out[:] = (
            1.0,
            float(np.clip(distance / cfg.preview_m, -1.0, 1.0)),
            1.0 if intervals else 0.0,
            1.0 if blocked else 0.0,
            float(offset / half_width),
        )
        return out

    def traffic_corridor_features(self) -> np.ndarray:
        """The opt-in traffic block (``TRAFFIC_CORRIDOR_FEATURES``).

        Uses the same hazard group and nearest corridor (by centre) as the
        corridor block; the swerve target is that corridor's nearest point
        ``corridor_margin_m`` inside its edge.  Cars come from the live road,
        i.e. the same information the neighbour rows carry, condensed.
        """

        from .scenarios import contact_free_center_intervals

        cfg = self.obs_config
        out = np.zeros(cfg.traffic_dimension, dtype=np.float32)
        if not cfg.traffic_corridor_features:
            return out
        out[2] = out[3] = 1.0
        if not self.arm.observe_potholes or self.task.scenario is None:
            return out
        base = self.task.base
        ego = base.vehicle
        wheels = self.experiment.wheels
        x = self.task.unwrapped_x_m
        y = float(ego.position[1])
        ahead = [
            p for p in self.task.scenario.potholes
            if p.near_edge_x_m - (x + wheels.front_axle_offset_m) <= cfg.preview_m
            and x + wheels.rear_axle_offset_m <= p.far_edge_x_m
        ]
        if not ahead:
            return out
        nearest = min(ahead, key=lambda p: p.near_edge_x_m)
        group = [p for p in ahead if p.near_edge_x_m <= nearest.far_edge_x_m]
        intervals = contact_free_center_intervals(group, wheels, self.experiment.scenario_space.center_y_bounds_m)
        if not intervals:
            return out
        a, b = min(intervals, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - y))
        margin = min(float(cfg.corridor_margin_m), 0.5 * (b - a))
        target = min(max(y, a + margin), b - margin)
        if abs(target - y) < 1e-9:
            return out
        out[0] = 1.0
        low, high = min(y, target), max(y, target)
        road_length = float(base.config["road_length"])
        x_ego, vx_ego = float(ego.position[0]), float(ego.vx)
        gap_ahead = gap_behind = math.inf
        closing_ahead = closing_behind = 0.0
        for other in base.road.vehicles:
            if other is ego:
                continue
            pad = 0.5 * (float(other.width) + float(ego.width)) + float(cfg.traffic_lateral_margin_m)
            oy = float(other.position[1])
            if oy + pad < low or oy - pad > high:
                continue
            dx = ((float(other.position[0]) - x_ego + 0.5 * road_length) % road_length) - 0.5 * road_length
            gap = abs(dx) - 0.5 * (float(other.length) + float(ego.length))
            if gap < float(cfg.traffic_alongside_m):
                out[1] = 1.0
            gap = max(gap, 0.0)
            if dx >= 0.0 and gap < gap_ahead:
                gap_ahead, closing_ahead = gap, vx_ego - float(other.vx)
            elif dx < 0.0 and gap < gap_behind:
                gap_behind, closing_behind = gap, float(other.vx) - vx_ego
        rng = float(cfg.traffic_range_m)
        if gap_ahead <= rng:
            out[2], out[4] = gap_ahead / rng, closing_ahead / 10.0
        if gap_behind <= rng:
            out[3], out[5] = gap_behind / rng, closing_behind / 10.0
        return out

    def avoidance_potential(self) -> float:
        """Phi(s) of the opt-in avoidance shaping (see PotholeExperimentConfig).

        The next hazard group is the not-yet-passed potholes whose near edge
        lies within the nearest one's longitudinal span (the corridor
        features' grouping, without the preview cut).  Computed from the
        scenario geometry, so it is a reward-side quantity only; the policy
        still sees the raw slots.
        """

        from .scenarios import contact_free_center_intervals

        exp = self.experiment
        weight = float(exp.avoidance_shaping_weight)
        if not weight or self.task.scenario is None:
            return 0.0
        wheels = exp.wheels
        x = self.task.unwrapped_x_m
        ahead = [p for p in self.task.scenario.potholes if x + wheels.rear_axle_offset_m <= p.far_edge_x_m]
        if not ahead:
            return 0.0
        nearest = min(ahead, key=lambda p: p.near_edge_x_m)
        group = [p for p in ahead if p.near_edge_x_m <= nearest.far_edge_x_m]
        distance = min(p.near_edge_x_m for p in group) - (x + wheels.front_axle_offset_m)
        urgency = min(max(1.0 - distance / float(exp.avoidance_shaping_horizon_m), 0.0), 1.0)
        if urgency <= 0.0:
            return 0.0
        intervals = contact_free_center_intervals(group, wheels, exp.scenario_space.center_y_bounds_m)
        if not intervals:
            return 0.0
        y = float(self.task.base.vehicle.position[1])
        gap = math.inf
        for a, b in intervals:
            margin = min(float(exp.avoidance_shaping_margin_m), 0.5 * (b - a))
            gap = min(gap, max(a + margin - y, 0.0, y - (b - margin)))
        return -weight * urgency * gap

    def _augment(self, observation: np.ndarray) -> np.ndarray:
        canonical = np.asarray(observation, dtype=np.float32).reshape(-1)
        if canonical.size != self.canonical_dimension:
            raise ValueError(
                f"canonical observation width changed: {canonical.size} != {self.canonical_dimension}"
            )
        if self.experiment.task.traffic_blind_observation:
            # Canonical layout: (1 + neighbors_count) rows of equal width (ego
            # first; absent neighbours are zero rows), then the previous action.
            base = self.task.base
            rows = 1 + int(base.config["neighbors_count"])
            width = (canonical.size - 2) // rows
            if width * rows + 2 != canonical.size:
                raise ValueError("unexpected canonical observation layout for traffic_blind_observation")
            canonical = canonical.copy()
            canonical[width:rows * width] = 0.0
        return np.concatenate(
            (canonical, self.slot_features(), self.corridor_features(), self.traffic_corridor_features())
        ).astype(np.float32)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        info = dict(info)
        info["pothole_arm"] = self.arm.name
        self._potential = self.avoidance_potential()
        return self._augment(observation), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        status = self.task.status
        terminal = 0.0
        if status == STATUS_BOUNDARY:
            terminal = self.boundary_penalty
        elif status == STATUS_STALL:
            terminal = self.stall_penalty
        elif status == STATUS_COLLISION:
            terminal = self.collision_penalty
        elif status == STATUS_TIMEOUT:
            terminal = -abs(self.timeout_penalty)
        low_speed = 0.0
        threshold = self.experiment.task.low_speed_threshold_mps
        if threshold is not None and status != STATUS_COMPLETED:
            speed = float(self.task.base.vehicle.vx)
            if speed < threshold:
                low_speed = -float(self.experiment.task.low_speed_penalty) * (1.0 - max(speed, 0.0) / threshold)
        terminal += low_speed
        costs = self.task.step_costs
        training_cost = (
            0.0 if self.arm.training_cost is None else float(costs[self.arm.training_cost.name])
        )
        contact_weight = float(self.experiment.contact_cost_weight)
        if contact_weight and self.arm.training_cost is not None:
            if self.arm.training_cost.severity_rule != "true":
                raise NotImplementedError("the contact price is defined for true-severity arms only")
            training_cost += contact_weight * float(costs[SPEED_NEUTRAL_COST.name])
        damage_term = -self.damage_weight * training_cost
        highway = float(reward)
        shaping = 0.0
        if self.experiment.avoidance_shaping_weight:
            potential = 0.0 if terminated else self.avoidance_potential()
            if self.experiment.avoidance_shaping_mode == "potential":
                shaping = float(self.experiment.avoidance_shaping_gamma) * potential - getattr(self, "_potential", 0.0)
            else:
                shaping = potential
            self._potential = potential
        total = highway + terminal + damage_term + shaping
        eval_total = highway + terminal - self.damage_weight * float(costs[FULL_COST.name])
        info = dict(info)
        info.update(
            {
                "pothole_arm": self.arm.name,
                "pothole_reward_highway": highway,
                "pothole_reward_terminal": float(terminal),
                "pothole_reward_low_speed": float(low_speed),
                "pothole_reward_damage": float(damage_term),
                "pothole_reward_shaping": float(shaping),
                "pothole_reward_total": float(total),
                "pothole_eval_reward": float(eval_total),
                "pothole_step_training_cost": float(training_cost),
                "pothole_damage_weight": float(self.damage_weight),
            }
        )
        self._episode_training_cost = getattr(self, "_episode_training_cost", 0.0) + training_cost
        info["pothole_episode_training_cost"] = float(self._episode_training_cost)
        if terminated or truncated:
            self._episode_training_cost = 0.0
        return self._augment(observation), float(total), terminated, truncated, info


def ideal_cruise_step_reward(
    reward_config: Mapping[str, Any], env_config: Mapping[str, Any], reference_speed: float
) -> float:
    """Highway reward of one policy step of ideal cruising on a clean road.

    Zero speed and lateral error and no jerk make the reciprocal tracking term
    exactly 1; the progress term is that of ``reference_speed`` for one policy
    step.  Used only to credit the time left after an early finish in the
    time-budget evaluation return.
    """

    policy_dt = 1.0 / float(env_config["policy_frequency"])
    scale = max(float(reward_config.get("progress_distance_scale_m", 2.0)), 1e-6)
    progress = min(reference_speed * policy_dt / scale, float(reward_config.get("progress_clip", 1.25)))
    return 1.0 + float(reward_config.get("progress_reward_weight", 0.0)) * progress


class MinimumSpeedActionWrapper(gym.Wrapper):
    """Highway minimum speed: braking is limited so the ego never drops below ``min_speed_mps``.

    Sits *inside* the CBF/physical-action wrapper (which checks that the
    executed action equals the staged one), so it receives the normalised
    simulator action in [-1, 1] that maps linearly onto ``ax_bounds``.  A
    braking command is raised to the normalised value of
    ``(v_min - v) / dt`` (never above zero acceleration), so one policy step
    of braking ends at about ``v_min``; acceleration and every lateral
    command pass unchanged.  The policy still chooses how much to
    slow down above the floor.  Motivation (tuning_dense_v1): a
    deterministic policy could brake to a standstill while holding full
    lateral acceleration (lateral speed is capped at 0.3 v, so it cannot
    move) and stay there until the stall termination.
    """

    def __init__(self, env: gym.Env, *, task: "PotholeTaskWrapper", min_speed_mps: float, policy_dt_s: float,
                 ax_bounds: tuple[float, float]) -> None:
        super().__init__(env)
        self.task = task
        self.min_speed_mps = float(min_speed_mps)
        self.policy_dt_s = float(policy_dt_s)
        self.ax_low, self.ax_high = (float(b) for b in ax_bounds)

    def step(self, action):
        command = np.array(action, dtype=np.float32, copy=True).reshape(-1)
        speed = float(self.task.base.vehicle.vx)
        floor_phys = min(0.0, (self.min_speed_mps - speed) / self.policy_dt_s)
        floor = 2.0 * (floor_phys - self.ax_low) / (self.ax_high - self.ax_low) - 1.0
        if command[0] < floor:
            command[0] = floor
        return self.env.step(command.reshape(np.shape(action)))


class TrafficCBFWrapper(gym.Wrapper):
    """The highway study's traffic CBF on the executed acceleration (see ``TaskConfig.traffic_cbf``).

    Sits inside :class:`MinimumSpeedActionWrapper` and the lateral-target
    wrapper, so it receives the normalised physical command that actually
    reaches the simulator.  The constraint rows come from the outer
    :class:`CBFContextPhysicalActionWrapper` (``context``, set after
    construction) for the current state, once per policy step.
    """

    def __init__(self, env: gym.Env, *, mode: str, penalty: float, ax_bounds: tuple[float, float],
                 ay_bounds: tuple[float, float], edge_priority: bool = False, rear: str = "hard",
                 rear_brake_cap_mps2: float | None = None, boundary_rows: bool = True,
                 charge_cap: float | None = None, accel_charge_cap: float | None = None) -> None:
        super().__init__(env)
        self.charge_cap = None if charge_cap is None else float(charge_cap)
        self.accel_charge_cap = None if accel_charge_cap is None else float(accel_charge_cap)
        self.boundary_rows = bool(boundary_rows)
        self.mode = str(mode)
        self.penalty = float(penalty)
        self.edge_priority = bool(edge_priority)
        self.rear = str(rear)
        self.rear_brake_cap = None if rear_brake_cap_mps2 is None else float(rear_brake_cap_mps2)
        self.lateral: Any = None  # the LateralTargetActionWrapper, for edge_priority
        self.low = np.asarray([ax_bounds[0], ay_bounds[0]], dtype=np.float64)
        self.high = np.asarray([ax_bounds[1], ay_bounds[1]], dtype=np.float64)
        self.context: Any = None
        self.interventions = 0

    def _system(self, low: np.ndarray, high: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
        from scripts.common.cbf_ray_mask import build_cbf_action_constraints

        c = self.context
        ns = c.namespace
        ego = ns["get_ego_state"](c)
        neighbors = ns["get_neighbor_states"](c, neighbor_range=c.neighbor_range)
        if self.rear == "ignore":
            ego_length = float(self.unwrapped.vehicle.LENGTH)
            behind = [n for n in neighbors if n["signed_dx"] < -0.5 * (ego_length + float(n["length"]))]
            neighbors = [n for n in neighbors if n["signed_dx"] >= -0.5 * (ego_length + float(n["length"]))]
            if self.rear_brake_cap is not None and any(n["signed_dx"] > -30.0 for n in behind):
                low = low.copy()
                low[0] = max(low[0], -self.rear_brake_cap)
        elif self.rear == "assume_brake":
            ego_vehicle = self.unwrapped.vehicle
            ego_length, ego_vx = float(ego_vehicle.LENGTH), float(ego_vehicle.vx)
            neighbors = [dict(n, ax=min(float(n.get("ax", 0.0)), -self.rear_brake_cap))
                         if (n["signed_dx"] < -0.5 * (ego_length + float(n["length"])) and float(n["vx"]) > ego_vx)
                         else n for n in neighbors]
        road_width = float(ns["_lane_free_base"](c).config["road_width"])
        system = build_cbf_action_constraints(ns, ego, neighbors, road_width, (float(low[0]), float(high[0])),
                                              (float(low[1]), float(high[1])), c.eps_side, c.k0, c.k1,
                                              c.max_neighbor_constraints)
        if not self.boundary_rows:
            # Rows are [neighbour rows, left edge, right edge, box rows]; the
            # edge filter's interval (already in the box) replaces the edge pair.
            n = int(system["num_neighbor_constraints"])
            keep = np.r_[0:n, n + 2:len(system["bounds"])].astype(int)
            system = dict(system, rows=np.asarray(system["rows"])[keep], bounds=np.asarray(system["bounds"])[keep])
        return system, low

    def step(self, action):
        from scripts.common.cbf_projection import project_polytope_2d_numpy

        command = np.array(action, dtype=np.float64, copy=True).reshape(-1)
        physical = self.low + 0.5 * (np.clip(command[:2], -1.0, 1.0) + 1.0) * (self.high - self.low)
        low, high = self.low.copy(), self.high.copy()
        if self.edge_priority:
            ego = self.unwrapped.vehicle
            y, vy = float(ego.position[1]), float(ego.vy)
            low[1] = self.lateral.filter_ay(self.lateral.ay_low, y, vy)
            high[1] = max(low[1], self.lateral.filter_ay(self.lateral.ay_high, y, vy))
        if self.rear == "hard" and not self.edge_priority:
            system = self.context._constraint_system()
        else:
            system, low = self._system(low, high)
        result = project_polytope_2d_numpy(np.clip(physical, low, high), system["rows"], system["bounds"],
                                           action_low=low, action_high=high)
        safe = np.clip(np.asarray(result.action, dtype=np.float64).reshape(-1)[:2], low, high)
        delta = 2.0 * (safe - physical) / (self.high - self.low)
        correction = float(np.dot(delta, delta))
        intervened = correction > 1e-8
        self.interventions += int(intervened)
        if self.mode in ("filter", "both"):
            command[:2] = 2.0 * (safe - self.low) / (self.high - self.low) - 1.0
        observation, reward, terminated, truncated, info = self.env.step(
            command.astype(np.float32).reshape(np.shape(action)))
        shaped = correction
        if self.accel_charge_cap is not None and delta[0] > 0.0:
            c = self.accel_charge_cap
            shaped = c * math.tanh(float(delta[0]) ** 2 / c) + float(delta[1]) ** 2
        if self.charge_cap is not None:
            shaped = self.charge_cap * math.tanh(shaped / self.charge_cap)
        charge = self.penalty * shaped if self.mode in ("penalty", "both") else 0.0
        info = dict(info)
        info.update(traffic_cbf_correction=correction, traffic_cbf_intervened=intervened, traffic_cbf_charge=charge,
                    traffic_cbf_dax=float(safe[0] - physical[0]), traffic_cbf_day=float(safe[1] - physical[1]))
        return observation, float(reward) - charge, terminated, truncated, info


class LateralTargetActionWrapper(gym.Wrapper):
    """The lateral action is a target position, tracked by a fixed PD law.

    Sits inside the CBF/physical-action wrapper next to
    :class:`MinimumSpeedActionWrapper`, so it receives the normalised
    simulator action in [-1, 1].  The lateral component u maps linearly onto
    a target body-centre position y* in [y_lo, y_hi], the drivable span
    ``half body width + margin`` from each road edge (u = 0 is the road
    centre), and is replaced by the normalised value of
    ``a_y = clip(kp (y* - y) - kd v_y, ay_bounds)``.  The longitudinal action
    passes unchanged.  Motivation (diag_avoid_ppo, finetune_v1): with
    acceleration actions, independent per-step Gaussian noise averages out and
    never produces a 1.5-3 m sidestep, so PPO never sees an avoided pothole;
    with a position target, a shifted mean is a held lateral position.
    """

    def __init__(self, env: gym.Env, *, task: "PotholeTaskWrapper", kp: float, kd: float, margin_m: float,
                 ay_bounds: tuple[float, float], policy_dt_s: float = 0.05, boundary_filter: bool = False,
                 filter_buffer_m: float = 0.05, filter_decel_mps2: float = 2.5) -> None:
        super().__init__(env)
        self.task = task
        self.kp = float(kp)
        self.kd = float(kd)
        self.margin_m = float(margin_m)
        self.ay_low, self.ay_high = (float(b) for b in ay_bounds)
        self.policy_dt_s = float(policy_dt_s)
        self.boundary_filter = bool(boundary_filter)
        self.filter_buffer_m = float(filter_buffer_m)
        self.filter_decel_mps2 = float(filter_decel_mps2)
        self.filter_interventions = 0

    def edge_limits(self) -> tuple[float, float]:
        """Body-centre positions the filter keeps the ego within.

        Uses the vehicle's ``width`` attribute, the one the simulator's
        boundary check uses (the class ``WIDTH`` can differ).
        """

        vehicle = self.task.base.vehicle
        half = 0.5 * float(getattr(vehicle, "width", vehicle.WIDTH))
        road_width = float(self.task.base.config["road_width"])
        return half + self.filter_buffer_m, road_width - half - self.filter_buffer_m

    def filter_ay(self, ay: float, y: float, vy: float) -> float:
        """The a_y closest to ``ay`` whose end-of-step state can still stop inside the edges.

        Holding a_y for one policy step dt gives y1 = y + vy dt + a dt^2 / 2 and
        v1 = vy + a dt; braking at d from there stops at y1 + v1 |v1| / (2 d).
        That stopping point increases monotonically with a, so the admissible
        set is an interval [a_min, a_max], found by bisection.  If it is empty
        (already too late), the full brake toward the nearer edge is used.
        """

        dt, d = self.policy_dt_s, self.filter_decel_mps2
        lo_edge, hi_edge = self.edge_limits()

        def stop(a: float) -> float:
            v1 = vy + a * dt
            return y + vy * dt + 0.5 * a * dt * dt + v1 * abs(v1) / (2.0 * d)

        def solve(target: float) -> float:  # the a in [ay_low, ay_high] with stop(a) = target
            a, b = self.ay_low, self.ay_high
            for _ in range(40):
                m = 0.5 * (a + b)
                a, b = (m, b) if stop(m) < target else (a, m)
            return 0.5 * (a + b)

        a_max = self.ay_high if stop(self.ay_high) <= hi_edge else (
            solve(hi_edge) if stop(self.ay_low) <= hi_edge else self.ay_low)
        a_min = self.ay_low if stop(self.ay_low) >= lo_edge else (
            solve(lo_edge) if stop(self.ay_high) >= lo_edge else self.ay_high)
        if a_min > a_max:  # both edges binding (cannot happen on a 10 m road); brake toward the nearer one
            return a_max if (hi_edge - y) < (y - lo_edge) else a_min
        return min(max(ay, a_min), a_max)

    def target_y(self, command: float) -> float:
        road_width = float(self.task.base.config["road_width"])
        y_lo = 0.5 * float(self.task.base.vehicle.WIDTH) + self.margin_m
        y_hi = road_width - y_lo
        if not y_hi > y_lo:
            raise ValueError("no drivable span for the lateral target")
        u = min(max(float(command), -1.0), 1.0)
        return y_lo + 0.5 * (u + 1.0) * (y_hi - y_lo)

    def step(self, action):
        command = np.array(action, dtype=np.float32, copy=True).reshape(-1)
        ego = self.task.base.vehicle
        target = self.target_y(command[1])
        ay = self.kp * (target - float(ego.position[1])) - self.kd * float(ego.vy)
        ay = min(max(ay, self.ay_low), self.ay_high)
        filtered = False
        if self.boundary_filter:
            safe = self.filter_ay(ay, float(ego.position[1]), float(ego.vy))
            filtered = abs(safe - ay) > 1e-9
            self.filter_interventions += int(filtered)
            ay = safe
        command[1] = 2.0 * (ay - self.ay_low) / (self.ay_high - self.ay_low) - 1.0
        observation, reward, terminated, truncated, info = self.env.step(command.reshape(np.shape(action)))
        if self.boundary_filter:
            info = dict(info)
            info["pothole_edge_filter_active"] = filtered
        return observation, reward, terminated, truncated, info


def make_pothole_env(
    namespace: dict[str, Any],
    *,
    env_config: Mapping[str, Any],
    reward_config: Mapping[str, Any],
    experiment: PotholeExperimentConfig,
    arm: str,
    monitor_path: Any = None,
    record_trace: bool = False,
    render_mode: str | None = None,
) -> gym.Env:
    """Build the traffic-free pothole PPO environment for one arm."""

    from scripts.common.ppo_cbf_env import CBFContextPhysicalActionWrapper
    from scripts.common.ppo_observation_variants import install_previous_action_observation

    try:
        from saferl.rewards import wrap_reward_variants
    except ModuleNotFoundError:  # pragma: no cover
        from ..rewards import wrap_reward_variants

    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {sorted(ARMS)}")
    env_config = copy.deepcopy(dict(env_config))
    reward_config = copy.deepcopy(dict(reward_config))
    env_config["vehicles_count"] = int(experiment.task.vehicles_count)
    env_config["ego_dynamics"] = experiment.task.ego_dynamics
    if experiment.task.traffic_ego_guard != "off":
        safety = dict(env_config.get("traffic_safety", {}))
        safety["guard_ego_interactions"] = {"followers": "followers", "all": True}[experiment.task.traffic_ego_guard]
        env_config["traffic_safety"] = safety
    if bool(env_config.get("cbf_substep_filtering", False)):
        raise ValueError("the pothole study runs with the CBF disabled")
    if bool(env_config.get("ppo_append_previous_action", False)) and (
        namespace.get("PPO_OBSERVATION_VARIANT") != "target_y_plus_previous_action"
    ):
        install_previous_action_observation(namespace)
    reference_speed = resolve_reference_speed(reward_config, env_config)
    reward_wrapper = wrap_reward_variants(namespace["KaralakouRewardWrapper"], reward_config)

    base = gym.make("lane-free-v0", render_mode=render_mode, config=copy.deepcopy(env_config))
    task = PotholeTaskWrapper(
        base, experiment=experiment, reference_speed_mps=reference_speed, record_trace=record_trace
    )
    env: gym.Env = reward_wrapper(task, reward_config=copy.deepcopy(reward_config))
    env = slot_wrapper = PotholeSlotRewardWrapper(
        env,
        task=task,
        arm=ARMS[arm],
        experiment=experiment,
        collision_penalty=float(reward_config.get("collision_penalty", -2.5)),
        ideal_step_reward=ideal_cruise_step_reward(reward_config, env_config, reference_speed),
    )
    traffic_cbf = None
    if experiment.task.traffic_cbf != "off":
        env = traffic_cbf = TrafficCBFWrapper(env, mode=experiment.task.traffic_cbf,
                                              penalty=experiment.task.traffic_cbf_penalty,
                                              ax_bounds=tuple(namespace["CBF_AX_BOUNDS"]),
                                              ay_bounds=tuple(namespace["CBF_AY_BOUNDS"]),
                                              edge_priority=experiment.task.traffic_cbf_edge_priority,
                                              rear=experiment.task.traffic_cbf_rear,
                                              rear_brake_cap_mps2=experiment.task.traffic_cbf_rear_brake_cap_mps2,
                                              boundary_rows=experiment.task.traffic_cbf_boundary_rows,
                                              charge_cap=experiment.task.traffic_cbf_charge_cap,
                                              accel_charge_cap=experiment.task.traffic_cbf_accel_charge_cap)
    if experiment.task.min_speed_mps is not None:
        env = MinimumSpeedActionWrapper(env, task=task, min_speed_mps=float(experiment.task.min_speed_mps),
                                        policy_dt_s=1.0 / float(env_config["policy_frequency"]),
                                        ax_bounds=tuple(namespace["CBF_AX_BOUNDS"]))
    if experiment.task.lateral_action == "target":
        env = LateralTargetActionWrapper(
            env, task=task, kp=experiment.task.lateral_target_kp, kd=experiment.task.lateral_target_kd,
            margin_m=experiment.task.lateral_target_margin_m,
            ay_bounds=tuple(namespace["CBF_AY_BOUNDS"]),
            policy_dt_s=1.0 / float(env_config["policy_frequency"]),
            boundary_filter=experiment.task.lateral_boundary_filter,
            filter_buffer_m=experiment.task.lateral_filter_buffer_m,
            filter_decel_mps2=experiment.task.lateral_filter_decel_mps2,
        )
        if experiment.task.swerve_gate_prior is not None:
            from .gated import GatedSwerveActionWrapper

            env = GatedSwerveActionWrapper(
                env, lateral=env, task=task, prior_path=experiment.task.swerve_gate_prior,
                canonical_dim=slot_wrapper.canonical_dimension, neighbor_rows=int(env_config["neighbors_count"]),
                ax_bounds=tuple(namespace["CBF_AX_BOUNDS"]), ay_bounds=tuple(namespace["CBF_AY_BOUNDS"]),
            )
    env = CBFContextPhysicalActionWrapper(
        env,
        namespace=namespace,
        ax_bounds=namespace["CBF_AX_BOUNDS"],
        ay_bounds=namespace["CBF_AY_BOUNDS"],
        neighbor_range=float(namespace["CBF_NEIGHBOR_RANGE"]),
        eps_side=float(namespace["CBF_EPS_SIDE"]),
        k0=float(namespace["CBF_K0"]),
        k1=float(namespace["CBF_K1"]),
        max_neighbor_constraints=int(namespace["CBF_MAX_NEIGHBOR_CONSTRAINTS"]),
        psi1_gain=float(namespace.get("CBF_PSI1_GAIN", 2.3)),
        base_observation_dim=int(np.prod(env.observation_space.shape)),
        project_inputs=False,
        lambda_delta=0.0,
        lambda_intervention=0.0,
        correction_epsilon=0.03,
    )
    if bool(env_config.get("traffic_safety", {}).get("spawn_cbf_safe_set", False)) or env_config.get(
            "cbf_require_initial_safe_set"):
        task.reset_safety_check = lambda cbf=env: bool(cbf._initial_safety_diagnostics()["cbf_initial_safe_set"])
    if traffic_cbf is not None:
        traffic_cbf.context = env
        lateral = env
        while lateral is not None and not isinstance(lateral, LateralTargetActionWrapper):
            lateral = getattr(lateral, "env", None)
        traffic_cbf.lateral = lateral
        if experiment.task.traffic_cbf_edge_priority and lateral is None:
            raise ValueError("traffic_cbf_edge_priority needs the lateral-target wrapper")
    env.pothole_task = task  # type: ignore[attr-defined]
    env.pothole_reference_speed_mps = reference_speed  # type: ignore[attr-defined]
    if monitor_path is not None:
        from stable_baselines3.common.monitor import Monitor
        from pathlib import Path

        Path(monitor_path).parent.mkdir(parents=True, exist_ok=True)
        monitored = Monitor(env, filename=str(monitor_path), info_keywords=MONITOR_INFO_KEYS)
        monitored.pothole_task = task  # type: ignore[attr-defined]
        return monitored
    return env


def find_task_wrapper(env: gym.Env) -> PotholeTaskWrapper:
    current: Any = env
    while current is not None:
        if isinstance(current, PotholeTaskWrapper):
            return current
        current = getattr(current, "env", None)
    raise LookupError("no PotholeTaskWrapper in this environment stack")


def find_slot_wrapper(env: gym.Env) -> PotholeSlotRewardWrapper:
    current: Any = env
    while current is not None:
        if isinstance(current, PotholeSlotRewardWrapper):
            return current
        current = getattr(current, "env", None)
    raise LookupError("no PotholeSlotRewardWrapper in this environment stack")
