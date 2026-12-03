"""Typed configuration for the traffic-free, severity-aware pothole study.

The canonical laneless contract (100 Hz physics, 20 Hz policy, physical
acceleration box, ego speed target) is *read* from the resolved notebook
environment and reward configuration; nothing here redeclares it.  This
module only adds the pothole-specific, opt-in quantities and the four
comparison arms.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import copy
import math
from typing import Any, Mapping

from .contact import FULL_COST, SEVERITY_BLIND_COST, SPEED_NEUTRAL_COST, CostModel
from .geometry import WheelGeometry
from .scenarios import MEDIUM_SEVERITY, ScenarioSpace


SLOT_FEATURES = (
    "present",
    "near_edge_distance",
    "lateral_offset",
    "semi_major",
    "semi_minor",
    "sin_2theta",
    "cos_2theta",
    "severity",
)

# Opt-in corridor block (``PotholeObservationConfig.corridor_features``),
# appended once after the slots.  It describes the *next hazard group*: the
# visible potholes whose longitudinal span overlaps the nearest one's.
CORRIDOR_FEATURES = (
    "group_present",     # 1 if a hazard group is visible
    "group_distance",    # (group near edge x - front axle x) / preview, clipped to [-1, 1]
    "has_free_corridor", # 1 if some constant-y passage misses every pothole of the group
    "blocked_here",      # 1 if holding the current y would put a wheel in the group
    "free_offset",       # (nearest contact-free body-centre y - ego y) / (road_width / 2); 0 if none
)
# Version 2 (``corridor_version = 2``).  Version 1 switches ``blocked_here``
# and ``free_offset`` off as soon as the body centre is inside a corridor,
# even 1 cm from its edge, so the policy cannot tell how deep inside it is
# and learns to stop at the edge (and clip it).  Version 2 tells the policy
# where it sits within the corridor.
CORRIDOR_FEATURES_V2 = (
    "group_present",       # as v1
    "group_distance",      # as v1
    "has_free_corridor",   # as v1
    "blocked_here",        # 1 unless the body centre is >= corridor_margin_m inside a corridor
    "corridor_offset",     # (centre of the nearest corridor - ego y) / (road_width / 2), signed; 0 if none
    "corridor_half_width", # half the width of that corridor / (road_width / 2); 0 if none
)
# Version 3 (``corridor_version = 3``): v2 plus the group's severity.  Slot
# severities are per pothole and spread over six slots, and with v2 the
# policies learned one shared slow-down for every road-spanning band
# (entry about 10 / 9 / 7 m/s for severity 0.5 / 1 / 2, although the reward
# optimum for 0.5 is to hold speed).  The group's price as one number lets
# the policy key its speed to it directly.
CORRIDOR_FEATURES_V3 = CORRIDOR_FEATURES_V2 + (
    "group_severity",      # max severity in the group / severity_scale (medium if severity is not observed)
)
# Opt-in traffic block (``PotholeObservationConfig.traffic_corridor_features``),
# appended after the corridor block.  It answers "is my way around the next
# hazard group blocked by a car?" in a few numbers instead of leaving the
# policy to infer it from the raw neighbour rows.  The swept band is the
# lateral range between the ego centre and the nearest point of the nearest
# contact-free corridor (with ``corridor_margin_m``); a car is *in the band*
# when its lateral extent, padded by half the ego width plus
# ``traffic_lateral_margin_m``, overlaps it.  Gaps are bumper to bumper.
# All zeros (except the two "none" gaps at 1) when no hazard group is
# visible, the group has no corridor, or the ego already sits inside it.
TRAFFIC_CORRIDOR_FEATURES = (
    "swerve_needed",     # 1 if a corridor exists and the ego is not inside it
    "band_alongside",    # 1 if a car in the band overlaps the ego longitudinally (|gap| < traffic_alongside_m)
    "band_gap_ahead",    # nearest in-band car ahead: gap / traffic_range_m, clipped to [0, 1]; 1 if none
    "band_gap_behind",   # nearest in-band car behind: gap / traffic_range_m, clipped to [0, 1]; 1 if none
    "band_closing_ahead",   # (ego vx - that car's vx) / 10; 0 if none
    "band_closing_behind",  # (that car's vx - ego vx) / 10; 0 if none
)


@dataclass(frozen=True)
class PotholeObservationConfig:
    """Fixed-size pothole slots appended after the canonical PPO features.

    Per slot, in order (:data:`SLOT_FEATURES`):

    * ``present``: 1 for a visible pothole, 0 for padding;
    * ``near_edge_distance``: (pothole near edge x - front axle x) / preview,
      clipped to [-1, 1]; negative while the axles are over the pothole;
    * ``lateral_offset``: (pothole centre y - ego y) / (road_width / 2);
    * ``semi_major`` and ``semi_minor``: semi-axes / ``axis_scale_m``;
    * ``sin_2theta``, ``cos_2theta``: the major-axis angle doubled, because
      an ellipse is unchanged by a half turn (theta and theta + pi are the
      same pothole), so the doubled angle is the continuous encoding;
    * ``severity``: severity / ``severity_scale``.

    A pothole is visible from when its near edge is within ``preview_m`` of
    the front axle until the rear axle has passed its far edge.  Visible
    potholes are sorted by ``near_edge_distance`` ascending, ties broken by
    ``|lateral_offset|`` then pothole id; slots beyond the visible count are
    all-zero padding.
    """

    slots: int = 3
    preview_m: float = 80.0
    axis_scale_m: float = 2.0
    severity_scale: float = 2.0
    corridor_features: bool = False
    corridor_margin_m: float = 0.3
    corridor_version: int = 1
    traffic_corridor_features: bool = False
    traffic_range_m: float = 30.0
    traffic_alongside_m: float = 1.0
    traffic_lateral_margin_m: float = 0.3

    def __post_init__(self) -> None:
        if self.corridor_version not in (1, 2, 3):
            raise ValueError("corridor_version must be 1, 2 or 3")
        if self.traffic_corridor_features and not self.corridor_features:
            raise ValueError("traffic_corridor_features needs corridor_features")
        if self.traffic_range_m <= 0.0 or self.traffic_alongside_m < 0.0 or self.traffic_lateral_margin_m < 0.0:
            raise ValueError("traffic_range_m must be positive; traffic margins non-negative")

    @property
    def corridor_feature_names(self) -> tuple[str, ...]:
        return {1: CORRIDOR_FEATURES, 2: CORRIDOR_FEATURES_V2, 3: CORRIDOR_FEATURES_V3}[self.corridor_version]

    @property
    def features_per_slot(self) -> int:
        return len(SLOT_FEATURES)

    @property
    def corridor_dimension(self) -> int:
        return len(self.corridor_feature_names) if self.corridor_features else 0

    @property
    def traffic_dimension(self) -> int:
        return len(TRAFFIC_CORRIDOR_FEATURES) if self.traffic_corridor_features else 0

    @property
    def dimension(self) -> int:
        return self.slots * self.features_per_slot + self.corridor_dimension + self.traffic_dimension

    def as_dict(self) -> dict[str, Any]:
        data = {**asdict(self), "slot_features": list(SLOT_FEATURES), "dimension": self.dimension}
        if self.corridor_version == 1:  # keep earlier records unchanged
            data.pop("corridor_version")
        if not self.corridor_features:  # keep v1 / v2 records unchanged
            data.pop("corridor_features")
            data.pop("corridor_margin_m")
            data.pop("corridor_version", None)
        else:
            data["corridor_feature_names"] = list(self.corridor_feature_names)
        if not self.traffic_corridor_features:  # keep earlier records unchanged
            for key in ("traffic_corridor_features", "traffic_range_m", "traffic_alongside_m",
                        "traffic_lateral_margin_m"):
                data.pop(key)
        else:
            data["traffic_corridor_feature_names"] = list(TRAFFIC_CORRIDOR_FEATURES)
        return data


@dataclass(frozen=True)
class ArmSpec:
    """One comparison arm: what the policy sees and what it is charged."""

    name: str
    observe_potholes: bool
    observed_severity: str  # "true" or "fixed"
    training_cost: CostModel | None
    purpose: str

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["training_cost"] = None if self.training_cost is None else self.training_cost.as_dict()
        return data


ARMS: Mapping[str, ArmSpec] = {
    "highway_only": ArmSpec(
        "highway_only", observe_potholes=False, observed_severity="true", training_cost=None,
        purpose="nominal driving objective on the same road scenes; every slot masked",
    ),
    "severity_blind": ArmSpec(
        "severity_blind", observe_potholes=True, observed_severity="fixed",
        training_cost=SEVERITY_BLIND_COST,
        purpose="geometry visible, severity fixed to medium in both observation and cost",
    ),
    "speed_neutral": ArmSpec(
        "speed_neutral", observe_potholes=True, observed_severity="true",
        training_cost=SPEED_NEUTRAL_COST,
        purpose="true severity; contact distance priced, no incentive to slow down",
    ),
    "full": ArmSpec(
        "full", observe_potholes=True, observed_severity="true", training_cost=FULL_COST,
        purpose="true severity and squared normalised speed per unit contact time",
    ),
}
ARM_ORDER = ("highway_only", "severity_blind", "speed_neutral", "full")


@dataclass(frozen=True)
class TaskConfig:
    """Fixed-distance task with a time limit (unwrapped progress)."""

    max_policy_steps: int = 750
    boundary_failure_penalty: float | None = None  # None -> reward collision_penalty
    timeout_penalty: float = 0.0
    # Stall failure (opt-in): before completion, the body must advance at
    # least ``stall_min_progress_m`` over every window of ``stall_window_s``
    # seconds; otherwise the episode ends as a failure (a car stopping on the
    # highway), terminated with ``stall_failure_penalty`` (None -> the
    # boundary-failure penalty).  ``stall_window_s`` None disables the rule.
    stall_window_s: float | None = None
    stall_min_progress_m: float = 0.0
    stall_failure_penalty: float | None = None
    # Low-speed penalty (opt-in): every policy step with forward speed v below
    # ``low_speed_threshold_mps`` costs ``low_speed_penalty * (1 - v / threshold)``,
    # so crawling is priced when it happens rather than only through the stall
    # termination 10 s later (which gamma 0.98 discounts to almost nothing).
    low_speed_threshold_mps: float | None = None
    low_speed_penalty: float = 0.0
    # Highway minimum speed (opt-in): braking is limited so the ego never
    # drops below this speed (see env.MinimumSpeedActionWrapper).
    min_speed_mps: float | None = None
    # Lateral action (opt-in): "acceleration" (default) passes the policy's
    # lateral acceleration through; "target" reads the lateral action as a
    # target body-centre position across the drivable width, which a fixed PD
    # law a_y = kp (y* - y) - kd v_y tracks (see env.LateralTargetActionWrapper).
    lateral_action: str = "acceleration"
    lateral_target_kp: float = 3.0
    lateral_target_kd: float = 2.5
    lateral_target_margin_m: float = 0.2
    # Road-edge filter (opt-in, target lateral action only): the tracked a_y is
    # limited so that, after this policy step, braking at
    # lateral_filter_decel_mps2 still stops the body centre at least
    # lateral_filter_buffer_m inside the road edge (see
    # env.LateralTargetActionWrapper).  Without it the PD overshoot past the
    # target clamp can carry the body off the road.
    lateral_boundary_filter: bool = False
    lateral_filter_buffer_m: float = 0.05
    lateral_filter_decel_mps2: float = 2.5
    # Traffic (opt-in): total vehicles on the ring including the ego (1 =
    # traffic-free).  The other vehicles are the canonical MTM traffic of the
    # highway study; they do not see the potholes.  A collision ends the
    # episode with ``collision_penalty`` (None -> the boundary-failure penalty).
    vehicles_count: int = 1
    collision_penalty: float | None = None
    # Training draws only: each training episode samples its vehicle count
    # (ego included) from these values; evaluation uses vehicles_count.
    traffic_density_choices: tuple[int, ...] | None = None
    # Traffic CBF of the highway study, applied to the executed physical
    # acceleration (after the lateral PD, edge filter and speed floor), once
    # per policy step.  "filter" projects the action onto the CBF-safe set;
    # "penalty" leaves the action and charges traffic_cbf_penalty x the
    # squared normalised correction the filter would have made (a dense
    # "this action is unsafe for traffic" signal); "both" does both.
    traffic_cbf: str = "off"
    traffic_cbf_penalty: float = 0.0
    # Filter variants.  edge_priority: the road-edge filter's admissible a_y
    # interval bounds the projection (the CBF can never push the ego off the
    # road).  rear "ignore": vehicles entirely behind the ego are left out of
    # the projection (responsibility split: the ego answers for what is ahead
    # and beside it); with rear_brake_cap_mps2 set, braking is limited to that
    # deceleration while such a follower is within 30 m.  rear "assume_brake":
    # followers stay in the projection, but a closing follower is assumed to
    # brake at least rear_brake_cap_mps2 (the HOCBF otherwise uses its current
    # acceleration, i.e. assumes it will not react to the ego slowing).
    traffic_cbf_edge_priority: bool = False
    traffic_cbf_rear: str = "hard"
    traffic_cbf_rear_brake_cap_mps2: float | None = None
    # boundary_rows False: drop the highway CBF's road-boundary barrier rows and
    # let the pothole road-edge filter own the edge alone (needs edge_priority,
    # whose a_y interval keeps the ego on the road).  The highway barrier is far
    # more conservative near the edge and blocked most pothole side-steps.
    traffic_cbf_boundary_rows: bool = True
    # Saturating penalty: the charge per step is penalty x c tanh(correction / c)
    # with c = traffic_cbf_charge_cap (None: penalty x correction, unbounded).
    # Linear for small corrections, at most penalty x c per step.  Unbounded,
    # 7.6% of steps (corrections >= 4, i.e. projections across the whole action
    # box when the CBF is infeasible) carried 59% of the charge, and the charge
    # was 17x the pothole damage term per episode (R_conf_ab 600k, 28 cars).
    traffic_cbf_charge_cap: float | None = None
    # Same saturation applied only to the longitudinal part of a correction that
    # asks for MORE acceleration (in practice the rear rows: a faster car behind),
    # before the total cap above.  Braking and lateral parts stay unbounded.  The
    # whole-charge cap restored severity slowing but crashes rose, mostly into cars
    # ahead (35 vs 22 per 160 episodes); with rear rows ignored the acceleration
    # part falls from 1330 to 125 per episode, so it is what prices braking for a
    # pothole with a follower behind.
    traffic_cbf_accel_charge_cap: float | None = None
    # Modular deployment: the policy observes the road as if it were empty
    # (the neighbour rows of the canonical observation are zeroed, exactly as
    # in the traffic-free training env); traffic is left to the filter.
    traffic_blind_observation: bool = False
    # Pothole-aware traffic (user decision 2026-11-20: the other drivers see
    # the potholes too).  Each MTM vehicle whose footprint (+0.3 m) overlaps a
    # pothole ahead lowers its desired speed to the severity target
    # (np.interp over severities 0.5 / 1 / 2) and approaches it at no more than
    # traffic_pothole_decel_mps2: desired = min(own, sqrt(v_t^2 + 2 b d)).
    # Past the pothole it returns to its own desired speed.  Its followers
    # react through the car-following model as usual.
    traffic_pothole_aware: bool = False
    # Ego vehicle dynamics: "point_mass" (the simulator's double integrator,
    # default) or "kinematic_bicycle" (wheelbase 2.4 m, CG midway, steering
    # limited to +-0.5 rad behind a 0.1 s first-order lag; the commanded
    # (a_x, a_y) is realised through throttle and steering, see
    # LaneFreeVehicle.step_bicycle).  With the bicycle the contact wheels
    # rotate with the yaw angle.
    ego_dynamics: str = "point_mass"
    # How social traffic treats the ego (simulator traffic guard; never
    # changes the ego's own action): "off" (default: the guard covers
    # social-social pairs only, so followers ignore an ego that slows),
    # "followers" (social followers brake / yield for the ego ahead) or
    # "all" (also social leaders make room for the ego behind them).
    traffic_ego_guard: str = "off"
    traffic_pothole_speeds_mps: tuple[float, float, float] = (15.0, 13.3, 7.8)
    traffic_pothole_decel_mps2: float = 2.0
    # Training draws only: the fraction of traffic episodes turned into a
    # *conflict* case (see PotholeTaskWrapper._inject_conflict): one pothole
    # patch blocks the ego's line and one side of the road, and a car is moved
    # beside the ego in the remaining corridor, close (the swerve is unsafe)
    # or farther away (it is safe); sometimes a second car follows the ego.
    traffic_conflict_fraction: float = 0.0
    # Gated swerve (saferl.potholes.gated): path of a frozen policy checkpoint
    # whose lateral command the policy's second action gates.  None = off.
    swerve_gate_prior: str | None = None

    def __post_init__(self) -> None:
        if int(self.vehicles_count) < 1:
            raise ValueError("vehicles_count counts the ego and must be >= 1")
        if self.traffic_density_choices is not None:
            choices = tuple(int(c) for c in self.traffic_density_choices)
            # A count of 1 draws a traffic-free episode (only the ego on the
            # ring), which rehearses the pothole skill without traffic.
            if not choices or min(choices) < 1 or self.vehicles_count < 2:
                raise ValueError("traffic_density_choices need counts >= 1 and vehicles_count >= 2")
            object.__setattr__(self, "traffic_density_choices", choices)
        if self.traffic_cbf not in ("off", "filter", "penalty", "both"):
            raise ValueError("traffic_cbf must be off, filter, penalty or both")
        if self.traffic_cbf != "off" and self.vehicles_count < 2:
            raise ValueError("the traffic CBF needs traffic")
        if self.traffic_cbf_penalty < 0.0:
            raise ValueError("traffic_cbf_penalty must be non-negative")
        for cap in (self.traffic_cbf_charge_cap, self.traffic_cbf_accel_charge_cap):
            if cap is not None and cap <= 0.0:
                raise ValueError("traffic_cbf_charge_cap / traffic_cbf_accel_charge_cap must be positive")
        if self.traffic_cbf_rear not in ("hard", "ignore", "assume_brake"):
            raise ValueError("traffic_cbf_rear must be hard, ignore or assume_brake")
        if self.traffic_cbf_rear == "assume_brake" and not self.traffic_cbf_rear_brake_cap_mps2:
            raise ValueError("traffic_cbf_rear assume_brake needs traffic_cbf_rear_brake_cap_mps2 > 0")
        if self.ego_dynamics not in ("point_mass", "kinematic_bicycle"):
            raise ValueError("ego_dynamics must be point_mass or kinematic_bicycle")
        if self.traffic_ego_guard not in ("off", "followers", "all"):
            raise ValueError("traffic_ego_guard must be off, followers or all")
        if self.traffic_pothole_aware and int(self.vehicles_count) < 2:
            raise ValueError("traffic_pothole_aware needs traffic (vehicles_count >= 2)")
        object.__setattr__(self, "traffic_pothole_speeds_mps", tuple(float(v) for v in self.traffic_pothole_speeds_mps))
        if len(self.traffic_pothole_speeds_mps) != 3 or min(self.traffic_pothole_speeds_mps) <= 0.0:
            raise ValueError("traffic_pothole_speeds_mps needs three positive speeds (low, medium, high)")
        if self.traffic_pothole_decel_mps2 <= 0.0:
            raise ValueError("traffic_pothole_decel_mps2 must be positive")
        if not 0.0 <= self.traffic_conflict_fraction <= 1.0:
            raise ValueError("traffic_conflict_fraction must lie in [0, 1]")
        if self.traffic_conflict_fraction and self.vehicles_count < 2:
            raise ValueError("traffic_conflict_fraction needs traffic")
        if self.swerve_gate_prior is not None and self.lateral_action != "target":
            raise ValueError("swerve_gate_prior needs lateral_action 'target'")
        if not self.traffic_cbf_boundary_rows and not self.traffic_cbf_edge_priority:
            raise ValueError("traffic_cbf_boundary_rows False needs traffic_cbf_edge_priority")
        if self.traffic_cbf_edge_priority and not self.lateral_boundary_filter:
            raise ValueError("traffic_cbf_edge_priority needs the road-edge filter")
        if self.lateral_action not in ("acceleration", "target"):
            raise ValueError("lateral_action must be 'acceleration' or 'target'")
        if self.lateral_boundary_filter and self.lateral_action != "target":
            raise ValueError("the road-edge filter needs lateral_action='target'")
        if self.lateral_filter_decel_mps2 <= 0.0 or self.lateral_filter_buffer_m < 0.0:
            raise ValueError("lateral filter deceleration must be positive and the buffer non-negative")

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.lateral_action == "acceleration":  # keep earlier records unchanged
            for key in ("lateral_action", "lateral_target_kp", "lateral_target_kd", "lateral_target_margin_m"):
                data.pop(key)
        if self.low_speed_threshold_mps is None:  # keep earlier records unchanged
            data.pop("low_speed_threshold_mps")
            data.pop("low_speed_penalty")
        if self.min_speed_mps is None:
            data.pop("min_speed_mps")
        if not self.lateral_boundary_filter:  # keep earlier records unchanged
            for key in ("lateral_boundary_filter", "lateral_filter_buffer_m", "lateral_filter_decel_mps2"):
                data.pop(key)
        if self.vehicles_count == 1 and self.collision_penalty is None:  # keep traffic-free records unchanged
            data.pop("vehicles_count")
            data.pop("collision_penalty")
        if self.traffic_density_choices is None:
            data.pop("traffic_density_choices")
        if self.traffic_cbf == "off" and not self.traffic_cbf_penalty:
            data.pop("traffic_cbf")
            data.pop("traffic_cbf_penalty")
        if (not self.traffic_cbf_edge_priority and self.traffic_cbf_rear == "hard"
                and self.traffic_cbf_rear_brake_cap_mps2 is None):
            for key in ("traffic_cbf_edge_priority", "traffic_cbf_rear", "traffic_cbf_rear_brake_cap_mps2"):
                data.pop(key)
        if self.traffic_cbf_boundary_rows:
            data.pop("traffic_cbf_boundary_rows")
        if self.traffic_cbf_charge_cap is None:
            data.pop("traffic_cbf_charge_cap")
        if self.traffic_cbf_accel_charge_cap is None:
            data.pop("traffic_cbf_accel_charge_cap")
        if not self.traffic_blind_observation:
            data.pop("traffic_blind_observation")
        if self.ego_dynamics == "point_mass":
            data.pop("ego_dynamics")
        if self.traffic_ego_guard == "off":
            data.pop("traffic_ego_guard")
        if not self.traffic_conflict_fraction:
            data.pop("traffic_conflict_fraction")
        if self.swerve_gate_prior is None:
            data.pop("swerve_gate_prior")
        if not self.traffic_pothole_aware:
            for key in ("traffic_pothole_aware", "traffic_pothole_speeds_mps", "traffic_pothole_decel_mps2"):
                data.pop(key)
        else:
            data["traffic_pothole_speeds_mps"] = list(self.traffic_pothole_speeds_mps)
        return data


@dataclass(frozen=True)
class PotholeExperimentConfig:
    """Everything pothole-specific that a run depends on."""

    wheels: WheelGeometry = field(default_factory=WheelGeometry)
    observation: PotholeObservationConfig = field(default_factory=PotholeObservationConfig)
    scenario_space: ScenarioSpace = field(default_factory=ScenarioSpace)
    task: TaskConfig = field(default_factory=TaskConfig)
    damage_weight: float = 0.0  # lambda_D; frozen by the pilot (see docs)
    approach_distance_m: float = 30.0
    medium_severity: float = MEDIUM_SEVERITY
    # Speed exponent p of the modeled damage dt * f * sigma * (v / v_ref) ** p
    # (full and severity-blind costs; speed-neutral stays p = 1).  A steady
    # crossing then costs sigma * L * (v / v_ref) ** (p - 1) / v_ref, so p = 2
    # (the v1 / v2 default) is linear in crossing speed and p = 3 quadratic.
    damage_speed_exponent: float = 2.0
    # Speed-independent contact price mu (opt-in): the training cost becomes
    # C_arm + mu * C_speed_neutral, i.e. sigma * L * ((v / v_ref) ** (p - 1) + mu) / v_ref
    # for a steady crossing.  Slowing down shrinks only the first part;
    # only avoiding the pothole removes the second, so mu > 0 gives avoidance
    # a value that slowing cannot replace.  Evaluation damage is unchanged.
    contact_cost_weight: float = 0.0
    # Avoidance shaping (opt-in, training reward only; see
    # env.PotholeSlotRewardWrapper.avoidance_potential).  Phi(s) =
    # -weight * w(s) * d(s), where d is the lateral distance (m) from the body
    # centre to the nearest contact-free corridor (shrunk by margin_m) of the
    # next hazard group, 0 when already inside one or when the group has no
    # corridor, and w = clip(1 - group distance / horizon_m, 0, 1) ramps the
    # urgency up as the group approaches.  "potential" adds
    # gamma * Phi(s') - Phi(s) (Phi = 0 at termination); "penalty" adds
    # Phi(s') itself every step.  Evaluation damage and the selection reward
    # are unchanged.
    avoidance_shaping_mode: str = "potential"
    avoidance_shaping_weight: float = 0.0
    avoidance_shaping_horizon_m: float = 40.0
    avoidance_shaping_margin_m: float = 0.3
    avoidance_shaping_gamma: float = 1.0

    def __post_init__(self) -> None:
        if self.avoidance_shaping_mode not in ("potential", "penalty"):
            raise ValueError("avoidance_shaping_mode must be 'potential' or 'penalty'")
        if not math.isfinite(self.avoidance_shaping_weight) or self.avoidance_shaping_weight < 0.0:
            raise ValueError("avoidance_shaping_weight must be finite and non-negative")
        if not self.avoidance_shaping_horizon_m > 0.0:
            raise ValueError("avoidance_shaping_horizon_m must be positive")
        if not math.isfinite(self.damage_weight) or self.damage_weight < 0.0:
            raise ValueError("damage_weight must be finite and non-negative")
        if not self.damage_speed_exponent > 1.0:
            raise ValueError("damage_speed_exponent must exceed the speed-neutral exponent 1")
        if not math.isfinite(self.contact_cost_weight) or self.contact_cost_weight < 0.0:
            raise ValueError("contact_cost_weight must be finite and non-negative")

    def cost_models(self) -> tuple[CostModel, ...]:
        """Full, speed-neutral and severity-blind costs for this experiment."""

        p = float(self.damage_speed_exponent)
        if p == FULL_COST.speed_exponent:
            return (FULL_COST, SPEED_NEUTRAL_COST, SEVERITY_BLIND_COST)
        return (replace(FULL_COST, speed_exponent=p), SPEED_NEUTRAL_COST,
                replace(SEVERITY_BLIND_COST, speed_exponent=p))

    def with_damage_weight(self, value: float) -> "PotholeExperimentConfig":
        return replace(self, damage_weight=float(value))

    def as_dict(self) -> dict[str, Any]:
        data = {
            "wheels": self.wheels.as_dict(),
            "observation": self.observation.as_dict(),
            "scenario_space": self.scenario_space.as_dict(),
            "task": self.task.as_dict(),
            "damage_weight": self.damage_weight,
            "approach_distance_m": self.approach_distance_m,
            "medium_severity": self.medium_severity,
            "arms": {name: ARMS[name].as_dict() for name in ARM_ORDER},
        }
        if self.damage_speed_exponent != FULL_COST.speed_exponent:  # v1 / v2 records unchanged
            data["damage_speed_exponent"] = self.damage_speed_exponent
            data["cost_models"] = [model.as_dict() for model in self.cost_models()]
        if self.contact_cost_weight:
            data["contact_cost_weight"] = self.contact_cost_weight
        if self.avoidance_shaping_weight:
            data["avoidance_shaping"] = {
                "mode": self.avoidance_shaping_mode,
                "weight": self.avoidance_shaping_weight,
                "horizon_m": self.avoidance_shaping_horizon_m,
                "margin_m": self.avoidance_shaping_margin_m,
                "gamma": self.avoidance_shaping_gamma,
            }
        return data


def traffic_free_env_config(canonical_env_config: Mapping[str, Any]) -> dict[str, Any]:
    """Derive the traffic-free environment from the resolved canonical one.

    Only the traffic count and the simulator's own (unused here) step cap
    change.  ``neighbors_count`` stays at its canonical value, so the
    observation keeps the canonical layout and surrounding traffic can be
    added later by changing ``vehicles_count`` alone.  The CBF stays off
    (``cbf_substep_filtering`` False, no projection).
    """

    config = copy.deepcopy(dict(canonical_env_config))
    config["vehicles_count"] = 1
    # The pothole task owns the time limit; keep the simulator's internal
    # physics-frame cap far beyond it so it can never end an episode first.
    config["episode_steps"] = 1_000_000
    config["duration"] = 1_000_000
    config["cbf_substep_filtering"] = False
    config["ego_controlled"] = True
    return config


def resolve_reference_speed(reward_config: Mapping[str, Any], env_config: Mapping[str, Any]) -> float:
    """The nominal cruise target used by reward and observation (m/s)."""

    for source in (reward_config, env_config):
        value = source.get("ego_desired_speed")
        if value is not None:
            speed = float(value)
            if speed > 0.0 and math.isfinite(speed):
                return speed
    raise ValueError("no positive ego_desired_speed in the resolved configuration")
