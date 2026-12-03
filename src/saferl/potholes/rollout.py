"""One-episode rollouts and the per-episode / per-encounter / per-wheel rows.

Row definitions
---------------
* **episode** - one row per (policy, scenario).  ``completed`` requires the
  unwrapped body progress to reach the task distance before the time limit
  and without a boundary failure.  ``travel_time_s`` is defined for completed
  episodes only.
* **encounter** - one row per pothole of the scenario.  A pothole enters
  encounter denominators only when ``reached`` (the front axle reached its
  near edge); unreached hazards stay in the table with ``reached = False``.
* **wheel entry** - one row per continuous wheel-pothole overlap.

Returns
-------
``return_eval`` is the undiscounted episode sum of ``r_highway + r_terminal
- lambda_D * modeled_damage`` (full formula, every arm).  Because the route
has a fixed length and the per-step highway reward is positive, that sum
grows when the ego simply takes longer.  ``return_budget`` removes this:
it is the same reward over the *fixed time limit*, crediting the steps left
after a completed route with the ideal clean-road cruise reward and
forfeiting them after a boundary failure.  ``return_budget`` is the
checkpoint-selection objective.

Event thresholds (clean-road control)
-------------------------------------
* braking event: a maximal run of at least ``EVENT_MIN_STEPS`` consecutive
  policy steps with executed ``a_x <= BRAKE_THRESHOLD_MPS2``;
* lateral event: a maximal run of at least ``EVENT_MIN_STEPS`` consecutive
  policy steps with ``|a_y| >= LATERAL_THRESHOLD_MPS2``.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from .env import find_slot_wrapper, find_task_wrapper
from .scenarios import Scenario, pothole_events

BRAKE_THRESHOLD_MPS2 = -1.0
LATERAL_THRESHOLD_MPS2 = 1.0
EVENT_MIN_STEPS = 5  # 0.25 s at 20 Hz


def _runs(mask: np.ndarray, minimum: int) -> int:
    count, run = 0, 0
    for value in list(mask) + [False]:
        if value:
            run += 1
        else:
            if run >= minimum:
                count += 1
            run = 0
    return count


def run_episode(
    env: Any,
    scenario: Scenario,
    act: Callable[[np.ndarray, Any], np.ndarray],
    *,
    seed: int,
    gamma: float = 0.98,
    keep_steps: bool = False,
) -> dict[str, Any]:
    """Roll out one episode; ``act(observation, task)`` returns a physical action."""

    observation, _info = env.reset(seed=int(seed), options={"scenario": scenario})
    task = find_task_wrapper(env)
    slot = find_slot_wrapper(env)
    policy_dt = 1.0 / float(task.base.config["policy_frequency"])
    reference_speed = task.reference_speed_mps
    y0 = float(task.base.vehicle.position[1])
    steps: list[dict[str, Any]] = []
    first_visible_step = None
    while True:
        if first_visible_step is None and np.any(slot.slot_features()[:: slot.obs_config.features_per_slot] > 0):
            first_visible_step = len(steps)
        action = np.asarray(act(observation, task), dtype=np.float32)
        observation, reward, terminated, truncated, info = env.step(action)
        ego = task.base.vehicle
        steps.append(
            {
                "reward": float(reward),
                "highway": float(info["pothole_reward_highway"]),
                "terminal": float(info["pothole_reward_terminal"]),
                "damage_term": float(info["pothole_reward_damage"]),
                "eval_reward": float(info["pothole_eval_reward"]),
                "modeled_damage": float(info["pothole_step_modeled_damage"]),
                "training_cost": float(info["pothole_step_training_cost"]),
                "tracking": float(info.get("karalakou_reward", 0.0))
                - float(info.get("karalakou_progress_reward", 0.0))
                + float(info.get("karalakou_jerk_penalty", 0.0)),
                "progress_reward": float(info.get("karalakou_progress_reward", 0.0)),
                "jerk_penalty": float(info.get("karalakou_jerk_penalty", 0.0)),
                "cx": float(info.get("karalakou_cx", 0.0)),
                "cy": float(info.get("karalakou_cy", 0.0)),
                "ax": float(info["pothole_executed_ax_mps2"]),
                "ay": float(info["pothole_executed_ay_mps2"]),
                "vx": float(ego.vx),
                "y": float(ego.position[1]),
            }
        )
        if terminated or truncated:
            break
    status = task.status
    summary = task.tracker.summary()
    ax = np.asarray([s["ax"] for s in steps])
    ay = np.asarray([s["ay"] for s in steps])
    vx = np.asarray([s["vx"] for s in steps])
    ys = np.asarray([s["y"] for s in steps])
    jerk = np.diff(np.column_stack((ax, ay)), axis=0, prepend=np.zeros((1, 2))) / policy_dt
    jerk[0] = 0.0
    elapsed = float(task.base.time)
    progress = float(task.progress_m)
    discount = gamma ** np.arange(len(steps))
    rewards = np.asarray([s["reward"] for s in steps])
    eval_rewards = np.asarray([s["eval_reward"] for s in steps])
    start = first_visible_step if first_visible_step is not None else 0
    tail = np.asarray(rewards[start:])
    row: dict[str, Any] = {
        **_scenario_keys(scenario),
        "seed": int(seed),
        "status": status,
        "completed": status == "completed",
        "timeout": status == "timeout",
        "boundary_failure": status == "boundary_failure",
        "stall_failure": status == "stall_failure",
        "collision": status == "collision",
        "policy_steps": len(steps),
        "elapsed_s": elapsed,
        "travel_time_s": elapsed if status == "completed" else float("nan"),
        "progress_m": progress,
        "distance_km": progress / 1000.0,
        "mean_speed_mps": progress / elapsed if elapsed > 0 else float("nan"),
        "mean_abs_cruise_error_mps": float(np.mean(np.abs(vx - reference_speed))),
        "min_speed_mps": float(np.min(vx)),
        "mean_abs_ax_mps2": float(np.mean(np.abs(ax))),
        "mean_abs_ay_mps2": float(np.mean(np.abs(ay))),
        "max_abs_ay_mps2": float(np.max(np.abs(ay))),
        "rms_jerk_mps3": float(np.sqrt(np.mean(np.sum(jerk**2, axis=1)))),
        "max_lateral_excursion_m": float(np.max(np.abs(ys - y0))),
        "hard_brake_steps": int(np.sum(ax <= BRAKE_THRESHOLD_MPS2)),
        "braking_events": _runs(ax <= BRAKE_THRESHOLD_MPS2, EVENT_MIN_STEPS),
        "lateral_events": _runs(np.abs(ay) >= LATERAL_THRESHOLD_MPS2, EVENT_MIN_STEPS),
        "return_total": float(rewards.sum()),
        "return_eval": float(eval_rewards.sum()),
        "return_highway": float(sum(s["highway"] for s in steps)),
        "return_terminal": float(sum(s["terminal"] for s in steps)),
        "return_damage_term": float(sum(s["damage_term"] for s in steps)),
        "return_tracking": float(sum(s["tracking"] for s in steps)),
        "return_progress": float(sum(s["progress_reward"] for s in steps)),
        "return_jerk_penalty": float(sum(s["jerk_penalty"] for s in steps)),
        "discounted_return": float(np.sum(discount * rewards)),
        "first_visible_step": -1 if first_visible_step is None else int(first_visible_step),
        "discounted_return_from_preview": float(np.sum((gamma ** np.arange(tail.size)) * tail)),
        "training_cost": float(sum(s["training_cost"] for s in steps)),
        **{key: float(value) for key, value in summary.items()},
    }
    # Time-budget return: the evaluation reward over the fixed time limit.
    # Steps left after a completed route earn the ideal clean-road cruise
    # reward; a boundary failure forfeits them; a timeout used them all.
    budget = int(task.experiment.task.max_policy_steps)
    remaining = max(budget - len(steps), 0) if status == "completed" else 0
    row["ideal_step_reward"] = float(slot.ideal_step_reward)
    row["return_budget"] = float(eval_rewards.sum() + remaining * slot.ideal_step_reward)
    row["return_budget_highway"] = float(
        row["return_highway"] + row["return_terminal"] + remaining * slot.ideal_step_reward
    )
    row["modeled_damage_per_km"] = (
        row["modeled_damage"] / row["distance_km"] if row["distance_km"] > 0 else float("nan")
    )
    events = pothole_events(scenario)
    encounters = [{**_scenario_keys(scenario), **events.get(int(r["pothole_id"]), {}), **r}
                  for r in task.tracker.encounter_rows()]
    entries = [{**_scenario_keys(scenario), **r} for r in task.tracker.entry_rows()]
    result = {"episode": row, "encounters": encounters, "entries": entries}
    if keep_steps:
        result["steps"] = steps
    if task.record_trace:
        result["trace"] = [{**_scenario_keys(scenario), **r} for r in task.trace]
    return result


def _scenario_keys(scenario: Scenario) -> dict[str, Any]:
    return {
        "scenario_id": scenario.scenario_id,
        "layout_id": scenario.layout_id,
        "pool": scenario.pool,
        "family": scenario.family,
        "variant": scenario.variant,
        "base_index": scenario.base_index,
        "n_potholes": len(scenario.potholes),
    }
