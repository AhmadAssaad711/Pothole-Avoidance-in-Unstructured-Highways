"""Score scripted pothole maneuvers on matched scenarios (pre-training).

Runs hold-speed, brake-and-cross at several crossing speeds, bypass-and-
recover and wait-for-timeout on the same severity-matched layouts, logs every
reward component per maneuver, and evaluates the total
``r_highway + r_terminal - lambda_D * modeled_damage`` for a grid of damage
weights.  The trajectories do not depend on ``lambda_D``, so one rollout set
serves the whole grid.

Example::

    python -m scripts.evaluation.score_pothole_scripted_maneuvers \
        --output-dir artifacts/potholes/scripted_scoring_v1 --workers 14
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from saferl.artifacts import write_json_atomic  # noqa: E402
from saferl.potholes import PotholeExperimentConfig  # noqa: E402
from saferl.potholes.env import make_pothole_env  # noqa: E402
from saferl.potholes.rollout import run_episode  # noqa: E402
from saferl.potholes.runtime import load_pothole_runtime  # noqa: E402
from saferl.potholes.scenarios import evaluation_scenarios  # noqa: E402
from saferl.potholes.scripted import ScriptedController, default_maneuvers  # noqa: E402

DEFAULT_LAMBDAS = (0.0, 5.0, 10.0, 20.0, 40.0, 60.0, 80.0, 120.0, 160.0, 240.0)

_WORKER: dict[str, Any] = {}


def _experiment(protocol: dict[str, Any] | None) -> PotholeExperimentConfig:
    if protocol is None:
        return PotholeExperimentConfig(damage_weight=0.0)
    from scripts.training.run_pothole_ppo import experiment_from_protocol

    return experiment_from_protocol(protocol, 0.0)


def _init_worker(gamma: float, protocol: dict[str, Any] | None = None) -> None:
    from scripts.training.run_pothole_ppo import reward_config_from_protocol

    runtime = load_pothole_runtime()
    experiment = _experiment(protocol)
    _WORKER["env"] = make_pothole_env(
        runtime.namespace, env_config=runtime.env_config,
        reward_config=reward_config_from_protocol(runtime.reward_config, protocol or {}),
        experiment=experiment, arm="full",
    )
    _WORKER["cruise"] = runtime.reference_speed_mps
    _WORKER["gamma"] = float(gamma)


def _score(job: tuple[int, dict[str, Any], str]) -> dict[str, Any]:
    from saferl.potholes.scenarios import Scenario

    index, scenario_dict, maneuver = job
    scenario = Scenario.from_dict(scenario_dict)
    controller = ScriptedController(maneuver, cruise_mps=_WORKER["cruise"])
    env = _WORKER["env"]
    gamma = _WORKER["gamma"]

    def act(_obs, task):
        if task.policy_steps == 0:
            controller.reset(task)
        return controller.action(task)

    result = run_episode(env, scenario, act, seed=1000 + index, gamma=gamma, keep_steps=True)
    row = result["episode"]
    steps = result["steps"]
    start = max(row["first_visible_step"], 0)
    tail = steps[start:]
    weights = gamma ** np.arange(len(tail))
    row["maneuver"] = maneuver
    row["disc_preview_highway_terminal"] = float(
        np.sum(weights * np.asarray([s["highway"] + s["terminal"] for s in tail]))
    )
    row["disc_preview_damage"] = float(np.sum(weights * np.asarray([s["modeled_damage"] for s in tail])))
    return {"episode": row, "encounters": [{**e, "maneuver": maneuver} for e in result["encounters"]]}


def lambda_table(episodes: pd.DataFrame, lambdas: list[float]) -> pd.DataFrame:
    rows = []
    for lam in lambdas:
        frame = episodes.assign(
            total=episodes["return_highway"] + episodes["return_terminal"] - lam * episodes["modeled_damage"],
            disc_total=episodes["disc_preview_highway_terminal"] - lam * episodes["disc_preview_damage"],
            budget_total=episodes["return_budget_highway"] - lam * episodes["modeled_damage"],
        )
        grouped = frame.groupby(["family", "variant", "maneuver"], as_index=False).agg(
            total=("total", "mean"),
            disc_total=("disc_total", "mean"),
            budget_total=("budget_total", "mean"),
            modeled_damage=("modeled_damage", "mean"),
            completed=("completed", "mean"),
            travel_time_s=("travel_time_s", "mean"),
            n=("total", "size"),
        )
        for (family, variant), group in grouped.groupby(["family", "variant"]):
            best_total = group.loc[group["total"].idxmax()]
            best_disc = group.loc[group["disc_total"].idxmax()]
            best_budget = group.loc[group["budget_total"].idxmax()]
            crossing = group[group["maneuver"].str.startswith("brake_cross") | (group["maneuver"] == "hold_speed")]
            best_cross = crossing.loc[crossing["disc_total"].idxmax()] if len(crossing) else None
            rows.append(
                {
                    "lambda_D": lam,
                    "family": family,
                    "variant": variant,
                    "best_by_total": best_total["maneuver"],
                    "best_by_discounted_from_preview": best_disc["maneuver"],
                    "best_by_time_budget": best_budget["maneuver"],
                    "best_crossing_by_discounted": None if best_cross is None else best_cross["maneuver"],
                    "wait_rank_by_total": int(
                        group.sort_values("total", ascending=False)["maneuver"].tolist().index("wait") + 1
                    ) if "wait" in set(group["maneuver"]) else -1,
                    "wait_rank_by_time_budget": int(
                        group.sort_values("budget_total", ascending=False)["maneuver"].tolist().index("wait") + 1
                    ) if "wait" in set(group["maneuver"]) else -1,
                    "n_maneuvers": int(len(group)),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pool", default="diagnostic")
    parser.add_argument("--layouts-per-family", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gamma", type=float, default=0.98)
    parser.add_argument("--lambdas", type=float, nargs="+", default=list(DEFAULT_LAMBDAS))
    parser.add_argument("--protocol", type=Path, default=None,
                        help="protocol JSON whose scenario distribution / observation to use (default v1)")
    parser.add_argument("--combined", action="store_true",
                        help="also score bypass_brake:<v> (bypass where possible, else brake)")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8")) if args.protocol else None
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to reuse {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    experiment = _experiment(protocol)
    scenarios = evaluation_scenarios(
        args.pool, layouts_per_family=args.layouts_per_family,
        space=experiment.scenario_space, wheels=experiment.wheels,
    )
    maneuvers = default_maneuvers(combined=args.combined)
    jobs = [
        (index, scenario.as_dict(), maneuver)
        for index, scenario in enumerate(scenarios)
        for maneuver in maneuvers
    ]
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.gamma, protocol)) as pool:
        results = list(pool.map(_score, jobs, chunksize=4))
    episodes = pd.DataFrame([r["episode"] for r in results])
    encounters = pd.DataFrame([e for r in results for e in r["encounters"]])
    episodes.to_csv(args.output_dir / "scripted_episodes.csv", index=False)
    encounters.to_csv(args.output_dir / "scripted_encounters.csv", index=False)
    components = episodes.groupby(["family", "variant", "maneuver"], as_index=False)[
        ["return_highway", "return_tracking", "return_progress", "return_jerk_penalty",
         "return_terminal", "return_budget_highway", "modeled_damage", "completed", "travel_time_s", "policy_steps",
         "disc_preview_highway_terminal", "disc_preview_damage"]
    ].mean()
    components.to_csv(args.output_dir / "scripted_components_by_maneuver.csv", index=False)
    table = lambda_table(episodes, list(args.lambdas))
    table.to_csv(args.output_dir / "lambda_selection.csv", index=False)
    write_json_atomic(
        args.output_dir / "manifest.json",
        {
            "entrypoint": "scripts.evaluation.score_pothole_scripted_maneuvers",
            "pool": args.pool,
            "layouts_per_family": args.layouts_per_family,
            "scenarios": len(scenarios),
            "maneuvers": maneuvers,
            "gamma": args.gamma,
            "lambdas": list(args.lambdas),
            "protocol": None if args.protocol is None else str(args.protocol),
            "experiment": experiment.as_dict(),
            "runtime_s": time.time() - started,
        },
    )
    print(json.dumps({"episodes": len(episodes), "runtime_s": round(time.time() - started, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
