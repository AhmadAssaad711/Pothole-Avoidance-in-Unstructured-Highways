"""Evaluate pothole PPO checkpoints deterministically on matched scenario pools.

Modes
-----
``validation``
    Every checkpoint of every run on the validation pool.  Writes
    ``<run>/evaluation/validation/checkpoint_<steps>.csv`` (one row per
    episode), ``<run>/evaluation/validation_summary.csv`` and applies the
    predeclared checkpoint-selection rule, writing
    ``<run>/evaluation/selected_checkpoint.json``.  Already evaluated
    checkpoints are skipped, so an interrupted validation resumes.
``test``
    The selected checkpoint of every run on the held-out test pool; writes
    ``episodes.csv``, ``encounters.csv`` and ``wheel_entries.csv`` (one row
    per episode / pothole / continuous wheel-pothole overlap) under
    ``--output-dir``.
``diagnostic``
    Like ``test`` on the small diagnostic pool, also writing per-physics-frame
    ``traces.csv`` for figures.

Every arm is scored with the same *full* modeled-damage formula; the
training cost each arm was optimised with is reported separately.  Episode
seeds depend on the scenario only, so all arms see identical initial states.

Checkpoint selection (predeclared, validation only, identical for every arm):
choose the checkpoint with the highest mean validation ``return_budget`` - the
sum of ``r_highway + r_terminal - lambda_D * modeled_damage`` (full formula)
over the fixed time limit, where steps left after a completed route earn the
ideal clean-road cruise reward (see ``saferl.potholes.rollout``) - ties to
the later checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "src"))
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from saferl.artifacts import write_json_atomic  # noqa: E402
from saferl.potholes.provenance import git_provenance  # noqa: E402
from saferl.potholes.scenarios import V1_FAMILY_EVENT_KIND, Scenario, evaluation_scenarios, scenario_fingerprint  # noqa: E402

SEVERITY_NAMES = {0.5: "low", 1.0: "medium", 2.0: "high"}
SELECTION_RULE = (
    "argmax over checkpoints of mean validation return_budget "
    "(r_highway + r_terminal - lambda_D * full modeled damage over the fixed time limit; "
    "steps after a completed route earn the ideal cruise reward); ties -> later checkpoint"
)
EPISODE_SEED_BASE = 5_000_000

_WORKER: dict[str, Any] = {}


def _experiment_from_config(config: dict[str, Any]):
    from scripts.training.run_pothole_ppo import experiment_from_protocol

    return experiment_from_protocol(config["protocol"], float(config["damage_weight"]))


def _worker_env(config: dict[str, Any], record_trace: bool):
    from saferl.potholes.env import make_pothole_env
    from saferl.potholes.runtime import load_pothole_runtime

    if "runtime" not in _WORKER:
        import torch as th

        th.set_num_threads(1)
        _WORKER["runtime"] = load_pothole_runtime(WORKSPACE)
        _WORKER["envs"] = {}
    overrides = config.get("env_overrides") or {}
    key = (config["arm"], float(config["damage_weight"]), json.dumps(config["protocol"], sort_keys=True), record_trace,
           json.dumps(overrides, sort_keys=True))
    if key not in _WORKER["envs"]:
        import copy

        from scripts.training.run_pothole_ppo import reward_config_from_protocol

        runtime = _WORKER["runtime"]
        env_config = _deep_merge(copy.deepcopy(runtime.env_config), overrides)
        _WORKER["envs"][key] = make_pothole_env(
            runtime.namespace, env_config=env_config,
            reward_config=reward_config_from_protocol(runtime.reward_config, config["protocol"]),
            experiment=_experiment_from_config(config), arm=config["arm"], record_trace=record_trace,
        )
    return _WORKER["envs"][key]


def _worker_model(path: str):
    from scripts.common.projected_ppo_cbf import LatentActionPPO

    if _WORKER.get("model_path") != path:
        _WORKER["model"] = LatentActionPPO.load(path, device="cpu")
        _WORKER["model_path"] = path
    return _WORKER["model"]


def _evaluate_chunk(job: dict[str, Any]) -> dict[str, Any]:
    from saferl.potholes.rollout import run_episode

    config = job["config"]
    env = _worker_env(config, bool(job["record_trace"]))
    model = _worker_model(job["checkpoint"])
    gamma = float(config["ppo"]["gamma"])

    def act(observation, _task):
        action, _ = model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float32).reshape(-1)[:2]

    episodes, encounters, entries, traces = [], [], [], []
    tags = job["tags"]
    for index, scenario_dict in job["scenarios"]:
        scenario = Scenario.from_dict(scenario_dict)
        result = run_episode(env, scenario, act, seed=EPISODE_SEED_BASE + index, gamma=gamma)
        episodes.append({**tags, **result["episode"]})
        encounters.extend({**tags, **row} for row in result["encounters"])
        entries.extend({**tags, **row} for row in result["entries"])
        if "trace" in result:
            traces.extend({**tags, **row} for row in result["trace"])
    return {"episodes": episodes, "encounters": encounters, "entries": entries, "traces": traces,
            "key": job["key"]}


def _checkpoint_steps(path: Path) -> int:
    return int(path.stem.split("_")[-1]) if path.stem.startswith("model_") else -1


def _chunks(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


# Held-out task overrides (``--vehicles-count``): evaluate a policy under a
# changed task, e.g. a traffic-free policy in traffic.  Never in validation,
# which writes into the run directory and drives checkpoint selection.
TASK_OVERRIDES: dict[str, Any] = {}
# Held-out simulator overrides (``--env-override``), deep-merged into the
# runtime env config, e.g. a different MTM driver population.  Carried in the
# run config so spawned workers see them.
ENV_OVERRIDES: dict[str, Any] = {}


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _load_run(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if TASK_OVERRIDES:
        config["protocol"].setdefault("task", {}).update(TASK_OVERRIDES)
    if ENV_OVERRIDES:
        config["env_overrides"] = ENV_OVERRIDES
    return config, manifest


def _scenarios(config: dict[str, Any], pool: str, layouts: int) -> list[Scenario]:
    experiment = _experiment_from_config(config)
    return evaluation_scenarios(pool, layouts_per_family=layouts, space=experiment.scenario_space,
                                wheels=experiment.wheels)


# A wheel that only grazes the rim is scored as a miss at these tolerances:
# contact counts only if the wheel got more than this fraction of the way
# from the rim toward the centre (Encounter.max_penetration).  The plain
# contact rate is still reported; damage is unaffected.
GRAZE_TOLERANCES = (0.05, 0.10)
# The official avoidance metric (chosen 2026-11-19): hits up to 10% deep are grazes.
OFFICIAL_GRAZE_TOLERANCE = 0.10


def summarize_encounters(encounters: pd.DataFrame | None) -> dict[str, float]:
    """Severity response on validation: forced-trench entry speed and bypass contact."""

    out: dict[str, float] = {}
    if encounters is None or encounters.empty:
        return out
    reached = encounters[encounters["reached"]]
    if "event_kind" in reached:
        kind = reached["event_kind"]
    else:  # older encounter files: the kind follows the v1 family
        kind = reached["family"].map(V1_FAMILY_EVENT_KIND)
    # Group by the encounter's own severity (equal to the variant except in
    # mixed-severity variants).
    level = reached["severity"].map(SEVERITY_NAMES) if "severity" in reached else reached["variant"]
    forced = reached[(kind == "unavoidable") & reached["contact"]]
    for variant in ("low", "medium", "high"):
        values = forced.loc[level[forced.index] == variant, "first_entry_speed_mps"]
        out[f"forced_entry_speed_{variant}"] = float(values.mean()) if len(values) else float("nan")
    bypass = reached[(kind == "avoidable") & (reached["family"] != "multiple")]
    for variant in ("low", "medium", "high"):
        sub = bypass[level[bypass.index] == variant]
        out[f"bypass_contact_rate_{variant}"] = float(sub["contact"].mean()) if len(sub) else float("nan")
    avoidable = reached[kind == "avoidable"]
    if len(avoidable):
        out["avoidable_contact_rate"] = float(avoidable["contact"].mean())
        if "max_penetration" in avoidable:  # graze-tolerant variants (newer encounter files)
            for tolerance in GRAZE_TOLERANCES:
                hit = avoidable["contact"].astype(bool) & (avoidable["max_penetration"] > tolerance)
                out[f"avoidable_contact_rate_tol{round(100 * tolerance):02d}"] = float(hit.mean())
            out["avoid_rate"] = out[f"avoidable_contact_rate_tol{round(100 * OFFICIAL_GRAZE_TOLERANCE):02d}"]
    return out


def summarize_episodes(frame: pd.DataFrame) -> dict[str, float]:
    completed = frame[frame["completed"]]
    return {
        "episodes": int(len(frame)),
        "return_budget_mean": float(frame["return_budget"].mean()),
        "return_eval_mean": float(frame["return_eval"].mean()),
        "return_total_mean": float(frame["return_total"].mean()),
        "completion_rate": float(frame["completed"].mean()),
        "timeout_rate": float(frame["timeout"].mean()),
        "boundary_failure_rate": float(frame["boundary_failure"].mean()),
        "stall_failure_rate": float(frame["stall_failure"].mean()) if "stall_failure" in frame else 0.0,
        "collision_rate": float(frame["collision"].mean()) if "collision" in frame else 0.0,
        "modeled_damage_mean": float(frame["modeled_damage"].mean()),
        "modeled_damage_completed_mean": float(completed["modeled_damage"].mean()) if len(completed) else float("nan"),
        "contact_rate": float(frame["potholes_contacted"].sum() / max(frame["potholes_reached"].sum(), 1.0)),
        "travel_time_completed_mean_s": float(completed["travel_time_s"].mean()) if len(completed) else float("nan"),
        "mean_speed_mps": float(frame["mean_speed_mps"].mean()),
    }


NEAR_BEST_RULE = (
    "among checkpoints with completion rate >= the best checkpoint's and mean validation return_budget "
    "within {tolerance:.0%} of |best| of the best, the lowest mean validation modeled damage; "
    "ties -> later checkpoint"
)


FEASIBLE_RULE = (
    "among checkpoints with completion rate >= {min_completion:g}, mean speed >= {min_speed_mps:g} m/s and "
    "low-minus-high unavoidable-band entry speed >= {min_band_gap_mps:g} m/s, the lowest mean validation "
    "modeled damage; ties -> later checkpoint.  If none qualifies: the highest completion rate, then the "
    "lowest damage (flagged feasible=false)"
)
FEASIBLE_DEFAULTS = {"min_completion": 0.95, "min_speed_mps": 11.0, "min_band_gap_mps": 2.0}


def select_checkpoint(summary: pd.DataFrame, selection: dict[str, Any] | None = None) -> dict[str, Any]:
    """The predeclared selection rule (protocol ``evaluation.selection``).

    Default ``argmax_return_budget`` (v1 / v2).  ``near_best_min_damage``:
    the validation return budget is noisy at the scale of a damage
    difference, so among near-best checkpoints (that complete at least as
    often as the best) take the least damaging one.
    """

    ordered = summary.sort_values(["return_budget_mean", "checkpoint_steps"], ascending=[False, False])
    best = ordered.iloc[0]
    rule = dict(selection or {}).get("rule", "argmax_return_budget")
    if rule == "argmax_return_budget":
        chosen, text = best, SELECTION_RULE
    elif rule == "near_best_min_damage":
        tolerance = float(selection.get("tolerance", 0.02))
        floor = float(best["return_budget_mean"]) - tolerance * abs(float(best["return_budget_mean"]))
        near = summary[(summary["return_budget_mean"] >= floor)
                       & (summary["completion_rate"] >= float(best["completion_rate"]) - 1e-9)]
        chosen = near.sort_values(["modeled_damage_mean", "checkpoint_steps"], ascending=[True, False]).iloc[0]
        text = NEAR_BEST_RULE.format(tolerance=tolerance)
    elif rule == "feasible_min_damage":
        limits = {key: float(dict(selection).get(key, value)) for key, value in FEASIBLE_DEFAULTS.items()}
        gap = summary["forced_entry_speed_low"] - summary["forced_entry_speed_high"]
        ok = ((summary["completion_rate"] >= limits["min_completion"] - 1e-9)
              & (summary["mean_speed_mps"] >= limits["min_speed_mps"])
              & (gap >= limits["min_band_gap_mps"]))  # NaN gap (no band entered) is infeasible
        feasible = bool(ok.any())
        pool = summary[ok] if feasible else summary[summary["completion_rate"] >= summary["completion_rate"].max() - 1e-9]
        chosen = pool.sort_values(["modeled_damage_mean", "checkpoint_steps"], ascending=[True, False]).iloc[0]
        text = FEASIBLE_RULE.format(**limits)
        extra = {"feasible": feasible, "feasible_checkpoints": int(ok.sum()), "limits": limits,
                 "completion_rate": float(chosen["completion_rate"]), "mean_speed_mps": float(chosen["mean_speed_mps"]),
                 "band_gap_mps": float(gap[chosen.name])}
    else:
        raise ValueError(f"unknown checkpoint selection rule {rule!r}")
    if rule != "feasible_min_damage":
        extra = {}
    return {"rule": text, **extra, "checkpoint": str(chosen["checkpoint"]),
            "checkpoint_steps": int(chosen["checkpoint_steps"]),
            "return_budget_mean": float(chosen["return_budget_mean"]),
            "modeled_damage_mean": float(chosen["modeled_damage_mean"]),
            "best_return_budget_checkpoint": str(best["checkpoint"])}


def run_validation(args, pool_executor) -> None:
    jobs = []
    pending: dict[tuple[str, str], list] = {}
    for run_dir in args.runs:
        config, manifest = _load_run(run_dir)
        if manifest.get("status") != "complete" and not args.allow_incomplete:
            print(f"[pothole-eval] skip incomplete run {run_dir.name}", flush=True)
            continue
        scenarios = _scenarios(config, "validation", args.layouts_per_family)
        out_dir = run_dir / "evaluation" / "validation"
        out_dir.mkdir(parents=True, exist_ok=True)
        for checkpoint in sorted((run_dir / "checkpoints").glob("model_*.zip")):
            target = out_dir / f"checkpoint_{_checkpoint_steps(checkpoint):07d}.csv"
            if target.exists():
                continue
            key = (str(run_dir), checkpoint.name)
            indexed = list(enumerate(s.as_dict() for s in scenarios))
            chunks = _chunks(indexed, args.chunk_size)
            pending[key] = [len(chunks), [], target, []]
            tags = {"run_id": run_dir.name, "arm": config["arm"], "training_seed": int(config["seed"]),
                    "checkpoint": checkpoint.name, "checkpoint_steps": _checkpoint_steps(checkpoint)}
            for chunk in chunks:
                jobs.append({"config": config, "checkpoint": str(checkpoint), "scenarios": chunk,
                             "record_trace": False, "tags": tags, "key": key})
    print(f"[pothole-eval] validation jobs={len(jobs)} checkpoints={len(pending)}", flush=True)
    futures = [pool_executor.submit(_evaluate_chunk, job) for job in jobs]
    for future in as_completed(futures):
        result = future.result()
        state = pending[result["key"]]
        state[1].extend(result["episodes"])
        state[3].extend(result["encounters"])
        state[0] -= 1
        if state[0] == 0:
            # Encounters first: the episode file marks the checkpoint as done.
            encounter_path = state[2].with_name(state[2].stem + "_encounters.csv")
            pd.DataFrame(state[3]).to_csv(encounter_path, index=False)
            frame = pd.DataFrame(state[1]).sort_values("scenario_id")
            temporary = state[2].with_suffix(".tmp")
            frame.to_csv(temporary, index=False)
            os.replace(temporary, state[2])
    for run_dir in args.runs:
        out_dir = run_dir / "evaluation" / "validation"
        files = sorted(p for p in out_dir.glob("checkpoint_*.csv") if not p.stem.endswith("_encounters"))
        if not files:
            continue
        rows = []
        for path in files:
            frame = pd.read_csv(path)
            encounter_path = path.with_name(path.stem + "_encounters.csv")
            encounters = pd.read_csv(encounter_path) if encounter_path.exists() else None
            rows.append({"checkpoint": frame["checkpoint"].iloc[0],
                         "checkpoint_steps": int(frame["checkpoint_steps"].iloc[0]),
                         **summarize_episodes(frame), **summarize_encounters(encounters)})
        summary = pd.DataFrame(rows).sort_values("checkpoint_steps")
        summary.to_csv(run_dir / "evaluation" / "validation_summary.csv", index=False)
        expected = len(list((run_dir / "checkpoints").glob("model_*.zip")))
        config, _ = _load_run(run_dir)
        rule = config["protocol"].get("evaluation", {}).get("selection")
        if args.selection_rule:  # explicit override, e.g. re-selecting older runs with a newer rule
            rule = {"rule": args.selection_rule}
        selection = select_checkpoint(summary, rule)
        selection["checkpoints_evaluated"] = int(len(summary))
        selection["checkpoints_available"] = int(expected)
        selection["validation_layouts_per_family"] = int(args.layouts_per_family)
        selection["validation_fingerprint"] = scenario_fingerprint(
            _scenarios(config, "validation", args.layouts_per_family))
        write_json_atomic(run_dir / "evaluation" / "selected_checkpoint.json", selection)
        print(f"[pothole-eval] {run_dir.name}: selected {selection['checkpoint']} "
              f"({selection['return_budget_mean']:.2f})", flush=True)


def run_heldout(args, pool_executor, pool: str, record_trace: bool) -> None:
    if args.output_dir is None:
        raise SystemExit("--output-dir is required for test/diagnostic evaluation")
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    jobs, run_records = [], []
    fingerprint = None
    for run_dir in args.runs:
        config, manifest = _load_run(run_dir)
        if args.checkpoint == "selected":
            selection_path = run_dir / "evaluation" / "selected_checkpoint.json"
            if not selection_path.exists():
                raise FileNotFoundError(f"{run_dir.name}: run validation first ({selection_path})")
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
            checkpoint = run_dir / "checkpoints" / selection["checkpoint"]
        elif args.checkpoint == "final":
            checkpoint = run_dir / "model.zip"
        else:
            checkpoint = run_dir / "checkpoints" / args.checkpoint
        scenarios = _scenarios(config, pool, args.layouts_per_family)
        fingerprint = scenario_fingerprint(scenarios)
        tags = {"run_id": run_dir.name, "arm": config["arm"], "training_seed": int(config["seed"]),
                "checkpoint": checkpoint.name, "checkpoint_steps": _checkpoint_steps(checkpoint)}
        run_records.append({**tags, "checkpoint_path": str(checkpoint),
                            "git_commit": manifest.get("git_commit"),
                            "actual_timesteps": manifest.get("actual_timesteps")})
        indexed = list(enumerate(s.as_dict() for s in scenarios))
        for chunk in _chunks(indexed, args.chunk_size):
            jobs.append({"config": config, "checkpoint": str(checkpoint), "scenarios": chunk,
                         "record_trace": record_trace, "tags": tags, "key": tags["run_id"]})
        (out / "scenario_manifest.json").write_text(
            json.dumps([s.as_dict() for s in scenarios], indent=1), encoding="utf-8")
    print(f"[pothole-eval] {pool} jobs={len(jobs)} runs={len(run_records)}", flush=True)
    collected = {"episodes": [], "encounters": [], "entries": [], "traces": []}
    started = time.time()
    for future in as_completed([pool_executor.submit(_evaluate_chunk, job) for job in jobs]):
        result = future.result()
        for key in collected:
            collected[key].extend(result[key])
    pd.DataFrame(collected["episodes"]).to_csv(out / "episodes.csv", index=False)
    pd.DataFrame(collected["encounters"]).to_csv(out / "encounters.csv", index=False)
    pd.DataFrame(collected["entries"]).to_csv(out / "wheel_entries.csv", index=False)
    if record_trace:
        pd.DataFrame(collected["traces"]).to_csv(out / "traces.csv", index=False)
    write_json_atomic(out / "manifest.json", {
        "entrypoint": "scripts.evaluation.evaluate_pothole_policies",
        "mode": pool,
        "checkpoint_policy": args.checkpoint,
        "selection_rule": SELECTION_RULE,
        "layouts_per_family": args.layouts_per_family,
        "scenario_fingerprint": fingerprint,
        "episode_seed_base": EPISODE_SEED_BASE,
        "deterministic_policy": True,
        "damage_metric": "full: dt * f * sigma * (v / v_ref)^2 summed over wheels and potholes",
        "runs": run_records,
        "task_overrides": dict(TASK_OVERRIDES),
        "env_overrides": dict(ENV_OVERRIDES),
        "source": git_provenance(WORKSPACE),
        "runtime_s": time.time() - started,
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("validation", "test", "diagnostic"), required=True)
    parser.add_argument("--runs", type=Path, nargs="*", default=[])
    parser.add_argument("--study-dir", type=Path, default=None, help="evaluate every run_* inside")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--layouts-per-family", type=int, default=None)
    parser.add_argument("--checkpoint", default="selected", help="selected | final | model_<steps>.zip")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=12)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--selection-rule", default=None,
                        choices=("argmax_return_budget", "near_best_min_damage", "feasible_min_damage"),
                        help="override the protocol's checkpoint-selection rule (validation mode)")
    parser.add_argument("--vehicles-count", type=int, default=None,
                        help="held-out modes only: evaluate with this many vehicles on the ring (ego included)")
    parser.add_argument("--traffic-cbf", default=None, choices=("off", "filter"),
                        help="held-out modes only: deploy with (filter) or without (off) the traffic CBF")
    parser.add_argument("--task-override", default=None,
                        help="held-out modes only: JSON object of further task fields (e.g. traffic_cbf variants)")
    parser.add_argument("--env-override", default=None,
                        help="held-out modes only: JSON object deep-merged into the simulator env config")
    args = parser.parse_args()
    if args.env_override is not None:
        if args.mode == "validation" or args.output_dir is None:
            raise SystemExit("--env-override needs a held-out mode and an explicit --output-dir")
        ENV_OVERRIDES.update(json.loads(args.env_override))
    if args.task_override is not None:
        if args.mode == "validation" or args.output_dir is None:
            raise SystemExit("--task-override needs a held-out mode and an explicit --output-dir")
        TASK_OVERRIDES.update(json.loads(args.task_override))
    if args.vehicles_count is not None or args.traffic_cbf is not None:
        if args.mode == "validation" or args.output_dir is None:
            raise SystemExit("--vehicles-count / --traffic-cbf need a held-out mode and an explicit --output-dir")
    if args.vehicles_count is not None:
        TASK_OVERRIDES["vehicles_count"] = int(args.vehicles_count)
    if args.traffic_cbf is not None:
        TASK_OVERRIDES["traffic_cbf"] = args.traffic_cbf
        TASK_OVERRIDES["traffic_cbf_penalty"] = 0.0
    runs = list(args.runs)
    if args.study_dir is not None:
        runs.extend(sorted(p for p in args.study_dir.glob("run_*") if p.is_dir()))
    if not runs:
        raise SystemExit("no runs given")
    args.runs = [p.resolve() for p in runs]
    if args.layouts_per_family is None:
        config, _ = _load_run(args.runs[0])
        defaults = config["protocol"].get("evaluation", {})
        args.layouts_per_family = int(defaults.get(f"{args.mode}_layouts_per_family",
                                                   {"validation": 6, "test": 30, "diagnostic": 3}[args.mode]))
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        if args.mode == "validation":
            run_validation(args, executor)
        else:
            run_heldout(args, executor, args.mode, record_trace=args.mode == "diagnostic")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
