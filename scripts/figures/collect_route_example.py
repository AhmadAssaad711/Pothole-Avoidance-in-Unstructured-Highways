"""Roll out pothole drivers on one held-out route and save their paths for the route-example figure.

Usage: python -m scripts.figures.collect_route_example --index I [--variant mixed] --output out.json
       python -m scripts.figures.collect_route_example --scan 0-39 --output scan.json   (route search)

Rows: straight 16 m/s driver, S_pen1 s0 early checkpoint, S_pen1 s0 selected checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
RUN = WORKSPACE / "artifacts" / "potholes" / "sev_v1" / "S_pen1" / "run_pothole_full_s0"
ROWS = [("scripted:hold_speed", "Straight driver (16 m/s)"),
        ("model_0150000.zip", "S_pen1, 150k steps"),
        ("model_1050000.zip", "S_pen1, 1.05M steps (final)")]


def rollout(runtime, checkpoint, pool, index, variant):
    from saferl.potholes.env import find_task_wrapper, make_pothole_env
    from saferl.potholes.scenarios import generate_layout, severity_variants
    from saferl.potholes.scripted import ScriptedController
    from scripts.training.run_pothole_ppo import experiment_from_protocol, reward_config_from_protocol

    config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    experiment = experiment_from_protocol(config["protocol"], float(config["damage_weight"]))
    env = make_pothole_env(runtime.namespace, env_config=dict(runtime.env_config),
                           reward_config=reward_config_from_protocol(runtime.reward_config, config["protocol"]),
                           experiment=experiment, arm=config["arm"])
    base = generate_layout(pool, "dense_route", index, space=experiment.scenario_space, wheels=experiment.wheels)
    scenario = next(s for s in severity_variants(base) if s.variant == variant)
    if checkpoint.startswith("scripted:"):
        controller = ScriptedController(checkpoint.split(":", 1)[1], cruise_mps=runtime.reference_speed_mps)

        def act(_obs, task):
            if task.policy_steps == 0:
                controller.reset(task)
            return controller.action(task)
    else:
        from scripts.common.projected_ppo_cbf import LatentActionPPO

        model = LatentActionPPO.load(str(RUN / "checkpoints" / checkpoint), device="cpu")

        def act(obs, _task):
            return model.predict(obs, deterministic=True)[0]

    obs, _ = env.reset(seed=0, options={"scenario": scenario})
    task = find_task_wrapper(env)
    ego = task.base.vehicle
    path = [(task.unwrapped_x_m, float(ego.position[1]), float(ego.vx), 0.0)]
    while True:
        obs, _r, term, trunc, _i = env.step(act(obs, task))
        ego = task.base.vehicle
        path.append((task.unwrapped_x_m, float(ego.position[1]), float(ego.vx), float(task.tracker.totals["full"])))
        if term or trunc:
            break
    env.close()
    pots = [dict(id=p.pothole_id, x=p.center_x_m, y=p.center_y_m, a=p.semi_major_m, b=p.semi_minor_m,
                 th=p.orientation_rad, sev=p.severity) for p in scenario.potholes]
    events = [dict(kind=e.kind, shape=e.shape, ids=list(e.pothole_ids)) for e in scenario.events]
    return dict(path=path, potholes=pots, events=events, status=task.status,
                damage=float(task.tracker.totals["full"]), entries=int(task.tracker.wheel_entry_count),
                road_width=float(runtime.env_config.get("road_width", 10.2)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="test")
    ap.add_argument("--index", type=int)
    ap.add_argument("--scan")
    ap.add_argument("--variant", default="mixed")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    from saferl.potholes.runtime import load_pothole_runtime

    runtime = load_pothole_runtime(WORKSPACE)
    if a.scan:
        lo, hi = (int(v) for v in a.scan.split("-"))
        out = []
        for i in range(lo, hi + 1):
            r = {lab: rollout(runtime, ck, a.pool, i, a.variant) for ck, lab in (ROWS[0], ROWS[2])}
            s, t = r[ROWS[0][1]], r[ROWS[2][1]]
            out.append(dict(index=i, straight_damage=s["damage"], trained_damage=t["damage"],
                            straight_entries=s["entries"], trained_entries=t["entries"], status=t["status"],
                            shapes=[e["shape"] for e in t["events"]]))
            print(out[-1], flush=True)
        a.output.write_text(json.dumps(out, indent=1))
        return 0
    data = {"pool": a.pool, "index": a.index, "variant": a.variant, "run": str(RUN.relative_to(WORKSPACE)),
            "rows": [dict(checkpoint=ck, label=lab, **rollout(runtime, ck, a.pool, a.index, a.variant))
                     for ck, lab in ROWS]}
    a.output.write_text(json.dumps(data))
    print(a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
