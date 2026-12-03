"""Where do the gate and the residual act?  Per-step logging of the gated-residual policy's lateral parts
(u = g * u_prior + (1 - g) * u_hold + d) against the driving situation, on held-out test routes in traffic.

    python -m scripts.analysis.gate_residual_analysis --arm A_gres_x2 [--scenarios 48] [--workers 5]

For every seed of the arm (validation-selected checkpoint, from its test manifest) the first --scenarios
scenarios of the test pool are replayed with the evaluation's episode seeds.  Writes
artifacts/potholes/arch_v1/gate_analysis_<arm>/steps.csv (one row per policy step) and prints summaries.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "src"))
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

A = WORKSPACE / "artifacts" / "potholes" / "arch_v1"
SEED_BASE = 5_000_000
PREVIEW_M = 40.0


def _seed_job(job: dict) -> list[dict]:
    import torch as th

    from saferl.potholes.env import find_task_wrapper, make_pothole_env
    from saferl.potholes.runtime import load_pothole_runtime
    from saferl.potholes.scenarios import Scenario
    from scripts.common.projected_ppo_cbf import LatentActionPPO
    from scripts.training.run_pothole_ppo import experiment_from_protocol, reward_config_from_protocol

    th.set_num_threads(1)
    run = Path(job["run"])
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    runtime = load_pothole_runtime(WORKSPACE)
    experiment = experiment_from_protocol(config["protocol"], float(config["damage_weight"]))
    env = make_pothole_env(runtime.namespace, env_config=dict(runtime.env_config),
                           reward_config=reward_config_from_protocol(runtime.reward_config, config["protocol"]),
                           experiment=experiment, arm=config["arm"])
    model = LatentActionPPO.load(str(run / "checkpoints" / job["checkpoint"]), device="cpu")
    policy = model.policy
    t_lo, t_hi = policy.traffic_slice
    wheels = experiment.wheels
    rows = []
    for index, sdict in job["scenarios"]:
        sc = Scenario.from_dict(sdict)
        kind_of = {pid: e.kind for e in sc.events for pid in e.pothole_ids}
        obs, _ = env.reset(seed=SEED_BASE + index, options={"scenario": sc})
        t = find_task_wrapper(env)
        L = float(t.base.config["road_length"])
        step = 0
        while True:
            ot, _ = policy.obs_to_tensor(obs)
            parts = policy.lateral_parts(ot)
            feats = policy.extract_features(ot, policy.pi_features_extractor)[0].numpy()
            tb = feats[t_lo:t_hi]
            ego, x = t.base.vehicle, t.unwrapped_x_m
            ahead = [p for p in sc.potholes if x + wheels.rear_axle_offset_m <= p.far_edge_x_m]
            nxt = min(ahead, key=lambda p: p.near_edge_x_m) if ahead else None
            dist = (nxt.near_edge_x_m - (x + wheels.front_axle_offset_m)) if nxt is not None else math.inf
            near_d, near_dx, near_dy, n20 = math.inf, math.nan, math.nan, 0
            for v in t.base.road.vehicles:
                if v is ego:
                    continue
                dx = ((v.position[0] - ego.position[0] + L / 2) % L) - L / 2
                dy = float(v.position[1] - ego.position[1])
                d = math.hypot(dx, dy)
                n20 += d < 20.0
                if d < near_d:
                    near_d, near_dx, near_dy = d, dx, dy
            g, res = float(parts["gate"][0, 0]), float(parts["residual"][0, 0])
            up, uh = float(parts["u_prior"][0, 0]), float(parts["u_hold"][0, 0])
            rows.append(dict(seed=job["seed"], scenario=sc.scenario_id, family=sc.family, step=step,
                             v=float(ego.vx), y=float(ego.position[1]), gate=g, residual=res, u_prior=up, u_hold=uh,
                             prior_term=g * (up - uh), lateral=float(parts["lateral"][0, 0]),
                             swerve_needed=float(tb[0]), alongside=float(tb[1]), gap_ahead=float(tb[2]),
                             gap_behind=float(tb[3]), closing_ahead=float(tb[4]), closing_behind=float(tb[5]),
                             pothole_dist=dist, pothole_sev=nxt.severity if nxt is not None else math.nan,
                             pothole_kind=kind_of.get(nxt.pothole_id, "") if nxt is not None else "",
                             near_car_m=near_d, near_dx=near_dx, near_dy=near_dy, cars_20m=n20))
            action, _ = model.predict(obs, deterministic=True)
            obs, _r, term, trunc, _i = env.step(action)
            step += 1
            if term or trunc:
                rows[-1]["final_status"] = t.status
                break
    env.close()
    return rows


def situation(df):
    import pandas as pd

    no_pot = ~(df.pothole_dist <= PREVIEW_M)
    path_car = (df.gap_ahead < 1.0) | (df.gap_behind < 1.0)
    cat = np.select(
        [no_pot,
         (df.swerve_needed < 0.5) & (df.pothole_kind == "unavoidable"),
         (df.swerve_needed < 0.5),
         (df.swerve_needed > 0.5) & (df.alongside > 0.5),
         (df.swerve_needed > 0.5) & path_car,
         (df.swerve_needed > 0.5)],
        ["1 no pothole within 40 m", "2 unavoidable pothole ahead", "3 avoidable, already in corridor",
         "6 swerve needed, car alongside on path", "5 swerve needed, car ahead/behind on path",
         "4 swerve needed, path clear"],
        default="other")
    return pd.Series(cat, index=df.index)


def summarise(df) -> None:
    import pandas as pd

    pd.set_option("display.width", 220)
    df = df.copy()
    df["situation"] = situation(df)
    df["abs_res"] = df.residual.abs()
    df["abs_prior"] = df.prior_term.abs()
    g = df.groupby("situation")
    tab = pd.DataFrame({"steps %": 100 * g.size() / len(df), "gate mean": g.gate.mean(),
                        "gate <0.5 %": 100 * g.gate.apply(lambda s: (s < 0.5).mean()),
                        "|prior term|": g.abs_prior.mean(), "|residual|": g.abs_res.mean(),
                        "residual p90": g.abs_res.quantile(0.9), "speed": g.v.mean()}).round(3)
    print("\n== by situation (lateral commands in normalised units, +-1 = full lateral range)")
    print(tab.to_string())
    near = pd.cut(df.near_car_m, [0, 5, 8, 12, 20, 40, np.inf])
    print("\n== residual vs distance to the nearest car (all steps)")
    print(df.groupby(near, observed=True).agg(steps=("abs_res", "size"), abs_residual=("abs_res", "mean"),
                                              p90=("abs_res", lambda s: s.quantile(0.9))).round(3).to_string())
    sw = df[df.swerve_needed > 0.5]
    print("\n== gate vs swerve-path traffic (steps where a swerve is needed)")
    for col, bins in (("gap_ahead", [-0.01, 0.05, 0.15, 0.3, 0.6, 0.999, 1.0]),
                      ("gap_behind", [-0.01, 0.05, 0.15, 0.3, 0.6, 0.999, 1.0])):
        b = pd.cut(sw[col], bins)
        print(f"-- {col} (fraction of traffic range; 1 = no car on the path)")
        print(sw.groupby(b, observed=True).agg(steps=("gate", "size"), gate=("gate", "mean"),
                                               gate_lt_05=("gate", lambda s: (s < 0.5).mean())).round(3).to_string())
    # which side: residual sign vs the nearest car's side (dy > 0: car at larger y)
    close = df[(df.near_car_m < 8) & (df.near_dx.abs() < 6)]
    if len(close):
        print("\n== residual sign vs side of a car within 8 m (|dx| < 6 m); +d moves toward larger y")
        print(close.groupby(np.sign(close.near_dy)).agg(steps=("residual", "size"),
                                                        mean_residual=("residual", "mean")).round(3).to_string())
    print("\n== per seed: mean gate and |residual| in 'car alongside' vs 'path clear'")
    print(df[df.situation.str.startswith(("4", "6"))].groupby(["seed", "situation"]).agg(
        gate=("gate", "mean"), abs_res=("abs_res", "mean"), steps=("gate", "size")).round(3).to_string())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="A_gres_x2")
    ap.add_argument("--scenarios", type=int, default=48)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()

    import pandas as pd

    out = A / f"gate_analysis_{a.arm}"
    out.mkdir(parents=True, exist_ok=True)
    if not a.summary_only:
        test = A / f"test_{a.arm}"
        manifest = json.loads((test / "manifest.json").read_text(encoding="utf-8"))
        pool = json.loads((test / "scenario_manifest.json").read_text(encoding="utf-8"))
        # spread the subset over the pool (families and variants are interleaved in the manifest)
        idx = np.linspace(0, len(pool) - 1, a.scenarios).round().astype(int)
        scen = [(int(i), pool[int(i)]) for i in idx]
        jobs = [dict(run=r["checkpoint_path"].rsplit("checkpoints", 1)[0].rstrip("\\/"), checkpoint=r["checkpoint"],
                     seed=int(r["training_seed"]), scenarios=scen) for r in manifest["runs"]]
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            rows = [row for part in ex.map(_seed_job, jobs) for row in part]
        pd.DataFrame(rows).to_csv(out / "steps.csv", index=False)
    df = pd.read_csv(out / "steps.csv")
    print(f"{len(df)} steps, {df.seed.nunique()} seeds, {df.scenario.nunique()} scenarios")
    summarise(df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
