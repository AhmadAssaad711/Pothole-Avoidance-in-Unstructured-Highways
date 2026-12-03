"""Gate and residual over time in the hand-crafted stress cases.

    python -m scripts.analysis.gate_timeline --arm A_gres_x2 --seed 0 --cases weave_g_high boxed_medium ...

Uses the arm's validation-selected checkpoint for that seed (from its test manifest) and the stress-case
setup of scripts.figures.fig_stress_case.  Writes artifacts/potholes/arch_v1/gate_timeline_<arm>_s<seed>.csv
and fig_gate_timeline_<arm>_s<seed>.{pdf,svg,png} in artifacts/potholes/figures.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "src"))
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

A = WORKSPACE / "artifacts" / "potholes" / "arch_v1"
FIG = WORKSPACE / "artifacts" / "potholes" / "figures"


def run_case(runtime, run: Path, checkpoint: str, case_name: str) -> list[dict]:
    from saferl.potholes.env import find_task_wrapper, make_pothole_env
    from scripts.common.projected_ppo_cbf import LatentActionPPO
    from scripts.evaluation import stress_pothole_decisions as sp
    from scripts.training.run_pothole_ppo import experiment_from_protocol
    from lane_free_env import LaneFreeTrafficEnv

    case = sp.with_fillers(sp.CASES[case_name])
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    task = config["protocol"]["task"]
    task.pop("traffic_density_choices", None)
    task.update(vehicles_count=1 + len(case["npcs"]), traffic_cbf="off", traffic_cbf_penalty=0.0,
                traffic_pothole_aware=True, traffic_ego_guard="followers")
    experiment = experiment_from_protocol(config["protocol"], float(config["damage_weight"]))
    if not hasattr(LaneFreeTrafficEnv, "_spawn_original"):
        LaneFreeTrafficEnv._spawn_original = LaneFreeTrafficEnv._create_vehicles
    LaneFreeTrafficEnv._create_vehicles = LaneFreeTrafficEnv._spawn_original
    sp.install_vehicle_layout(case)
    env = make_pothole_env(runtime.namespace, env_config=dict(runtime.env_config), reward_config=runtime.reward_config,
                           experiment=experiment, arm=config["arm"])
    scenario = sp.build_scenario(case)
    model = LatentActionPPO.load(str(run / "checkpoints" / checkpoint), device="cpu")
    policy = model.policy
    t_lo, t_hi = policy.traffic_slice
    n_real = len(case["npcs"]) - int(case.get("fillers", 0))
    obs, _ = env.reset(seed=0, options={"scenario": scenario})
    t = find_task_wrapper(env)
    L = float(t.base.config["road_length"])
    wheels = experiment.wheels
    rows = []
    while True:
        ot, _ = policy.obs_to_tensor(obs)
        parts = policy.lateral_parts(ot)
        tb = policy.extract_features(ot, policy.pi_features_extractor)[0].numpy()[t_lo:t_hi]
        ego, x = t.base.vehicle, t.unwrapped_x_m
        p = scenario.potholes[0]
        near = math.inf
        for v in t.base.road.vehicles[1:1 + n_real]:
            dx = ((v.position[0] - ego.position[0] + L / 2) % L) - L / 2
            near = min(near, math.hypot(dx, float(v.position[1] - ego.position[1])))
        g, up, uh = (float(parts[k][0, 0]) for k in ("gate", "u_prior", "u_hold"))
        rows.append(dict(case=case_name, time=float(t.base.time), x=x, y=float(ego.position[1]), v=float(ego.vx),
                         gate=g, residual=float(parts["residual"][0, 0]), prior_term=g * (up - uh),
                         u_prior=up, u_hold=uh, swerve_needed=float(tb[0]), alongside=float(tb[1]),
                         gap_ahead=float(tb[2]), gap_behind=float(tb[3]), near_car_m=near,
                         pothole_dist=p.near_edge_x_m - (x + wheels.front_axle_offset_m),
                         damage=float(t.tracker.totals["full"])))
        action, _ = model.predict(obs, deterministic=True)
        obs, _r, term, trunc, _i = env.step(action)
        if term or trunc:
            rows[-1]["status"] = t.status
            break
    env.close()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="A_gres_x2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cases", nargs="+", default=["weave_g_high", "boxed_medium", "dilemma_one_high"])
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from saferl.potholes.runtime import load_pothole_runtime
    from scripts.figures._style import RC, save_at_width

    manifest = json.loads((A / f"test_{a.arm}" / "manifest.json").read_text(encoding="utf-8"))
    r = next(r for r in manifest["runs"] if int(r["training_seed"]) == a.seed)
    run = Path(r["checkpoint_path"].rsplit("checkpoints", 1)[0].rstrip("\\/"))
    runtime = load_pothole_runtime(WORKSPACE)
    df = pd.DataFrame([row for c in a.cases for row in run_case(runtime, run, r["checkpoint"], c)])
    df.to_csv(A / f"gate_timeline_{a.arm}_s{a.seed}.csv", index=False)
    for c, d in df.groupby("case", sort=False):
        last = d.iloc[-1]
        print(json.dumps(dict(case=c, status=last.get("status"), damage=round(float(last.damage), 3),
                              min_gate=round(float(d.gate.min()), 3), max_abs_residual=round(float(d.residual.abs().max()), 3))))

    plt.rcParams.update(RC)
    fig, axes = plt.subplots(len(a.cases), 1, figsize=(7.16, 2.0 * len(a.cases)), sharex=False)
    axes = [axes] if len(a.cases) == 1 else list(axes)
    for ax, (c, d) in zip(axes, df.groupby("case", sort=False)):
        ax.plot(d.time, d.gate, color="black", lw=1.5, label="gate $g$")
        ax.plot(d.time, d.prior_term, color="0.45", lw=1.2, ls="--", label=r"prior term $g\,(u_{prior}-u_{hold})$")
        ax.plot(d.time, d.residual, color="#2A78D6", lw=1.4, label="residual $d$")
        blocked = d.alongside > 0.5
        for t0, t1 in _spans(d.time.values, blocked.values):
            ax.axvspan(t0, t1, color="0.85", lw=0, zorder=0)
        inside = (d.pothole_dist <= 0) & (d.pothole_dist > -6)
        for t0, t1 in _spans(d.time.values, inside.values):
            ax.axvspan(t0, t1, color="#0D366B", alpha=0.25, lw=0, zorder=0)
        ax.axhline(0, color="black", lw=0.5)
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlim(0, d.time.max())
        ax.set_ylabel("command")
        ax.set_title(c.replace("_", " "), loc="left")
        ax.grid(alpha=0.25, lw=0.5)
    axes[-1].set_xlabel("time (s)")
    from matplotlib.patches import Patch
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Patch(color="0.85", label="car alongside on the swerve path"),
                Patch(color="#0D366B", alpha=0.25, label="at the pothole")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    FIG.mkdir(parents=True, exist_ok=True)
    save_at_width(fig, FIG / f"fig_gate_timeline_{a.arm}_s{a.seed}")
    return 0


def _spans(t, mask):
    out, start = [], None
    for ti, m in zip(t, mask):
        if m and start is None:
            start = ti
        elif not m and start is not None:
            out.append((start, ti)); start = None
    if start is not None:
        out.append((start, t[-1]))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
