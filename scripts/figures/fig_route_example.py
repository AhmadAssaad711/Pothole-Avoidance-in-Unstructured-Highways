"""Route-example figure: simulator screenshot (ego past several potholes, wheel tracks coloured by
speed) above the speed profile along the same stretch of road.

Usage:
    python -m scripts.figures.fig_route_example --index I --snap-x X [--view-m 200] [--variant mixed]

Writes artifacts/potholes/figures/fig_route_example.{pdf,svg,png} and the raw screenshot PNG.
S_pen1 s0 selected checkpoint (1.05M) and the straight 16 m/s driver, held-out test pool.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "src"))
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

RUN = WORKSPACE / "artifacts" / "potholes" / "sev_v1" / "S_pen1" / "run_pothole_full_s0"
OUT = WORKSPACE / "artifacts" / "potholes" / "figures"
SCALE = 20.0          # pixels per metre in the screenshot
CENTER = 0.88         # ego position across the screenshot width
LATERAL_X = 2.5       # lateral scale exaggeration of the screenshot panel (state it in the caption)


def rollout(runtime, checkpoint, pool, index, variant, snap_x=None, view_m=200.0):
    from scripts.rendering.render_pothole_comparison import DrawState, install_overlay
    from saferl.potholes.env import find_task_wrapper, make_pothole_env
    from saferl.potholes.scenarios import generate_layout, severity_variants
    from saferl.potholes.scripted import ScriptedController
    from scripts.training.run_pothole_ppo import experiment_from_protocol, reward_config_from_protocol

    config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    experiment = experiment_from_protocol(config["protocol"], float(config["damage_weight"]))
    env_config = dict(runtime.env_config)
    render = snap_x is not None
    if render:
        env_config.update({"real_time_rendering": False, "screen_width": int(view_m * SCALE),
                           "screen_height": int(30.0 * SCALE), "scaling": SCALE,
                           "centering_position": [CENTER, 0.5], "offscreen_rendering": True})
    env = make_pothole_env(runtime.namespace, env_config=env_config,
                           reward_config=reward_config_from_protocol(runtime.reward_config, config["protocol"]),
                           experiment=experiment, arm=config["arm"],
                           render_mode="rgb_array" if render else None)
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

    holder = {}
    if render:
        install_overlay(lambda: holder.get("state"))
        holder["state"] = DrawState(scenario=scenario, half_track=0.5 * experiment.wheels.track_width_m)
    obs, _ = env.reset(seed=0, options={"scenario": scenario})
    task = find_task_wrapper(env)
    if render:
        env.render()
        task.base.viewer.enabled = True
    path, shot, shot_x = [], None, None
    while True:
        ego = task.base.vehicle
        path.append((task.unwrapped_x_m, float(ego.position[1]), float(ego.vx)))
        if render:
            holder["state"].trail.append((task.unwrapped_x_m, float(ego.position[1]), float(ego.vx)))
            holder["state"].offset = float(ego.position[0]) - task.unwrapped_x_m
            if shot is None and task.unwrapped_x_m >= snap_x:
                shot, shot_x = np.asarray(env.render()), task.unwrapped_x_m
        obs, _r, term, trunc, _i = env.step(act(obs, task))
        if term or trunc:
            break
    env.close()
    return dict(path=np.array(path), scenario=scenario, shot=shot, shot_x=shot_x,
                damage=float(task.tracker.totals["full"]), status=task.status)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="test")
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--variant", default="mixed")
    ap.add_argument("--snap-x", type=float, required=True)
    ap.add_argument("--view-m", type=float, default=200.0)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from saferl.potholes.runtime import load_pothole_runtime

    runtime = load_pothole_runtime(WORKSPACE)
    trained = rollout(runtime, "model_1050000.zip", a.pool, a.index, a.variant, snap_x=a.snap_x, view_m=a.view_m)
    straight = rollout(runtime, "scripted:hold_speed", a.pool, a.index, a.variant)
    OUT.mkdir(parents=True, exist_ok=True)
    shot = trained["shot"]
    grey = shot[..., :3].astype(float)
    dark = (np.abs(grey - grey.mean(axis=2, keepdims=True)).max(axis=2) < 6) & (grey.mean(axis=2) < 85)
    rows = np.where(dark.mean(axis=1) > 0.5)[0]          # rows that are mostly road asphalt
    top, bot = max(rows.min() - 4, 0), min(rows.max() + 5, shot.shape[0])
    trained["shot"] = shot[top:bot]
    plt.imsave(OUT / "route_example_screenshot.png", trained["shot"])

    # x extent of the screenshot in road coordinates (ego at CENTER of the width)
    x1 = trained["shot_x"] + (1.0 - CENTER) * a.view_m
    x0 = x1 - a.view_m
    from scripts.figures._style import RC, save_at_width
    plt.rcParams.update(RC)
    img = trained["shot"]
    xr = trained["shot_x"] + 6.0                       # right edge shown: just past the ego
    h_in = 7.16 * img.shape[0] / img.shape[1] * a.view_m / (xr - x0) * LATERAL_X
    fig, (ax_img, ax_v) = plt.subplots(2, 1, figsize=(7.16, h_in + 2.1), sharex=True,
                                       gridspec_kw={"height_ratios": [h_in, 2.1], "hspace": 0.42})
    ax_img.imshow(img, extent=(x0, x1, 0, 1), aspect="auto", interpolation="lanczos")
    ax_img.set_yticks([])
    ax_img.text(-0.085, 0.5, "(a)", transform=ax_img.transAxes, ha="right", va="center")

    sev_col = {0.5: "#86B6EF", 1.0: "#2A78D6", 2.0: "#0D366B"}
    sev_name = {0.5: "low", 1.0: "medium", 2.0: "high"}
    pots = {p.pothole_id: p for p in trained["scenario"].potholes}
    for e in trained["scenario"].events:
        ps = [pots[i] for i in e.pothole_ids]
        lo = min(p.center_x_m - p.semi_major_m for p in ps)
        hi = max(p.center_x_m + p.semi_major_m for p in ps)
        if hi < x0 or lo > xr:
            continue
        sev = max(p.severity for p in ps)
        ax_v.axvspan(lo, hi, color=sev_col[sev], alpha=0.35 if e.kind == "avoidable" else 0.8, lw=0)
        ax_v.text((lo + hi) / 2, 1.02, f"{e.shape}\n{sev_name[sev]}", ha="center", va="bottom", fontsize=9,
                  transform=ax_v.get_xaxis_transform())
    for res, lab, st in ((straight, "straight 16 m/s driver", "--"), (trained, "S_pen1 (trained)", "-")):
        p = res["path"]
        m = (p[:, 0] >= x0) & (p[:, 0] <= trained["shot_x"])
        ax_v.plot(p[m, 0], p[m, 2], st, color="black" if st == "-" else "0.45", lw=1.4 if st == "-" else 1.0,
                  label=lab)
    ax_v.set_xlim(x0, xr)
    ax_v.set_ylim(0, 20)
    ax_v.set_xlabel("distance along the road (m)")
    ax_v.set_ylabel("speed (m/s)")
    ax_v.text(-0.085, 0.5, "(b)", transform=ax_v.transAxes, ha="right", va="center")
    ax_v.legend(loc="lower right", frameon=False)
    ax_v.grid(alpha=0.25, lw=0.5)
    save_at_width(fig, OUT / "fig_route_example")
    print(json.dumps({"trained_damage": trained["damage"], "straight_damage": straight["damage"],
                      "status": trained["status"], "x_range": [x0, x1]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
