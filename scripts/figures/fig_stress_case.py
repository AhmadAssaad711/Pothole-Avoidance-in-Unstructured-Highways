"""One stress case, one figure: (a) one simulator frame at the critical moment (wheel tracks coloured
by speed), (b) ego speed over time with that moment marked.

Default policy: pothole + traffic x4 s3, validation-selected 375k checkpoint (--run / --checkpoint
pick another).

Usage:
    python -m scripts.figures.fig_stress_case --case boxed_high [--snap pothole|decision] [--snap-x X]
        [--view M] [--run DIR --checkpoint model_X.zip --tag _new]

Case and traffic setup follow scripts.evaluation.stress_pothole_decisions (fillers on, followers
guard, pothole-aware NPCs, no filter).  Fillers (far-ahead cars that only fill the observation) are
not part of the decision.  Writes artifacts/potholes/figures/fig_stress_<case><tag>.*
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

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "src"))
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

P = WORKSPACE / "artifacts" / "potholes"
OUT = P / "figures"
RUN = P / "gres_v1" / "R_conf_ab_dbs_ac005_x4" / "run_pothole_full_s3"
CHECKPOINT = "model_0375000.zip"
SCALE = 20.0          # pixels per metre in the screenshots
CENTER = 0.4          # ego position across the screenshot width (more road ahead than behind)
VIEW_M = 70.0         # road length shown in each screenshot
LATERAL_X = 1.5       # lateral exaggeration of the screenshots (state it in the caption)


def rollout(runtime, case_name: str, run: Path, checkpoint: str, snaps: list[float] | None = None) -> dict:
    from saferl.potholes.env import find_task_wrapper, make_pothole_env
    from scripts.common.projected_ppo_cbf import LatentActionPPO
    from scripts.evaluation import stress_pothole_decisions as sp
    from scripts.rendering.render_pothole_comparison import DrawState, install_overlay
    from scripts.training.run_pothole_ppo import experiment_from_protocol

    case = sp.with_fillers(sp.CASES[case_name])
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    task = config["protocol"]["task"]
    task.pop("traffic_density_choices", None)
    task.update(vehicles_count=1 + len(case["npcs"]), traffic_cbf="off", traffic_cbf_penalty=0.0,
                traffic_pothole_aware=True, traffic_ego_guard="followers")
    experiment = experiment_from_protocol(config["protocol"], float(config["damage_weight"]))
    from lane_free_env import LaneFreeTrafficEnv  # re-install from the original spawn so layouts never stack

    if not hasattr(LaneFreeTrafficEnv, "_spawn_original"):
        LaneFreeTrafficEnv._spawn_original = LaneFreeTrafficEnv._create_vehicles
    LaneFreeTrafficEnv._create_vehicles = LaneFreeTrafficEnv._spawn_original
    sp.install_vehicle_layout(case)
    render = snaps is not None
    env_config = dict(runtime.env_config)
    if render:
        env_config.update({"real_time_rendering": False, "screen_width": int(VIEW_M * SCALE),
                           "screen_height": int(30.0 * SCALE), "scaling": SCALE,
                           "centering_position": [CENTER, 0.5], "offscreen_rendering": True})
    env = make_pothole_env(runtime.namespace, env_config=env_config, reward_config=runtime.reward_config,
                           experiment=experiment, arm=config["arm"], render_mode="rgb_array" if render else None)
    scenario = sp.build_scenario(case)
    model = LatentActionPPO.load(str(run / "checkpoints" / checkpoint), device="cpu")

    holder = {}
    if render:
        holder["state"] = DrawState(scenario=scenario, half_track=0.5 * experiment.wheels.track_width_m)
        install_overlay(lambda: holder.get("state"))
    obs, _ = env.reset(seed=0, options={"scenario": scenario})
    t = find_task_wrapper(env)
    if render:
        env.render()
        t.base.viewer.enabled = True
    L = float(t.base.config["road_length"])
    half_len = 0.5 * float(t.base.vehicle.length)
    frames, poses, shots = [], [], []
    pending = sorted(snaps or [])

    def record():
        ego, ex = t.base.vehicle, t.unwrapped_x_m
        poses.append([(ex + ((v.position[0] - ego.position[0] + L / 2) % L) - L / 2, float(v.position[1]))
                      for v in t.base.road.vehicles])
        frames.append((float(t.base.time), ex, float(ego.vx), float(t.tracker.totals["full"])))

    while True:
        record()
        if render:
            ego = t.base.vehicle
            holder["state"].trail.append((t.unwrapped_x_m, float(ego.position[1]), float(ego.vx)))
            holder["state"].offset = float(ego.position[0]) - t.unwrapped_x_m
            while pending and t.unwrapped_x_m >= pending[0]:
                shots.append((np.asarray(env.render()), float(t.base.time), t.unwrapped_x_m))
                pending.pop(0)
        obs, _r, term, trunc, _i = env.step(model.predict(obs, deterministic=True)[0])
        if term or trunc:
            break
    record()
    env.close()
    f = np.array(frames)
    p = scenario.potholes[0]
    inside = (f[:, 1] + half_len >= p.center_x_m - p.semi_major_m) & (f[:, 1] - half_len <= p.center_x_m + p.semi_major_m)
    span = (f[inside, 0].min(), f[inside, 0].max()) if inside.any() else None
    k = int(np.argmax(inside)) if inside.any() else None
    n_real = len(case["npcs"]) - int(case.get("fillers", 0))
    return dict(frames=f, poses=poses, pothole=p, shots=shots, status=t.status, damage=f[-1, 3],
                pothole_span=span, v_pothole=f[k, 2] if k is not None else None, n_real=n_real,
                half_len=half_len, entries=int(t.tracker.wheel_entry_count))


def decision_x(r: dict) -> float:
    """Ego position where the case's own cars are closest, pothole still ahead and in view."""

    f, p = r["frames"], r["pothole"]
    near_edge = p.center_x_m - p.semi_major_m
    best, best_x = np.inf, None
    for k in range(len(f)):
        x = f[k, 1]
        if x + r["half_len"] > near_edge - 4.0 or near_edge > x + (1 - CENTER) * VIEW_M - 6.0:
            continue
        ex, ey = r["poses"][k][0]
        d = min(math.hypot(cx - ex, cy - ey) for cx, cy in r["poses"][k][1:1 + r["n_real"]])
        if d < best:
            best, best_x = d, x
    return best_x if best_x is not None else near_edge - 20.0


def crop(shot: np.ndarray) -> np.ndarray:
    grey = shot[..., :3].astype(float)
    dark = (np.abs(grey - grey.mean(axis=2, keepdims=True)).max(axis=2) < 6) & (grey.mean(axis=2) < 85)
    rows = np.where(dark.mean(axis=1) > 0.5)[0]          # rows that are mostly road asphalt
    return shot[max(rows.min() - 4, 0):min(rows.max() + 5, shot.shape[0])]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="boxed_high")
    ap.add_argument("--snap", choices=["pothole", "decision"], default="pothole",
                    help="critical moment: ego front 2 m before the pothole, or closest approach of the case's cars")
    ap.add_argument("--snap-x", type=float, default=None, help="ego position (m) of the frame (overrides --snap)")
    ap.add_argument("--run", type=Path, default=RUN, help="training run dir of the policy")
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    ap.add_argument("--view", type=float, default=None, help="road length (m) in the frame (default 70)")
    a = ap.parse_args()
    if a.view is not None:
        globals()["VIEW_M"] = a.view

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from saferl.potholes.runtime import load_pothole_runtime
    from scripts.rendering.render_pothole_comparison import SPEED_RANGE, speed_rgb

    runtime = load_pothole_runtime(WORKSPACE)
    probe = rollout(runtime, a.case, a.run, a.checkpoint)
    near = min(q.center_x_m - q.semi_major_m for q in [probe["pothole"]])
    if a.snap_x is not None:
        xs = a.snap_x
    elif a.snap == "decision":
        xs = decision_x(probe)
    else:
        xs = near - probe["half_len"] - 2.0
    pol = rollout(runtime, a.case, a.run, a.checkpoint, snaps=[xs])
    assert np.allclose(pol["frames"], probe["frames"]), "rollout is not deterministic"
    name = f"{a.case}{a.tag}"
    img = crop(pol["shots"][0][0])
    ts, xe = pol["shots"][0][1], pol["shots"][0][2]
    OUT.mkdir(parents=True, exist_ok=True)
    plt.imsave(OUT / f"stress_{name}_screenshot.png", img)

    from scripts.figures._style import RC, save_at_width
    plt.rcParams.update(RC)
    W = 7.16
    h_img = W * 0.86 * img.shape[0] / img.shape[1] * LATERAL_X
    fig = plt.figure(figsize=(W, h_img + 2.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[h_img, 2.0], width_ratios=[1.0, 0.018], hspace=0.42,
                          wspace=0.025)
    x1 = xe + (1.0 - CENTER) * VIEW_M
    ax_img = fig.add_subplot(gs[0, 0])
    ax_img.imshow(img, extent=(x1 - VIEW_M, x1, 0, 1), aspect="auto", interpolation="lanczos")
    ax_img.set_yticks([])
    ax_img.set_xlabel("distance along the road (m)")
    cax = fig.add_subplot(gs[0, 1])
    vs = np.linspace(*SPEED_RANGE, 64)
    cax.imshow(np.array([speed_rgb(v) for v in vs])[:, None, :] / 255.0, aspect="auto", origin="lower",
               extent=(0, 1, *SPEED_RANGE))
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    cax.set_ylabel("speed (m/s)")

    f = pol["frames"]
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(f[:, 0], f[:, 2], color="black", lw=1.5)
    if pol["pothole_span"] is not None:
        ax.axvspan(*pol["pothole_span"], color="#0D366B", alpha=0.25, lw=0, label="passing the pothole")
    ax.axvline(ts, color="black", lw=0.6, ls=":")
    ax.text(ts, 21.4, " time of (a)", va="top", ha="left")
    ax.set_xlim(0, f[-1, 0])
    ax.set_ylim(0, 22)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("ego speed (m/s)")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(loc="lower right", frameon=False)
    lx = ax.get_position().x0 - 0.085
    for axis, lab in ((ax_img, "(a)"), (ax, "(b)")):
        pos = axis.get_position()
        fig.text(lx, pos.y0 + 0.5 * pos.height, lab, ha="right", va="center")

    save_at_width(fig, OUT / f"fig_stress_{name}")
    print(json.dumps(dict(case=a.case, status=pol["status"], damage=round(float(pol["damage"]), 3),
                          entries=pol["entries"],
                          v_pothole=None if pol["v_pothole"] is None else round(float(pol["v_pothole"]), 2),
                          snap_x=round(xs, 1), snap_t=round(ts, 2), t_end=round(float(f[-1, 0]), 2))))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
