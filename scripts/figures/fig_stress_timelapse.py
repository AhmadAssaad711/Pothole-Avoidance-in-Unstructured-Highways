"""Stress-case time-lapse: three drivers in the same hand-built car-vs-pothole dilemma.

Each panel is a top view of the road with the ego and the other cars drawn every DT_SNAP seconds,
shaded by time (light = early, dark = late); the bottom panel is the ego speed over time.

Usage:
    python -m scripts.figures.fig_stress_timelapse [--case dilemma_platoon_tail_high]

Case and traffic setup follow scripts.evaluation.stress_pothole_decisions (fillers on, followers
guard, pothole-aware NPCs, no filter).  Writes artifacts/potholes/figures/fig_stress_timelapse.*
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
S_PEN1 = P / "sev_v1" / "S_pen1" / "run_pothole_full_s0"
X4 = P / "gres_v1" / "R_conf_ab_dbs_ac005_x4" / "run_pothole_full_s3"
DRIVERS = [  # (run dir, checkpoint, panel title)
    (S_PEN1, "model_1050000.zip", "Pothole policy only (S_pen1, no traffic training)"),
    (S_PEN1, "scripted:hold_speed", "Straight driver, constant 16 m/s"),
    (X4, "model_0375000.zip", "Proposed policy (pothole + traffic)"),
]
DT_SNAP = 0.6
X_VIEW = (-4.0, 72.0)
LATERAL_X = 1.8            # lateral exaggeration of the road panels (state it in the caption)


def rollout(runtime, run: Path, checkpoint: str, case_name: str) -> dict:
    from saferl.potholes.env import find_task_wrapper, make_pothole_env
    from saferl.potholes.runtime import load_pothole_runtime
    from saferl.potholes.scripted import ScriptedController
    from scripts.evaluation import stress_pothole_decisions as sp
    from scripts.training.run_pothole_ppo import experiment_from_protocol

    case = sp.with_fillers(sp.CASES[case_name])
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    task = config["protocol"]["task"]
    task.pop("traffic_density_choices", None)
    task.update(vehicles_count=1 + len(case["npcs"]), traffic_cbf="off", traffic_cbf_penalty=0.0,
                traffic_pothole_aware=True, traffic_ego_guard="followers")
    experiment = experiment_from_protocol(config["protocol"], float(config["damage_weight"]))
    if not getattr(sp, "_layout_installed", False):
        sp.install_vehicle_layout(case)
        sp._layout_installed = True
    env = make_pothole_env(runtime.namespace, env_config=dict(runtime.env_config),
                           reward_config=runtime.reward_config, experiment=experiment, arm=config["arm"])
    scenario = sp.build_scenario(case)
    if checkpoint.startswith("scripted:"):
        controller = ScriptedController(checkpoint.split(":", 1)[1], cruise_mps=runtime.reference_speed_mps)

        def act(_obs, t):
            if t.policy_steps == 0:
                controller.reset(t)
            return controller.action(t)
    else:
        from scripts.common.projected_ppo_cbf import LatentActionPPO

        model = LatentActionPPO.load(str(run / "checkpoints" / checkpoint), device="cpu")

        def act(obs, _t):
            return model.predict(obs, deterministic=True)[0]

    obs, _ = env.reset(seed=0, options={"scenario": scenario})
    t = find_task_wrapper(env)
    L = float(t.base.config["road_length"])

    def snap():
        ego = t.base.vehicle
        ex = t.unwrapped_x_m
        cars = []
        for v in t.base.road.vehicles:
            dx = ((v.position[0] - ego.position[0] + L / 2) % L) - L / 2
            head = math.atan2(float(v.vy), max(float(v.vx), 0.1))
            cars.append((ex + dx, float(v.position[1]), head, float(v.length), float(v.width)))
        return dict(time=float(t.base.time), x=ex, y=float(ego.position[1]), v=float(ego.vx), cars=cars,
                    damage=float(t.tracker.totals["full"]))

    frames = [snap()]
    while True:
        obs, _r, term, trunc, _i = env.step(act(obs, t))
        frames.append(snap())
        if term or trunc:
            break
    env.close()
    p = scenario.potholes[0]
    front = np.array([f["x"] for f in frames]) + 0.5 * float(t.base.vehicle.length)
    k = int(np.argmax(front >= p.near_edge_x_m)) if np.any(front >= p.near_edge_x_m) else None
    return dict(frames=frames, status=t.status, damage=frames[-1]["damage"], pothole=p,
                speed_at_pothole=frames[k]["v"] if k is not None else None,
                time_at_pothole=frames[k]["time"] if k is not None else None,
                entries=int(t.tracker.wheel_entry_count))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="dilemma_one_high")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    from matplotlib.patches import Ellipse, Polygon

    from saferl.potholes.runtime import load_pothole_runtime
    runtime = load_pothole_runtime(WORKSPACE)
    res = [rollout(runtime, r, c, a.case) for r, c, _ in DRIVERS]
    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    W = 10.2
    span = X_VIEW[1] - X_VIEW[0]
    w_in = 6.3                                     # road axes width; the rest is margin + colour bar
    road_h = w_in * W / span * LATERAL_X
    t_max = max(f["time"] for r in res for f in r["frames"] if f["x"] <= X_VIEW[1])
    t_max = DT_SNAP * math.ceil(t_max / DT_SNAP)
    norm = colors.Normalize(0.0, t_max)
    cmap = colors.LinearSegmentedColormap.from_list("t", [cm.Blues(0.25), cm.Blues(1.0)])
    fig = plt.figure(figsize=(7.16, 3 * road_h + 2.4))
    gs = fig.add_gridspec(4, 2, height_ratios=[road_h] * 3 + [1.55], width_ratios=[w_in, 0.12],
                          hspace=0.55, wspace=0.03, left=0.09, right=0.93, top=0.95, bottom=0.08)
    sev_col = {0.5: "#86B6EF", 1.0: "#2A78D6", 2.0: "#0D366B"}

    for i, ((_, _, title), r) in enumerate(zip(DRIVERS, res)):
        ax = fig.add_subplot(gs[i, 0])
        ax.add_patch(plt.Rectangle((X_VIEW[0], 0), span, W, facecolor="0.93", edgecolor="none", zorder=0))
        for yb in (0.0, W):
            ax.plot(X_VIEW, [yb, yb], color="black", lw=1.0, zorder=1)
        p = r["pothole"]
        ax.add_patch(Ellipse((p.center_x_m, p.center_y_m), 2 * p.semi_major_m, 2 * p.semi_minor_m,
                             angle=math.degrees(p.orientation_rad), facecolor=sev_col[p.severity],
                             edgecolor="none", zorder=1.5))
        fr = [f for f in r["frames"] if f["x"] <= X_VIEW[1] + 2]
        ax.plot([f["x"] for f in fr], [f["y"] for f in fr], color="black", lw=0.7, zorder=2)
        times = np.arange(0.0, fr[-1]["time"] + 1e-9, DT_SNAP)
        picks = sorted({int(np.argmin([abs(f["time"] - tt) for f in fr])) for tt in times} | {len(fr) - 1})
        for j in picks:
            f = fr[j]
            c = cmap(norm(f["time"]))
            for n, (x, y, h, ln, wd) in enumerate(f["cars"]):
                if not X_VIEW[0] - 3 < x < X_VIEW[1] + 3:
                    continue
                ca, sa = math.cos(h), math.sin(h)
                pts = [(x + ca * dx - sa * dy, y + sa * dx + ca * dy)
                       for dx, dy in ((ln / 2, wd / 2), (-ln / 2, wd / 2), (-ln / 2, -wd / 2), (ln / 2, -wd / 2))]
                if n == 0:
                    ax.add_patch(Polygon(pts, closed=True, facecolor=c, edgecolor="black", lw=0.6, zorder=4))
                else:
                    ax.add_patch(Polygon(pts, closed=True, facecolor="white", edgecolor=c, lw=1.1, zorder=3))
        last = fr[-1]
        if r["status"] == "collision":
            ax.plot(last["x"] + 2.4, last["y"] + 1.2, marker="x", color="#C0392B", ms=7, mew=1.8, zorder=6)
            out = f"collision at t = {last['time']:.2f} s"
        else:
            out = (f"enters the pothole at {r['speed_at_pothole']:.1f} m/s, damage {r['damage']:.2f}"
                   if r["entries"] else "avoids the pothole")
        ax.set_xlim(*X_VIEW)
        ax.set_ylim(-0.3, W + 0.3)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=8)
        if i < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("distance along the road (m)")
        for s in ("left", "right", "top"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"({'abc'[i]})  {title}:  {out}", loc="left", fontsize=9, pad=3)
        if i == 0:
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(facecolor=cmap(0.5), edgecolor="black", lw=0.6, label="ego"),
                               Patch(facecolor="white", edgecolor=cmap(0.5), lw=1.1, label="other vehicle"),
                               Patch(facecolor=sev_col[2.0], label="pothole (high severity)")],
                      loc="upper right", fontsize=8, frameon=False, ncol=1, handlelength=1.6)

    cax = fig.add_subplot(gs[0:3, 1])
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("time (s)")
    cb.ax.tick_params(labelsize=8)

    ax = fig.add_subplot(gs[3, 0])
    styles = [(":", "0.3", 1.3), ("--", "0.45", 1.1), ("-", "black", 1.5)]
    for (_, _, title), r, (ls, col, lw), lab in zip(DRIVERS, res, styles, "abc"):
        fr = [f for f in r["frames"] if f["x"] <= X_VIEW[1]]
        ax.plot([f["time"] for f in fr], [f["v"] for f in fr], ls=ls, color=col, lw=lw, label=f"({lab})")
        if r["status"] == "collision":
            ax.plot(fr[-1]["time"], fr[-1]["v"], marker="x", color="#C0392B", ms=6, mew=1.6)
        if r["time_at_pothole"] is not None:
            ax.plot(r["time_at_pothole"], r["speed_at_pothole"], marker="o", ms=4, color=col, zorder=5)
    ax.set_xlim(0, t_max)
    ax.set_ylim(0, 20)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("ego speed (m/s)")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(loc="lower left", ncol=3, fontsize=8, frameon=False)
    ax.text(-0.115, 0.5, "(d)", transform=ax.transAxes, ha="right", va="center")

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"fig_stress_timelapse.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    print(json.dumps([dict(driver=d[2], status=r["status"], damage=r["damage"], v_pothole=r["speed_at_pothole"],
                           t_end=r["frames"][-1]["time"]) for d, r in zip(DRIVERS, res)]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
