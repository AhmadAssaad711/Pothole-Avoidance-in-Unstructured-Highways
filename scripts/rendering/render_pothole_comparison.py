"""Render pothole-study episodes side by side, with wheel paths and a live chart.

Each row is one episode drawn by the unchanged ``lane-free-v0`` renderer
(camera following its own ego), with the pothole ellipses shaded by severity
and the two wheel tracks drawn behind the car, coloured by speed (yellow fast,
dark red slow).  Rows are synchronised in simulated time, so a slower car
visibly falls behind.  Under the rows an optional chart grows with the video:

* ``speed``: speed against distance to the first unavoidable hazard (or to
  the first pothole), one line per row;
* ``path``: top-down body-centre path y against x, with every pothole drawn,
  one line per row (the potholes are those of the first row's scenario).

Rows are given as ``RUN_DIR|CHECKPOINT|VARIANT|LABEL`` (CHECKPOINT ``model.zip``
for the final policy, ``scripted:<maneuver>`` for a scripted driver).  All
rows share ``--pool/--family/--index``.  Bounded: one GIF, explicit output,
refuses to overwrite.

Example::

    python -m scripts.rendering.render_pothole_comparison \
        --row "artifacts/potholes/study_v2b/run_pothole_highway_only_s0|model.zip|high|highway-only" \
        --row "artifacts/potholes/pilot_v4/v3_l90/run_pothole_full_s2|model.zip|high|full v3 l90 s2" \
        --pool diagnostic --family avoidable_patch --index 0 --chart path \
        --output artifacts/potholes/renders/v4/avoid_patch0_high.gif
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "src"))
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

SEVERITY_RGB = {0.5: (134, 182, 239), 1.0: (42, 120, 214), 2.0: (13, 54, 107)}
SEVERITY_NAME = {0.5: "low", 1.0: "medium", 2.0: "high"}
ROW_COLOURS = ("#0d366b", "#d95f02", "#1b9e77", "#7570b3")  # chart lines, one per row
SPEED_RANGE = (6.0, 18.0)


def speed_rgb(v: float) -> tuple[int, int, int]:
    """Yellow (fast) to dark red (slow)."""

    lo, hi = SPEED_RANGE
    t = float(np.clip((hi - v) / (hi - lo), 0.0, 1.0))
    stops = np.array([[255, 225, 60], [245, 140, 30], [200, 40, 20], [110, 0, 10]], dtype=float)
    pos = t * (len(stops) - 1)
    i = min(int(pos), len(stops) - 2)
    c = stops[i] + (pos - i) * (stops[i + 1] - stops[i])
    return tuple(int(round(x)) for x in c)


@dataclass
class DrawState:
    scenario: Any = None
    trail: list = field(default_factory=list)  # (unwrapped x, y, v)
    half_track: float = 0.75
    offset: float = 0.0  # simulator x minus unwrapped x for the current ego


def install_overlay(get_state):
    """Wrap the lane-free road drawing: potholes, wheel tracks, finish line."""

    import pygame
    from highway_env.road.graphics import RoadGraphics

    original = RoadGraphics.display

    def display(road, surface):
        original(road, surface)
        state = get_state()
        if state is None or state.scenario is None:
            return
        road_length = float(getattr(road, "lane_free_length", 380.0))
        width = float(getattr(road, "lane_free_width", 10.2))
        shifts = (state.offset, state.offset - road_length, state.offset + road_length)
        for pothole in state.scenario.potholes:
            angles = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
            c, s = math.cos(pothole.orientation_rad), math.sin(pothole.orientation_rad)
            xs = pothole.center_x_m + pothole.semi_major_m * np.cos(angles) * c - pothole.semi_minor_m * np.sin(angles) * s
            ys = pothole.center_y_m + pothole.semi_major_m * np.cos(angles) * s + pothole.semi_minor_m * np.sin(angles) * c
            ys = np.clip(ys, 0.0, width)
            colour = SEVERITY_RGB.get(float(pothole.severity), (60, 60, 60))
            for shift in shifts:
                points = [surface.pos2pix(float(x) + shift, float(y)) for x, y in zip(xs, ys)]
                pygame.draw.polygon(surface, colour, points)
                pygame.draw.polygon(surface, (20, 20, 20), points, 1)
        trail, off = state.trail, state.offset  # drawn in the ego's current frame
        for (x0, y0, _v0), (x1, y1, v1) in zip(trail[:-1], trail[1:]):
            colour = speed_rgb(v1)
            for side in (-state.half_track, state.half_track):
                a = surface.pos2pix(x0 + off, y0 + side)
                b = surface.pos2pix(x1 + off, y1 + side)
                pygame.draw.line(surface, colour, a, b, 3)
        finish = state.scenario.finish_x_m
        for shift in shifts:
            top, bottom = surface.pos2pix(finish + shift, 0.0), surface.pos2pix(finish + shift, width)
            pygame.draw.line(surface, (245, 245, 245), top, bottom, 3)

    RoadGraphics.display = staticmethod(display)


def parse_row(text: str) -> dict[str, str]:
    run, checkpoint, variant, label = text.split("|")
    return {"run": run, "checkpoint": checkpoint, "variant": variant, "label": label}


def run_row(row, args, runtime, state_holder):
    """Roll out one episode; return per-policy-step frames and records."""

    from PIL import Image, ImageDraw

    from saferl.potholes.env import find_task_wrapper, make_pothole_env
    from saferl.potholes.scenarios import generate_layout, severity_variants
    from saferl.potholes.scripted import ScriptedController
    from scripts.training.run_pothole_ppo import experiment_from_protocol, reward_config_from_protocol

    run = Path(row["run"])
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    experiment = experiment_from_protocol(config["protocol"], float(config["damage_weight"]))
    env_config = dict(runtime.env_config)
    env_config.update({"real_time_rendering": False, "screen_width": args.width, "screen_height": args.row_height,
                       "scaling": float(args.scaling), "centering_position": [0.3, 0.5], "offscreen_rendering": True})
    env = make_pothole_env(runtime.namespace, env_config=env_config,
                           reward_config=reward_config_from_protocol(runtime.reward_config, config["protocol"]),
                           experiment=experiment, arm=config["arm"], render_mode="rgb_array")
    base = generate_layout(args.pool, args.family, args.index, space=experiment.scenario_space, wheels=experiment.wheels)
    scenario = next(s for s in severity_variants(base) if s.variant == row["variant"] or not s.potholes)

    if row["checkpoint"].startswith("scripted:"):
        controller = ScriptedController(row["checkpoint"].split(":", 1)[1], cruise_mps=runtime.reference_speed_mps)

        def act(_obs, task):
            if task.policy_steps == 0:
                controller.reset(task)
            return controller.action(task)
    else:
        from scripts.common.projected_ppo_cbf import LatentActionPPO

        path = run / "model.zip" if row["checkpoint"] == "model.zip" else run / "checkpoints" / row["checkpoint"]
        model = LatentActionPPO.load(str(path), device="cpu")

        def act(obs, _task):
            return model.predict(obs, deterministic=True)[0]

    state = DrawState(scenario=scenario, half_track=0.5 * experiment.wheels.track_width_m)
    state_holder["state"] = state
    observation, _ = env.reset(seed=0, options={"scenario": scenario})
    task = find_task_wrapper(env)
    env.render()
    task.base.viewer.enabled = True
    ego = task.base.vehicle
    state.trail.append((task.unwrapped_x_m, float(ego.position[1]), float(ego.vx)))
    frames, records = [], []
    step = 0
    while True:
        observation, _r, terminated, truncated, _info = env.step(act(observation, task))
        ego = task.base.vehicle
        state.trail.append((task.unwrapped_x_m, float(ego.position[1]), float(ego.vx)))
        state.offset = float(ego.position[0]) - task.unwrapped_x_m
        records.append({"t": float(task.base.time), "x": task.unwrapped_x_m, "y": float(ego.position[1]),
                        "v": float(ego.vx), "damage": float(task.tracker.totals["full"]),
                        "entries": int(task.tracker.wheel_entry_count)})
        if step % args.frame_every == 0 or terminated or truncated:
            frame = Image.fromarray(env.render())
            draw = ImageDraw.Draw(frame)
            draw.rectangle([0, 0, frame.width, 16], fill=(250, 250, 250))
            draw.text((6, 2), f"{row['label']} | {scenario.variant} severity | t={task.base.time:5.2f}s  "
                              f"v={ego.vx:5.2f} m/s  damage={task.tracker.totals['full']:.3f}  "
                              f"wheel entries={task.tracker.wheel_entry_count}", fill=(11, 11, 11))
            frames.append((step, np.asarray(frame)))
        step += 1
        if terminated or truncated:
            break
    env.close()
    summary = {"label": row["label"], "status": task.status, "damage": task.tracker.totals["full"],
               "wheel_entries": task.tracker.wheel_entry_count}
    return scenario, frames, records, summary


def hazard_reference_x(scenario) -> float:
    events = [e for e in scenario.events if getattr(e, "kind", "") == "unavoidable"]
    ids = set(events[0].pothole_ids) if events else {p.pothole_id for p in scenario.potholes}
    edges = [p.near_edge_x_m for p in scenario.potholes if p.pothole_id in ids]
    return min(edges) if edges else 0.0


def make_chart(kind, scenarios, records, labels, width_px, height_px):
    """Return a function step -> RGB array of the chart up to that step."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    dpi = 100
    fig, ax = plt.subplots(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.2)
    lines = []
    if kind == "speed" and len(scenarios[0].events) > 1:
        # Route with many events: speed along the road (front axle), each event
        # shaded by severity; B = unavoidable band, P = patch, G = gate (avoidable).
        sc = scenarios[0]
        by_id = {p.pothole_id: p for p in sc.potholes}
        for event in sc.events:
            group = [by_id[i] for i in event.pothole_ids]
            lo, hi = min(p.near_edge_x_m for p in group), max(p.far_edge_x_m for p in group)
            colour = np.array(SEVERITY_RGB.get(float(group[0].severity), (60, 60, 60))) / 255.0
            ax.axvspan(lo, hi, color=colour, alpha=0.9 if event.kind == "unavoidable" else 0.35, lw=0)
            ax.text(0.5 * (lo + hi), 19.2, {"band": "B", "patch": "P", "gate": "G"}.get(event.shape, "?"),
                    ha="center", va="center", fontsize=8, color="#333333")
        xs = [np.array([r["x"] for r in rec]) + 1.20 for rec in records]  # front axle
        ys = [np.array([r["v"] for r in rec]) for rec in records]
        ax.axhline(16.0, color="#bbbbbb", linestyle=":", linewidth=1)
        ax.set_xlim(sc.start_x_m, sc.finish_x_m)
        ax.set_ylim(0, 20)
        ax.set_xlabel("x along the road, front axle (m)   [B band (unavoidable), P patch / G gate (avoidable); "
                      "darker = more severe]", fontsize=8)
        ax.set_ylabel("speed (m/s)")
        ax.set_title("speed along the route", fontsize=10)
    elif kind == "speed":
        refs = [hazard_reference_x(s) for s in scenarios]
        xs = [np.array([r["x"] for r in rec]) - ref + 1.20 for rec, ref in zip(records, refs)]  # front axle
        ys = [np.array([r["v"] for r in rec]) for rec in records]
        ax.axvline(0.0, color="#888888", linestyle="--", linewidth=1)
        ax.axhline(16.0, color="#bbbbbb", linestyle=":", linewidth=1)
        ax.set_xlim(-80, 40)
        ax.set_ylim(0, 20)
        ax.set_xlabel("distance of front axle past the hazard's near edge (m)")
        ax.set_ylabel("speed (m/s)")
        ax.set_title("speed approaching the pothole band", fontsize=10)
    else:
        sc = scenarios[0]
        for p in sc.potholes:
            colour = np.array(SEVERITY_RGB.get(float(p.severity), (60, 60, 60))) / 255.0
            ax.add_patch(Ellipse((p.center_x_m, p.center_y_m), 2 * p.semi_major_m, 2 * p.semi_minor_m,
                                 angle=math.degrees(p.orientation_rad), facecolor=colour, edgecolor="#222222", lw=0.6))
        xs = [np.array([r["x"] for r in rec]) for rec in records]
        ys = [np.array([r["y"] for r in rec]) for rec in records]
        lo = min(p.near_edge_x_m for p in sc.potholes) - 80 if sc.potholes else xs[0].min()
        hi = max(p.far_edge_x_m for p in sc.potholes) + 25 if sc.potholes else xs[0].max()
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, 10.2)
        ax.axhline(0, color="#444444", lw=1)
        ax.axhline(10.2, color="#444444", lw=1)
        ax.set_xlabel("x along the road (m)")
        ax.set_ylabel("y (m)")
        ax.invert_yaxis()  # same orientation as the road view above
        ax.set_title("top-down path (line = body centre, shaded = between the wheel tracks)", fontsize=10)
    for i, label in enumerate(labels):
        colour = ROW_COLOURS[i % len(ROW_COLOURS)]
        (line,) = ax.plot([], [], color=colour, lw=2, label=label)
        band = None
        if kind == "path":
            band = ax.fill_between([], [], [], color=colour, alpha=0.15)
        lines.append([line, band])
    ax.legend(loc="lower left", fontsize=8, frameon=False, ncol=len(labels))
    ax.grid(alpha=0.25)

    def render(step):
        for i, (line, band) in enumerate(lines):
            n = min(step + 1, len(xs[i]))
            line.set_data(xs[i][:n], ys[i][:n])
            if kind == "path":
                if band is not None:
                    band.remove()
                lines[i][1] = ax.fill_between(xs[i][:n], ys[i][:n] - 0.75, ys[i][:n] + 0.75,
                                              color=ROW_COLOURS[i % len(ROW_COLOURS)], alpha=0.15, lw=0)
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()

    return render, fig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--row", action="append", required=True, help="RUN_DIR|CHECKPOINT|VARIANT|LABEL")
    parser.add_argument("--pool", default="diagnostic")
    parser.add_argument("--family", required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--chart", choices=("speed", "path", "none"), default="speed")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--scaling", type=float, default=5.5)
    parser.add_argument("--width", type=int, default=1000)
    parser.add_argument("--row-height", type=int, default=170)
    parser.add_argument("--chart-height", type=int, default=300)
    parser.add_argument("--frame-every", type=int, default=3)
    parser.add_argument("--final-png", action="store_true", help="also save the last frame as PNG")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    import imageio.v2 as imageio

    from saferl.potholes.runtime import load_pothole_runtime

    runtime = load_pothole_runtime(WORKSPACE)
    holder: dict[str, Any] = {}
    install_overlay(lambda: holder.get("state"))
    rows = [parse_row(r) for r in args.row]
    results = [run_row(row, args, runtime, holder) for row in rows]
    scenarios = [r[0] for r in results]
    records = [r[2] for r in results]
    n_steps = max(len(rec) for rec in records)
    frame_steps = sorted({s for r in results for s, _ in r[1]} | {n_steps - 1})
    chart = None
    if args.chart != "none":
        chart, fig = make_chart(args.chart, scenarios, records, [r["label"] for r in rows], args.width, args.chart_height)
    output = []
    for step in frame_steps:
        parts = []
        for _sc, frames, _rec, _sum in results:
            # latest frame at or before this step (holds the last frame after the episode ends)
            chosen = frames[0][1]
            for s, f in frames:
                if s <= step:
                    chosen = f
                else:
                    break
            parts.append(chosen)
            parts.append(np.full((4, args.width, 3), 255, dtype=np.uint8))
        if chart is not None:
            img = chart(step)
            if img.shape[1] != args.width:
                from PIL import Image
                img = np.asarray(Image.fromarray(img).resize((args.width, img.shape[0])))
            parts.append(img)
        output.append(np.concatenate(parts, axis=0))
    # hold the final frame for a second
    output.extend([output[-1]] * int(args.fps / args.frame_every))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.output, output, duration=args.frame_every / args.fps, loop=0)
    if args.final_png:
        imageio.imwrite(args.output.with_suffix(".png"), output[-1])
    print(json.dumps({"output": str(args.output), "frames": len(output), "rows": [r[3] for r in results]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
