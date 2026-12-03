"""Render one pothole-study episode with the native lane-free renderer.

The road, ego and traffic are drawn by the ``lane-free-v0`` renderer.  This
script adds an overlay for the scenario's pothole ellipses (shaded by
severity), the finish line, the periodic copies of the ring road and a short
caption, and writes a GIF or mp4.  Frames are flipped so that larger lateral
positions are up, as in the analysis figures.  Bounded: one episode, explicit
output.

Example::

    python -m scripts.rendering.render_pothole_episode \
        --run artifacts/potholes/pilot_v5/run_full_l240_b500_g0.98 --checkpoint model_0160000.zip \
        --pool validation --family forced_contact --index 0 --variant high \
        --output artifacts/potholes/renders/forced_high_pilot.gif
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

SEVERITY_RGB = {0.5: (134, 182, 239), 1.0: (42, 120, 214), 2.0: (16, 66, 129)}
CAPTION_PX = 17  # caption font size (pixels); the caption bar is CAPTION_PX + 8 high


def draw_caption(rgb, text: str, collision: bool = False, y_up: bool = True):
    """Return the frame with a caption bar on top (and a red COLLISION bar at the bottom if collided).

    The simulator draws larger lateral positions lower on screen; ``y_up`` flips the frame so that they are
    higher, matching the lateral axis of the figures (the camera is centred on the road, so the road stays put).
    """

    from PIL import Image, ImageDraw, ImageFont

    frame = Image.fromarray(np.ascontiguousarray(rgb[::-1]) if y_up else rgb)
    font = ImageFont.load_default(size=CAPTION_PX)
    draw = ImageDraw.Draw(frame)
    bar = CAPTION_PX + 8
    draw.rectangle([0, 0, frame.width, bar], fill=(250, 250, 250))
    draw.text((8, 3), text, fill=(11, 11, 11), font=font)
    if collision:
        draw.rectangle([0, frame.height - bar, frame.width, frame.height], fill=(200, 30, 30))
        draw.text((8, frame.height - bar + 3), "COLLISION", fill=(255, 255, 255), font=font)
    return np.asarray(frame)


def install_overlay(get_scene, get_offset=None, caption_bar_px: int = CAPTION_PX + 8):
    """Wrap the lane-free road drawing so potholes appear under the vehicles.

    Potholes live in unwrapped route coordinates.  With traffic the ego keeps its spawn position, so the
    simulator frame is the route frame shifted by ``get_offset()`` (ego simulator x minus ego route x);
    potholes and the finish line are drawn at route x + offset (modulo the ring).

    The road is a ring of length L, but the native renderer draws only x in [0, L], so near the wrap the
    camera showed bare background and lost the cars on the other side.  The overlay also draws the road
    and every vehicle at x - L and x + L, so the view is continuous across the wrap.  The camera follows
    the ego along the road but stays centred on the road laterally, so the road does not move in the frame;
    the road is centred in the part of the frame below the caption bar (``draw_caption`` flips frames y-up).
    """

    import copy

    import pygame
    from highway_env.envs.common.graphics import EnvViewer
    from highway_env.road.graphics import RoadGraphics, VehicleGraphics

    original = RoadGraphics.display
    original_traffic = RoadGraphics.display_traffic
    original_window = EnvViewer.window_position

    def window_position(viewer):
        position = np.array(original_window(viewer), dtype=float)
        road = getattr(viewer.env, "road", None)
        if road is not None and getattr(road, "lane_free", False):
            scaling = float(viewer.env.config.get("scaling", 5.5))
            position[1] = 0.5 * float(getattr(road, "lane_free_width", 10.2)) + 0.5 * caption_bar_px / scaling
        return position

    def display(road, surface):
        original(road, surface)
        road_length = float(getattr(road, "lane_free_length", 380.0))
        width = float(getattr(road, "lane_free_width", 10.2))
        if getattr(road, "lane_free", False):
            for shift in (-road_length, road_length):  # periodic copies of the asphalt and its edges
                left, top = surface.pos2pix(shift, 0.0)
                rect = pygame.Rect(left, top, max(1, surface.pix(road_length)), max(1, surface.pix(width)))
                pygame.draw.rect(surface, (70, 70, 70), rect)
                pygame.draw.line(surface, (245, 245, 245), rect.topleft, rect.topright, 2)
                pygame.draw.line(surface, (245, 245, 245), rect.bottomleft, rect.bottomright, 2)
        scene = get_scene()
        if scene is None:
            return
        offset = float(get_offset()) % road_length if get_offset is not None else 0.0
        shifts = tuple(offset + k * road_length for k in (-2, -1, 0, 1))
        for pothole in scene.potholes:
            angles = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
            c, s = math.cos(pothole.orientation_rad), math.sin(pothole.orientation_rad)
            xs = pothole.center_x_m + pothole.semi_major_m * np.cos(angles) * c - pothole.semi_minor_m * np.sin(angles) * s
            ys = pothole.center_y_m + pothole.semi_major_m * np.cos(angles) * s + pothole.semi_minor_m * np.sin(angles) * c
            ys = np.clip(ys, 0.0, width)
            colour = SEVERITY_RGB.get(float(pothole.severity), (60, 60, 60))
            for shift in shifts:  # periodic road copies
                points = [surface.pos2pix(float(x) + shift, float(y)) for x, y in zip(xs, ys)]
                pygame.draw.polygon(surface, colour, points)
                pygame.draw.polygon(surface, (20, 20, 20), points, 1)
        finish = scene.finish_x_m
        for shift in shifts:
            top, bottom = surface.pos2pix(finish + shift, 0.0), surface.pos2pix(finish + shift, width)
            pygame.draw.line(surface, (245, 245, 245), top, bottom, 3)

    def display_traffic(road, surface, simulation_frequency=15, offscreen=False):
        original_traffic(road, surface, simulation_frequency=simulation_frequency, offscreen=offscreen)
        if not getattr(road, "lane_free", False):
            return
        road_length = float(getattr(road, "lane_free_length", 380.0))
        for vehicle in road.vehicles:
            for shift in (-road_length, road_length):  # the same vehicle on the periodic road copies
                ghost = copy.copy(vehicle)
                ghost.position = np.array(vehicle.position, dtype=float) + np.array([shift, 0.0])
                VehicleGraphics.display(ghost, surface, offscreen=offscreen)

    RoadGraphics.display = staticmethod(display)
    RoadGraphics.display_traffic = staticmethod(display_traffic)
    EnvViewer.window_position = window_position


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="run directory (for config and policy)")
    parser.add_argument("--checkpoint", default="model.zip", help="checkpoint file name, or 'scripted:<maneuver>'")
    parser.add_argument("--pool", default="validation")
    parser.add_argument("--family", default="forced_contact")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--variant", default="high", choices=("low", "medium", "high", "mixed", "none"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--scaling", type=float, default=5.5, help="pixels per metre (canonical 5.5)")
    parser.add_argument("--height", type=int, default=110, help="frame height in pixels")
    parser.add_argument("--frame-every", type=int, default=2, help="keep every n-th policy step")
    parser.add_argument("--task-override", default=None, help="JSON object of task fields (e.g. traffic settings)")
    parser.add_argument("--seed", type=int, default=0, help="episode seed (traffic draw)")
    parser.add_argument("--label", default=None, help="caption label for the policy")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    import imageio.v2 as imageio

    from saferl.potholes.env import find_task_wrapper, make_pothole_env
    from saferl.potholes.runtime import load_pothole_runtime
    from saferl.potholes.scenarios import generate_layout, severity_variants
    from saferl.potholes.scripted import ScriptedController
    from scripts.training.run_pothole_ppo import experiment_from_protocol

    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    if args.task_override:
        config["protocol"]["task"].update(json.loads(args.task_override))
    experiment = experiment_from_protocol(config["protocol"], float(config["damage_weight"]))
    runtime = load_pothole_runtime(WORKSPACE)
    env_config = dict(runtime.env_config)
    env_config.update({"real_time_rendering": False, "screen_width": 1280, "screen_height": int(args.height),
                       "scaling": float(args.scaling), "centering_position": [0.3, 0.5], "offscreen_rendering": True})
    env = make_pothole_env(runtime.namespace, env_config=env_config, reward_config=runtime.reward_config,
                           experiment=experiment, arm=config["arm"], render_mode="rgb_array")
    base_layout = generate_layout(args.pool, args.family, args.index,
                                  space=experiment.scenario_space, wheels=experiment.wheels)
    scenario = next(s for s in severity_variants(base_layout) if s.variant == args.variant or not s.potholes)
    task_holder = {}
    install_overlay(lambda: task_holder.get("scenario"),
                    lambda: task_holder["task"].base.vehicle.position[0] - task_holder["task"].unwrapped_x_m)

    if args.checkpoint.startswith("scripted:"):
        controller = ScriptedController(args.checkpoint.split(":", 1)[1], cruise_mps=runtime.reference_speed_mps)
        policy_label = f"scripted {controller.maneuver}"

        def act(_obs, task):
            if task.policy_steps == 0:
                controller.reset(task)
            return controller.action(task)
    else:
        from scripts.common.projected_ppo_cbf import LatentActionPPO

        model = LatentActionPPO.load(str(args.run / "checkpoints" / args.checkpoint)
                                     if args.checkpoint != "model.zip" else str(args.run / "model.zip"), device="cpu")
        policy_label = args.label or f"{config['arm']} PPO ({args.run.name}/{args.checkpoint})"

        def act(obs, _task):
            action, _ = model.predict(obs, deterministic=True)
            return action

    observation, _info = env.reset(seed=args.seed, options={"scenario": scenario})
    task = find_task_wrapper(env)
    task_holder["scenario"] = scenario
    task_holder["task"] = task
    # highway-env disables its viewer under SDL_VIDEODRIVER=dummy even when it
    # draws offscreen; drawing onto the offscreen surface needs no display.
    env.render()
    task.base.viewer.enabled = True
    frames = []
    step = 0
    while True:
        observation, _r, terminated, truncated, info = env.step(act(observation, task))
        if step % args.frame_every == 0 or terminated or truncated:
            ego = task.base.vehicle
            frames.append(draw_caption(env.render(), f"{policy_label} | {scenario.variant} severity | "
                                       f"t = {task.base.time:4.1f} s   v = {ego.vx:4.1f} m/s   "
                                       f"progress = {task.progress_m:5.1f} m   damage = {task.tracker.totals['full']:.2f}",
                                       collision=task.status == "collision"))
        step += 1
        if terminated or truncated:
            break
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".mp4":
        frames += [frames[-1]] * int(args.fps / args.frame_every)  # hold the last frame ~1 s
        imageio.mimsave(args.output, frames, fps=args.fps / args.frame_every, macro_block_size=1)
    else:
        imageio.mimsave(args.output, frames, duration=1.0 / args.fps * args.frame_every, loop=0)
    print(json.dumps({"output": str(args.output), "frames": len(frames), "status": task.status,
                      "modeled_damage": task.tracker.totals["full"]}))
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
