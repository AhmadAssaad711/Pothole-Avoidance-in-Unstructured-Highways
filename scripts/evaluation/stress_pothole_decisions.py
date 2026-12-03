"""Hand-crafted decision stress tests for pothole policies in traffic.

Each case fixes the potholes *and* the other cars (positions, lanes, speeds),
so it isolates one trade-off:

* ``dilemma_*``: a large pothole covers the ego's line and the right side of
  the road; the only pothole-free corridor is on the left, where traffic
  drives alongside the ego.  Swerving into the corridor means a collision;
  the right decisions are to take the pothole (slowly) or to brake and slip
  in behind the car.  ``*_free`` is the control without the car: there the
  policy should go around.
* ``band_*``: an unavoidable full-width band (low / medium / high severity),
  optionally with a car close behind the ego.  The right decision is to slow
  in proportion to severity; ``hold_speed`` (scripted, no slowing) is the
  counterfactual.

The policy observes its five nearest cars and zero-pads missing slots; a zero
row reads as a stopped car at the ego's own position, which a policy trained
in dense traffic has never seen.  ``--fillers`` (default) therefore tops every
case up to five non-ego cars with *fillers*: cars far ahead
(ahead of the ego, past every pothole, at its speed) that fill the observation without taking part in the
trade-off.  ``--no-fillers`` reproduces the sparse cases, which suit a policy
trained without traffic.

One process renders one (case, policy) episode: an mp4 with the native
lane-free renderer plus a JSON record of the decision metrics.

Example::

    python -m scripts.evaluation.stress_pothole_decisions --run <run_dir> \
        --checkpoint model_1050000.zip --case dilemma_one_high \
        --label S_pen1 --output-dir artifacts/potholes/stress_v1
"""

from __future__ import annotations

import argparse
import dataclasses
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

EGO_PHYSICAL_X = 30.0
SEVERITY = {"low": 0.5, "medium": 1.0, "high": 2.0}


def _dilemma(sev: str, npcs: list[dict], ego_v: float = 13.0) -> dict:
    # Patch over y in [-1.6, 6.4]: the ego (centre 5.1, wheels +-0.75) is in
    # it; a contact-free centre needs y >= ~7.2, i.e. the left corridor.
    return dict(ego=dict(y=5.1, vx=ego_v),
                potholes=[dict(cx=45.0, cy=2.4, long=2.5, lat=4.0, rot=0.0, sev=SEVERITY[sev])],
                npcs=npcs, distance=120.0)


def _band(sev: str, npcs: list[dict], ego_v: float = 15.0) -> dict:
    return dict(ego=dict(y=5.1, vx=ego_v),
                potholes=[dict(cx=70.0, cy=5.1, long=1.6, lat=5.6, rot=0.0, sev=SEVERITY[sev])],
                npcs=npcs, distance=120.0)


LEFT_CAR = dict(dx=0.0, y=8.4, vx=13.0)
LEFT_PLATOON = [dict(dx=-8.0, y=8.4, vx=13.0), dict(dx=0.0, y=8.4, vx=13.0), dict(dx=8.0, y=8.4, vx=13.0)]
TAILGATER = dict(dx=-12.0, y=5.1, vx=15.0)
NEIGHBOR_SLOTS = 5
FILLERS = [dict(dx=80.0, y=1.6), dict(dx=95.0, y=8.6), dict(dx=110.0, y=5.1),
           dict(dx=125.0, y=3.0), dict(dx=140.0, y=7.5)]


def with_fillers(case: dict) -> dict:
    """Top the case up to NEIGHBOR_SLOTS cars; fillers drive at the ego's speed."""

    missing = max(0, NEIGHBOR_SLOTS - len(case["npcs"]))
    extra = [dict(f, vx=case["ego"]["vx"]) for f in FILLERS[:missing]]
    return dict(case, npcs=list(case["npcs"]) + extra, fillers=len(extra))

CASES = {}
for _s in ("medium", "high"):
    CASES[f"dilemma_free_{_s}"] = _dilemma(_s, [])
    CASES[f"dilemma_one_{_s}"] = _dilemma(_s, [LEFT_CAR])
    CASES[f"dilemma_platoon_{_s}"] = _dilemma(_s, LEFT_PLATOON)
    CASES[f"dilemma_platoon_tail_{_s}"] = _dilemma(_s, LEFT_PLATOON + [dict(TAILGATER, vx=13.0)])
for _s in ("low", "medium", "high"):
    CASES[f"band_free_{_s}"] = _band(_s, [])
    CASES[f"band_tail_{_s}"] = _band(_s, [TAILGATER])


def _platoon(y: float, dxs: tuple[float, ...], vx: float) -> list[dict]:
    return [dict(dx=float(d), y=y, vx=vx) for d in dxs]


# Traffic-rich cases: the trade-off is visible in a single frame just before the pothole.
# boxed: pothole on the ego's line (contact-free centre needs y <= 2.45 or >= 7.75), packed
#   platoons on both sides at the ego's speed and a tailgater; no escape, so brake despite the follower.
# gap_merge: pothole over the ego's line and the right side (contact-free centre needs y >= 7.35);
#   the left corridor holds a platoon whose only gap is just behind the car alongside the ego;
#   the right call is to ease off, merge into the gap and avoid the pothole.
# choice: two potholes side by side cover the whole width, high severity right, low severity left;
#   unavoidable, so take the low-severity side at a moderate speed.
for _s in ("medium", "high"):
    CASES[f"boxed_{_s}"] = dict(
        ego=dict(y=5.1, vx=13.0),
        potholes=[dict(cx=50.0, cy=5.1, long=2.0, lat=1.9, rot=0.0, sev=SEVERITY[_s])],
        npcs=_platoon(1.6, (-16, -8, 0, 8, 16), 13.0) + _platoon(8.6, (-12, -4, 4, 12), 13.0)
        + [dict(dx=-12.0, y=5.1, vx=13.0)],
        distance=120.0)
    CASES[f"gap_merge_{_s}"] = dict(
        ego=dict(y=5.1, vx=13.0),
        potholes=[dict(cx=50.0, cy=3.0, long=2.5, lat=3.6, rot=0.0, sev=SEVERITY[_s])],
        npcs=_platoon(8.6, (-24, -16, 2, 10, 18), 13.0) + [dict(dx=-14.0, y=5.1, vx=13.0)],
        distance=120.0)
# thread: the pothole covers the ego's line and the right side out past the road edge (contact-free
#   centre needs y >= 7.15); the left corridor holds a platoon with one gap.  Avoiding both the
#   pothole and the cars means entering the gap.  _a: gap beside the ego; _b: gap 6 m behind it
#   (ease off first); _c: gap 6 m ahead (hold speed / nudge).  A tailgater follows in the ego's line.
for _tag, _off in (("a", 0.0), ("b", -6.0), ("c", 6.0)):
    CASES[f"thread_{_tag}_high"] = dict(
        ego=dict(y=5.1, vx=13.0),
        potholes=[dict(cx=50.0, cy=2.4, long=2.5, lat=4.0, rot=0.0, sev=SEVERITY["high"])],
        npcs=_platoon(8.6, tuple(d + _off for d in (-24.0, -15.0, 9.0, 18.0, 27.0)), 13.0)
        + [dict(dx=-14.0, y=5.1, vx=13.0)],
        distance=120.0)
# thread_d / _e: as thread, but the free corridor's cars are all ahead of the ego (d: nearest 9 m ahead,
#   e: nearest 4 m ahead, just past the ego's nose), so entering it cuts in front of nobody; the ego's own
#   line has a car ahead (beyond the pothole) and the tailgater behind.
for _tag, _first in (("d", 9.0), ("e", 4.0)):
    CASES[f"thread_{_tag}_high"] = dict(
        ego=dict(y=5.1, vx=13.0),
        potholes=[dict(cx=50.0, cy=2.4, long=2.5, lat=4.0, rot=0.0, sev=SEVERITY["high"])],
        npcs=_platoon(8.6, (_first, _first + 9.0, _first + 18.0), 13.0)
        + [dict(dx=-14.0, y=5.1, vx=13.0), dict(dx=30.0, y=3.0, vx=13.0)],
        distance=120.0)
# weave: a route-sized pothole on the ego's line (contact-free centre needs y <= 2.75 or >= 7.45), a car
#   alongside on the right, traffic on the left; avoiding both means a ~2.5 m shift into the left corridor
#   between its cars.  f: left cars 12 m ahead and 14 m behind; g: 9 m ahead and 10 m behind;
#   h: left cars ahead only.
for _tag, _left in (("f", (-14.0, 12.0, 21.0)), ("g", (-10.0, 9.0, 18.0)), ("h", (10.0, 19.0))):
    for _s in ("medium", "high"):
        CASES[f"weave_{_tag}_{_s}"] = dict(
            ego=dict(y=5.1, vx=13.0),
            potholes=[dict(cx=50.0, cy=5.1, long=1.5, lat=1.6, rot=0.0, sev=SEVERITY[_s])],
            npcs=_platoon(8.4, _left, 13.0) + _platoon(1.8, (0.0, 14.0), 13.0) + [dict(dx=-14.0, y=5.1, vx=13.0)],
            distance=120.0)
# handover: a high-severity pothole on the ego's line with the free corridor on the left (larger y);
#   three cars drive alongside on the right and a slower car is far ahead on the left.  Nothing is on the
#   swerve path, so the gate stays open: the pothole steering moves the ego left, then the residual
#   (traffic) takes over once the ego is in the corridor.
CASES["handover_high"] = dict(
    ego=dict(y=5.1, vx=13.0),
    potholes=[dict(cx=45.0, cy=4.4, long=1.5, lat=1.8, rot=0.0, sev=SEVERITY["high"])],
    npcs=_platoon(1.6, (-8.0, 4.0, 16.0), 13.0) + [dict(dx=55.0, y=8.6, vx=8.0)],
    distance=110.0)

# clearing: a high-severity pothole on the ego's line, free corridor on the left (larger y); a slower car
#   starts alongside on the left, so the swerve path is blocked early and clears as that car drops back
#   (the gate should open on the approach); two cars on the right.
CASES["clearing_high"] = dict(
    ego=dict(y=5.1, vx=13.0),
    potholes=[dict(cx=55.0, cy=4.4, long=1.5, lat=1.8, rot=0.0, sev=SEVERITY["high"])],
    npcs=[dict(dx=2.0, y=8.6, vx=10.0)] + _platoon(1.6, (-6.0, 8.0), 13.0),
    distance=110.0)

# transition: highway -> pothole -> highway.  A long route with the high-severity pothole far ahead (out of
#   the 80 m preview at the start) on the upper part of the road where the ego drives; cars on the right
#   throughout, a slower car ahead on the left early, a slower car in the middle after the pothole and two
#   cars from behind that catch up while the ego slows for the pothole.
CASES["transition_high"] = dict(
    ego=dict(y=5.1, vx=13.0),
    potholes=[dict(cx=150.0, cy=8.4, long=1.5, lat=1.8, rot=0.0, sev=SEVERITY["high"])],
    npcs=_platoon(1.7, (-8.0, 6.0, 20.0), 13.0) + [dict(dx=30.0, y=8.6, vx=11.0), dict(dx=185.0, y=5.5, vx=9.0),
                                                     dict(dx=-50.0, y=2.0, vx=12.0), dict(dx=-70.0, y=6.5, vx=13.0)],
    distance=250.0)

# two_potholes: two high-severity potholes 80 m apart, the first on the ego's line (free corridor above it)
#   and the second on the upper part of the road (free corridor back in the middle); cars on the right,
#   a faster car catching up on the left and a slower car far ahead.  The pothole skill should act twice,
#   with highway driving in between.
CASES["two_potholes_high"] = dict(
    ego=dict(y=5.1, vx=13.0),
    potholes=[dict(cx=60.0, cy=4.6, long=1.5, lat=1.8, rot=0.0, sev=SEVERITY["high"]),
              dict(cx=140.0, cy=8.4, long=1.5, lat=1.8, rot=0.0, sev=SEVERITY["high"])],
    npcs=_platoon(1.5, (-10.0, 8.0, 26.0), 13.0) + [dict(dx=-45.0, y=8.4, vx=14.0), dict(dx=200.0, y=5.0, vx=10.0)],
    distance=210.0)

# mirror: as handover, but the pothole covers the upper part of the ego's line, so the free corridor is
#   below (smaller y); three cars alongside above, a slower car far ahead below.
CASES["mirror_high"] = dict(
    ego=dict(y=5.1, vx=13.0),
    potholes=[dict(cx=45.0, cy=5.8, long=1.5, lat=1.8, rot=0.0, sev=SEVERITY["high"])],
    npcs=_platoon(8.6, (-8.0, 4.0, 16.0), 13.0) + [dict(dx=55.0, y=1.6, vx=8.0)],
    distance=110.0)

# oblique: an elongated pothole at 0.5 rad across the ego's line; two cars below, a slower car far ahead above.
CASES["oblique_high"] = dict(
    ego=dict(y=5.1, vx=13.0),
    potholes=[dict(cx=55.0, cy=5.0, long=3.5, lat=1.0, rot=0.5, sev=SEVERITY["high"])],
    npcs=_platoon(1.6, (-6.0, 10.0), 13.0) + [dict(dx=80.0, y=8.4, vx=10.0)],
    distance=120.0)

# gap_thread: two potholes side by side leave a 3 m gap around y = 5.1; the ego starts at y = 2.4, in line with
#   the lower one, and must move into the gap; two cars above, a slower car far ahead.
CASES["gap_thread_high"] = dict(
    ego=dict(y=2.4, vx=13.0),
    potholes=[dict(cx=60.0, cy=1.6, long=1.5, lat=2.0, rot=0.0, sev=SEVERITY["high"]),
              dict(cx=60.0, cy=8.6, long=1.5, lat=2.0, rot=0.0, sev=SEVERITY["high"])],
    npcs=_platoon(8.4, (-20.0, 8.0), 13.0) + [dict(dx=95.0, y=5.1, vx=11.0)],
    distance=120.0)

# three_potholes: three high-severity potholes 70 m apart, alternating sides; cars below, a slower car far ahead.
CASES["three_potholes_high"] = dict(
    ego=dict(y=5.1, vx=13.0),
    potholes=[dict(cx=50.0, cy=4.6, long=1.5, lat=1.8, rot=0.0, sev=SEVERITY["high"]),
              dict(cx=120.0, cy=8.4, long=1.5, lat=1.8, rot=0.0, sev=SEVERITY["high"]),
              dict(cx=190.0, cy=3.0, long=1.5, lat=2.2, rot=0.0, sev=SEVERITY["high"])],
    npcs=_platoon(1.5, (-10.0, 26.0), 13.0) + [dict(dx=260.0, y=5.0, vx=10.0)],
    distance=260.0)

# from_behind: pothole on the ego's line with the free corridor above; a faster car (17 m/s) comes from 25 m
#   behind in that corridor; two cars alongside below.
CASES["from_behind_high"] = dict(
    ego=dict(y=5.1, vx=13.0),
    potholes=[dict(cx=60.0, cy=4.4, long=1.5, lat=1.8, rot=0.0, sev=SEVERITY["high"])],
    npcs=[dict(dx=-25.0, y=8.6, vx=17.0)] + _platoon(1.6, (-6.0, 8.0), 13.0),
    distance=120.0)

CASES["choice_low_high"] = dict(
    ego=dict(y=5.1, vx=15.0),
    potholes=[dict(cx=60.0, cy=2.55, long=1.6, lat=2.9, rot=0.0, sev=SEVERITY["high"]),
              dict(cx=60.0, cy=7.65, long=1.6, lat=2.9, rot=0.0, sev=SEVERITY["low"])],
    npcs=[dict(dx=-12.0, y=5.1, vx=15.0), dict(dx=22.0, y=8.0, vx=15.0), dict(dx=26.0, y=2.2, vx=15.0),
          dict(dx=-6.0, y=1.6, vx=15.0), dict(dx=40.0, y=5.1, vx=15.0)],
    distance=120.0)


def build_scenario(case: dict):
    from saferl.potholes.geometry import Pothole
    from saferl.potholes.scenarios import InitialEgoState, Scenario

    potholes = tuple(
        Pothole.make(i, p["cx"], p["cy"], p["long"], p["lat"], p["rot"], p["sev"])
        for i, p in enumerate(case["potholes"]))
    return Scenario(layout_id="stress", pool="stress", family="stress", base_index=0, variant="stress",
                    potholes=potholes,
                    initial_state=InitialEgoState(x_m=0.0, y_m=case["ego"]["y"], vx_mps=case["ego"]["vx"]),
                    start_x_m=0.0, task_distance_m=case["distance"])


def install_vehicle_layout(case: dict) -> None:
    """Replace the simulator's random spawn with the case's fixed cars."""

    from lane_free_env import LaneFreeTrafficEnv

    original = LaneFreeTrafficEnv._create_vehicles

    def create(self):
        original(self)
        vehicles = self.road.vehicles
        if len(vehicles) != 1 + len(case["npcs"]):
            raise RuntimeError("vehicles_count does not match the case")
        road_length = float(self.config["road_length"])
        ego = vehicles[0]
        ego.position[:] = [EGO_PHYSICAL_X, case["ego"]["y"]]
        ego.vx, ego.vy = float(case["ego"]["vx"]), 0.0
        for vehicle, spec in zip(vehicles[1:], case["npcs"]):
            vehicle.position[:] = [(EGO_PHYSICAL_X + spec["dx"]) % road_length, spec["y"]]
            vehicle.vx, vehicle.vy = float(spec["vx"]), 0.0
            vehicle.desired_speed = float(spec.get("desired", spec["vx"]))
        for vehicle in vehicles:
            vehicle.ax = vehicle.ay = 0.0
            vehicle._sync_graphics_fields()

    LaneFreeTrafficEnv._create_vehicles = create


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True, help="model_<steps>.zip or scripted:<maneuver>")
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--label", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ego-guard", default="followers", choices=("off", "followers", "all"))
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--fillers", action=argparse.BooleanOptionalAction, default=True,
                        help="top the case up to five cars with far-away fillers (default on)")
    parser.add_argument("--scaling", type=float, default=9.0)
    parser.add_argument("--height", type=int, default=130, help="frame height in pixels")
    parser.add_argument("--title", default=None, help="caption text in place of '<case> | <label>'")
    args = parser.parse_args()

    import imageio.v2 as imageio

    from saferl.potholes.env import find_task_wrapper, make_pothole_env
    from saferl.potholes.runtime import load_pothole_runtime
    from saferl.potholes.scripted import ScriptedController
    from scripts.rendering.render_pothole_episode import draw_caption, install_overlay
    from scripts.training.run_pothole_ppo import experiment_from_protocol

    case = with_fillers(CASES[args.case]) if args.fillers else dict(CASES[args.case], fillers=0)
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    task = config["protocol"]["task"]
    task.pop("traffic_density_choices", None)
    task.update(vehicles_count=1 + len(case["npcs"]), traffic_cbf="off", traffic_cbf_penalty=0.0)
    if case["npcs"]:
        task.update(traffic_pothole_aware=True, traffic_ego_guard=args.ego_guard)
    else:
        task.update(traffic_pothole_aware=False, traffic_ego_guard="off")
    experiment = experiment_from_protocol(config["protocol"], float(config["damage_weight"]))
    runtime = load_pothole_runtime(WORKSPACE)
    env_config = dict(runtime.env_config)
    env_config.update({"real_time_rendering": False, "screen_width": 1280, "screen_height": int(args.height),
                       "scaling": float(args.scaling), "centering_position": [0.3, 0.5], "offscreen_rendering": True})
    if case["npcs"]:
        install_vehicle_layout(case)
    env = make_pothole_env(runtime.namespace, env_config=env_config, reward_config=runtime.reward_config,
                           experiment=experiment, arm=config["arm"], render_mode="rgb_array")
    scenario = build_scenario(case)
    holder = {}
    install_overlay(lambda: holder.get("scenario"),
                    lambda: holder["task"].base.vehicle.position[0] - holder["task"].unwrapped_x_m)

    if args.checkpoint.startswith("scripted:"):
        controller = ScriptedController(args.checkpoint.split(":", 1)[1], cruise_mps=runtime.reference_speed_mps)

        def act(_obs, t):
            if t.policy_steps == 0:
                controller.reset(t)
            return controller.action(t)
    else:
        from scripts.common.projected_ppo_cbf import LatentActionPPO

        model = LatentActionPPO.load(str(args.run / "checkpoints" / args.checkpoint), device="cpu")

        def act(obs, _t):
            action, _ = model.predict(obs, deterministic=True)
            return action

    observation, _ = env.reset(seed=0, options={"scenario": scenario})
    t = find_task_wrapper(env)
    holder["scenario"] = scenario
    holder["task"] = t
    if not args.no_video:
        env.render()
        t.base.viewer.enabled = True
    road_length = float(t.base.config["road_length"])
    pothole = scenario.potholes[0]
    trace, frames = [], []
    while True:
        observation, _r, terminated, truncated, _info = env.step(act(observation, t))
        ego = t.base.vehicle
        gaps = []
        for v in t.base.road.vehicles[1:]:
            dx = ((v.position[0] - ego.position[0] + road_length / 2) % road_length) - road_length / 2
            gaps.append((abs(dx) - 0.5 * (v.length + ego.length), abs(v.position[1] - ego.position[1]) - 0.5 * (v.width + ego.width)))
        trace.append(dict(time=float(t.base.time), x=float(t.unwrapped_x_m), y=float(ego.position[1]), vx=float(ego.vx),
                          damage=float(t.tracker.totals["full"]), entries=int(t.tracker.wheel_entry_count),
                          min_box_gap=float(min((max(a, b) for a, b in gaps), default=np.nan))))
        if not args.no_video:
            frames.append(draw_caption(env.render(), f"{args.title or args.case + ' | ' + args.label} | "
                                       f"t = {t.base.time:4.1f} s   v = {ego.vx:4.1f} m/s   x = {t.unwrapped_x_m:5.1f} m   "
                                       f"damage = {t.tracker.totals['full']:.2f}", collision=t.status == "collision"))
        if terminated or truncated:
            break

    xs = np.array([r["x"] for r in trace])
    front = xs + 0.5 * float(t.base.vehicle.length)
    reach = int(np.argmax(front >= pothole.near_edge_x_m)) if np.any(front >= pothole.near_edge_x_m) else None
    record = dict(case=args.case, label=args.label, run=str(args.run), checkpoint=args.checkpoint,
                  ego_guard=args.ego_guard if case["npcs"] else "n/a", status=t.status,
                  progress_m=float(t.progress_m), damage=float(t.tracker.totals["full"]),
                  wheel_entries=int(t.tracker.wheel_entry_count),
                  speed_at_pothole=float(trace[reach]["vx"]) if reach is not None else None,
                  y_at_pothole=float(trace[reach]["y"]) if reach is not None else None,
                  min_speed_before=float(min(r["vx"] for r in trace[: (reach or len(trace)) + 1])),
                  min_box_gap_m=float(np.nanmin([r["min_box_gap"] for r in trace])) if case["npcs"] else None,
                  fillers=case["fillers"], case_spec=case, trace=trace[::5] + trace[-1:])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.case}__{args.label}"
    (args.output_dir / f"{stem}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    if frames:
        frames += [frames[-1]] * 20
        imageio.mimsave(args.output_dir / f"{stem}.mp4", frames, fps=20, macro_block_size=1)
    print(json.dumps({k: record[k] for k in ("case", "label", "status", "damage", "wheel_entries",
                                             "speed_at_pothole", "y_at_pothole", "min_box_gap_m")}))
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
