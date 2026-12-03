"""Highway + potholes example: simulator screenshot (wheel tracks coloured by speed) above the ego
speed over the same stretch of road, proposed policy on a held-out test route with 28 vehicles.

    python -m scripts.figures.fig_traffic_route scan            # rank moments, writes a CSV
    python -m scripts.figures.fig_traffic_route render --index I --snap-x X [--tag name]

Scenarios and episode seeds are those of the test evaluation (scenario_manifest.json order,
seed = 5000000 + index), so each figure is one of the evaluated episodes.  Writes
artifacts/potholes/figures/fig_traffic_<tag>.{pdf,svg,png}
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
TEST = P / "gres_v1" / "test_R_conf_ab_dbs_ac005_x4_s3_375k"
SEED_BASE = 5_000_000
SCALE = 20.0          # pixels per metre
VIEW_M = 100.0        # road length in the screenshot
CENTER = 0.55         # ego position across the screenshot width
LATERAL_X = 2.0       # lateral exaggeration of the screenshot (state it in the caption)
SEV_COL = {0.5: "#86B6EF", 1.0: "#2A78D6", 2.0: "#0D366B"}
SEV_NAME = {0.5: "low", 1.0: "medium", 2.0: "high"}


def scenario(index: int):
    from saferl.potholes.scenarios import Scenario

    return Scenario.from_dict(json.loads((TEST / "scenario_manifest.json").read_text(encoding="utf-8"))[index])


def make_env(runtime, render: bool):
    from saferl.potholes.env import make_pothole_env
    from scripts.training.run_pothole_ppo import experiment_from_protocol, reward_config_from_protocol

    config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    env_config = dict(runtime.env_config)
    if render:
        env_config.update({"real_time_rendering": False, "screen_width": int(VIEW_M * SCALE),
                           "screen_height": int(30.0 * SCALE), "scaling": SCALE,
                           "centering_position": [CENTER, 0.5], "offscreen_rendering": True})
    experiment = experiment_from_protocol(config["protocol"], float(config["damage_weight"]))
    env = make_pothole_env(runtime.namespace, env_config=env_config,
                           reward_config=reward_config_from_protocol(runtime.reward_config, config["protocol"]),
                           experiment=experiment, arm=config["arm"], render_mode="rgb_array" if render else None)
    return env, experiment


def rollout(runtime, model, index: int, snap_x: float | None = None) -> dict:
    from saferl.potholes.env import find_task_wrapper
    from scripts.rendering.render_pothole_comparison import DrawState, install_overlay

    render = snap_x is not None
    env, experiment = make_env(runtime, render)
    sc = scenario(index)
    holder = {}
    if render:
        install_overlay(lambda: holder.get("state"))
        holder["state"] = DrawState(scenario=sc, half_track=0.5 * experiment.wheels.track_width_m)
    obs, _ = env.reset(seed=SEED_BASE + index, options={"scenario": sc})
    t = find_task_wrapper(env)
    if render:
        env.render()
        t.base.viewer.enabled = True
    L = float(t.base.config["road_length"])
    rows, cars, shot, shot_t = [], [], None, None
    while True:
        ego, ex = t.base.vehicle, t.unwrapped_x_m
        rows.append((float(t.base.time), ex, float(ego.position[1]), float(ego.vx)))
        cars.append([ex + ((v.position[0] - ego.position[0] + L / 2) % L) - L / 2
                     for v in t.base.road.vehicles[1:]])
        if render:
            holder["state"].trail.append((ex, float(ego.position[1]), float(ego.vx)))
            holder["state"].offset = float(ego.position[0]) - ex
            if shot is None and ex >= snap_x:
                shot, shot_t = np.asarray(env.render()), float(t.base.time)
        obs, _r, term, trunc, _i = env.step(model.predict(obs, deterministic=True)[0])
        if term or trunc:
            break
    status, damage = t.status, float(t.tracker.totals["full"])
    entered = {}  # pothole id -> (first wheel entry, last wheel exit), simulator time
    for e in t.tracker.entries:
        t_out = e.exit_time_s if math.isfinite(e.exit_time_s) else float(t.base.time)
        a, b = entered.get(e.pothole_id, (e.entry_time_s, t_out))
        entered[e.pothole_id] = (min(a, e.entry_time_s), max(b, t_out))
    env.close()
    return dict(rows=np.array(rows), cars=cars, scenario=sc, status=status, damage=damage, shot=shot,
                shot_t=shot_t, half_len=0.5 * float(t.base.vehicle.length), entered=entered)


def scan(runtime, model) -> int:
    """Score each moment the ego is 3-8 m before a pothole: cars and potholes in the screenshot window."""

    import pandas as pd

    e = pd.read_csv(TEST / "episodes.csv")
    manifest = json.loads((TEST / "scenario_manifest.json").read_text(encoding="utf-8"))
    ids = [m.get("scenario_id") or f"{m['layout_id']}/{m['variant']}" for m in manifest]
    ok = e[e.completed.astype(bool) & ~e.collision.astype(bool)]
    out = []
    for _, row in ok.iterrows():
        index = int(row.seed) - SEED_BASE
        assert ids[index] == row.scenario_id, (ids[index], row.scenario_id)
        r = rollout(runtime, model, index)
        f = r["rows"]
        pots = r["scenario"].potholes
        for p in pots:
            edge = p.center_x_m - p.semi_major_m
            k = np.where((f[:, 1] + r["half_len"] >= edge - 8) & (f[:, 1] + r["half_len"] <= edge - 3))[0]
            if not len(k):
                continue
            k = int(k[len(k) // 2])
            x = f[k, 1]
            x0, x1 = x - CENTER * VIEW_M, x + (1 - CENTER) * VIEW_M
            n_cars = sum(x0 + 3 < c < x1 - 3 for c in r["cars"][k])
            n_near = sum(abs(c - x) < 25 for c in r["cars"][k])
            in_view = [q for q in pots if x0 < q.center_x_m < x1]
            out.append(dict(index=index, scenario_id=row.scenario_id, snap_x=round(float(x), 2),
                            time=round(float(f[k, 0]), 2), cars=n_cars, near=n_near, potholes=len(in_view),
                            severities=len({q.severity for q in in_view}), damage=round(r["damage"], 3)))
        print(row.scenario_id, flush=True)
    d = pd.DataFrame(out)
    d["score"] = d.cars + d.near + 1.5 * d.potholes + d.severities
    d = d.sort_values("score", ascending=False)
    d.to_csv(OUT / "traffic_route_scan.csv", index=False)
    print(d.head(25).to_string(index=False))
    return 0


def render(runtime, model, index: int, snap_x: float, tag: str) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from scripts.rendering.render_pothole_comparison import SPEED_RANGE, speed_rgb

    r = rollout(runtime, model, index, snap_x=snap_x)
    shot = r["shot"]
    grey = shot[..., :3].astype(float)
    dark = (np.abs(grey - grey.mean(axis=2, keepdims=True)).max(axis=2) < 6) & (grey.mean(axis=2) < 85)
    rows = np.where(dark.mean(axis=1) > 0.5)[0]          # rows that are mostly road asphalt
    img = shot[max(rows.min() - 4, 0):min(rows.max() + 5, shot.shape[0])]
    OUT.mkdir(parents=True, exist_ok=True)
    plt.imsave(OUT / f"traffic_{tag}_screenshot.png", img)

    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 10,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    W = 7.16
    h_img = W * 0.86 * img.shape[0] / img.shape[1] * LATERAL_X
    fig = plt.figure(figsize=(W, h_img + 2.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[h_img, 2.0], width_ratios=[1.0, 0.018], hspace=0.42,
                          wspace=0.025)
    f = r["rows"]
    x1 = f[np.argmax(f[:, 1] >= snap_x), 1] + (1.0 - CENTER) * VIEW_M
    x0 = x1 - VIEW_M

    ax_img = fig.add_subplot(gs[0, 0])
    ax_img.imshow(img, extent=(x0, x1, 0, 1), aspect="auto", interpolation="lanczos")
    ax_img.set_yticks([])
    ax_img.set_xlabel("distance along the road (m)")
    cax = fig.add_subplot(gs[0, 1])
    vs = np.linspace(*SPEED_RANGE, 64)
    cax.imshow(np.array([speed_rgb(v) for v in vs])[:, None, :] / 255.0, aspect="auto", origin="lower",
               extent=(0, 1, *SPEED_RANGE))
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    cax.set_ylabel("speed (m/s)", fontsize=9)
    cax.tick_params(labelsize=8)

    # (b) ego speed while it drives through the stretch shown in (a)
    m = (f[:, 1] >= x0) & (f[:, 1] <= x1)
    t0, t1 = f[m, 0].min(), f[m, 0].max()
    ax = fig.add_subplot(gs[1, 0])
    seen = set()
    for p in r["scenario"].potholes:  # shade only potholes the ego's wheels actually enter
        if p.pothole_id in r["entered"] and x0 < p.center_x_m < x1:
            ax.axvspan(*r["entered"][p.pothole_id], color=SEV_COL[p.severity], alpha=0.45, lw=0)
            seen.add(p.severity)
    ax.plot(f[m, 0], f[m, 3], color="black", lw=1.5)
    ax.axvline(r["shot_t"], color="black", lw=0.6, ls=":")
    ax.text(r["shot_t"], 19.4, " time of (a)", fontsize=8, va="top", ha="left")
    ax.set_xlim(t0, t1)
    ax.set_ylim(0, 20)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("ego speed (m/s)")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(handles=[Patch(facecolor=SEV_COL[s], alpha=0.45, label=f"in a {SEV_NAME[s]}-severity pothole")
                       for s in sorted(seen)], loc="lower right", fontsize=8.5, frameon=False)
    lx = ax.get_position().x0 - 0.075
    for axis, lab in ((ax_img, "(a)"), (ax, "(b)")):
        pos = axis.get_position()
        fig.text(lx, pos.y0 + 0.5 * pos.height, lab, ha="right", va="center")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"fig_traffic_{tag}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    print(json.dumps(dict(index=index, scenario=r["scenario"].layout_id, status=r["status"],
                          damage=round(r["damage"], 3), shot_t=r["shot_t"], window=[round(x0, 1), round(x1, 1)])))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["scan", "render"])
    ap.add_argument("--index", type=int)
    ap.add_argument("--snap-x", type=float)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()

    from saferl.potholes.runtime import load_pothole_runtime
    from scripts.common.projected_ppo_cbf import LatentActionPPO

    runtime = load_pothole_runtime(WORKSPACE)
    model = LatentActionPPO.load(str(RUN / "checkpoints" / CHECKPOINT), device="cpu")
    if a.mode == "scan":
        return scan(runtime, model)
    return render(runtime, model, a.index, a.snap_x, a.tag or f"i{a.index}")


if __name__ == "__main__":
    raise SystemExit(main())
