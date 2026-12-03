"""Gate and residual over time in the three published stress cases, one figure per case, with the same
policy / checkpoint as that case's stress figure (fig_stress_<case>) so the two can be read together.

    python -m scripts.analysis.fig_stress_gate [--cases weave_g_high boxed_medium choice_low_high]

Panels (shared time axis):
  (a) situation: distance to the next pothole and to the nearest car (m)
  (b) gate g, with the steps where a swerve is needed and where a car is alongside on the swerve path
  (c) lateral command split: prior term g (u_prior - u_hold) and residual d   (u = u_hold + prior term + d)
The dotted line is the time of the stress figure's frame (ego front 2 m before the pothole).
Writes artifacts/potholes/figures/fig_stress_gate_<case>.{pdf,svg,png} and a csv per case.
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
FIG = P / "figures"
DEFAULT_RUN = (P / "gres_v1" / "R_conf_ab_dbs_ac005_x4" / "run_pothole_full_s3", "model_0375000.zip")
# policy of each published stress figure
POLICY = {
    "weave_g_high": (P / "arch_v1" / "A_gres_x4" / "run_pothole_full_s0", "model_0300000.zip"),
    "boxed_medium": DEFAULT_RUN,
    "choice_low_high": DEFAULT_RUN,
    # final policy (x2), validation-selected checkpoint of seed 0
    "handover_high": (P / "arch_v1" / "A_gres_x2" / "run_pothole_full_s0", "model_0450000.zip"),
    "clearing_high": (P / "arch_v1" / "A_gres_x2" / "run_pothole_full_s3", "model_0600000.zip"),
    "transition_high": (P / "arch_v1" / "A_gres_x2" / "run_pothole_full_s3", "model_0600000.zip"),
}
X_END = {"handover_high": 105.0, "clearing_high": 85.0, "transition_high": 250.0}
SKILL = {"transition_high"}         # schematic + steering share by skill (figure_skill)
GATE_ONLY = {"clearing_high"}       # schematic + gate only (figure_gate)
PHASES = {"handover_high": [(0.0, 22.0, "pothole policy steers"), (44.0, 105.0, "residual steers (traffic)")]}


def run_case(runtime, case_name: str, run: Path, checkpoint: str) -> list[dict]:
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
    from dataclasses import replace

    from saferl.potholes.env import PotholeSlotRewardWrapper
    slot = env
    while not isinstance(slot, PotholeSlotRewardWrapper):
        slot = slot.env
    no_potholes = replace(scenario, potholes=())
    rows = []
    while True:
        ot, _ = policy.obs_to_tensor(obs)
        parts = policy.lateral_parts(ot)
        tb = policy.extract_features(ot, policy.pi_features_extractor)[0].numpy()[t_lo:t_hi]
        ego, x = t.base.vehicle, t.unwrapped_x_m
        ahead = [p for p in scenario.potholes if x + wheels.rear_axle_offset_m <= p.far_edge_x_m]
        dist = min((p.near_edge_x_m - (x + wheels.front_axle_offset_m) for p in ahead), default=math.nan)
        near, cars = math.inf, []
        for v in t.base.road.vehicles[1:1 + n_real]:
            dx = ((v.position[0] - ego.position[0] + L / 2) % L) - L / 2
            near = min(near, math.hypot(dx, float(v.position[1] - ego.position[1])))
            cars.append([round(x + dx, 3), round(float(v.position[1]), 3)])
        g, up, uh = (float(parts[k][0, 0]) for k in ("gate", "u_prior", "u_hold"))
        # the same observation with every pothole removed (counterfactual for the pothole policy's input)
        t.scenario = no_potholes
        block = np.concatenate((slot.slot_features(), slot.corridor_features(), slot.traffic_corridor_features()))
        obs_np = np.asarray(obs, dtype=np.float32).copy()     # outer wrappers append traffic context after this block
        obs_np[slot.canonical_dimension:slot.canonical_dimension + block.size] = block
        t.scenario = scenario
        up_np = float(policy.lateral_parts(policy.obs_to_tensor(obs_np)[0])["u_prior"][0, 0])
        rows.append(dict(case=case_name, time=float(t.base.time), x=x, y=float(ego.position[1]), v=float(ego.vx),
                         gate=g, residual=float(parts["residual"][0, 0]), prior_term=g * (up - uh),
                         u_prior=up, u_hold=uh, pothole_steer=g * (up - up_np), lane_steer=g * (up_np - uh), lateral=float(parts["lateral"][0, 0]),
                         swerve_needed=float(tb[0]), alongside=float(tb[1]), gap_ahead=float(tb[2]),
                         gap_behind=float(tb[3]), near_car_m=near, pothole_dist=dist,
                         damage=float(t.tracker.totals["full"]), cars=json.dumps(cars)))
        action, _ = model.predict(obs, deterministic=True)
        obs, _r, term, trunc, _i = env.step(action)
        if term or trunc:
            rows[-1]["status"] = t.status
            break
    env.close()
    rows[0]["snap_x"] = (min(p.center_x_m - p.semi_major_m for p in scenario.potholes[:1])
                         - 0.5 * float(t.base.vehicle.length) - 2.0)
    rows[0]["potholes"] = json.dumps([[p.center_x_m, p.center_y_m, p.semi_major_m, p.semi_minor_m,
                                       p.orientation_rad, p.severity] for p in scenario.potholes])
    rows[0]["car_lw"] = json.dumps([float(t.base.vehicle.length), float(t.base.vehicle.width)])
    rows[0]["road_w"] = float(t.base.config.get("road_width", 10.2))
    return rows


def _spans(t, mask):
    out, start = [], None
    for ti, m in zip(t, mask):
        if m and start is None:
            start = ti
        elif not m and start is not None:
            out.append((start, ti))
            start = None
    if start is not None:
        out.append((start, t[-1]))
    return out


SEV_FILL = {0.5: "#C9C9C9", 1.0: "#8C8C8C", 2.0: "#3F3F3F"}
GATE_CMAP = ["#C0392B", "#B0B0B0", "#2A78D6"]     # closed (blocked) -> half -> open (allowed)


def figure(d, name: str, x_end: float | None = None) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Ellipse, Patch, Rectangle

    from scripts.figures._style import RC, save_at_width

    plt.rcParams.update(RC)
    x, y, g = d.x.values, d.y.values, d.gate.values
    pots = json.loads(d.potholes.iloc[0])
    car_l, car_w = json.loads(d.car_lw.iloc[0])
    road_w = float(d.road_w.iloc[0])
    k = int(np.argmax(x >= d.snap_x.iloc[0]))
    x_snap = x[k]
    swerve = d.swerve_needed.values > 0.5
    blocked = swerve & ((d.alongside.values > 0.5) | (d.gap_ahead.values < 1.0) | (d.gap_behind.values < 1.0))
    x0 = 0.0
    x1 = min(x[-1], max(p[0] + p[2] for p in pots) + 35.0) if x_end is None else min(x[-1], x_end)
    keep = x <= x1

    fig = plt.figure(figsize=(7.16, 5.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 0.8, 0.8], width_ratios=[1, 0.018], hspace=0.55, wspace=0.03)
    ax_r = fig.add_subplot(gs[0, 0])
    ax_g = fig.add_subplot(gs[1, 0], sharex=ax_r)
    ax_d = fig.add_subplot(gs[2, 0], sharex=ax_r)
    cax = fig.add_subplot(gs[0, 1])

    # (a) the road from above
    ax_r.add_patch(Rectangle((x0, 0), x1 - x0, road_w, facecolor="#F2F2F2", edgecolor="none", zorder=0))
    for yy in (0, road_w):
        ax_r.axhline(yy, color="black", lw=0.8)
    for cx, cy, a, b, th, sev in pots:
        ax_r.add_patch(Ellipse((cx, cy), 2 * a, 2 * b, angle=np.degrees(th), facecolor=SEV_FILL.get(sev, "#777777"),
                               edgecolor="black", lw=0.6, zorder=2))
    cmap = LinearSegmentedColormap.from_list("gate", GATE_CMAP)
    pts = np.column_stack([x[keep], y[keep]])
    lc = LineCollection(np.stack([pts[:-1], pts[1:]], axis=1), cmap=cmap, norm=Normalize(0, 1), lw=3.0, zorder=3)
    lc.set_array(np.clip(g[keep][:-1], 0, 1))
    ax_r.add_collection(lc)
    for cx, cy in json.loads(d.cars.iloc[k]):
        if x0 - car_l < cx < x1 + car_l:
            ax_r.add_patch(Rectangle((cx - car_l / 2, cy - car_w / 2), car_l, car_w, facecolor="white",
                                     edgecolor="black", lw=0.9, zorder=4))
    ax_r.add_patch(Rectangle((x_snap - car_l / 2, y[k] - car_w / 2), car_l, car_w, facecolor="#2E8B57",
                             edgecolor="black", lw=0.9, zorder=5))
    ax_r.set_ylim(-0.3, road_w + 0.3)
    ax_r.set_yticks([0, 5, 10])
    ax_r.set_ylabel("lateral (m)")
    ax_r.set_title(f"(a) road from above: ego path coloured by the gate; cars shown at t = {d.time.values[k]:.1f} s",
                   loc="left")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap), cax=cax)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["closed", "open"])
    cb.set_label("gate")

    # (b) gate, (c) residual, against the same road position
    for ax in (ax_g, ax_d):
        for s0, s1 in _spans(x, blocked):
            ax.axvspan(s0, s1, color="0.85", lw=0, zorder=0)
        for cx, cy, a, b, th, sev in pots:
            ax.axvspan(cx - a, cx + a, color="#0D366B", alpha=0.18, lw=0, zorder=0)
        ax.grid(alpha=0.25, lw=0.5)
    for ax in (ax_r, ax_g, ax_d):
        ax.axvline(x_snap, color="black", lw=0.7, ls=":", zorder=1)
    ax_g.plot(x, g, color="black", lw=1.6)
    ax_g.set_ylim(-0.05, 1.08)
    ax_g.set_yticks([0, 0.5, 1])
    ax_g.set_ylabel("gate")
    ax_g.set_title("(b) gate: share of the pothole steering let through (1 = all, 0 = none)", loc="left")
    ax_d.axhline(0, color="black", lw=0.5)
    ax_d.plot(x, d.prior_term.values, color="#0D366B", lw=1.6, ls="--", label="pothole policy (through the gate)")
    ax_d.plot(x, d.residual.values, color="#2A78D6", lw=1.6, label="residual (traffic)")
    m = float(np.abs(d[["residual", "prior_term"]].values[keep]).max())
    lim = max(0.3, 1.15 * m)
    ax_d.set_ylim(-lim, 2.0 * lim if name in PHASES else lim)
    ax_d.set_ylabel("steering")
    ax_d.set_title("(c) who steers: pothole policy vs residual (+ = toward larger lateral position)", loc="left")
    for p0, p1, lab in PHASES.get(name, []):
        ax_d.annotate("", xy=(p1, 1.2 * lim), xytext=(p0, 1.2 * lim),
                      arrowprops=dict(arrowstyle="<->", lw=0.8, color="black"))
        ax_d.text(0.5 * (p0 + p1), 1.3 * lim, lab, ha="center", va="bottom")
    ax_d.set_xlabel("distance along the road (m)")
    ax_d.set_xlim(x0, x1)
    plt.setp(ax_r.get_xticklabels(), visible=False)
    plt.setp(ax_g.get_xticklabels(), visible=False)
    handles = ax_d.get_legend_handles_labels()[0] + (
        [Patch(color="0.85", label="a car blocks the swerve path")] if blocked.any() else []) + [
               Patch(color="#0D366B", alpha=0.18, label="pothole"),
               plt.Line2D([], [], color="black", lw=0.7, ls=":", label="moment shown in (a)")]
    ax_d.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=3, frameon=False,
                columnspacing=1.0, handlelength=1.8)
    save_at_width(fig, FIG / f"fig_stress_gate_{name}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(POLICY))
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import pandas as pd

    from saferl.potholes.runtime import load_pothole_runtime

    runtime = load_pothole_runtime(WORKSPACE)
    FIG.mkdir(parents=True, exist_ok=True)
    for c in a.cases:
        run, ck = POLICY.get(c, DEFAULT_RUN)
        d = pd.DataFrame(run_case(runtime, c, run, ck))
        d["snap_x"] = d.snap_x.iloc[0]
        d.to_csv(FIG / f"stress_gate_{c}.csv", index=False)
        (figure_skill if c in SKILL else figure_gate if c in GATE_ONLY else figure)(d, c, X_END.get(c))
        last = d.iloc[-1]
        sw = d[d.swerve_needed > 0.5]
        al = sw[sw.alongside > 0.5]
        print(json.dumps(dict(case=c, run=str(run.relative_to(P)), checkpoint=ck, status=last.get("status"),
                              damage=round(float(last.damage), 3), t_end=round(float(last.time), 2),
                              swerve_s=round(len(sw) * float(d.time.diff().median()), 2),
                              alongside_s=round(len(al) * float(d.time.diff().median()), 2),
                              min_gate=round(float(d.gate.min()), 3),
                              gate_alongside=round(float(al.gate.mean()), 3) if len(al) else None,
                              max_abs_res=round(float(d.residual.abs().max()), 3))))
    return 0



def figure_gate(d, name: str, x_end: float | None = None) -> None:
    """Two panels: (a) the road from above with every car at two moments (blocked: outlined, later: filled),
    ego path coloured by the gate; (b) the gate against road position, the two moments marked."""

    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse, Patch, Rectangle

    from scripts.figures._style import RC, save_at_width

    plt.rcParams.update(RC)
    x, y, g = d.x.values, d.y.values, d.gate.values
    pots = json.loads(d.potholes.iloc[0])
    car_l, car_w = json.loads(d.car_lw.iloc[0])
    road_w = float(d.road_w.iloc[0])
    near_edge = min(p[0] - p[2] for p in pots)
    swerve = d.swerve_needed.values > 0.5
    blocked = swerve & ((d.alongside.values > 0.5) | (d.gap_ahead.values < 1.0) | (d.gap_behind.values < 1.0))
    before = np.where(x < near_edge - car_l)[0]
    k1 = int(before[np.argmin(g[before])])                          # gate lowest on the approach
    later = before[(before > k1) & (g[before] >= g[k1] + 0.6 * (g[before].max() - g[k1]))]
    k2 = int(later[0]) if len(later) else int(before[-1])            # gate has mostly reopened
    x1 = min(x[-1], x_end if x_end is not None else max(p[0] + p[2] for p in pots) + 35.0)
    keep = x <= x1

    fig = plt.figure(figsize=(7.16, 3.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1.0], width_ratios=[1, 0.018], hspace=0.45, wspace=0.03)
    ax_r = fig.add_subplot(gs[0, 0])
    ax_g = fig.add_subplot(gs[1, 0], sharex=ax_r)
    cax = fig.add_subplot(gs[0, 1])

    ax_r.add_patch(Rectangle((0, 0), x1, road_w, facecolor="#F2F2F2", edgecolor="none", zorder=0))
    for yy in (0, road_w):
        ax_r.axhline(yy, color="black", lw=0.8)
    for cx, cy, a, b, th, sev in pots:
        ax_r.add_patch(Ellipse((cx, cy), 2 * a, 2 * b, angle=np.degrees(th), facecolor=SEV_FILL.get(sev, "#777777"),
                               edgecolor="black", lw=0.6, zorder=2))
    cmap = LinearSegmentedColormap.from_list("gate", GATE_CMAP)
    pts = np.column_stack([x[keep], y[keep]])
    lc = LineCollection(np.stack([pts[:-1], pts[1:]], axis=1), cmap=cmap, norm=Normalize(0, 1), lw=3.0, zorder=3)
    lc.set_array(np.clip(g[keep][:-1], 0, 1))
    ax_r.add_collection(lc)
    for k, lab, solid in ((k1, "1", False), (k2, "2", True)):
        for cx, cy in json.loads(d.cars.iloc[k]):
            if -car_l < cx < x1 + car_l:
                ax_r.add_patch(Rectangle((cx - car_l / 2, cy - car_w / 2), car_l, car_w,
                                         facecolor="0.55" if solid else "none", edgecolor="black", lw=0.9,
                                         ls="-" if solid else (0, (2, 1.5)), zorder=4))
                ax_r.text(cx, cy, lab, ha="center", va="center", color="white" if solid else "black", zorder=6)
        ax_r.add_patch(Rectangle((x[k] - car_l / 2, y[k] - car_w / 2), car_l, car_w,
                                 facecolor="#2E8B57" if solid else "#A9D8B8", edgecolor="black", lw=0.9, zorder=5))
        ax_r.text(x[k], y[k], lab, ha="center", va="center", color="white" if solid else "black", zorder=6)
    ax_r.set_ylim(-0.3, road_w + 0.3)
    ax_r.set_yticks([0, 5, 10])
    ax_r.set_ylabel("lateral (m)")
    ax_r.set_title("(a) road from above: ego (green) and cars at moments 1 and 2; ego path coloured by the gate",
                   loc="left")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap), cax=cax)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["closed", "open"])

    for s0, s1 in _spans(x, blocked):
        ax_g.axvspan(s0, s1, color="0.85", lw=0, zorder=0)
    for cx, cy, a, b, th, sev in pots:
        ax_g.axvspan(cx - a, cx + a, color="#0D366B", alpha=0.18, lw=0, zorder=0)
    ax_g.plot(x, g, color="black", lw=1.7, zorder=3)
    for k, lab in ((k1, "1"), (k2, "2")):
        for ax in (ax_r, ax_g):
            ax.axvline(x[k], color="black", lw=0.7, ls=":", zorder=1)
        ax_g.plot([x[k]], [g[k]], "o", ms=6, color="black", zorder=4)
        ax_g.annotate(lab, (x[k], g[k]), textcoords="offset points", xytext=(5, 4))
    ax_g.set_ylim(-0.03, 1.08)
    ax_g.set_yticks([0, 0.5, 1])
    ax_g.set_ylabel("gate")
    ax_g.set_title("(b) gate: weight on pothole avoidance (1 = full, 0 = none)", loc="left")
    ax_g.set_xlabel("distance along the road (m)")
    ax_g.set_xlim(0, x1)
    ax_g.grid(alpha=0.25, lw=0.5)
    plt.setp(ax_r.get_xticklabels(), visible=False)
    handles = [Patch(color="0.85", label="a car blocks the swerve path"),
               Patch(color="#0D366B", alpha=0.18, label="pothole")]
    ax_g.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=2, frameon=False)
    save_at_width(fig, FIG / f"fig_gate_only_{name}")
    print(json.dumps(dict(case=name, moment1=dict(x=round(float(x[k1]), 1), gate=round(float(g[k1]), 2)),
                          moment2=dict(x=round(float(x[k2]), 1), gate=round(float(g[k2]), 2)))))


C_POT, C_HWY = "#D9822B", "#2A78D6"     # pothole avoidance, highway driving
SMOOTH_S = 2.0                            # display smoothing of the skill share (s)


def skill_share(d, eps: float = 0.05, smooth_s: float = 0.0):
    """Share of the lateral command caused by the pothole: |g (u_prior - u_prior without potholes)| against
    the residual |d| (the command caused by the cars).  Both are counterfactual differences, zero when
    there is no pothole in view / no car; eps keeps the share at 0 when neither acts."""

    import pandas as pd

    a, b = d.pothole_steer.abs().values, d.residual.abs().values
    share = a / (a + b + eps)
    if smooth_s > 0.0:      # centred moving average over smooth_s seconds (display only)
        n = max(1, int(round(smooth_s / float(np.median(np.diff(d.time.values))))))
        share = pd.Series(share).rolling(n, center=True, min_periods=1).mean().values
    return share


def figure_skill(d, name: str, x_end: float | None = None) -> None:
    """(a) the road from above, ego and cars at three moments (highway, pothole, highway), ego path coloured
    by the skill share; (b) share of the steering from pothole avoidance vs highway driving."""

    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Ellipse, Patch, Rectangle

    from scripts.figures._style import RC, save_at_width

    plt.rcParams.update(RC)
    x, y = d.x.values, d.y.values
    share = skill_share(d, smooth_s=SMOOTH_S)
    pots = json.loads(d.potholes.iloc[0])
    car_l, car_w = json.loads(d.car_lw.iloc[0])
    road_w = float(d.road_w.iloc[0])
    cx0 = min(p[0] for p in pots)
    x1 = min(x[-1], x_end if x_end is not None else x[-1])
    keep = x <= x1
    appr = np.where((x > cx0 - 40) & (x < cx0))[0]
    near = d.near_car_m.values
    pre = np.where((x > 5) & (x < cx0 - 90))[0]                    # pothole not yet in view
    post = np.where((x > cx0 + 10) & (x < min(cx0 + 80, x1 - 5)))[0]
    ks = [int(pre[np.argmin(near[pre])]), int(appr[np.argmax(share[appr])]), int(post[np.argmin(near[post])])]

    fig = plt.figure(figsize=(7.16, 3.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.75, 1.0], hspace=0.5)
    ax_r = fig.add_subplot(gs[0])
    ax_s = fig.add_subplot(gs[1], sharex=ax_r)
    ax_r.add_patch(Rectangle((0, 0), x1, road_w, facecolor="#F2F2F2", edgecolor="none", zorder=0))
    for yy in (0, road_w):
        ax_r.axhline(yy, color="black", lw=0.8)
    for cx, cy, a, b, th, sev in pots:
        ax_r.add_patch(Ellipse((cx, cy), 2 * a, 2 * b, angle=np.degrees(th), facecolor=SEV_FILL.get(sev, "#777777"),
                               edgecolor="black", lw=0.6, zorder=2))
    cmap = LinearSegmentedColormap.from_list("skill", [C_HWY, C_POT])
    pts = np.column_stack([x[keep], y[keep]])
    lc = LineCollection(np.stack([pts[:-1], pts[1:]], axis=1), cmap=cmap, norm=Normalize(0, 1), lw=3.0, zorder=3)
    lc.set_array(share[keep][:-1])
    ax_r.add_collection(lc)
    for n, k in enumerate(ks, start=1):
        for cx, cy in json.loads(d.cars.iloc[k]):
            if abs(cx - x[k]) < 30 and 0 < cx < x1:
                ax_r.add_patch(Rectangle((cx - car_l / 2, cy - car_w / 2), car_l, car_w, facecolor="white",
                                         edgecolor="black", lw=0.8, zorder=4))
                ax_r.text(cx, cy, str(n), ha="center", va="center", zorder=6)
        ax_r.add_patch(Rectangle((x[k] - car_l / 2, y[k] - car_w / 2), car_l, car_w, facecolor="#2E8B57",
                                 edgecolor="black", lw=0.9, zorder=5))
        ax_r.text(x[k], y[k], str(n), ha="center", va="center", color="white", zorder=6)
        for ax in (ax_r, ax_s):
            ax.axvline(x[k], color="black", lw=0.7, ls=":", zorder=1)
    ax_r.set_ylim(-0.3, road_w + 0.3)
    ax_r.set_yticks([0, 5, 10])
    ax_r.set_ylabel("lateral (m)")
    ax_r.set_title("(a) road from above: ego (green) and nearby cars at moments 1, 2, 3", loc="left")
    plt.setp(ax_r.get_xticklabels(), visible=False)

    ax_s.fill_between(x, 0, share, color=C_POT, lw=0, label="pothole avoidance")
    ax_s.fill_between(x, share, 1, color=C_HWY, alpha=0.35, lw=0, label="highway driving (traffic)")
    ax_s.plot(x, share, color="black", lw=1.0)
    for cx, cy, a, b, th, sev in pots:
        ax_s.axvline(cx, color="black", lw=0.6)
    for n, k in enumerate(ks, start=1):
        ax_s.text(x[k], 1.03, str(n), ha="center", va="bottom")
    ax_s.set_ylim(0, 1)
    ax_s.set_yticks([0, 0.5, 1])
    ax_s.set_ylabel("share")
    ax_s.set_title(f"(b) share of the steering command by skill ({SMOOTH_S:g} s moving average)", loc="left", pad=14)
    ax_s.set_xlabel("distance along the road (m)")
    ax_s.set_xlim(0, x1)
    ax_s.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=2, frameon=False)
    save_at_width(fig, FIG / f"fig_skill_{name}")
    print(json.dumps(dict(case=name, moments=[round(float(x[k]), 1) for k in ks],
                          share=[round(float(share[k]), 2) for k in ks])))


if __name__ == "__main__":
    raise SystemExit(main())
