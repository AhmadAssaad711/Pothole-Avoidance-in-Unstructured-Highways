"""Figure: the same pothole with the escape corridor free and occupied (final policy, x2 seed 3).

    python -m scripts.analysis.fig_gate_contrast

dilemma_free_high and dilemma_platoon_high place the same large pothole over the ego's line; the only
contact-free corridor is on the left (larger y).  In the free case nothing is there; in the occupied case
three cars drive alongside in it.  Panels: (a) road from above with both ego paths and the cars of the
occupied case at one moment; (b) the gate against road position.  Writes
artifacts/potholes/figures/fig_gate_contrast.{pdf,svg,png} and one csv per case.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "src"))
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

P = WORKSPACE / "artifacts" / "potholes"
FIG = P / "figures"
RUN = (P / "arch_v1" / "A_gres_x2" / "run_pothole_full_s3", "model_0600000.zip")
CASES = (("dilemma_free_high", "corridor free", "#2A78D6", "-"),
         ("dilemma_platoon_high", "corridor occupied by cars", "#C0392B", "--"))
X_END = 90.0


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.patches import Ellipse, Rectangle

    from saferl.potholes.runtime import load_pothole_runtime
    from scripts.analysis.fig_stress_gate import SEV_FILL, run_case
    from scripts.figures._style import RC, save_at_width

    runtime = load_pothole_runtime(WORKSPACE)
    data = {}
    for case, *_ in CASES:
        d = pd.DataFrame(run_case(runtime, case, *RUN))
        d.to_csv(FIG / f"gate_contrast_{case}.csv", index=False)
        data[case] = d
        print(json.dumps(dict(case=case, status=d.iloc[-1].get("status"), damage=round(float(d.damage.iloc[-1]), 3))))

    plt.rcParams.update(RC)
    first = data[CASES[0][0]]
    pots = json.loads(first.potholes.iloc[0])
    car_l, car_w = json.loads(first.car_lw.iloc[0])
    road_w = float(first.road_w.iloc[0])
    near_edge = min(p[0] - p[2] for p in pots)

    fig = plt.figure(figsize=(7.16, 3.3))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.85], hspace=0.5)
    ax_r = fig.add_subplot(gs[0])
    ax_g = fig.add_subplot(gs[1], sharex=ax_r)
    ax_r.add_patch(Rectangle((0, 0), X_END, road_w, facecolor="#F2F2F2", edgecolor="none", zorder=0))
    for yy in (0, road_w):
        ax_r.axhline(yy, color="black", lw=0.8)
    for cx, cy, a, b, th, sev in pots:
        ax_r.add_patch(Ellipse((cx, cy), 2 * a, 2 * b, angle=np.degrees(th), facecolor=SEV_FILL.get(sev, "#777777"),
                               edgecolor="black", lw=0.6, zorder=2))
    occ = data[CASES[1][0]]
    k = int(np.argmax(occ.x.values >= near_edge - 15.0))      # moment: ego 15 m before the pothole
    for cx, cy in json.loads(occ.cars.iloc[k]):
        if 0 < cx < X_END:
            ax_r.add_patch(Rectangle((cx - car_l / 2, cy - car_w / 2), car_l, car_w, facecolor="white",
                                     edgecolor=CASES[1][2], lw=1.0, zorder=4))
    for case, label, colour, ls in CASES:
        d = data[case]
        keep = d.x.values <= X_END
        ax_r.plot(d.x.values[keep], d.y.values[keep], color=colour, ls=ls, lw=2.0, zorder=3, label=label)
        ax_g.plot(d.x.values[keep], d.gate.values[keep], color=colour, ls=ls, lw=2.0, label=label)
    ax_r.add_patch(Rectangle((occ.x.values[k] - car_l / 2, occ.y.values[k] - car_w / 2), car_l, car_w,
                             facecolor="#2E8B57", edgecolor="black", lw=0.9, zorder=5))
    ax_r.axvline(occ.x.values[k], color="black", lw=0.7, ls=":", zorder=1)
    ax_g.axvline(occ.x.values[k], color="black", lw=0.7, ls=":", zorder=1)
    ax_r.set_ylim(-0.3, road_w + 0.3)
    ax_r.set_yticks([0, 5, 10])
    ax_r.set_ylabel("lateral (m)")
    ax_r.set_title("(a) road from above: ego paths, and the cars of the occupied case at the dotted moment",
                   loc="left")
    plt.setp(ax_r.get_xticklabels(), visible=False)
    for cx, cy, a, b, th, sev in pots:
        ax_g.axvspan(cx - a, cx + a, color="#0D366B", alpha=0.18, lw=0, zorder=0)
    ax_g.set_ylim(-0.03, 1.08)
    ax_g.set_yticks([0, 0.5, 1])
    ax_g.set_ylabel("gate")
    ax_g.set_title("(b) gate: weight on pothole avoidance (1 = full, 0 = none)", loc="left")
    ax_g.set_xlabel("distance along the road (m)")
    ax_g.set_xlim(0, X_END)
    ax_g.grid(alpha=0.25, lw=0.5)
    ax_g.legend(loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2, frameon=False)
    FIG.mkdir(parents=True, exist_ok=True)
    save_at_width(fig, FIG / "fig_gate_contrast")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
