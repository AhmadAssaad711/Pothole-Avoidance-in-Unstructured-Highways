"""Figure: where the gate and the residual act (from gate_residual_analysis steps.csv) and how gate closure
relates to each seed's crash rate on the test pool.

    python -m scripts.analysis.fig_gate_relations --arm A_gres_x2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))
A = WS / "artifacts" / "potholes" / "arch_v1"
FIG = WS / "artifacts" / "potholes" / "figures"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="A_gres_x2")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scripts.analysis.gate_residual_analysis import situation
    from scripts.figures._style import RC, save_at_width
    from scripts.figures.fig_tables import _per_seed

    df = pd.read_csv(A / f"gate_analysis_{a.arm}" / "steps.csv")
    df["situation"] = situation(df)
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5), gridspec_kw={"width_ratios": [1.05, 1.4, 0.8], "wspace": 0.42})

    # (a) gate vs distance of the nearest car on the swerve path (steps where a swerve is needed)
    ax = axes[0]
    sw = df[df.swerve_needed > 0.5]
    centers = np.array([0.025, 0.1, 0.225, 0.45, 0.8, 1.05])
    bins = [-0.01, 0.05, 0.15, 0.3, 0.6, 0.999, 1.0]
    for col, ls, lab in (("gap_behind", "-", "car behind"), ("gap_ahead", "--", "car ahead")):
        m = sw.groupby(pd.cut(sw[col], bins), observed=False).gate.mean().values
        ax.plot(centers, m, ls=ls, color="black", marker="o", ms=4, lw=1.3, label=lab)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.05])
    ax.set_xticklabels(["0", ".25", ".5", ".75", "none"])
    ax.set_xlabel("gap on swerve path (÷ range)")
    ax.set_ylabel("gate $g$")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower right", handlelength=1.6)
    ax.grid(alpha=0.25, lw=0.5)

    # (b) gate and |residual| by situation
    ax = axes[1]
    order = ["1 no pothole within 40 m", "2 unavoidable pothole ahead", "4 swerve needed, path clear",
             "5 swerve needed, car ahead/behind on path", "6 swerve needed, car alongside on path"]
    short = ["no pot-\nhole", "un-\navoid.", "path\nclear", "car on\npath", "car\nalongside"]
    g = df.groupby("situation")
    gm = [g.gate.mean()[s] for s in order]
    rm = [g.residual.apply(lambda s: s.abs().mean())[s] for s in order]
    xs = np.arange(len(order))
    ax.bar(xs - 0.2, gm, 0.38, color="black", label="gate $g$")
    ax.bar(xs + 0.2, rm, 0.38, color="#86B6EF", label="$|d|$")
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticks(xs)
    ax.set_xticklabels(short, fontsize=9)
    ax.legend(frameon=False, loc="upper center", ncol=2, handlelength=1.2)
    ax.grid(alpha=0.25, lw=0.5, axis="y")

    # (c) per seed: gate with a car alongside vs test crash rate
    ax = axes[2]
    along = df[df.situation.str.startswith("6")].groupby("seed").gate.mean()
    crash = _per_seed(A / f"test_{a.arm}")
    seeds = sorted(pd.read_csv(A / f"test_{a.arm}" / "episodes.csv", usecols=["training_seed"]).training_seed.unique())
    crash.index = seeds
    ax.scatter(along.loc[seeds], crash.crash, color="black", s=22, zorder=3)
    for s in seeds:
        ax.annotate(f"s{s}", (along[s], crash.crash[s]), textcoords="offset points", xytext=(4, 3), fontsize=9)
    ax.set_xlabel("gate, car alongside")
    ax.set_ylabel("crashes / km")
    ax.set_xlim(0, 0.8)
    ax.grid(alpha=0.25, lw=0.5)
    for axis, lab in zip(axes, "abc"):
        axis.set_title(f"({lab})", loc="left")
    FIG.mkdir(parents=True, exist_ok=True)
    save_at_width(fig, FIG / f"fig_gate_relations_{a.arm}")
    r = np.corrcoef(along.loc[seeds], crash.crash)[0, 1]
    print(f"per-seed correlation gate-alongside vs crashes: r = {r:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
