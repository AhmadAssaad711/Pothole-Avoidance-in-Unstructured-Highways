"""System-architecture figure: lane-free pothole + traffic policy (stage-2 gated residual, PPO).

Writes PDF / SVG / PNG to artifacts/potholes/figures/.  The simulator frame is
docs/figures/assets/sim_frame_x4_s3_375k.png (R_conf_ab_dbs_ac005_x4 s3 375k,
test pool, dense_route mixed index 3, seed 1003, 28 vehicles, t = 9 s).

Controller equations follow saferl.potholes.env.LateralTargetActionWrapper
(a_y = clip(kp (y* - y) - kd v_y), kp = 3, kd = 2.5) and
LaneFreeVehicle.step_bicycle (projection of (a_x, a_y) on the course angle,
steering by inverting the steady-state normal acceleration).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "potholes" / "figures"
FRAME = ROOT / "docs" / "figures" / "assets" / "sim_frame_x4_s3_375k.png"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 10,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})
INK = "black"
FROZEN = "#E4E4E4"
DASH = (0, (4, 2.5))


def box(ax, x, y, w, h, fill="white", ls="-", lw=0.9):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=INK, lw=lw, linestyle=ls, zorder=2))


FONT_SCALE = 10.0 / 8.5  # sizes below were laid out for 8.5 pt body text; print at 10 pt


def txt(ax, x, y, s, size=8.5, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size * FONT_SCALE, ha=ha, va=va, zorder=6, linespacing=1.3, **kw)


def line(ax, pts, ls="-", lw=0.9):
    for a, b in zip(pts[:-1], pts[1:]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=lw, ls=ls, zorder=3)


def arrow(ax, pts, ls="-", lw=0.9):
    line(ax, pts[:-1], ls=ls, lw=lw)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>,head_length=3.0,head_width=1.5",
                                 color=INK, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=4,
                                 mutation_scale=1))


def junction(ax, x, y, r, symbol):
    """Simulink-style sum (symbol '+', drawn as a cross-less circle with signs) or product ('×')."""
    ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=INK, lw=0.9, zorder=5))
    txt(ax, x, y - 0.05, symbol, size=9 if symbol == "×" else 8.5)


def main() -> None:
    fig = plt.figure(figsize=(7.16, 5.16))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 72)
    ax.axis("off")

    # ---------------------------------------------------------------- environment (top left)
    box(ax, 1, 52, 51.5, 19)
    txt(ax, 27, 68.6, "Environment: lane-free highway with potholes", size=10)
    img = mpimg.imread(FRAME)
    w = 49.0
    h = w * img.shape[0] / img.shape[1]
    ax.imshow(img, extent=(2.5, 2.5 + w, 60.4, 60.4 + h), zorder=3, interpolation="lanczos")
    txt(ax, 27, 56.6, "ego (green), 27 surrounding vehicles,\npotholes of low / medium / high severity "
        "(light to dark)", size=8)

    # ---------------------------------------------------------------- low-level controller (top right)
    cx0, cw = 61.0, 38.0
    box(ax, cx0, 52, cw, 19)
    xc = cx0 + cw / 2
    txt(ax, xc, 68.4, "Low-level controller", size=10)
    txt(ax, cx0 + 2.0, 63.4, "PD:", size=9, ha="left")
    txt(ax, cx0 + 10.0, 63.4, "$a_y = k_p\\,(y^{*} - y) - k_d\\,v_y$", size=9, ha="left")
    txt(ax, cx0 + 2.0, 58.6, "Bicycle:", size=9, ha="left")
    txt(ax, cx0 + 10.0, 58.6, "$a = a_x\\cos\\chi + a_y\\sin\\chi$", size=9, ha="left")
    txt(ax, cx0 + 10.0, 55.0, "$\\delta = \\arctan\\!\\left[\\frac{l}{l_r}\\,\\tan\\!\\left(\\arcsin"
        "\\frac{l_r\\,a_n}{v^{2}}\\right)\\right]$", size=9, ha="left")
    arrow(ax, [(cx0, 61.5), (52.5, 61.5)])
    txt(ax, 56.75, 63.0, "$(x, y, \\psi, v)$", size=8)

    # ---------------------------------------------------------------- agent frame
    box(ax, 22, 1, 77, 42)
    txt(ax, 98, 2.6, "PPO agent", size=10, ha="right", style="italic")

    # observation: one vector in three parts
    ox, ow = 23.5, 25.0
    txt(ax, ox + ow / 2, 40.8, "Observation  $s_t$", size=9)
    parts = [(31.5, 6.5, "Ego-centric  $s_{\\mathrm{ego}}$",
              "$y,\\ v_x,\\ v_y,\\ a_{t-1}$"),
             (21.0, 10.5, "Highway traffic  $s_{\\mathrm{traf}}$",
              "$(\\Delta x_i, \\Delta y_i, v_{x,i}, v_{y,i})$\n$i = 1,\\ldots,5$ nearest vehicles"),
             (10.5, 10.5, "Potholes  $s_{\\mathrm{pot}}$",
              "$(\\Delta x_j, \\Delta y_j, a_j, b_j, \\theta_j, \\sigma_j)$\n$j = 1,\\ldots,6$ potholes ahead\nnext free gap & severity")]
    box(ax, ox, 10.5, ow, 27.5, lw=1.1)
    for (yb, hh, head, body) in parts:
        line(ax, [(ox, yb + hh), (ox + ow, yb + hh)], lw=0.7)
        txt(ax, ox + ow / 2, yb + hh - 1.9, head, size=8.5)
        txt(ax, ox + ow / 2, yb + (hh - 2.6) / 2, body, size=7.8)

    # environment -> state, reward
    arrow(ax, [(14, 52), (14, 24), (ox, 24)])
    txt(ax, 12.6, 38, "$s_t$", size=9)
    box(ax, 1, 2.5, 19, 10, ls=DASH)
    txt(ax, 10.5, 9.8, "Reward", size=9.5)
    txt(ax, 10.5, 5.6, "$r_t = r_{\\mathrm{highway}} + r_{\\mathrm{pothole}}$", size=8.5)
    arrow(ax, [(6, 52), (6, 12.5)], ls=DASH)
    txt(ax, 4.6, 38, "$r_t$", size=9)

    # observation -> actor / critic
    bx = 49.3
    line(ax, [(ox + ow, 24), (bx, 24)])
    line(ax, [(bx, 8.0), (bx, 28.5)])
    arrow(ax, [(bx, 28.5), (50, 28.5)])
    arrow(ax, [(bx, 8.0), (50, 8.0)])

    # ---------------------------------------------------------------- actor: blocks + signal flow
    box(ax, 50, 13.5, 47, 27.5)
    txt(ax, 51.5, 39.4, "Actor network", size=10, ha="left")
    bw, bh, bl = 16.8, 4.3, 51.2
    blocks = [(32.3, "Pothole steering\n(pre-trained, frozen)", FROZEN),
              (26.6, "Gate", "white"),
              (20.9, "Residual", "white"),
              (15.2, "Longitudinal head", "white")]
    mids = []
    for (yb, name, fill) in blocks:
        box(ax, bl, yb, bw, bh, fill=fill, lw=0.8)
        txt(ax, bl + bw / 2, yb + bh / 2, name, size=8.3)
        mids.append(yb + bh / 2)
    ys, yg, yd, yax = mids
    xr = bl + bw
    r = 1.35
    s1, p1, s2 = (73.2, ys), (80.2, ys), (87.2, ys)

    # y*_S - y
    arrow(ax, [(xr, ys), (s1[0] - r, ys)])
    txt(ax, (xr + s1[0] - r) / 2, ys + 1.0, "$y^{*}_{S}$", size=8.5)
    junction(ax, *s1, r, "Σ")
    txt(ax, s1[0] - r - 0.4, ys - 1.2, "+", size=7.5)
    arrow(ax, [(s1[0], 39.2), (s1[0], ys + r)])
    txt(ax, s1[0] - 1.0, 38.6, "$y$", size=8.5)
    txt(ax, s1[0] + 0.9, ys + r + 0.6, "−", size=8)
    # g * (...)
    arrow(ax, [(s1[0] + r, ys), (p1[0] - r, ys)])
    junction(ax, *p1, r, "×")
    arrow(ax, [(xr, yg), (p1[0], yg), (p1[0], ys - r)])
    txt(ax, (xr + p1[0]) / 2, yg + 1.0, "$g$", size=8.5)
    # + y + d
    arrow(ax, [(p1[0] + r, ys), (s2[0] - r, ys)])
    junction(ax, *s2, r, "Σ")
    arrow(ax, [(s2[0], 39.2), (s2[0], ys + r)])
    txt(ax, s2[0] - 1.0, 38.6, "$y$", size=8.5)
    txt(ax, s2[0] + 0.9, ys + r + 0.6, "+", size=7.5)
    txt(ax, s2[0] - r - 0.4, ys - 1.2, "+", size=7.5)
    arrow(ax, [(xr, yd), (s2[0], yd), (s2[0], ys - r)])
    txt(ax, (xr + s2[0]) / 2, yd + 1.0, "$d$", size=8.5)
    txt(ax, s2[0] + 0.9, ys - r - 0.6, "+", size=7.5)
    # outputs up to the controller
    xo1, xo2 = 92.5, 95.5
    arrow(ax, [(s2[0] + r, ys), (xo1, ys), (xo1, 52.0)])
    txt(ax, xo1 - 0.8, 47.5, "$y^{*}$", size=9, ha="right")
    arrow(ax, [(xr, yax), (xo2, yax), (xo2, 52.0)])
    txt(ax, xo2 + 0.8, 47.5, "$a_x$", size=9, ha="left")

    # critic
    box(ax, 50, 4.0, 47, 7.0, ls=DASH)
    txt(ax, 73.5, 7.5, "Critic network  $V(s_t)$", size=10)
    arrow(ax, [(20, 5.5), (50, 5.5)], ls=DASH)
    arrow(ax, [(80, 11.0), (80, 13.5)], ls=DASH)
    txt(ax, 81, 12.25, "PPO update", size=8, ha="left", style="italic")

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"fig_system_architecture.{ext}", dpi=300)
    print(OUT)


if __name__ == "__main__":
    main()
