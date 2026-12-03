"""Publication tables, each rendered on its own page (pdf/svg/png, booktabs style) plus a LaTeX copy.

    python -m scripts.figures.fig_tables traffic     # highway + potholes, key reward steps
    python -m scripts.figures.fig_tables pothole     # pothole reward ablation (needs ablation_v1 tests)

Values are means over training seeds with 95% t-intervals, validation-selected checkpoints,
held-out test pool.  Writes artifacts/potholes/figures/tab_<name>.*
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parents[2]
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))
P = WS / "artifacts" / "potholes"
OUT = P / "figures"
TARGET = (15.0, 13.3, 7.8)
NL = chr(10)


def ci(v, nd=2, scale=1.0) -> str:
    v = np.asarray(v, dtype=float) * scale
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return "–"
    if len(v) < 2:
        return f"{v.mean():.{nd}f}"
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return f"{v.mean():.{nd}f} ± {h:.{nd}f}"


FULL_LABELS = {
    "S_pen1 s0, no traffic training": "Pothole reward only (no traffic training)",
    "+ traffic terms, CBF penalty (rear ignored)": "+ traffic terms, CBF penalty (rear ignored)",
    "+ rear-aware penalty (followers brake 3 m/s²)": "+ rear-aware penalty",
    "  (gate deadband + skip prior; architecture)": "+ gate deadband and skip prior (architecture)",
    "+ whole-charge cap (c = 0.2)": "+ whole-charge penalty cap (c = 0.2)$^{b}$",
    "+ acceleration-only cap (c = 0.05)": "+ acceleration-only penalty cap (c = 0.05)",
    "+ damage weight ×2, μ ÷2": "+ damage weight ×2, μ ÷ 2",
    "+ damage weight ×4, μ ÷4": "+ damage weight ×4, μ ÷ 4 (final)",
}


STORY_LABELS = {
    "S_pen1 s0, no traffic training": "Pothole reward only",
    "+ traffic terms, CBF penalty (rear ignored)": "+ traffic terms",
    "+ acceleration-only cap (c = 0.05)": "+ rear-aware traffic term$^{a}$",
    "+ damage weight ×2, μ ÷ 2": "+ damage weight ×2, μ ÷ 2",
    "+ damage weight ×2, μ ÷2": "+ damage weight ×2, μ ÷ 2",
    "+ damage weight ×4, μ ÷4": "+ damage weight ×4, μ ÷ 4 (final)",
}


def traffic_rows(full: bool = False, story: bool = False):
    from scripts.figures.traffic_table import ARMS, metrics

    keep = STORY_LABELS if story else FULL_LABELS if full else {"S_pen1 s0, no traffic training": "Pothole reward only (no traffic training)",
            "+ rear-aware penalty (followers brake 3 m/s²)": "+ traffic terms (rear-aware CBF penalty)",
            "+ damage weight ×4, μ ÷4": "Proposed (final reward)$^{a}$"}
    rows = []
    for label, dirs in ARMS:
        if label not in keep:
            continue
        m = pd.DataFrame([metrics(d) for d, _ in dirs])
        rows.append([keep[label], str(len(m)), ci(m.crash), ci(m.done, 0, 100), ci(m.avoid, 0, 100),
                     ci(m.dmg), ci(m.lo, 1), ci(m.med, 1), ci(m.hi, 1)])
    header = ["Reward", "Seeds", "Crashes\nper km", "Completed\n(%)", "Avoidable\nhits (%)", "Damage\nper km",
              "Low", "Medium", "High"]
    group = (6, 9, "Pothole entry speed (m/s)")
    notes = ["Held-out test routes, 28 pothole-aware vehicles, no safety filter. Mean ± 95% CI over training seeds.",
             f"Avoidable hits: entered beyond 10% penetration. Entry speed over unavoidable potholes; target {TARGET[0]:g} / {TARGET[1]:g} / {TARGET[2]:g} m/s.",
             "$^{a}$ Adds the gate deadband and skip prior, an acceleration-only CBF-penalty cap (c = 0.05), and damage weight ×4 with μ ÷ 4."]
    if story:
        notes = notes[:2] + ["$^{a}$ Followers are assumed to brake; this row also introduces the gate deadband, skip prior and an acceleration-only cap on the traffic term, kept in all later rows."]
    if full:
        notes = notes[:2] + ["Rows are cumulative (each adds to the row above), except $^{b}$: an alternative to the next row, not kept."]
    return header, group, rows, notes


def _per_seed(d: Path, seed: int | None = None) -> pd.DataFrame:
    from scripts.figures.traffic_table import metrics

    e = pd.read_csv(d / "episodes.csv", usecols=["training_seed"])
    seeds = sorted(e.training_seed.unique()) if seed is None else [seed]
    return pd.DataFrame([metrics(d, seed=int(s)) for s in seeds])


def traffic_arch_rows():
    """Architecture story: pothole only -> traffic terms (plain MLP) -> gated residual -> damage x2 -> x4.

    Final values come from artifacts/potholes/arch_v1 (5 seeds, validation-selected checkpoints).  Until an
    arm's tests exist, a matching earlier single-seed run is shown and marked with a dagger.
    """

    A = P / "arch_v1"
    G = P / "gres_v1"
    arms = [  # label, (final traffic dir, final empty dir), (prelim traffic dir, prelim empty dir, empty seed)
        ("Pothole reward only", (A / "test_S_pen1_traffic", P / "sev_v1" / "test_S_pen1"),
         (P / "traffic_v3" / "test_Spen1s0_v28_aware_fguard", P / "sev_v1" / "test_S_pen1", 0)),
        ("Joint reward from scratch (plain)", (A / "test_A_scratch", A / "test_A_scratch_empty"), None),
        ("+ traffic terms (plain)", (A / "test_A_plain", A / "test_A_plain_empty"),
         (P / "traffic_v6" / "test_T_occ_conf_300k", P / "traffic_v6" / "test_T_occ_conf_300k_v1", None)),
        ("+ gated residual", (A / "test_A_gres", A / "test_A_gres_empty"),
         (G / "test_R_conf_600k", G / "test_R_conf_600k_v1", None)),
        ("+ damage ×2, μ ÷ 2", (A / "test_A_gres_x2", A / "test_A_gres_x2_empty"), None),
        ("+ damage ×4, μ ÷ 4 (final)", (A / "test_A_gres_x4", A / "test_A_gres_x4_empty"), None),
    ]
    rows, prelim, pending = [], False, False
    for label, (ft, fe), pre in arms:
        if (ft / "episodes.csv").exists() and (fe / "episodes.csv").exists():
            t, z, mark = _per_seed(ft), _per_seed(fe), ""
        elif pre is not None:
            t, z, mark = _per_seed(pre[0]), _per_seed(pre[1], pre[2]), "$^{\dagger}$"
            prelim = True
        else:
            rows.append([label, "5"] + ["…"] * 9)
            pending = True
            continue
        rows.append([label, f"{len(t)}{mark}", ci(t.crash), ci(t.done, 0, 100), ci(t.avoid, 0, 100), ci(t.dmg),
                     ci(t.lo, 1), ci(t.med, 1), ci(t.hi, 1), ci(z.dmg), ci(z.avoid, 0, 100)])
    header = ["Configuration", "Seeds", f"Crashes{NL}per km", f"Completed{NL}(%)", f"Avoidable{NL}hits (%)",
              f"Damage{NL}per km", "Low", "Medium", "High", f"Damage{NL}per km", f"Avoidable{NL}hits (%)"]
    groups = [(2, 6, "Highway, 28 vehicles"), (6, 9, "Entry speed (m/s)"), (9, 11, "Empty road")]
    notes = ["Held-out test routes; no safety filter. Mean ± 95% CI over training seeds, validation-selected checkpoints.",
             f"Avoidable hits: entered beyond 10% penetration. Entry speed over unavoidable potholes; target {TARGET[0]:g} / {TARGET[1]:g} / {TARGET[2]:g} m/s.",
             "Same traffic terms in every traffic row (followers not modelled). From scratch: 1.65M steps; other rows fine-tune the pothole-only policy for 600k steps."]
    if prelim:
        notes.append("$^{\dagger}$ Preliminary: one seed from an earlier run with the same reward and architecture; 5-seed runs in progress.")
    if pending:
        notes.append("… 5-seed runs in progress.")
    return header, groups, rows, notes


def pothole_rows():
    from scripts.figures.ablation_table import STRAIGHT, seed_metrics

    A = P / "ablation_v1"
    arms = [("Full reward", P / "sev_v1" / "test_S_pen1"),
            ("without contact term (μ = 0)", A / "test_A_mu0"),
            ("without avoidance shaping", A / "test_A_noshape"),
            ("without lateral term ($w_y$ = 0)", A / "test_A_wy0"),
            ("damage weight λ ÷ 4", A / "test_A_lamlo"),
            ("damage weight λ × 4", A / "test_A_lamhi")]
    rows = []
    for label, d in arms:
        if not (d / "episodes.csv").exists():
            print(f"{label}: missing {d}", file=sys.stderr)
            rows.append([label] + ["…"] * 6)
            continue
        m = seed_metrics(d)
        rows.append([label, str(len(m)), ci(m.avoid, 0, 100), ci(m.damage, 2),
                     ci(m.lo, 1), ci(m.med, 1), ci(m.hi, 1)])
    header = ["Reward", "Seeds", "Avoidable\nhits (%)", "Damage rel.\nto straight",
              "Low", "Medium", "High"]
    group = (4, 7, "Pothole entry speed (m/s)")
    notes = ["Held-out test routes, no traffic. Each row changes one term of the full reward; same budget and selection.",
             f"Damage relative to a straight driver holding 16 m/s ({STRAIGHT:.3f} per route). Mean ± 95% CI over 5 training seeds."]
    return header, group, rows, notes


def render(name, header, group, rows, notes):
    groups = group if isinstance(group, list) else [group]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scripts.figures._style import FONT_PT, RC, TEXT_WIDTH_IN

    ncol = len(header)
    bold_last = name.startswith("traffic") or name == "pothole_none"
    PAD = 0.14                                    # inches between columns
    MIN_PT = 9.0

    def layout(fs):
        plt.rcParams.update(dict(RC, **{"font.size": fs}))
        fig = plt.figure(figsize=(TEXT_WIDTH_IN, 3.0))
        renderer = fig.canvas.get_renderer()

        def width_in(text, **kw):
            t = fig.text(0, 0, text, **kw)
            out = t.get_window_extent(renderer).width / fig.dpi
            t.remove()
            return out

        w = []
        for c in range(ncol):
            cells = [width_in(r[c], fontweight="bold" if bold_last and i == len(rows) - 1 else "normal")
                     for i, r in enumerate(rows)]
            cells += [width_in(line) for line in header[c].split(NL)]
            w.append(max(cells) + PAD)
        for g0, g1, gtext in groups:
            span = sum(w[g0:g1])
            if width_in(gtext) + PAD > span:      # widen the grouped columns to fit their label
                extra = (width_in(gtext) + PAD - span) / (g1 - g0)
                for c in range(g0, g1):
                    w[c] += extra
        return fig, w

    # print at the paper's body size; shrink only as far as needed to fit the text width, never below 9 pt
    fs = FONT_PT
    fig, w = layout(fs)
    target = TEXT_WIDTH_IN - 0.08
    while sum(w) > target and fs > MIN_PT:
        plt.close(fig)
        fs = max(MIN_PT, fs * (target - ncol * PAD) / (sum(w) - ncol * PAD) - 0.05)
        fig, w = layout(fs)
    print(f"[table {name}] {fs:.1f} pt, width {sum(w):.2f} in", file=sys.stderr)
    x = np.concatenate([[0.0], np.cumsum(w)])
    W = float(x[-1])
    LINE = 0.19 * fs / 10.0                       # inches per text line
    hdr_lines = max(h.count(NL) + 1 for h in header)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    def cx(c):  # first column left-aligned, others centred
        return (x[c], "left") if c == 0 else ((x[c] + x[c + 1] - PAD) / 2 + PAD / 2, "center")

    y = 0.05
    ax.plot([0, W], [y, y], color="black", lw=1.0)
    y += 0.2
    for g0, g1, gtext in groups:
        ax.text((x[g0] + x[g1]) / 2, y, gtext, ha="center", va="center")
        ax.plot([x[g0] + PAD / 2, x[g1] - PAD / 2], [y + 0.13, y + 0.13], color="black", lw=0.5)
    y += 0.13
    y += 0.06 + LINE * hdr_lines / 2
    for c, h in enumerate(header):
        xx, ha = cx(c)
        ax.text(xx, y, h, ha=ha, va="center", linespacing=1.15)
    y += LINE * hdr_lines / 2 + 0.06
    ax.plot([0, W], [y, y], color="black", lw=0.6)
    y += 0.05
    for i, r in enumerate(rows):
        y += LINE * 0.62
        for c, v in enumerate(r):
            xx, ha = cx(c)
            ax.text(xx, y, v, ha=ha, va="center",
                    fontweight="bold" if bold_last and i == len(rows) - 1 else "normal")
        y += LINE * 0.62
    y += 0.05
    ax.plot([0, W], [y, y], color="black", lw=1.0)
    y += 0.04
    for n in notes:
        y += 0.16 * fs / 10.0
        ax.text(0, y, n, ha="left", va="center", fontsize=min(9.0, fs - 0.5))
    H = y + 0.1
    fig.set_size_inches(W, H)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"tab_{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)

    tex = ["\\begin{tabular}{l" + "c" * (ncol - 1) + "}", "\\toprule",
           " & " * g0 + f"\\multicolumn{{{g1 - g0}}}{{c}}{{{gtext}}}" + " \\\\",
           f"\\cmidrule(lr){{{g0 + 1}-{g1}}}",
           " & ".join(h.replace("\n", " ") for h in header) + " \\\\", "\\midrule"]
    tex += [" & ".join(v.replace("±", "$\\pm$").replace("μ", "$\\mu$").replace("λ", "$\\lambda$")
                       .replace("×", "$\\times$").replace("÷", "$\\div$")
                       .replace("%", "\\%") for v in r) + " \\\\" for r in rows]
    tex += ["\\bottomrule", "\\end{tabular}"]
    (OUT / f"tab_{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n".join(" | ".join(r) for r in [header] + rows))


def _group_tex(groups, ncol: int) -> str:
    cells, c = [], 0
    for g0, g1, gtext in sorted(groups):
        cells += [""] * (g0 - c) + [f"\multicolumn{{{g1 - g0}}}{{c}}{{{gtext}}}"]
        c = g1
    return " & ".join(cells + [""] * (ncol - c))


def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else "traffic"
    rows = {"traffic": traffic_rows, "traffic_full": lambda: traffic_rows(full=True),
            "traffic_story": lambda: traffic_rows(story=True),
            "traffic_arch": traffic_arch_rows, "pothole": pothole_rows}
    render(which, *rows[which]())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
