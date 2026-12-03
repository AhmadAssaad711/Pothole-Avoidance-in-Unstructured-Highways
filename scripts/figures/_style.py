"""Shared publication style: Times / STIX at the paper's body size, figures saved at their printed width.

IEEE two-column conference format: text width 7.16 in (figure*), column width 3.5 in, body text 10 pt.
A figure saved at its printed width with 10 pt text needs no scaling in LaTeX, so its text matches the paper.
"""

from __future__ import annotations

from pathlib import Path

TEXT_WIDTH_IN = 7.16
COLUMN_WIDTH_IN = 3.5
FONT_PT = 10.0

RC = {"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": FONT_PT,
      "axes.labelsize": FONT_PT, "axes.titlesize": FONT_PT, "xtick.labelsize": FONT_PT,
      "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT, "pdf.fonttype": 42, "svg.fonttype": "none"}


def save_at_width(fig, stem: Path, width_in: float = TEXT_WIDTH_IN, exts=("pdf", "svg", "png"), dpi: int = 300,
                  pad_in: float = 0.03) -> float:
    """Adjust the figure width until its tight bounding box is ``width_in``, then save; returns the width."""

    w = width_in
    for _ in range(6):
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        w = bb.width + 2 * pad_in
        if abs(w - width_in) < 0.005:
            break
        fw, fh = fig.get_size_inches()
        fig.set_size_inches(fw + (width_in - w), fh)
    for ext in exts:
        fig.savefig(f"{stem}.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=pad_in)
    return w
