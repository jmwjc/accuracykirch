#!/usr/bin/env python3
"""Plot the clamped circular plate results with matplotlib.

The benchmark is the clamped disk of radius R = 5 under the uniform load
q̄ = 1.28e6 with D = 2e4 and nu = 0.3, whose exact solution is the quartic
polynomial w = q̄ (R² - r²)² / (64 D).  Two sweeps are drawn:

    RKGSI : program/circle_rkgsi.jl  ->  results/circle_rkgsi_*.csv
    Gauss : program/circle_gauss.jl  ->  results/circle_gauss_*.csv

Output: 3 (p = 2, 3, 4) x 3 (L2, H1, H2) = 9 figures

    program/figures/circle_plots/circle_p2_L2.png
    program/figures/circle_plots/circle_p2_H1.png
    ...

Each figure overlays all configurations:
  * RKGSI, q = 0, 1, 2
  * the newest Gauss run in program/results/circle_gauss_*.csv

The horizontal axis is log10 h with h = sqrt(4 A / (sqrt(3) n_cells)) the
equivalent element size of the triangular cells, so the four meshes
ndiv = 4, 8, 16, 32 of the sweeps are equally spaced.

The style of every figure can be edited independently in FIGURE_OVERRIDES
below.  Global series styles are in RKGSI_STYLES / GAUSS_STYLE.  No figure
carries a title, and the theory reference slope never shows up in the legend:
it is described by THEORY_LINE below and can be given per figure through the
"theory_lines" field (number of lines, height, fade, colour).

Dependencies:
    python3 -m pip install matplotlib
    # or: uv run --with matplotlib python program/plot_circle.py
"""

from __future__ import annotations

import csv
import glob
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

plt.rcParams.update({
    "mathtext.fontset": "cm",
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.unicode_minus": False,
})

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "program" / "results"
OUT_DIR = ROOT / "program" / "figures" / "circle_plots"

PS = (2, 3, 4)
NORMS = ("L2", "H1", "H2")

FIG_W = 4.0       # 3 figures across  -> 12 in
FIG_H = 5.5       # 3 figures stacked -> 10.8 in
DPI = 300

YLAB = {
    "L2": r"$\log_{10}\Vert e\Vert_{L_2}$",
    "H1": r"$\log_{10}\Vert e\Vert_{H_1}$",
    "H2": r"$\log_{10}\Vert e\Vert_{H_2}$",
}

# ===========================================================================
# Style configuration -- edit this block
# ===========================================================================

# Default style of one figure.  Every field can be overridden per figure in
# FIGURE_OVERRIDES, and per curve through "series" (linewidth, markeredgewidth,
# markersize).
DEFAULT_FIG_STYLE = {
    "figsize": (FIG_W, FIG_H),
    "title": None,          # None -> no title; a string is drawn as the title
    "title_fontsize": 10,
    "label_fontsize": 16,   # x and y axis labels
    "tick_labelsize": 10,    # tick labels
    "linewidth": 1.5,       # curve thickness
    "markersize": 5,      # symbol size
    "markeredgewidth": 1.0, # symbol edge
    "legend_loc": "best",
    "legend_fontsize": 10,
    "handlelength": 3.0,
    "handletextpad": 0.6,
    "borderaxespad": 0.4,
    "labelspacing": 0.35,
    "xlim": None,
    "ylim": None,
    "theory_lines": None,   # None -> one line, see THEORY_LINE below
}

# Reference lines of the theoretical slope.  Both constants hold lists, so every
# figure can carry several lines:
#
#   THEORY_LINE_DEFAULTS : fields of one line that an entry does not set itself
#   THEORY_LINE          : the default lines of every figure, one entry per line
#
# Add entries to THEORY_LINE to give all figures several lines at once; a list in
# FIGURE_OVERRIDES[(p, norm)]["theory_lines"] replaces THEORY_LINE for that
# figure only.  Per entry:
#
#   "slope" : integer rate, or None -> the analytic rate of p (see "p")
#   "p"     : p whose analytic rate is used when "slope" is None (optional;
#             defaults to the p of the figure)
#   "y"     : height of the right end, as a fraction of the visible y range
#             (1 = top); the line spans the whole x range, so a steep line is
#             simply clipped by the axes
#   "fade"  : how much lighter the colour is, 0.0 = the given colour,
#             1.0 = white (e.g. 0.6 -> 60 % lighter)
#   "style" : matplotlib style of the line (color, linestyle, linewidth, ...)
#
# The lines never carry a legend label.
THEORY_LINE_DEFAULTS = {
    "slope": None,
    "y": 0.90,
    "fade": 0.0,
    "style": {"color": "black", "linestyle": "--", "linewidth": 1.0},
}

THEORY_LINE = [
    {"slope": None, "y": 0.90, "fade": 0.0,
     "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
]

# Per-figure overrides.  Every figure has its own entry keyed by (p, norm), so
# xlim, ylim and theory_lines are configured one figure at a time.  Any
# DEFAULT_FIG_STYLE field can be overridden, and "series" overrides one curve at
# a time.  A None value means "automatic".
FIGURE_OVERRIDES = {
    (2, "L2"): {"xlim": (-1.08, 0.17), "ylim": (-3.63, -0.49), "theory_lines": [
            {"slope": 2, "y": 0.901, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
    ]},
    (2, "H1"): {"xlim": (-1.08, 0.17), "ylim": (-3.56, -0.41), "theory_lines": [
            {"slope": 2, "y": 0.885, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
    ]},
    (2, "H2"): {"xlim": (-1.08, 0.17), "ylim": (-1.93, 0.06), "theory_lines": [
            {"slope": 1, "y": 0.803, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
    ]},
    (3, "L2"): {"xlim": (-1.08, 0.17), "ylim": (-8.40, -0.26), "theory_lines": [
            {"slope": 2, "y": 0.894, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
            {"slope": 4, "y": 0.715, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
    ]},
    (3, "H1"): {"xlim": (-1.08, 0.17), "ylim": (-7.20, -0.23), "theory_lines": [
            {"slope": 2, "y": 0.876, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
            {"slope": 3, "y": 0.701, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
    ]},
    (3, "H2"): {"xlim": (-1.08, 0.17), "ylim": (-3.07, -0.01), "theory_lines": [
            {"slope": 1, "y": 0.733, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
            {"slope": 2, "y": 0.857, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
    ]},
    (4, "L2"): {"xlim": (-1.08, 0.17), "ylim": (-13.20, -0.63), "theory_lines": [
            {"slope": 2, "y": 0.967, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
            {"slope": 4, "y": 0.795, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
            {"slope": 5, "y": 0.706, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
    ]},
    (4, "H1"): {"xlim": (-1.08, 0.17), "ylim": (-12.78, 0.81), "theory_lines": [
            {"slope": 2, "y": 0.950, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
            {"slope": 3, "y": 0.710, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
            {"slope": 4, "y": 0.640, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
    ]},
    (4, "H2"): {"xlim": (-1.08, 0.17), "ylim": (-11.72, 2.11), "theory_lines": [
            {"slope": 1, "y": 0.950, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
            {"slope": 2, "y": 0.708, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
            {"slope": 3, "y": 0.632, "fade": 0.5,
             "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
    ]},
}

# Base styles of the RKGSI curves.  The labels are formatted with the p of the
# figure and the q of the curve, so every figure names its own p.
RKGSI_STYLES = {
    "RKGSI_q0": {
        "label": r"$\mathrm{{RKGSI}}(p={p},\ q={q})$",
        "color": "C0", "linestyle": "-", "marker": "o",
    },
    "RKGSI_q1": {
        "label": r"$\mathrm{{RKGSI}}(p={p},\ q={q})$",
        "color": "C1", "linestyle": "-", "marker": "s",
    },
    "RKGSI_q2": {
        "label": r"$\mathrm{{RKGSI}}(p={p},\ q={q})$",
        "color": "C2", "linestyle": "-", "marker": "^",
    },
}

# Style of the Gauss-integration reference run; only the newest
# circle_gauss_*.csv is drawn.
GAUSS_STYLE = {
    "label": r"$\mathrm{{GI}}(p={p})$",
    "color": "C3", "linestyle": "-", "marker": "D",
}

# ===========================================================================


def _float(row: dict, key: str):
    value = row.get(key, "")
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def read_results(path: Path):
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row.get("valid", "yes") not in ("yes", ""):
                continue
            p = _float(row, "p")
            h = _float(row, "h")
            if p is None or h is None or h <= 0.0:
                continue
            vals = {name: _float(row, name) for name in NORMS}
            if any(v is None or v <= 0.0 for v in vals.values()):
                continue
            q = _float(row, "q")
            rows.append({
                "p": int(p),
                "q": None if q is None else int(q),
                "h": h,
                **vals,
            })
    return rows


def rkgsi_files():
    """All RKGSI result files, oldest first (the legacy name is included)."""
    files = [p for p in glob.glob(str(RESULT_DIR / "circle_rkgsi_*.csv"))
             if not p.endswith(("_rates.csv", "_config.csv"))]
    legacy = RESULT_DIR / "circle_results.csv"
    if legacy.is_file():
        files.append(str(legacy))
    return [Path(p) for p in sorted(files, key=os.path.getmtime)]


def gauss_files():
    """All Gauss result files, oldest first."""
    return [Path(p) for p in sorted(
        [p for p in glob.glob(str(RESULT_DIR / "circle_gauss_*.csv"))
         if not p.endswith(("_rates.csv", "_config.csv"))],
        key=os.path.getmtime)]


def rows_by_curve(files, curve):
    """Rows of every file, taking each curve whole from its newest file.

    The sweeps are often run one p (or one q) at a time, so reading only the
    newest file would silently drop every curve it does not hold.  A curve is
    therefore read from the newest file that contains it: `curve` maps a row to
    the key of its curve, e.g. (p, q) for RKGSI and p for GI.
    """
    chosen = {}
    for path in files:                      # oldest first, newest wins
        for row in read_results(path):
            chosen[curve(row)] = path
    rows, origin = [], {}
    for path in dict.fromkeys(chosen.values()):
        kept = [r for r in read_results(path) if chosen[curve(r)] == path]
        rows += kept
        for row in kept:
            origin[curve(row)] = path.name
    return rows, origin


def merged_fig_style(p: int, norm: str):
    """Style of the (p, norm) figure."""
    style = dict(DEFAULT_FIG_STYLE)
    style.update(FIGURE_OVERRIDES.get((p, norm), {}))
    return style


def merged_series_style(base: dict, fig_style: dict, series_id: str):
    style = dict(base)
    overrides = fig_style.get("series", {}).get(series_id, {})
    style.update(overrides)
    return style


def theory_slope(p: int, norm: str) -> int:
    """Optimal RKGSI rate for the given p and error norm."""
    if norm == "L2":
        return 2 if p == 2 else p + 1
    if norm == "H1":
        return p
    return p - 1


def theory_specs(fig_style: dict, p: int, norm: str):
    """Resolved reference lines of one axes, one entry per line to draw."""
    entries = fig_style.get("theory_lines")
    if entries is None:
        entries = THEORY_LINE
    specs = []
    for entry in entries:
        spec = dict(THEORY_LINE_DEFAULTS)
        spec.update(entry)
        style = dict(THEORY_LINE_DEFAULTS["style"])
        style.update(entry.get("style", {}))
        spec["style"] = style
        spec.pop("x", None)        # every line spans the whole x range
        style["color"] = faded(style["color"], spec["fade"])
        pp = spec.pop("p", None)
        if spec["slope"] is None:
            spec["slope"] = theory_slope(p if pp is None else pp, norm)
        specs.append(spec)
    return specs


def faded(color, fraction: float):
    """Mix `color` towards white; `fraction` 0 keeps it, 1 gives white."""
    f = min(max(float(fraction), 0.0), 1.0)
    if f == 0.0:
        return color
    r, g, b = mcolors.to_rgb(color)
    return (r + (1.0 - r)*f, g + (1.0 - g)*f, b + (1.0 - b)*f)


def add_reference_line(ax, spec: dict):
    """Draw one theoretical slope across the whole axes; no legend entry."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    yb = y0 + spec["y"]*(y1 - y0)
    ya = yb - spec["slope"]*(x1 - x0)
    ax.plot([x0, x1], [ya, yb], label="_nolegend_", zorder=1,
            clip_on=True, **spec["style"])


def plot_one(p: int, norm: str, rkgsi, gauss):
    fs = merged_fig_style(p, norm)
    fig, ax = plt.subplots(figsize=fs["figsize"])
    # RKGSI q = 0, 1, 2
    for q in (0, 1, 2):
        pts = sorted(
            [r for r in rkgsi if r["p"] == p and r["q"] == q],
            key=lambda r: r["h"],
        )
        if not pts:
            continue
        sid = f"RKGSI_q{q}"
        st = merged_series_style(RKGSI_STYLES[sid], fs, sid)
        x = [math.log10(r["h"]) for r in pts]
        y = [math.log10(r[norm]) for r in pts]
        ax.plot(x, y, label=st["label"].format(p=p, q=q + 2), color=st["color"],
                linestyle=st["linestyle"], marker=st["marker"],
                markersize=st.get("markersize", fs["markersize"]),
                markeredgewidth=st.get("markeredgewidth",
                                       fs["markeredgewidth"]),
                linewidth=st.get("linewidth", fs["linewidth"]))

    # Gauss integration reference run
    pts = sorted([r for r in gauss if r["p"] == p], key=lambda r: r["h"])
    if pts:
        st = merged_series_style(GAUSS_STYLE, fs, "GI")
        x = [math.log10(r["h"]) for r in pts]
        y = [math.log10(r[norm]) for r in pts]
        ax.plot(x, y, label=st["label"].format(p=p), color=st["color"],
                linestyle=st["linestyle"], marker=st["marker"],
                markersize=st.get("markersize", fs["markersize"]),
                markeredgewidth=st.get("markeredgewidth",
                                       fs["markeredgewidth"]),
                linewidth=st.get("linewidth", fs["linewidth"]))

    ax.set_xlabel(r"$\log_{10} h$", fontsize=fs["label_fontsize"])
    ax.set_ylabel(YLAB[norm], fontsize=fs["label_fontsize"])
    ax.tick_params(labelsize=fs["tick_labelsize"])
    if fs["title"]:
        ax.set_title(fs["title"], fontsize=fs["title_fontsize"])
    ax.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.7)
    if fs["xlim"] is not None:
        ax.set_xlim(fs["xlim"])
    if fs["ylim"] is not None:
        ax.set_ylim(fs["ylim"])
    # The reference lines span the whole axes, so they are drawn after the
    # limits are fixed.
    for spec in theory_specs(fs, p, norm):
        add_reference_line(ax, spec)
    ax.legend(fontsize=fs["legend_fontsize"], frameon=False,
              loc=fs["legend_loc"], handlelength=fs["handlelength"],
              handletextpad=fs["handletextpad"],
              borderaxespad=fs["borderaxespad"],
              labelspacing=fs["labelspacing"])
    fig.tight_layout()

    out = OUT_DIR / f"circle_p{p}_{norm}.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rkgsi_src = rkgsi_files()
    if not rkgsi_src:
        raise SystemExit("no RKGSI CSV found in program/results/")
    rkgsi, rkgsi_from = rows_by_curve(rkgsi_src, lambda r: (r["p"], r["q"]))
    gauss, gauss_from = rows_by_curve(gauss_files(), lambda r: r["p"])

    print(f"RKGSI: {len(rkgsi)} row(s), each curve from its newest file")
    for (p, q), name in sorted(rkgsi_from.items()):
        print(f"  p = {p}, q = {q}: {name}")
    print(f"Gauss: {len(gauss)} row(s), each curve from its newest file")
    for p, name in sorted(gauss_from.items()):
        print(f"  p = {p}: {name}")
    for p in PS:
        for q in (0, 1, 2):
            if (p, q) not in rkgsi_from:
                print(f"  warning: no RKGSI rows for p = {p}, q = {q}")
        if p not in gauss_from:
            print(f"  warning: no GI rows for p = {p}")

    written = []
    for p in PS:
        for norm in NORMS:
            written.append(plot_one(p, norm, rkgsi, gauss))

    print("written:")
    for path in written:
        print(" ", path)


if __name__ == "__main__":
    main()
