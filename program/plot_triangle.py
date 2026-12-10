#!/usr/bin/env python3
"""Plot the equilateral-triangle-plate results with matplotlib.

Both integration schemes of the manuscript are drawn in the same figures:

    RKGSI  : program/triangle_rkgsi.jl   ->  results/triangle_rkgsi_*.csv
    Gauss  : program/triangle_gauss.jl   ->  results/triangle_gauss_*.csv

Output: 3 (p = 2, 3, 4) x 3 (L2, H1, H2) = 9 figures, plus one combined figure
per norm

    program/figures/triangle_plots/triangle_p2_L2.png
    program/figures/triangle_plots/triangle_p2_H1.png
    ...
    program/figures/triangle_plots/triangle_convergence_L2.png

Each (p, norm) figure holds the RKGSI and the Gauss curve of that p together
with the theory reference slope; the combined figure overlays the three p of
both methods for one norm.  The style of every figure can be edited
independently in FIGURE_OVERRIDES below -- every figure, including the combined
one, has its own entry for xlim, ylim and theory_lines -- the series styles in
SERIES_STYLES and METHOD_STYLES.  No title is drawn unless FIGURE_OVERRIDES sets
one; font sizes, line width and marker size are per figure as well, and the
reference slopes never show
up in the legend: they are described by THEORY_LINE below and can be given per
figure through the "theory_lines" field (number of lines, height, fade, colour).

Only one mesh ladder is plotted: the newest result file defines the ladder, and
only the files recorded with that same `ndiv` ladder are read (newest wins for a
repeated (p, ndiv)), so RKGSI and Gauss are always compared on the same meshes
(currently ndiv = 5, 10, 20, 40).  Merging several files of a family is opt-in (`--merge`)
and is only useful when the p were swept separately; it can mix different
ladders, because files recorded with another ndiv set are not replaced by the
newest one.  A single CSV path may also be given as the first argument, in
which case only that file (and hence only that method) is read.

The horizontal axis is log10 h with h = 2a/(sqrt(3) ndiv) the side of the
equilateral cells of the regular triangular lattice, so the four meshes
ndiv = 5, 10, 20, 40 are equally spaced.  Note that the exact solution of
triangle.tex is a polynomial of degree five, i.e. one degree higher than the
highest approximation (p = 4) that the sweeps test; the theory slopes below are
the optimal RKGSI rates of Section 4 and do not depend on the exact solution.

Usage:
    python program/plot_triangle.py                       # newest mesh ladder
    python program/plot_triangle.py <results.csv>          # one given file
    python program/plot_triangle.py --merge                # merge all files

Dependencies:
    python3 -m pip install matplotlib
    # or: uv run --with matplotlib python program/plot_triangle.py
"""

from __future__ import annotations

import csv
import glob
import math
import os
import sys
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
OUT_DIR = ROOT / "program" / "figures" / "triangle_plots"

PS = (2, 3, 4)
NORMS = ("L2", "H1", "H2")

# File prefix of every method, in the order of the curves.
METHOD_PREFIX = {"RKGSI": "triangle_rkgsi", "Gauss": "triangle_gauss"}
METHODS = tuple(METHOD_PREFIX)

FIG_W = 4.0
FIG_H = 5.5
DPI = 300

YLAB = {
    "L2": r"$\log_{10}\Vert e\Vert_{L_2}$",
    "H1": r"$\log_{10}\Vert e\Vert_{H_1}$",
    "H2": r"$\log_{10}\Vert e\Vert_{H_2}$",
}

# ===========================================================================
# Style configuration -- edit this block
# ===========================================================================

# Sizes, thicknesses and fonts of one figure.  Every field can be overridden per
# figure in FIGURE_OVERRIDES, and per curve through "series" (linewidth,
# markeredgewidth, markersize).
DEFAULT_FIG_STYLE = {
    "figsize": (FIG_W, FIG_H),
    "title": None,          # None -> no title; a string is drawn as the title
    "title_fontsize": 10,
    "label_fontsize": 10,   # x and y axis labels
    "tick_labelsize": 9,    # tick labels
    "linewidth": 1.3,       # curve thickness
    "markersize": 5.0,      # symbol size
    "markeredgewidth": 1.1, # symbol edge
    "legend_loc": "best",
    "legend_fontsize": 7,
    "handlelength": 3.0,
    "handletextpad": 0.6,
    "borderaxespad": 0.4,
    "labelspacing": 0.35,
    "legend_ncols": None,   # None -> 3 below the axes, 1 inside
    "legend_below": None,   # None -> True when the figure holds more than 6 curves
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
# FIGURE_OVERRIDES[(key, norm)]["theory_lines"] replaces THEORY_LINE for that
# figure only.  Per entry:
#
#   "slope" : integer rate, or None -> the analytic rate of p (see "p")
#   "p"     : p whose analytic rate is used when "slope" is None (optional;
#             defaults to the p of the figure; in the combined figure an entry
#             without "slope" and "p" is drawn once per p, in the colour of p)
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

# Key of the combined figures (all p in one axes) in FIGURE_OVERRIDES.
COMBINED = "all"

# Per-figure overrides.  Every figure has its own entry, so xlim, ylim and
# theory_lines are configured one figure at a time: keys are (p, norm) for the
# (p, norm) figures and (COMBINED, norm) for the combined figure of one norm.
# Any DEFAULT_FIG_STYLE field can be overridden, and "series" overrides one
# curve at a time -- by p (`"p3"`) or by p and method (`"p3_Gauss"`).  A None
# value means "automatic".
FIGURE_OVERRIDES = {
    # ---- p = 2 ----------------------------------------------------------
    (2, "L2"): {"xlim": None, "ylim": None, "theory_lines": None},
    (2, "H1"): {"xlim": None, "ylim": None, "theory_lines": None},
    (2, "H2"): {"xlim": None, "ylim": None, "theory_lines": None},
    # ---- p = 3 ----------------------------------------------------------
    (3, "L2"): {"xlim": None, "ylim": None, "theory_lines": None},
    (3, "H1"): {"xlim": None, "ylim": None, "theory_lines": None},
    (3, "H2"): {"xlim": None, "ylim": None, "theory_lines": None},
    # ---- p = 4 ----------------------------------------------------------
    (4, "L2"): {"xlim": None, "ylim": None, "theory_lines": None},
    (4, "H1"): {"xlim": None, "ylim": None, "theory_lines": None},
    (4, "H2"): {"xlim": None, "ylim": None, "theory_lines": None},
    # ---- combined figure, all p of one norm -----------------------------
    (COMBINED, "L2"): {"xlim": (-0.70, 0.45), "ylim": (-7.78, -0.31), "theory_lines": [
            {"p": 2, "y": 0.917, "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
            {"p": 3, "y": 0.853, "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
            {"p": 4, "y": 0.738, "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
        ]
    },
    (COMBINED, "H1"): {"xlim": (-0.70, 0.45), "ylim": (-6.62, -0.29), "theory_lines": [
            {"p": 2, "y": 0.927, "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
            {"p": 3, "y": 0.830, "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
            {"p": 4, "y": 0.715, "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
        ]
    },
    (COMBINED, "H2"): {"xlim": (-0.70, 0.45), "ylim": (-4.78, -0.01), "theory_lines": [
            {"p": 2, "y": 0.923, "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
            {"p": 3, "y": 0.851, "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
            {"p": 4, "y": 0.740, "style": {"color": "black", "linestyle": "--", "linewidth": 1.0}},
        ]
    },

    # Example: a single figure with three reference lines of different slope,
    # interval, height and colour.
    #
    # (3, "H2"): {
    #     "xlim": (-0.5, 0.5),
    #     "ylim": (-3.0, -0.5),
    #     "title": r"$p = 3$",
    #     "title_fontsize": 12,
    #     "label_fontsize": 12,
    #     "tick_labelsize": 11,
    #     "linewidth": 2.0,
    #     "markersize": 7.0,
    #     "markeredgewidth": 1.4,
    #     "series": {"p3_Gauss": {"marker": "D", "linewidth": 1.0,
    #                             "markersize": 4.0}},
    #     "theory_lines": [
    #         {"slope": 1, "y": 0.95, "fade": 0.4,
    #          "style": {"color": "red", "linestyle": ":"}},
    #         {"p": 2, "y": 0.80, "fade": 0.7},
    #         {"y": 0.50, "style": {"linewidth": 2.0}},
    #     ],
    # },
}

# Base styles of the curves, one per p (the RKGSI sweep only runs q = p - 2);
# the colour and the marker identify p for both methods.
SERIES_STYLES = {
    2: {"color": "C0", "linestyle": "-", "marker": "o"},
    3: {"color": "C1", "linestyle": "-", "marker": "s"},
    4: {"color": "C2", "linestyle": "-", "marker": "^"},
}

# Style of the two integration schemes: solid with filled markers for RKGSI,
# solid with hollow markers for GI.  The labels carry the p-dependent q of
# the RKGSI moment field; Gauss has no moment degree.
METHOD_STYLES = {
    "RKGSI": {"linestyle": "-", "fillstyle": "full", "alpha": 1.0},
    "Gauss": {"linestyle": "-", "fillstyle": "none", "alpha": 0.95},
}
METHOD_LABEL = {
    "RKGSI": r"$\mathrm{{RKGSI}}(p={p},\ q={q})$",
    "Gauss": r"$\mathrm{{GI}}(p={p})$",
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
            ndiv = _float(row, "ndiv")
            method = (row.get("method") or "").strip() or default_method(path)
            rows.append({"p": int(p), "h": h, "method": method,
                         "ndiv": int(ndiv) if ndiv is not None else 0, **vals})
    return rows


def default_method(path: Path) -> str:
    """RKGSI files carry no `method` column; identify them by the file name."""
    for method, prefix in METHOD_PREFIX.items():
        if path.name.startswith(prefix + "_"):
            return method
    return "RKGSI"


def result_csvs(prefix: str):
    """All result CSVs of one family, oldest first."""
    return [Path(p) for p in sorted(
        [p for p in glob.glob(str(RESULT_DIR / f"{prefix}_*.csv"))
         if not p.endswith(("_rates.csv", "_config.csv"))],
        key=os.path.getmtime,
    )]


def file_ndivs(path: Path):
    """The ndiv ladder recorded in one result file."""
    return tuple(sorted({r["ndiv"] for r in read_results(path) if r["ndiv"]}))


def pick_files():
    """Result files per method that share the ladder of the newest file."""
    families = {m: result_csvs(METHOD_PREFIX[m]) for m in METHODS}
    newest = [(os.path.getmtime(p), p) for m in METHODS for p in families[m]]
    if not newest:
        raise SystemExit(
            "no triangle_rkgsi_*.csv or triangle_gauss_*.csv found in "
            f"{RESULT_DIR}")
    ladder = file_ndivs(max(newest)[1])
    chosen = {}
    for method in METHODS:
        paths = [path for path in families[method] if file_ndivs(path) == ladder]
        if paths:
            chosen[method] = paths
    return chosen, ladder


def merge_files():
    """All files of every method (may mix different ladders)."""
    families = {m: result_csvs(METHOD_PREFIX[m]) for m in METHODS}
    if not any(families.values()):
        raise SystemExit(
            "no triangle_rkgsi_*.csv or triangle_gauss_*.csv found in "
            f"{RESULT_DIR}")
    return {m: paths for m, paths in families.items() if paths}, None


def merge_results(paths):
    """Rows of several files: for each (method, p, ndiv) the newest row wins."""
    merged = {}
    origin = {}
    for path in paths:
        for row in read_results(path):
            key = (row["method"], row["p"], row["ndiv"] or round(math.log10(row["h"]), 6))
            merged[key] = row
            origin[key] = path.name
    rows = list(merged.values())
    return rows, origin


def merged_fig_style(key, norm: str):
    """Style of one figure: `key` is a p, or COMBINED for the combined one."""
    style = dict(DEFAULT_FIG_STYLE)
    style.update(FIGURE_OVERRIDES.get((key, norm), {}))
    return style


def series_style(p: int, method: str, fig_style: dict):
    style = dict(SERIES_STYLES[p])
    style.update(METHOD_STYLES.get(method, {}))
    overrides = fig_style.get("series", {})
    style.update(overrides.get(f"p{p}_{method}", {}))
    style.update(overrides.get(f"p{p}", {}))
    style["label"] = METHOD_LABEL.get(method, METHOD_LABEL["RKGSI"]).format(
        p=p, q=p - 2)
    return style


def theory_slope(p: int, norm: str) -> int:
    """Optimal RKGSI rate for the given p and error norm (Section 4)."""
    if norm == "L2":
        return 2 if p == 2 else p + 1
    if norm == "H1":
        return p
    return p - 1


def theory_specs(fig_style: dict, p: int, norm: str, drawn):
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
        if spec["slope"] is not None:
            specs.append(spec)
        elif pp is not None:
            spec["slope"] = theory_slope(pp, norm)
            specs.append(spec)
        elif len(drawn) > 1:
            # Combined figure: a line per p, coloured by p unless the entry
            # gives its own style.
            own = entry.get("style", {})
            for d in drawn:
                sub = dict(spec)
                sub["style"] = dict(style)
                sub["slope"] = theory_slope(d, norm)
                if "color" not in own:
                    sub["style"]["color"] = faded(SERIES_STYLES[d]["color"],
                                                  spec["fade"])
                if "linewidth" not in own:
                    sub["style"]["linewidth"] = 0.9
                if "alpha" not in own:
                    sub["style"]["alpha"] = 0.85
                specs.append(sub)
        else:
            spec["slope"] = theory_slope(p, norm)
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


def points_of(rows, p: int, method: str):
    return sorted([r for r in rows if r["p"] == p and r["method"] == method],
                  key=lambda r: r["h"])


def present_methods(rows):
    return tuple(m for m in METHODS if any(r["method"] == m for r in rows))


def draw(ax, rows, p: int, norm: str, fig_style: dict):
    drew = False
    for method in present_methods(rows):
        pts = points_of(rows, p, method)
        if not pts:
            continue
        st = series_style(p, method, fig_style)
        x = [math.log10(r["h"]) for r in pts]
        y = [math.log10(r[norm]) for r in pts]
        ax.plot(x, y, label=st["label"], color=st["color"],
                linestyle=st["linestyle"], marker=st["marker"],
                fillstyle=st["fillstyle"], markeredgecolor=st["color"],
                markersize=st.get("markersize", fig_style["markersize"]),
                markeredgewidth=st.get("markeredgewidth",
                                       fig_style["markeredgewidth"]),
                linewidth=st.get("linewidth", fig_style["linewidth"]),
                alpha=st["alpha"])
        drew = True
    return drew


def finish(ax, p, norm, fig_style, drawn):
    ax.set_xlabel(r"$\log_{10} h$", fontsize=fig_style["label_fontsize"])
    ax.set_ylabel(YLAB[norm], fontsize=fig_style["label_fontsize"])
    ax.tick_params(labelsize=fig_style["tick_labelsize"])
    if fig_style["title"]:
        ax.set_title(fig_style["title"], fontsize=fig_style["title_fontsize"])
    ax.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.7)
    if fig_style["xlim"] is not None:
        ax.set_xlim(fig_style["xlim"])
    if fig_style["ylim"] is not None:
        ax.set_ylim(fig_style["ylim"])
    # The reference lines span the whole axes, so they are drawn after the
    # limits are fixed.
    for spec in theory_specs(fig_style, p, norm, drawn):
        add_reference_line(ax, spec)
    # A crowded figure (both integration schemes) gets the legend below the
    # axes, so that it cannot cover the curves.
    ncurves = len(ax.get_legend_handles_labels()[0])
    below = fig_style["legend_below"]
    below = (ncurves > 6) if below is None else below
    ncols = fig_style["legend_ncols"] or (3 if below else 1)
    place = ({"loc": "upper center", "bbox_to_anchor": (0.5, -0.18)}
             if below else {"loc": fig_style["legend_loc"]})
    ax.legend(fontsize=fig_style["legend_fontsize"], frameon=False,
              ncols=ncols, **place,
              handlelength=fig_style["handlelength"],
              handletextpad=fig_style["handletextpad"],
              borderaxespad=fig_style["borderaxespad"],
              labelspacing=fig_style["labelspacing"])


def plot_one(rows, p: int, norm: str):
    fs = merged_fig_style(p, norm)
    fig, ax = plt.subplots(figsize=fs["figsize"])
    if not draw(ax, rows, p, norm, fs):
        plt.close(fig)
        return None
    finish(ax, p, norm, fs, [p])
    fig.tight_layout()
    out = OUT_DIR / f"triangle_p{p}_{norm}.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_combined(rows, norm: str):
    fs = merged_fig_style(COMBINED, norm)
    fig, ax = plt.subplots(figsize=fs["figsize"])
    drawn = [p for p in PS if draw(ax, rows, p, norm, fs)]
    if not drawn:
        plt.close(fig)
        return None
    finish(ax, drawn[-1], norm, fs, drawn)
    fig.tight_layout()
    out = OUT_DIR / f"triangle_convergence_{norm}.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    unknown = flags - {"--merge"}
    if unknown:
        raise SystemExit(f"unknown option(s): {sorted(unknown)}")

    if args:
        paths = [Path(args[0])]
        if not paths[0].is_file():
            raise SystemExit(f"no such file: {paths[0]}")
        chosen = {default_method(paths[0]): paths}
        ladder = None
    elif "--merge" in flags:
        chosen, ladder = merge_files()
    else:
        # One mesh ladder only: for every method the files recorded with the
        # ladder of the newest file (newest wins on a repeated (p, ndiv)).
        chosen, ladder = pick_files()

    rows, origin = merge_results([p for paths in chosen.values() for p in paths])
    if not rows:
        raise SystemExit("no valid rows in the result files")
    ladders = sorted({r["ndiv"] for r in rows if r["ndiv"]})
    print(f"results: {len(chosen)} method(s), {len(rows)} row(s), p = "
          f"{sorted({r['p'] for r in rows})}, "
          f"ndiv = {ladder if ladder else ladders}")
    for method, paths in chosen.items():
        for path in paths:
            n = sum(1 for v in origin.values() if v == path.name)
            if n:
                print(f"  {method:5s} {path.name}: {n} row(s) used")

    written = []
    for p in PS:
        for norm in NORMS:
            out = plot_one(rows, p, norm)
            if out is not None:
                written.append(out)
    for norm in NORMS:
        out = plot_combined(rows, norm)
        if out is not None:
            written.append(out)

    print("written:")
    for path in written:
        print(" ", path)


if __name__ == "__main__":
    main()
