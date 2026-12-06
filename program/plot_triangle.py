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
independently in FIGURE_OVERRIDES below, the series styles in SERIES_STYLES and
METHOD_STYLES.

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
FIG_H = 3.6
DPI = 300

YLAB = {
    "L2": r"$\log_{10}\Vert e\Vert_{L_2}$",
    "H1": r"$\log_{10}\Vert e\Vert_{H_1}$",
    "H2": r"$\log_{10}\Vert e\Vert_{H_2}$",
}
NORM_SUB = {"L2": "L_2", "H1": "H_1", "H2": "H_2"}

# ===========================================================================
# Style configuration -- edit this block
# ===========================================================================

DEFAULT_FIG_STYLE = {
    "figsize": (FIG_W, FIG_H),
    "legend_loc": "best",
    "legend_fontsize": 7,
    "handlelength": 3.0,
    "handletextpad": 0.6,
    "borderaxespad": 0.4,
    "labelspacing": 0.35,
    "legend_ncols": None,   # None -> 3 below the axes, 1 inside
    "legend_below": None,   # None -> True when the figure holds more than 6 curves
    "title": None,          # None -> "$p = ..., H_i error$"
    "xlim": None,
    "ylim": None,
    "theory_style": {"color": "black", "linestyle": "--", "linewidth": 1.0},
}

# Per-figure overrides.  Keys are (p, norm); any DEFAULT_FIG_STYLE field can be
# overridden, and "series" overrides one curve at a time -- by p (`"p3"`) or by
# p and method (`"p3_Gauss"`).
FIGURE_OVERRIDES = {
    # (2, "L2"): {"legend_loc": "upper right"},
    # (4, "H2"): {"series": {"p4_Gauss": {"marker": "D"}}},
}

# Base styles of the curves, one per p (the RKGSI sweep only runs q = p - 2);
# the colour and the marker identify p for both methods.
SERIES_STYLES = {
    2: {"color": "C0", "linestyle": "-", "marker": "o"},
    3: {"color": "C1", "linestyle": "-", "marker": "s"},
    4: {"color": "C2", "linestyle": "-", "marker": "^"},
}

# Style of the two integration schemes: solid with filled markers for RKGSI,
# dashed with hollow markers for Gauss.  The labels carry the p-dependent q of
# the RKGSI moment field; Gauss has no moment degree.
METHOD_STYLES = {
    "RKGSI": {"linestyle": "-", "fillstyle": "full", "alpha": 1.0},
    "Gauss": {"linestyle": "--", "fillstyle": "none", "alpha": 0.95},
}
METHOD_LABEL = {
    "RKGSI": r"$\mathrm{{RKGSI}},\ p={p}\ (q={q})$",
    "Gauss": r"$\mathrm{{Gauss}},\ p={p}$",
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


def merged_fig_style(p: int, norm: str):
    style = dict(DEFAULT_FIG_STYLE)
    style.update(FIGURE_OVERRIDES.get((p, norm), {}))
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


def add_reference_line(ax, slope: int, label: str, style: dict):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xa = x0 + 0.05*(x1 - x0)
    xb = x0 + 0.30*(x1 - x0)
    yb = y1 - 0.10*(y1 - y0)
    ya = yb - slope*(xb - xa)
    if ya < y0 + 0.05*(y1 - y0):
        ya = y0 + 0.05*(y1 - y0)
        yb = ya + slope*(xb - xa)
    ax.plot([xa, xb], [ya, yb], label=label, zorder=1, **style)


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
                markersize=5.0, markeredgewidth=1.1, linewidth=1.3,
                alpha=st["alpha"])
        drew = True
    return drew


def finish(ax, p, norm, fig_style, single: bool, slopes=None):
    ax.set_xlabel(r"$\log_{10} h$")
    ax.set_ylabel(YLAB[norm])
    if single:
        ax.set_title(fig_style["title"] or
                     rf"$p = {p},\ {NORM_SUB[norm]}\ \mathrm{{error}}$")
    else:
        ax.set_title(fig_style["title"] or
                     rf"${NORM_SUB[norm]}\ \mathrm{{error}}$")
    ax.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.7)
    for pp, slope, style in slopes:
        label = (rf"$\mathrm{{theory}}: {slope}$" if single
                 else rf"$\mathrm{{theory}}\ p={pp}: {slope}$")
        add_reference_line(ax, slope, label, style)
    if fig_style["xlim"] is not None:
        ax.set_xlim(fig_style["xlim"])
    if fig_style["ylim"] is not None:
        ax.set_ylim(fig_style["ylim"])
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
    finish(ax, p, norm, fs, single=True,
           slopes=[(p, theory_slope(p, norm), fs["theory_style"])])
    fig.tight_layout()
    out = OUT_DIR / f"triangle_p{p}_{norm}.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_combined(rows, norm: str):
    fs = merged_fig_style(4, norm)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    slopes = []
    for p in PS:
        if draw(ax, rows, p, norm, fs):
            ref = dict(fs["theory_style"])
            ref["color"] = SERIES_STYLES[p]["color"]
            ref["linewidth"] = 0.9
            ref["alpha"] = 0.85
            slopes.append((p, theory_slope(p, norm), ref))
    if not slopes:
        plt.close(fig)
        return None
    finish(ax, 4, norm, fs, single=False, slopes=slopes)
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
