#!/usr/bin/env python3
"""把圆板的单 p 图按范数并排成 3 面板合并图（斜率标注可编辑）。

每个面板的底图是不带标注的 circle_p{p}_{norm}.png，
斜率标注（O(h^n) 文本框与引线）从同名的 _slope.drawio 里按比例缩放后
复制到面板里，因此在面板 drawio 中可以直接拖动、改字。

三个面板的坐标轴框统一对齐到同一位置（不同图的左边距、上边距不一样，
直接缩放会导致面板间距不一致）。

用法:
    python program/plot_circle_panels.py            # 生成 p = 3, 4
    python program/plot_circle_panels.py 3          # 只生成 p = 3
"""
from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib.image as mpimg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "manuscript" / "figs"
SRC_DIR = ROOT / "program" / "figures" / "circle_plots"

PS = (2, 3, 4)
NORMS = ("L2", "H1", "H2")
LABELS = ("(a)", "(b)", "(c)")

W_PX, H_PX = 380, 527       # 每个面板的格子尺寸
GAP = 22
X0, Y0, TITLE_H, CAP_H = 20, 12, 36, 34
AX_L, AX_T, AX_W, AX_H = 72, 18, 296, 452   # 三个面板统一的坐标轴框（面板内）
LABEL_SIZE = 26             # (a)(b)(c)：textwidth 下约等于正文 10pt
NOTE_FONT = 21              # O(h^n) 标注：同样对齐正文 10pt


def find_drawio() -> str:
    for cand in (
        os.environ.get("DRAWIO"),
        shutil.which("draw.io"),
        r"C:\Users\20499\Tools\drawio\draw.io.exe",
    ):
        if cand and Path(cand).is_file():
            return cand
    raise SystemExit("找不到 draw.io 可执行文件，请设置环境变量 DRAWIO")


def axes_box(png: Path):
    """找出一张图里坐标轴框的像素位置，返回 (左, 上, 宽, 高, 图宽, 图高)。"""
    im = mpimg.imread(str(png))
    dark = im[..., :3].min(axis=2) < 0.72
    h, w = dark.shape
    cols = np.where(dark.sum(axis=0) > 0.55 * h)[0]
    rows = np.where(dark.sum(axis=1) > 0.55 * w)[0]
    cols = cols[(cols > 3) & (cols < w - 4)]
    rows = rows[(rows > 3) & (rows < h - 4)]
    return int(cols.min()), int(rows.min()), int(cols.max() - cols.min()), \
        int(rows.max() - rows.min()), w, h


def read_annot(annot: Path):
    """读出 _slope.drawio 里所有标注单元，连同原图的宽高。"""
    root = ET.parse(annot).getroot()
    model = root.find(".//mxGraphModel")
    w = float(model.get("pageWidth"))
    h = float(model.get("pageHeight"))
    cells = []
    for cell in model.find("root"):
        if cell.get("id") in (None, "0", "1", "img"):
            continue
        cells.append(cell)
    return w, h, cells


def scaled_cells(cells, scale, ox, oy, tag):
    """把标注单元按 (sx, sy) 缩放并平移到面板内。"""
    sx, sy = scale
    s = (sx + sy) / 2
    out = []
    for cell in cells:
        cell = ET.fromstring(ET.tostring(cell))   # deep copy
        cid = cell.get("id")
        cell.set("id", f"{tag}_{cid}")
        for attr in ("source", "target"):
            ref = cell.get(attr)
            if ref:
                cell.set(attr, f"{tag}_{ref}")
        style = cell.get("style", "")
        is_text = "fontSize=40" in style
        k = (NOTE_FONT / (40 * s)) if is_text else 1.0
        style = style.replace("fontSize=40", f"fontSize={NOTE_FONT:.0f}")
        style = style.replace("strokeWidth=2", f"strokeWidth={2 * s:.1f}")
        cell.set("style", style)

        geo = cell.find("mxGeometry")
        if cell.get("vertex") == "1" and geo is not None:
            x = float(geo.get("x") or 0) * sx + ox
            y = float(geo.get("y") or 0) * sy + oy
            ww = float(geo.get("width") or 0) * sx
            hh = float(geo.get("height") or 0) * sy
            if is_text:
                # 字号加大后框也按比例加大，底边保持不动，引线仍贴框底
                y -= hh * (k - 1.0)
                ww *= k
                hh *= k
            geo.set("x", f"{x:.1f}")
            geo.set("y", f"{y:.1f}")
            geo.set("width", f"{ww:.1f}")
            geo.set("height", f"{hh:.1f}")
        elif cell.get("edge") == "1" and geo is not None:
            for pt in geo.iter("mxPoint"):
                px = float(pt.get("x") or 0) * sx + ox
                py = float(pt.get("y") or 0) * sy + oy
                pt.set("x", f"{px:.1f}")
                pt.set("y", f"{py:.1f}")
        out.append(cell)
    return out


def build_xml(p: int, sources, annots) -> str:
    n = len(sources)
    w = X0 * 2 + n * W_PX + (n - 1) * GAP
    h = TITLE_H + Y0 + H_PX + CAP_H
    cells = []
    cid = 10

    cid += 1
    cells.append(
        f'        <mxCell id="t{cid}" value="p = {p}" style="text;html=1;'
        f'align=center;verticalAlign=middle;fontFamily=Times New Roman;'
        f'fontSize=16;fontStyle=1;" vertex="1" parent="1">\n'
        f'          <mxGeometry x="{X0}" y="{Y0}" width="{n * W_PX + (n - 1) * GAP}" '
        f'height="26" as="geometry" />\n        </mxCell>'
    )

    for j, (src, annot) in enumerate(zip(sources, annots)):
        cell_x = X0 + j * (W_PX + GAP)
        cell_y = TITLE_H
        ax_l, ax_t, ax_w, ax_h, img_w, img_h = axes_box(src)
        # 横向按宽度、纵向按高度分别归一，三块坐标轴框完全一致
        sx = AX_W / ax_w
        sy = AX_H / ax_h
        ox = cell_x + AX_L - ax_l * sx
        oy = cell_y + AX_T - ax_t * sy

        b64 = base64.b64encode(src.read_bytes()).decode()
        cid += 1
        cells.append(
            f'        <mxCell id="i{cid}" value="" style="shape=image;imageAspect=0;'
            f'image=data:image/png,{b64};" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{ox:.1f}" y="{oy:.1f}" '
            f'width="{img_w * sx:.1f}" height="{img_h * sy:.1f}" '
            f'as="geometry" />\n        </mxCell>'
        )
        cid += 1
        cells.append(
            f'        <mxCell id="c{cid}" value="{LABELS[j]}" style="text;html=1;'
            f'align=right;verticalAlign=middle;fontFamily=Times New Roman;'
            f'fontSize={LABEL_SIZE};" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{cell_x + W_PX - 70}" y="{cell_y + H_PX - 30}" '
            f'width="64" height="30" as="geometry" />\n        </mxCell>'
        )

        # 斜率标注（从 _slope.drawio 复制、缩放）
        aw, ah, acells = read_annot(annot)
        for cell in scaled_cells(acells, (sx, sy), ox, oy, f"p{j}"):
            cells.append("        " + ET.tostring(cell, encoding="unicode"))

    body = "\n".join(cells)
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<mxfile host="app.diagrams.net" agent="dsh" version="24.7.17" type="device">
  <diagram id="circle_p{p}_panels" name="circle_p{p}_panels">
    <mxGraphModel dx="900" dy="400" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{w}" pageHeight="{h}" math="1" shadow="0">
      <root><mxCell id="0" /><mxCell id="1" parent="0" />
{body}
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
'''


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    ps = tuple(int(a) for a in args) if args else PS

    drawio = find_drawio()
    written = []
    for p in ps:
        sources = [SRC_DIR / f"circle_p{p}_{norm}.png" for norm in NORMS]
        annots = [FIG_DIR / f"circle_p{p}_{norm}_slope.drawio" for norm in NORMS]
        missing = [s for s in sources + annots if not s.is_file()]
        if missing:
            raise SystemExit(f"缺少文件: {', '.join(str(m) for m in missing)}")

        out_drawio = FIG_DIR / f"circle_p{p}_panels.drawio"
        out_drawio.write_text(build_xml(p, sources, annots),
                               encoding="utf-8", newline="\n")

        for ext, extra in (("png", ["--scale", "2", "--border", "0"]),
                           ("pdf", ["--border", "0"])):
            out = FIG_DIR / f"circle_p{p}_panels.{ext}"
            subprocess.run([drawio, "--export", "--format", ext, *extra,
                            "--output", str(out), str(out_drawio)], check=False)
            if out.is_file():
                written.append(out)
        written.append(out_drawio)

    print("written:")
    for path in written:
        print(" ", path)


if __name__ == "__main__":
    main()
