#!/usr/bin/env python3
"""把正弦板的单 p 图按范数并排成 3 面板合并图。

每个面板直接用带斜率标注的 sinusoidal_p{p}_{norm}_slope.png（标注随图片嵌入），
三个面板横向排在一张画布上，每张图右下角标 (a)、(b)、(c)。
输出 .drawio / .png / .pdf。

用法:
    python program/plot_sinusoidal_panels.py            # 生成 p = 3, 4
    python program/plot_sinusoidal_panels.py 3          # 只生成 p = 3
"""
from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "manuscript" / "figs"

PS = (3, 4)
NORMS = ("L2", "H1", "H2")
LABELS = ("(a)", "(b)", "(c)")

W_PX, H_PX = 380, 527       # 每个面板的尺寸（原图 1167×1618 等比）
GAP = 22
X0, Y0, TITLE_H, CAP_H = 20, 12, 36, 34


def find_drawio() -> str:
    for cand in (
        os.environ.get("DRAWIO"),
        shutil.which("draw.io"),
        r"C:\Users\20499\Tools\drawio\draw.io.exe",
    ):
        if cand and Path(cand).is_file():
            return cand
    raise SystemExit("找不到 draw.io 可执行文件，请设置环境变量 DRAWIO")


def build_xml(p: int, sources) -> str:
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

    for j, src in enumerate(sources):
        x = X0 + j * (W_PX + GAP)
        b64 = base64.b64encode(src.read_bytes()).decode()
        cid += 1
        cells.append(
            f'        <mxCell id="i{cid}" value="" style="shape=image;imageAspect=0;'
            f'image=data:image/png,{b64};" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{x}" y="{TITLE_H}" width="{W_PX}" height="{H_PX}" '
            f'as="geometry" />\n        </mxCell>'
        )
        cid += 1
        cells.append(
            f'        <mxCell id="c{cid}" value="{LABELS[j]}" style="text;html=1;'
            f'align=right;verticalAlign=middle;fontFamily=Times New Roman;'
            f'fontSize=34;" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{x + W_PX - 80}" y="{TITLE_H + H_PX - 34}" '
            f'width="72" height="34" as="geometry" />\n        </mxCell>'
        )

    body = "\n".join(cells)
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<mxfile host="app.diagrams.net" agent="dsh" version="24.7.17" type="device">
  <diagram id="sinusoidal_p{p}_panels" name="sinusoidal_p{p}_panels">
    <mxGraphModel dx="900" dy="400" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{w}" pageHeight="{h}" math="0" shadow="0">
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
        sources = [FIG_DIR / f"sinusoidal_p{p}_{norm}_slope.png" for norm in NORMS]
        missing = [s for s in sources if not s.is_file()]
        if missing:
            raise SystemExit(f"缺少源图: {', '.join(str(m) for m in missing)}")

        out_drawio = FIG_DIR / f"sinusoidal_p{p}_panels.drawio"
        out_drawio.write_text(build_xml(p, sources), encoding="utf-8", newline="\n")

        for ext, extra in (("png", ["--scale", "2", "--border", "0"]),
                           ("pdf", ["--border", "0"])):
            out = FIG_DIR / f"sinusoidal_p{p}_panels.{ext}"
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
